"""Quality gating: physics tiles, unbiased_v4 4-level pure-image-quality gate, CNN, or none."""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np
from skimage.measure import regionprops

from .config import QualityConfig


@dataclass(slots=True)
class TileScore:
    """Quality score and decision for a single grid tile."""

    tile_id: str
    y: int
    x: int
    height: int
    width: int
    usable: bool
    score: float
    laplacian_var: float
    tenengrad: float
    contrast: float


@dataclass(slots=True)
class QualityResult:
    """Full-image quality mask and gate metadata."""

    quality_mask: np.ndarray
    tiles: list[TileScore]
    usable_area_fraction: float
    passes_gate: bool
    backend: str
    # Instance-level exclusions populated by unbiased_v4 (empty for legacy tile backends)
    bad_blur: set[int] = field(default_factory=set)
    bad_grip_a: set[int] = field(default_factory=set)
    bad_grip_b: set[int] = field(default_factory=set)
    quality_flag: np.ndarray | None = None


def _normalize_global(gray: np.ndarray) -> np.ndarray:
    """Normalize image intensity using global P02-P98 percentiles to reduce exposure drift."""
    p02, p98 = np.percentile(gray, [2.0, 98.0])
    span = max(float(p98 - p02), 1e-6)
    scaled = (gray.astype(np.float64) - float(p02)) / span * 255.0
    return np.clip(scaled, 0.0, 255.0)


def _iter_tiles(shape: tuple[int, int], tile_size: int):
    height, width = shape
    for y in range(0, height, tile_size):
        for x in range(0, width, tile_size):
            y1 = min(y + tile_size, height)
            x1 = min(x + tile_size, width)
            yield y, x, y1 - y, x1 - x


def score_tiles_physics(gray: np.ndarray, cfg: QualityConfig) -> QualityResult:
    """Score full-resolution 256px tiles via Laplacian variance, Tenengrad, and contrast."""
    norm = _normalize_global(gray)
    height, width = gray.shape
    quality_mask = np.zeros((height, width), dtype=bool)
    tiles: list[TileScore] = []
    usable_px = 0

    for y, x, th, tw in _iter_tiles((height, width), cfg.tile_size):
        patch = norm[y : y + th, x : x + tw]
        lap_var = float(cv2.Laplacian(patch, cv2.CV_64F).var())
        gx = cv2.Sobel(patch, cv2.CV_64F, 1, 0, ksize=3)
        gy = cv2.Sobel(patch, cv2.CV_64F, 0, 1, ksize=3)
        tenengrad = float(np.mean(gx**2 + gy**2))
        contrast = float(np.percentile(patch, 95.0) - np.percentile(patch, 5.0))
        usable = (
            lap_var >= cfg.min_laplacian_var
            and tenengrad >= cfg.min_tenengrad
            and contrast >= cfg.min_contrast
        )
        if usable:
            quality_mask[y : y + th, x : x + tw] = True
            usable_px += th * tw
        tiles.append(
            TileScore(
                tile_id=f"y{y}_x{x}",
                y=y,
                x=x,
                height=th,
                width=tw,
                usable=usable,
                score=lap_var,
                laplacian_var=lap_var,
                tenengrad=tenengrad,
                contrast=contrast,
            )
        )

    usable_frac = usable_px / max(height * width, 1)
    return QualityResult(
        quality_mask=quality_mask,
        tiles=tiles,
        usable_area_fraction=usable_frac,
        passes_gate=usable_frac >= cfg.min_usable_area_fraction,
        backend="physics",
    )


def evaluate_unbiased_v4(
    gray_gate: np.ndarray,
    mask: np.ndarray,
    cellprob: np.ndarray,
    cfg: QualityConfig,
) -> QualityResult:
    """Run the 4-level unbiased_v4 pure-image-quality gate (zero shape bias, no CLAHE).

    - Level 1: 256px tile gate (fg_frac, mean_cellprob, edge_snr, border_grad)
    - Level 2: per-instance blur baseline (mean_cellprob, border_grad, edge_snr)
    - Level 3: Grip A — 8-sector boundary weak-link clarity on erode(5x5) ring
    - Level 4: Grip B — interior mosaic seam / dark-drop / step_p99 on erode(9x9) core

    ``quality_flag`` codes: 0=background, 1=clean, 2=blur/GripA/outside-tile, 3=GripB.
    """
    h, w = gray_gate.shape
    mask_i32 = mask.astype(np.int32, copy=False)
    m_u16 = mask.astype(np.uint16, copy=False)
    max_lbl = int(mask_i32.max())

    if max_lbl == 0:
        return QualityResult(
            quality_mask=np.zeros((h, w), dtype=bool),
            tiles=[],
            usable_area_fraction=0.0,
            passes_gate=False,
            backend="unbiased_v4",
            quality_flag=np.zeros((h, w), dtype=np.uint8),
        )

    img_f = gray_gate.astype(np.float32)
    gx = cv2.Sobel(img_f, cv2.CV_32F, 1, 0, ksize=3) / 4.0
    gy = cv2.Sobel(img_f, cv2.CV_32F, 0, 1, ksize=3) / 4.0
    grad = np.hypot(gx, gy)

    er3 = cv2.erode(m_u16, np.ones((3, 3), np.uint8))
    border3 = (mask_i32 > 0) & (er3 != m_u16)
    er7 = cv2.erode(m_u16, np.ones((7, 7), np.uint8))
    interior7 = (mask_i32 > 0) & (er7 == m_u16)

    # Level 1: 256px tile gate (cover_edges=True)
    quality_mask = np.zeros((h, w), dtype=bool)
    tiles: list[TileScore] = []
    usable_px = 0
    for y, x, th, tw in _iter_tiles((h, w), cfg.tile_size):
        y1, x1 = y + th, x + tw
        tm = mask_i32[y:y1, x:x1]
        fg = tm > 0
        fg_frac = float(fg.mean())
        tb = border3[y:y1, x:x1]
        bg = 0.0
        snr = 0.0
        mean_cp = 0.0
        usable = False
        if fg_frac >= cfg.v4_tile_min_fg_frac and int(tb.sum()) >= 20:
            tg = grad[y:y1, x:x1]
            bg = float(np.median(tg[tb]))
            ti = interior7[y:y1, x:x1]
            ig = float(np.median(tg[ti])) if int(ti.sum()) >= 20 else bg
            snr = bg / max(ig, 1.0)
            mean_cp = float(cellprob[y:y1, x:x1][fg].mean())
            if (
                mean_cp >= cfg.v4_tile_min_cellprob
                and snr >= cfg.v4_tile_min_edge_snr
                and bg >= cfg.v4_tile_min_border_grad
            ):
                usable = True
                quality_mask[y:y1, x:x1] = True
                usable_px += th * tw
        tiles.append(
            TileScore(
                tile_id=f"y{y}_x{x}",
                y=y,
                x=x,
                height=th,
                width=tw,
                usable=usable,
                score=mean_cp,
                laplacian_var=0.0,
                tenengrad=bg,
                contrast=snr,
            )
        )

    usable_frac = usable_px / max(h * w, 1)

    # Level 2: Per-instance blur baseline
    m_flat = mask_i32.ravel()
    b_flat = np.where(border3, mask_i32, 0).ravel()
    i_flat = np.where(interior7, mask_i32, 0).ravel()

    cnt_all = np.bincount(m_flat, minlength=max_lbl + 1)
    sum_cp = np.bincount(m_flat, weights=cellprob.ravel().astype(np.float64), minlength=max_lbl + 1)
    cnt_b = np.bincount(b_flat, minlength=max_lbl + 1)
    sum_bg = np.bincount(b_flat, weights=grad.ravel().astype(np.float64), minlength=max_lbl + 1)
    cnt_i = np.bincount(i_flat, minlength=max_lbl + 1)
    sum_ig = np.bincount(i_flat, weights=grad.ravel().astype(np.float64), minlength=max_lbl + 1)

    all_lbls = np.flatnonzero(cnt_all > 0)
    all_lbls = all_lbls[all_lbls > 0]

    mean_cp_arr = sum_cp[all_lbls] / np.maximum(cnt_all[all_lbls], 1)
    b_grad_arr = sum_bg[all_lbls] / np.maximum(cnt_b[all_lbls], 1)
    i_grad_arr = np.where(
        cnt_i[all_lbls] > 0, sum_ig[all_lbls] / np.maximum(cnt_i[all_lbls], 1), b_grad_arr
    )
    edge_snr_arr = b_grad_arr / np.maximum(i_grad_arr, 1.0)
    bad_blur_mask = (
        (mean_cp_arr < cfg.v4_inst_min_cellprob)
        | (b_grad_arr < cfg.v4_inst_min_border_grad)
        | (edge_snr_arr < cfg.v4_inst_min_edge_snr)
    )
    bad_blur: set[int] = set(all_lbls[bad_blur_mask].astype(int).tolist())

    # Level 3: Grip A (8-sector boundary weak-link clarity)
    er5 = cv2.erode(m_u16, np.ones((5, 5), np.uint8))
    border5 = np.where((mask_i32 > 0) & (er5 != m_u16), mask_i32, 0)
    ys, xs = np.nonzero(mask_i32 > 0)
    lbls_all = mask_i32[ys, xs]
    cx = np.bincount(lbls_all, weights=xs, minlength=max_lbl + 1) / np.maximum(cnt_all, 1)
    cy = np.bincount(lbls_all, weights=ys, minlength=max_lbl + 1) / np.maximum(cnt_all, 1)

    bys, bxs = np.nonzero(border5 > 0)
    blbls = border5[bys, bxs]
    ang = np.arctan2(bys - cy[blbls], bxs - cx[blbls])
    sec = np.clip(((ang + np.pi) / (2.0 * np.pi) * 8.0).astype(np.int32), 0, 7)
    keys = blbls * 8 + sec
    bgrad5 = grad[bys, bxs]
    sec_cnt = np.bincount(keys, minlength=(max_lbl + 1) * 8).reshape(max_lbl + 1, 8)
    sec_sum = np.bincount(keys, weights=bgrad5, minlength=(max_lbl + 1) * 8).reshape(max_lbl + 1, 8)
    sec_mean = np.where(sec_cnt > 0, sec_sum / np.maximum(sec_cnt, 1), np.nan)

    # Level 4: Grip B (interior mosaic seam + dark-drop + step_p99)
    dx = np.abs(np.diff(img_f, axis=1, prepend=img_f[:, :1]))
    dy = np.abs(np.diff(img_f, axis=0, prepend=img_f[:1, :]))
    h_cand = ((dy >= 14.0) & (dx <= 3.0)).astype(np.float32)
    v_cand = ((dx >= 14.0) & (dy <= 3.0)).astype(np.float32)
    h_run = cv2.boxFilter(h_cand, -1, (7, 1), normalize=False) >= 5.0
    v_run = cv2.boxFilter(v_cand, -1, (1, 7), normalize=False) >= 5.0
    seam_mask = (h_run | v_run).astype(np.float32)
    max_axis_step = np.maximum(dx, dy)

    er9 = cv2.erode(m_u16, np.ones((9, 9), np.uint8))
    inner9 = np.where((mask_i32 > 0) & (er9 == m_u16), mask_i32, 0).astype(np.int32)
    seam_px_all = np.bincount(inner9.ravel(), weights=seam_mask.ravel(), minlength=max_lbl + 1)

    bad_a: set[int] = set()
    bad_b: set[int] = set()
    for lbl in all_lbls:
        lbl_i = int(lbl)
        if lbl_i in bad_blur:
            continue
        k_sec = np.sort(np.where(np.isnan(sec_mean[lbl_i]), 999.0, sec_mean[lbl_i]))
        if (
            float(k_sec[0]) < cfg.v4_grip_a_min_sector
            or float(k_sec[:2].mean()) < cfg.v4_grip_a_min_weak2_mean
        ):
            bad_a.add(lbl_i)
            continue
        if float(seam_px_all[lbl_i]) >= cfg.v4_grip_b_max_seam_px:
            bad_b.add(lbl_i)

    need_inner = set(all_lbls.astype(int).tolist()) - bad_blur - bad_a - bad_b
    if need_inner:
        for p in regionprops(inner9):
            lbl_i = int(p.label)
            if lbl_i not in need_inner:
                continue
            r0, c0, r1, c1 = p.bbox
            m_sub = inner9[r0:r1, c0:c1] == lbl_i
            sub = img_f[r0:r1, c0:c1][m_sub]
            if sub.size < 20:
                continue
            p90 = float(np.percentile(sub, 90))
            dark_frac = float((sub < (p90 - cfg.v4_grip_b_dark_drop)).mean())
            step_p99 = float(np.percentile(max_axis_step[r0:r1, c0:c1][m_sub], 99))
            if (
                dark_frac > cfg.v4_grip_b_max_dark_frac
                or step_p99 > cfg.v4_grip_b_max_step_p99
            ):
                bad_b.add(lbl_i)

    in_quality_full_all = fully_inside_quality(mask_i32, quality_mask, all_lbls)
    lut = np.zeros(max_lbl + 1, dtype=np.uint8)
    for lbl_i, full_ok in zip(all_lbls.astype(int).tolist(), in_quality_full_all, strict=True):
        if lbl_i in bad_b:
            lut[lbl_i] = 3
        elif (lbl_i in bad_blur) or (lbl_i in bad_a) or (not full_ok):
            lut[lbl_i] = 2
        else:
            lut[lbl_i] = 1
    qflag = lut[np.clip(mask_i32, 0, max_lbl)]

    return QualityResult(
        quality_mask=quality_mask,
        tiles=tiles,
        usable_area_fraction=usable_frac,
        passes_gate=usable_frac >= cfg.min_usable_area_fraction,
        backend="unbiased_v4",
        bad_blur=bad_blur,
        bad_grip_a=bad_a,
        bad_grip_b=bad_b,
        quality_flag=qflag,
    )


def _build_tilenet():
    """Lazily construct the 4-block grayscale CNN architecture."""
    import torch.nn as nn

    class TileNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            layers: list[nn.Module] = []
            channels = 1
            for width in (16, 32, 64, 96):
                layers.extend(
                    (
                        nn.Conv2d(channels, width, 3, padding=1),
                        nn.BatchNorm2d(width),
                        nn.ReLU(inplace=True),
                        nn.MaxPool2d(2),
                    )
                )
                channels = width
            self.features = nn.Sequential(*layers)
            self.head = nn.Sequential(
                nn.AdaptiveAvgPool2d((1, 1)),
                nn.Flatten(),
                nn.Linear(96, 32),
                nn.ReLU(),
                nn.Linear(32, 1),
            )

        def forward(self, x):
            return self.head(self.features(x)).flatten()

    return TileNet()


def score_tiles_cnn(gray: np.ndarray, cfg: QualityConfig) -> QualityResult:
    """Score 256px tiles using a trained TileNet PyTorch checkpoint."""
    if cfg.cnn_model_path is None:
        raise ValueError("cnn_model_path must be provided when quality backend is 'cnn'")
    try:
        import torch
    except ImportError as exc:
        raise ImportError(
            'CNN quality backend requires PyTorch. Install with: pip install -e ".[cnn]"'
        ) from exc

    checkpoint = torch.load(cfg.cnn_model_path, map_location="cpu", weights_only=True)
    model = _build_tilenet()
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    height, width = gray.shape
    coords = list(_iter_tiles((height, width), cfg.tile_size))
    size = cfg.cnn_input_size
    patches = [
        cv2.resize(gray[y : y + th, x : x + tw], (size, size), interpolation=cv2.INTER_AREA)
        for y, x, th, tw in coords
    ]
    tensor = torch.from_numpy(np.stack(patches)).unsqueeze(1).float().div(255.0)
    with torch.no_grad():
        probs = np.concatenate([model(chunk).sigmoid().numpy() for chunk in tensor.split(128)])

    quality_mask = np.zeros((height, width), dtype=bool)
    tiles: list[TileScore] = []
    usable_px = 0
    for (y, x, th, tw), prob in zip(coords, probs, strict=True):
        usable = float(prob) >= cfg.cnn_threshold
        if usable:
            quality_mask[y : y + th, x : x + tw] = True
            usable_px += th * tw
        tiles.append(
            TileScore(
                tile_id=f"y{y}_x{x}",
                y=y,
                x=x,
                height=th,
                width=tw,
                usable=usable,
                score=float(prob),
                laplacian_var=0.0,
                tenengrad=0.0,
                contrast=0.0,
            )
        )

    usable_frac = usable_px / max(height * width, 1)
    return QualityResult(
        quality_mask=quality_mask,
        tiles=tiles,
        usable_area_fraction=usable_frac,
        passes_gate=usable_frac >= cfg.min_usable_area_fraction,
        backend="cnn",
    )


def score_tiles_none(gray: np.ndarray, cfg: QualityConfig) -> QualityResult:
    """Bypass quality filtering and mark the entire image usable."""
    height, width = gray.shape
    tiles = [
        TileScore(
            tile_id=f"y{y}_x{x}",
            y=y,
            x=x,
            height=th,
            width=tw,
            usable=True,
            score=1.0,
            laplacian_var=0.0,
            tenengrad=0.0,
            contrast=0.0,
        )
        for y, x, th, tw in _iter_tiles((height, width), cfg.tile_size)
    ]
    return QualityResult(
        quality_mask=np.ones((height, width), dtype=bool),
        tiles=tiles,
        usable_area_fraction=1.0,
        passes_gate=True,
        backend="none",
    )


def evaluate_quality(
    gray: np.ndarray,
    cfg: QualityConfig,
    *,
    mask: np.ndarray | None = None,
    cellprob: np.ndarray | None = None,
) -> QualityResult:
    """Dispatch quality evaluation according to cfg.backend."""
    if cfg.backend == "unbiased_v4":
        if mask is None or cellprob is None:
            raise ValueError(
                "unbiased_v4 quality backend requires instance mask and cellprob "
                "(use segment_backend='onnx' or 'cellpose')"
            )
        return evaluate_unbiased_v4(gray, mask, cellprob, cfg)
    if cfg.backend == "physics":
        return score_tiles_physics(gray, cfg)
    if cfg.backend == "cnn":
        return score_tiles_cnn(gray, cfg)
    if cfg.backend == "none":
        return score_tiles_none(gray, cfg)
    raise ValueError(f"Unknown quality backend: {cfg.backend}")


def fully_inside_quality(
    mask: np.ndarray, quality_mask: np.ndarray, labels: np.ndarray | list[int]
) -> np.ndarray:
    """Return True for each label whose pixels all fall inside the usable region."""
    if mask.shape != quality_mask.shape:
        raise ValueError("Mask and quality_mask shapes differ")
    present = np.bincount(mask.ravel().astype(np.int64))
    outside = np.bincount(mask[~quality_mask].ravel().astype(np.int64), minlength=len(present))
    return np.array(
        [
            0 < int(lbl) < len(present) and present[int(lbl)] > 0 and outside[int(lbl)] == 0
            for lbl in labels
        ],
        dtype=bool,
    )


def image_border_labels(mask: np.ndarray, margin_px: int = 1) -> set[int]:
    """Return instance labels touching the image border margin (likely truncated fibers)."""
    if margin_px < 1:
        raise ValueError("margin_px must be at least 1")
    margin = min(margin_px, *mask.shape)
    edges = np.concatenate(
        (
            mask[:margin, :].ravel(),
            mask[-margin:, :].ravel(),
            mask[:, :margin].ravel(),
            mask[:, -margin:].ravel(),
        )
    )
    return {int(lbl) for lbl in np.unique(edges) if lbl > 0}
