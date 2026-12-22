"""Pure CPU (NumPy + OpenCV) Euler flow-field decoder and smooth 2x upsampler.

Zero PyTorch / Cellpose / SciPy dependencies — designed for standalone ONNX deployment.
"""

from __future__ import annotations

import cv2
import numpy as np
from skimage.measure import regionprops


def _follow_flows_cpu(
    dp_2x: np.ndarray,
    fg_ys: np.ndarray,
    fg_xs: np.ndarray,
    niter: int = 32,
    linear_steps: int = 16,
    step_scale: float = 0.2,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized cv2.remap Euler integration on 2x-downsampled grid."""
    _, h2, w2 = dp_2x.shape
    flow_yx = np.ascontiguousarray(np.transpose(dp_2x, (1, 2, 0)) * step_scale, dtype=np.float32)

    n_pts = fg_ys.size
    cols = 2048
    rows = (n_pts + cols - 1) // cols
    pad_n = rows * cols

    py = np.zeros(pad_n, dtype=np.float32)
    px = np.zeros(pad_n, dtype=np.float32)
    py[:n_pts] = fg_ys
    px[:n_pts] = fg_xs
    py2d = py.reshape(rows, cols)
    px2d = px.reshape(rows, cols)

    max_y = float(h2 - 1)
    max_x = float(w2 - 1)
    for i in range(niter):
        interp = cv2.INTER_LINEAR if i < linear_steps else cv2.INTER_NEAREST
        delta = cv2.remap(flow_yx, px2d, py2d, interp, borderMode=cv2.BORDER_REPLICATE)
        py2d += delta[..., 0]
        px2d += delta[..., 1]
        np.clip(py2d, 0.0, max_y, out=py2d)
        np.clip(px2d, 0.0, max_x, out=px2d)

    return np.rint(py[:n_pts]).astype(np.int32), np.rint(px[:n_pts]).astype(np.int32)


def _cluster_sinks_cpu(
    end_y: np.ndarray,
    end_x: np.ndarray,
    fg_ys: np.ndarray,
    fg_xs: np.ndarray,
    shape_2x: tuple[int, int],
    min_size_2x: int = 12,
) -> np.ndarray:
    """Histogram sink-basin clustering (pure NumPy + OpenCV)."""
    h2, w2 = shape_2x
    rpad = 12
    hp = h2 + 2 * rpad
    wp = w2 + 2 * rpad

    ey = np.clip(end_y + rpad, 0, hp - 1)
    ex = np.clip(end_x + rpad, 0, wp - 1)

    flat_end = ey * wp + ex
    h1 = np.bincount(flat_end, minlength=hp * wp).reshape(hp, wp).astype(np.float32)

    hmax = cv2.dilate(h1, np.ones((5, 5), np.uint8))
    seed_ys, seed_xs = np.nonzero((h1 >= hmax - 1e-6) & (h1 > 5.0))
    if len(seed_ys) == 0:
        return np.zeros(shape_2x, dtype=np.uint16)

    order = np.argsort(h1[seed_ys, seed_xs])
    seed_ys = seed_ys[order]
    seed_xs = seed_xs[order]

    n_seeds = len(seed_ys)
    valid_basin = h1 > 2.0
    m1 = np.zeros((hp, wp), dtype=np.int32)

    patches_valid = np.zeros((n_seeds, 11, 11), dtype=bool)
    for k in range(n_seeds):
        sy, sx = int(seed_ys[k]), int(seed_xs[k])
        y0, y1 = max(0, sy - 5), min(hp, sy + 6)
        x0, x1 = max(0, sx - 5), min(wp, sx + 6)
        py0, px0 = 5 - (sy - y0), 5 - (sx - x0)
        patches_valid[k, py0 : py0 + (y1 - y0), px0 : px0 + (x1 - x0)] = valid_basin[y0:y1, x0:x1]

    seed_masks = np.zeros((n_seeds, 11, 11), dtype=bool)
    seed_masks[:, 5, 5] = True
    for _ in range(5):
        dil = seed_masks.copy()
        dil[:, 1:, :] |= seed_masks[:, :-1, :]
        dil[:, :-1, :] |= seed_masks[:, 1:, :]
        dil[:, :, 1:] |= seed_masks[:, :, :-1]
        dil[:, :, :-1] |= seed_masks[:, :, 1:]
        seed_masks = dil & patches_valid

    for k in range(n_seeds):
        sy, sx = int(seed_ys[k]), int(seed_xs[k])
        y0, y1 = max(0, sy - 5), min(hp, sy + 6)
        x0, x1 = max(0, sx - 5), min(wp, sx + 6)
        py0, px0 = 5 - (sy - y0), 5 - (sx - x0)
        sub_m = seed_masks[k, py0 : py0 + (y1 - y0), px0 : px0 + (x1 - x0)]
        m1[y0:y1, x0:x1][sub_m] = k + 1

    labels_fg = m1[ey, ex]
    mask_2x = np.zeros(shape_2x, dtype=np.int32)
    mask_2x[fg_ys, fg_xs] = labels_fg

    counts = np.bincount(mask_2x.ravel())
    keep = np.flatnonzero(counts >= min_size_2x)
    keep = keep[keep != 0]
    if keep.size == 0:
        return np.zeros(shape_2x, dtype=np.uint16)

    remap = np.zeros(counts.size, dtype=np.int32)
    remap[keep] = np.arange(1, keep.size + 1, dtype=np.int32)
    return remap[mask_2x].astype(np.uint16)


def _upsample_smooth_2x_to_full(
    mask_2x: np.ndarray,
    full_shape: tuple[int, int],
    min_area_full: int = 50,
    sigma: float = 1.30,
    thresh: float = 0.485,
) -> np.ndarray:
    """Upsample 2x instance mask via Nyquist anti-aliased Gaussian + bicubic reconstruction."""
    fh, fw = full_shape
    h2, w2 = mask_2x.shape
    if mask_2x.max() == 0:
        return np.zeros(full_shape, dtype=np.uint16)

    out_mask = np.zeros(full_shape, dtype=np.uint16)
    best_score = np.full(full_shape, thresh, dtype=np.float32)

    for prop in regionprops(mask_2x):
        lbl = int(prop.label)
        y0, x0, y1, x1 = prop.bbox
        y0p, x0p = max(0, y0 - 4), max(0, x0 - 4)
        y1p, x1p = min(h2, y1 + 4), min(w2, x1 + 4)

        sub = (mask_2x[y0p:y1p, x0p:x1p] == lbl).astype(np.uint8)
        cnts, _ = cv2.findContours(sub, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        filled = np.zeros_like(sub)
        cv2.drawContours(filled, cnts, -1, 1, -1)

        smooth = cv2.GaussianBlur(filled.astype(np.float32), (0, 0), sigmaX=sigma, sigmaY=sigma)
        fy0, fx0 = y0p * 2, x0p * 2
        fy1, fx1 = min(fh, y1p * 2), min(fw, x1p * 2)
        up = cv2.resize(smooth, (fx1 - fx0, fy1 - fy0), interpolation=cv2.INTER_CUBIC)

        bs_sub = best_score[fy0:fy1, fx0:fx1]
        win = up > bs_sub
        if np.any(win):
            bs_sub[win] = up[win]
            out_mask[fy0:fy1, fx0:fx1][win] = lbl

    counts = np.bincount(out_mask.ravel())
    keep = np.flatnonzero(counts >= min_area_full)
    keep = keep[keep != 0]
    if keep.size == 0:
        return np.zeros(full_shape, dtype=np.uint16)

    remap = np.zeros(counts.size, dtype=np.uint16)
    remap[keep] = np.arange(1, keep.size + 1, dtype=np.uint16)
    return remap[out_mask]


def decode_flows_cpu_2x_to_full(
    dp_2x: np.ndarray,
    cellprob_2x: np.ndarray,
    full_shape: tuple[int, int] = (3044, 4032),
    *,
    cellprob_threshold: float = 0.0,
    niter: int = 32,
    linear_steps: int = 16,
    step_scale: float = 0.2,
    min_size_2x: int = 12,
    min_area_full: int = 50,
    smooth_sigma: float = 1.30,
    smooth_thresh: float = 0.485,
) -> tuple[np.ndarray, np.ndarray]:
    """Decode 2x (dP, cellprob) into full-resolution uint16 mask and float32 cellprob."""
    fh, fw = full_shape
    cp_full = cv2.resize(
        np.asarray(cellprob_2x, dtype=np.float32), (fw, fh), interpolation=cv2.INTER_LINEAR
    )

    fg_ys, fg_xs = np.nonzero(cellprob_2x > cellprob_threshold)
    if fg_ys.size == 0:
        return np.zeros(full_shape, dtype=np.uint16), cp_full

    end_y, end_x = _follow_flows_cpu(
        dp_2x,
        fg_ys,
        fg_xs,
        niter=niter,
        linear_steps=linear_steps,
        step_scale=step_scale,
    )
    mask_2x = _cluster_sinks_cpu(
        end_y,
        end_x,
        fg_ys,
        fg_xs,
        cellprob_2x.shape,
        min_size_2x=min_size_2x,
    )
    mask_full = _upsample_smooth_2x_to_full(
        mask_2x,
        full_shape=full_shape,
        min_area_full=min_area_full,
        sigma=smooth_sigma,
        thresh=smooth_thresh,
    )
    return mask_full, cp_full
