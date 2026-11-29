"""256px tile quality gating (physics sharpness default, optional TileNet CNN, or bypass)."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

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
    """Full-image tile quality mask and gate metadata."""

    quality_mask: np.ndarray
    tiles: list[TileScore]
    usable_area_fraction: float
    passes_gate: bool
    backend: str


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


def evaluate_quality(gray: np.ndarray, cfg: QualityConfig) -> QualityResult:
    """Dispatch tile quality evaluation according to cfg.backend."""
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
