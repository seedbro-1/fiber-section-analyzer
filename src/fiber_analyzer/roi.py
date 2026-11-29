"""Conservative sample ROI detection using KDTree local fiber density."""

from __future__ import annotations

import cv2
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

from .config import RoiConfig


def compute_sample_roi(
    centers: np.ndarray,
    diameters_px: np.ndarray,
    shape: tuple[int, int],
    cfg: RoiConfig | None = None,
    *,
    max_diameter_px: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Identify coherent dense sample clusters while dropping isolated outliers.

    Multiple substantial fiber clusters (e.g., bundles split by resin gaps) are
    preserved via a dual absolute/relative area cutoff:
    `max(min_cluster_fibers * typical_area, min_cluster_ratio * largest_cluster)`.
    """
    cfg = cfg or RoiConfig()
    h, w = shape
    if len(centers) == 0:
        return np.zeros((h, w), dtype=bool), np.zeros(0, dtype=bool)

    valid = np.isfinite(diameters_px) & (diameters_px > 0)
    if max_diameter_px is not None:
        valid &= diameters_px <= max_diameter_px
    if int(valid.sum()) < cfg.min_neighbors:
        return np.zeros((h, w), dtype=bool), np.zeros(len(centers), dtype=bool)

    typical = float(np.median(diameters_px[valid]))
    points = centers[valid]
    counts = cKDTree(points).query_ball_point(
        points, cfg.neighbor_radius_mult * typical, return_length=True
    )
    core_points = points[counts >= cfg.min_neighbors]
    if len(core_points) == 0:
        return np.zeros((h, w), dtype=bool), np.zeros(len(centers), dtype=bool)

    scale = cfg.downsample_scale
    roi_small = np.zeros(((h + scale - 1) // scale, (w + scale - 1) // scale), dtype=np.uint8)
    paint_radius = max(1, round(0.7 * typical / scale))
    for cx, cy in core_points:
        cv2.circle(roi_small, (round(cx / scale), round(cy / scale)), paint_radius, 1, -1)

    close_radius = max(1, round(0.6 * typical / scale))
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (2 * close_radius + 1, 2 * close_radius + 1)
    )
    roi_small = cv2.morphologyEx(roi_small, cv2.MORPH_CLOSE, kernel)

    comp_labels, _ = ndi.label(roi_small)
    sizes = np.bincount(comp_labels.ravel())
    sizes[0] = 0
    if sizes.max() == 0:
        return np.zeros((h, w), dtype=bool), np.zeros(len(centers), dtype=bool)

    cutoff = max(
        cfg.min_cluster_fibers * (typical / scale) ** 2,
        cfg.min_cluster_ratio * float(sizes.max()),
    )
    accepted = np.flatnonzero(sizes >= cutoff)
    accepted = accepted[accepted != 0]

    roi_clean = ndi.binary_fill_holes(np.isin(comp_labels, accepted)).astype(np.uint8)
    roi_full = cv2.resize(roi_clean, (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)

    xy = np.rint(centers).astype(int)
    inside = roi_full[np.clip(xy[:, 1], 0, h - 1), np.clip(xy[:, 0], 0, w - 1)]
    return roi_full, inside
