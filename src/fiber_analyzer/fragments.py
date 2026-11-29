"""Geometric filtering of incomplete fragments and suspected split-fiber pairs."""

from __future__ import annotations

import math

import cv2
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from .config import FragmentConfig


def fragment_reason(
    area_px: float,
    median_px: float,
    mad_scale_px: float,
    circularity: float,
    aspect_ratio: float,
    cfg: FragmentConfig,
) -> str:
    """Classify a single instance as a suspected fragment or keep ('')."""
    if area_px < cfg.min_area_ratio * median_px:
        return "suspected_fragment"
    soft_limit = min(cfg.soft_area_ratio * median_px, median_px - cfg.mad_k * mad_scale_px)
    if area_px < soft_limit and (
        circularity < cfg.min_circularity or aspect_ratio > cfg.max_aspect_ratio
    ):
        return "suspected_fragment"
    return ""


def filter_fragments(
    props_df: pd.DataFrame,
    mask: np.ndarray,
    cfg: FragmentConfig | None = None,
) -> tuple[pd.DataFrame, list[dict[str, object]], dict[str, float | int]]:
    """Detect suspected split pairs and fragments purely in pixel units (scale-invariant).

    By default (``cfg.allow_pair_merge=False``), both halves of a suspected split pair
    are conservatively excluded from statistical aggregation without altering masks.
    """
    cfg = cfg or FragmentConfig()
    df = props_df.copy().reset_index(drop=True)
    if df.empty:
        df["fragment_reason"] = []
        df["paired_labels"] = []
        df["included_after_fragment_filter"] = []
        return df, [], {"median_area_px": 0.0, "mad_scale_px": 0.0, "neighbor_gap_px": 0}

    area = df["area_px"].to_numpy(dtype=float)
    median_px = float(np.median(area))
    mad_scale_px = float(1.4826 * np.median(np.abs(area - median_px)))
    median_diam_px = 2.0 * math.sqrt(median_px / math.pi)
    gap_px = max(2, round(cfg.pair_gap_ratio * median_diam_px))

    reasons = [
        fragment_reason(
            float(a),
            median_px,
            mad_scale_px,
            float(r.circularity),
            float(r.major_axis_px) / max(float(r.minor_axis_px), 1e-6),
            cfg,
        )
        for a, r in zip(area, df.itertuples(), strict=True)
    ]
    paired: list[list[str]] = [[] for _ in range(len(df))]
    pairs: list[dict[str, object]] = []

    xy = df[["centroid_x", "centroid_y"]].to_numpy(dtype=float)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * gap_px + 1, 2 * gap_px + 1))

    for i, j in sorted(cKDTree(xy).query_pairs(median_diam_px)):
        ai, aj = float(area[i]), float(area[j])
        if not (
            ai < cfg.pair_max_single_ratio * median_px
            and aj < cfg.pair_max_single_ratio * median_px
            and cfg.pair_sum_min_ratio * median_px <= ai + aj <= cfg.pair_sum_max_ratio * median_px
        ):
            continue

        ri, rj = df.iloc[i], df.iloc[j]
        aspect_i = float(ri.major_axis_px) / max(float(ri.minor_axis_px), 1e-6)
        aspect_j = float(rj.major_axis_px) / max(float(rj.minor_axis_px), 1e-6)
        if not (
            min(float(ri.circularity), float(rj.circularity)) < cfg.min_circularity
            or max(aspect_i, aspect_j) > cfg.max_aspect_ratio
        ):
            continue

        x0 = max(0, int(min(xy[i, 0], xy[j, 0]) - median_diam_px))
        x1 = min(mask.shape[1], int(max(xy[i, 0], xy[j, 0]) + median_diam_px) + 1)
        y0 = max(0, int(min(xy[i, 1], xy[j, 1]) - median_diam_px))
        y1 = min(mask.shape[0], int(max(xy[i, 1], xy[j, 1]) + median_diam_px) + 1)
        crop = mask[y0:y1, x0:x1]

        first = (crop == int(ri.label)).astype(np.uint8)
        second = (crop == int(rj.label)).astype(np.uint8)
        near_pixels = int((cv2.dilate(first, kernel) & second).sum())
        if near_pixels < cfg.pair_min_touch_ratio * median_diam_px:
            continue

        union = first | second
        points = cv2.findNonZero(union)
        if points is None:
            continue
        hull = cv2.convexHull(points)
        hull_mask = np.zeros_like(union)
        cv2.fillConvexPoly(hull_mask, hull, 1)
        solidity = float(union.sum()) / max(int(hull_mask.sum()), 1)
        _, (w, h), _ = cv2.minAreaRect(points)
        combined_aspect = max(w, h) / max(min(w, h), 1.0)
        if solidity < cfg.pair_min_solidity or combined_aspect > cfg.pair_max_aspect:
            continue

        reasons[i] = "suspected_split_pair"
        reasons[j] = "suspected_split_pair"
        paired[i].append(str(int(rj.label)))
        paired[j].append(str(int(ri.label)))
        pairs.append(
            {
                "label_a": int(ri.label),
                "label_b": int(rj.label),
                "sum_area_px": ai + aj,
                "near_pixels": near_pixels,
                "combined_solidity": solidity,
                "combined_aspect": combined_aspect,
            }
        )

    df["fragment_reason"] = reasons
    df["paired_labels"] = [";".join(items) for items in paired]
    df["included_after_fragment_filter"] = df["fragment_reason"].eq("")
    meta = {
        "median_area_px": median_px,
        "mad_scale_px": mad_scale_px,
        "neighbor_gap_px": gap_px,
    }
    return df, pairs, meta
