"""Batch-level sample grouping, same-scale SIFT overlap screening, and Best-1 selection."""

from __future__ import annotations

import re
from pathlib import Path

import cv2
import numpy as np

from .io import load_grayscale

_FIELD_SUFFIX_RE = re.compile(
    r"(?:[\s_-]+(?:20|10|5|40)x(?:\s*\(?\d+\)?)?|[\s_-]+p\d+|[\s_-]+\(\d+\))$",
    re.IGNORECASE,
)


def infer_sample_name(stem: str) -> str:
    """Strip common magnification/field suffixes (e.g. '1114-1 20X 2' -> '1114-1')."""
    name = stem.strip()
    while True:
        updated = _FIELD_SUFFIX_RE.sub("", name).strip()
        if updated == name or not updated:
            break
        name = updated
    return name


def detect_sift_overlaps(
    image_paths: list[Path],
    *,
    downsample_max_side: int = 1024,
    ratio_thresh: float = 0.75,
    min_good_matches: int = 30,
    min_inliers: int = 25,
    ransac_reproj_thresh: float = 5.0,
) -> list[dict[str, object]]:
    """Detect likely overlapping image pairs among same-scale fields via SIFT + RANSAC."""
    if len(image_paths) < 2 or not hasattr(cv2, "SIFT_create"):
        return []

    sift = cv2.SIFT_create(nfeatures=2000)
    features: list[tuple[Path, np.ndarray | None]] = []
    for path in image_paths:
        gray = load_grayscale(path)
        h, w = gray.shape
        scale = min(1.0, downsample_max_side / max(h, w, 1))
        if scale < 1.0:
            small = cv2.resize(
                gray,
                (max(1, round(w * scale)), max(1, round(h * scale))),
                interpolation=cv2.INTER_AREA,
            )
        else:
            small = gray
        kps, desc = sift.detectAndCompute(small, None)
        features.append((path, desc if desc is not None and len(kps) >= min_good_matches else None))

    matcher = cv2.BFMatcher(cv2.NORM_L2)
    overlaps: list[dict[str, object]] = []
    for i in range(len(features)):
        path_a, desc_a = features[i]
        if desc_a is None:
            continue
        kps_cache_a = None
        for j in range(i + 1, len(features)):
            path_b, desc_b = features[j]
            if desc_b is None:
                continue
            raw_matches = matcher.knnMatch(desc_a, desc_b, k=2)
            good = [
                m
                for pair in raw_matches
                if len(pair) == 2
                for m, n in (pair,)
                if m.distance < ratio_thresh * n.distance
            ]
            if len(good) < min_good_matches:
                continue
            if kps_cache_a is None:
                gray_a = load_grayscale(path_a)
                sa = min(1.0, downsample_max_side / max(gray_a.shape[0], gray_a.shape[1], 1))
                small_a = (
                    cv2.resize(
                        gray_a,
                        (max(1, round(gray_a.shape[1] * sa)), max(1, round(gray_a.shape[0] * sa))),
                        interpolation=cv2.INTER_AREA,
                    )
                    if sa < 1.0
                    else gray_a
                )
                kps_cache_a, _ = sift.detectAndCompute(small_a, None)
            gray_b = load_grayscale(path_b)
            sb = min(1.0, downsample_max_side / max(gray_b.shape[0], gray_b.shape[1], 1))
            small_b = (
                cv2.resize(
                    gray_b,
                    (max(1, round(gray_b.shape[1] * sb)), max(1, round(gray_b.shape[0] * sb))),
                    interpolation=cv2.INTER_AREA,
                )
                if sb < 1.0
                else gray_b
            )
            kps_b, _ = sift.detectAndCompute(small_b, None)
            if not kps_cache_a or not kps_b:
                continue
            pts_a = np.float32([kps_cache_a[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
            pts_b = np.float32([kps_b[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
            _, inlier_mask = cv2.findHomography(pts_a, pts_b, cv2.RANSAC, ransac_reproj_thresh)
            n_inliers = int(inlier_mask.sum()) if inlier_mask is not None else 0
            if n_inliers >= min_inliers:
                overlaps.append(
                    {
                        "image_a": path_a.name,
                        "image_b": path_b.name,
                        "good_matches": len(good),
                        "inliers": n_inliers,
                    }
                )
    return overlaps


def select_best1_per_sample(results: list[dict[str, object]]) -> list[dict[str, object]]:
    """Select the single most reliable accepted field per sample.

    Ranking criterion (never uses area CV%):
      1. lowest ``excl_rate`` (ascending)
      2. highest ``usable_area_fraction`` (descending)
      3. highest ``n_kept_fibers`` (descending)
    """
    grouped: dict[str, list[dict[str, object]]] = {}
    for res in results:
        if res.get("status") != "accepted":
            continue
        key = str(res.get("sample_group") or res.get("sample") or "")
        grouped.setdefault(key, []).append(res)

    selected: list[dict[str, object]] = []
    for sample_key in sorted(grouped.keys()):
        candidates = grouped[sample_key]
        best = min(
            candidates,
            key=lambda r: (
                float(r.get("excl_rate", 0.0)),
                -float(r.get("usable_area_fraction", 0.0)),
                -int(r.get("n_kept_fibers", 0)),
            ),
        )
        selected.append(best)
    return selected
