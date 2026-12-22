"""Statistical aggregation, overlay rendering, and extreme-tail review generation."""

from __future__ import annotations

import math

import cv2
import numpy as np
import pandas as pd

ALLOWED_VERDICTS = [
    "valid",
    "merged",
    "split_or_fragment",
    "artifact",
    "blurry",
]


def summarize_fibers(kept_df: pd.DataFrame, sample_name: str) -> dict[str, object]:
    """Compute sample mean and sample CV% (ddof=1) for retained fibers."""
    n = int(len(kept_df))
    if n < 2:
        raise ValueError(f"At least 2 retained fibers are required for CV calculation, got {n}")

    row: dict[str, object] = {
        "sample": sample_name,
        "n_fibers": n,
    }
    for col, prefix in (
        ("area_um2", "area"),
        ("circularity", "circularity"),
        ("equiv_diam_um", "equiv_diam"),
    ):
        vals = kept_df[col].to_numpy(dtype=float)
        if not np.isfinite(vals).all() or float(vals.mean()) <= 0:
            raise ValueError(f"Invalid measurement values in column '{col}'")
        mean = float(vals.mean())
        cv_pct = float(vals.std(ddof=1) / mean * 100.0)
        suffix = "_um2" if col == "area_um2" else ("_um" if col == "equiv_diam_um" else "")
        row[f"{prefix}_mean{suffix}"] = round(mean, 4)
        row[f"{prefix}_cv_pct"] = round(cv_pct, 4)
    return row


def render_overlay(
    rgb: np.ndarray,
    mask: np.ndarray,
    kept_labels: set[int] | np.ndarray,
    roi_mask: np.ndarray,
    quality_mask: np.ndarray,
) -> np.ndarray:
    """Render an RGB diagnostic overlay with quality shading, green ROI, and red fiber edges."""
    canvas = rgb.copy()

    # Shade unusable quality tiles softly in warm amber
    unusable = ~quality_mask
    if np.any(unusable):
        tint = np.array([210, 95, 25], dtype=np.float32)
        canvas[unusable] = (0.65 * canvas[unusable].astype(np.float32) + 0.35 * tint).astype(
            np.uint8
        )

    # Draw retained instance boundaries in bright red (RGB)
    kept_arr = np.asarray(list(kept_labels), dtype=np.int64)
    if kept_arr.size > 0:
        kept_mask = np.where(np.isin(mask, kept_arr), mask, 0)
        edge = np.zeros(mask.shape, dtype=np.uint8)
        # forward + backward differences: mark boundary pixels on the kept-fiber
        # side in all four directions, otherwise top/left arcs adjacent to
        # background are silently dropped (half-outline bug)
        edge[:-1, :] |= ((kept_mask[:-1, :] != kept_mask[1:, :]) & (kept_mask[:-1, :] > 0)).astype(
            np.uint8
        )
        edge[1:, :] |= ((kept_mask[1:, :] != kept_mask[:-1, :]) & (kept_mask[1:, :] > 0)).astype(
            np.uint8
        )
        edge[:, :-1] |= ((kept_mask[:, :-1] != kept_mask[:, 1:]) & (kept_mask[:, :-1] > 0)).astype(
            np.uint8
        )
        edge[:, 1:] |= ((kept_mask[:, 1:] != kept_mask[:, :-1]) & (kept_mask[:, 1:] > 0)).astype(
            np.uint8
        )
        edge = cv2.dilate(edge, np.ones((2, 2), dtype=np.uint8))
        canvas[edge > 0] = (235, 40, 45)

    # Draw ROI boundary in green (RGB)
    if np.any(roi_mask):
        contours, _ = cv2.findContours(
            roi_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        cv2.drawContours(canvas, contours, -1, (45, 220, 75), 3)

    return canvas


def _select_tail_rows(kept_df: pd.DataFrame, k: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Select smallest k and largest k retained fibers sorted by area_um2."""
    if kept_df.empty or k <= 0:
        empty = kept_df.iloc[0:0]
        return empty, empty
    ordered = kept_df.sort_values("area_um2", ascending=True).reset_index(drop=True)
    smallest = ordered.head(k).copy()
    smallest["tail_group"] = "smallest"
    largest = ordered.tail(k).iloc[::-1].copy()
    largest = largest[~largest["label"].isin(smallest["label"])].copy()
    largest["tail_group"] = "largest"
    return smallest, largest


def build_tails_manifest(kept_df: pd.DataFrame, k: int = 5) -> list[dict[str, object]]:
    """Build a JSON-ready human-in-the-loop review manifest for extreme-area fibers."""
    smallest, largest = _select_tail_rows(kept_df, k)
    combined = pd.concat([smallest, largest], ignore_index=True)
    records: list[dict[str, object]] = []
    for rank, row in enumerate(combined.itertuples(), start=1):
        records.append(
            {
                "review_index": rank,
                "tail_group": str(row.tail_group),
                "label": int(row.label),
                "area_um2": round(float(row.area_um2), 3),
                "equiv_diam_um": round(float(row.equiv_diam_um), 3),
                "circularity": round(float(row.circularity), 4),
                "aspect_ratio": round(float(row.aspect_ratio), 3),
                "centroid_x": round(float(row.centroid_x), 1),
                "centroid_y": round(float(row.centroid_y), 1),
                "verdict": "pending",
                "allowed_verdicts": ALLOWED_VERDICTS,
                "notes": "",
            }
        )
    return records


def _render_tail_card(
    rgb: np.ndarray,
    mask: np.ndarray,
    row: object,
    *,
    group_tag: str,
    tile_px: int = 240,
    header_px: int = 38,
) -> np.ndarray:
    """Render a single annotated crop card centered on one fiber instance."""
    h, w = rgb.shape[:2]
    diam = float(getattr(row, "equiv_diam_px", 64.0))
    half = max(60, int(round(1.8 * diam)))
    cx = int(round(float(row.centroid_x)))
    cy = int(round(float(row.centroid_y)))

    x0 = max(0, min(w - 2 * half, cx - half))
    y0 = max(0, min(h - 2 * half, cy - half))
    x1 = min(w, x0 + 2 * half)
    y1 = min(h, y0 + 2 * half)

    crop_rgb = rgb[y0:y1, x0:x1].copy()
    crop_mask = (mask[y0:y1, x0:x1] == int(row.label)).astype(np.uint8)
    contours, _ = cv2.findContours(crop_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(crop_rgb, contours, -1, (240, 45, 50), 2)

    resized = cv2.resize(crop_rgb, (tile_px, tile_px), interpolation=cv2.INTER_AREA)
    card = np.full((tile_px + header_px, tile_px, 3), 24, dtype=np.uint8)
    card[header_px:, :] = resized

    title = f"{group_tag} #{int(row.label)} | A={float(row.area_um2):.1f}"
    sub = f"C={float(row.circularity):.2f} AR={float(row.aspect_ratio):.2f}"
    color = (90, 200, 255) if group_tag == "MIN" else (255, 190, 80)
    cv2.putText(card, title, (8, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.43, color, 1, cv2.LINE_AA)
    cv2.putText(card, sub, (8, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (220, 220, 220), 1, cv2.LINE_AA)
    return card


def render_tails_review(
    rgb: np.ndarray,
    mask: np.ndarray,
    kept_df: pd.DataFrame,
    k: int = 5,
    *,
    tile_px: int = 240,
) -> np.ndarray:
    """Render a 2-row contact sheet showing the smallest-k and largest-k retained fibers."""
    smallest, largest = _select_tail_rows(kept_df, k)
    cols = max(1, k)
    header_px = 38
    card_h = tile_px + header_px
    gap = 8
    grid = np.full((2 * card_h + 3 * gap, cols * tile_px + (cols + 1) * gap, 3), 16, dtype=np.uint8)

    for row_idx, (frame, tag) in enumerate(((smallest, "MIN"), (largest, "MAX"))):
        for col_idx, item in enumerate(frame.itertuples()):
            if col_idx >= cols:
                break
            card = _render_tail_card(rgb, mask, item, group_tag=tag, tile_px=tile_px)
            y = gap + row_idx * (card_h + gap)
            x = gap + col_idx * (tile_px + gap)
            grid[y : y + card_h, x : x + tile_px] = card
    return grid


def compute_border_margin_px(props_df: pd.DataFrame) -> int:
    """Compute protective border margin equal to median equivalent fiber radius."""
    if props_df.empty:
        return 1
    median_area = float(props_df["area_px"].median())
    if not math.isfinite(median_area) or median_area <= 0:
        return 1
    return max(1, round(math.sqrt(median_area / math.pi)))
