"""Unit tests for quality gating, KDTree ROI, and split-pair/fragment filtering."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from fiber_analyzer.config import FragmentConfig, QualityConfig, RoiConfig
from fiber_analyzer.fragments import filter_fragments
from fiber_analyzer.io import load_grayscale
from fiber_analyzer.quality import score_tiles_physics
from fiber_analyzer.roi import compute_sample_roi
from fiber_analyzer.segment import extract_properties

REPO_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_IMAGE = REPO_ROOT / "examples" / "sample_cross_section.png"


def test_physics_quality_distinguishes_sharp_blur_and_blank() -> None:
    """Physics sharpness accepts clear regions and rejects blurred or flat images."""
    cfg = QualityConfig()
    sharp = load_grayscale(SAMPLE_IMAGE)
    res_sharp = score_tiles_physics(sharp, cfg)
    assert res_sharp.passes_gate is True
    assert res_sharp.usable_area_fraction > 0.50

    blurred = cv2.GaussianBlur(sharp, (0, 0), 3.0)
    res_blur = score_tiles_physics(blurred, cfg)
    assert res_blur.passes_gate is False
    assert res_blur.usable_area_fraction == 0.0

    blank = np.full((512, 512), 128, dtype=np.uint8)
    res_blank = score_tiles_physics(blank, cfg)
    assert res_blank.passes_gate is False
    assert res_blank.usable_area_fraction == 0.0


def test_sample_roi_preserves_split_bundle_and_drops_outliers() -> None:
    """Two separated 36-fiber clusters are kept while distant stray points are excluded."""
    rng = np.random.default_rng(42)
    grid_a = np.array([(100 + 42 * (i % 6), 100 + 42 * (i // 6)) for i in range(36)], dtype=float)
    grid_b = np.array([(620 + 42 * (i % 6), 620 + 42 * (i // 6)) for i in range(36)], dtype=float)
    outliers = np.array([[40.0, 900.0], [950.0, 60.0], [920.0, 920.0]], dtype=float)

    centers = np.vstack([grid_a, grid_b, outliers])
    centers[:72] += rng.normal(0.0, 1.5, size=(72, 2))
    diameters = np.full(len(centers), 40.0, dtype=float)

    roi_mask, inside = compute_sample_roi(centers, diameters, (1024, 1024), RoiConfig())
    assert roi_mask.any()
    assert inside[:36].sum() >= 20
    assert inside[36:72].sum() >= 20
    assert not inside[72:].any()


def test_fragment_filter_detects_split_pair_and_fragment_scale_invariant() -> None:
    """Synthetic split semicircle pair and tiny fragment are flagged at arbitrary px_per_um."""
    mask = np.zeros((512, 512), dtype=np.uint16)

    # 8 intact reference circles of radius 30 px (diameter 60 px, distinct from 6.8 px/um scale)
    label_id = 1
    for row in range(2):
        for col in range(4):
            cx, cy = 80 + col * 100, 80 + row * 100
            cv2.circle(mask, (cx, cy), 30, label_id, -1)
            label_id += 1

    # 1 fiber split into two adjacent semicircles separated by a 2px gap
    split_canvas = np.zeros((100, 100), dtype=np.uint8)
    cv2.circle(split_canvas, (50, 50), 30, 1, -1)
    left_half = split_canvas.copy()
    left_half[:, 49:] = 0
    right_half = split_canvas.copy()
    right_half[:, :51] = 0
    mask[280:380, 80:180][left_half > 0] = label_id
    split_a = label_id
    label_id += 1
    mask[280:380, 80:180][right_half > 0] = label_id
    split_b = label_id
    label_id += 1

    # 1 tiny fragment (< 0.45 * median area)
    cv2.circle(mask, (350, 350), 12, label_id, -1)
    frag_id = label_id

    # Use px_per_um=3.4 (non-6.8) to verify scale invariance
    props = extract_properties(mask, px_per_um=3.4)
    filtered, pairs, _ = filter_fragments(props, mask, FragmentConfig())

    reasons = dict(zip(filtered["label"], filtered["fragment_reason"], strict=True))
    assert reasons[split_a] == "suspected_split_pair"
    assert reasons[split_b] == "suspected_split_pair"
    assert reasons[frag_id] == "suspected_fragment"
    assert all(reasons[k] == "" for k in range(1, 9))
    assert len(pairs) == 1
