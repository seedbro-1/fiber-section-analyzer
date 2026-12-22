"""Unit tests for v0.2.0 additions: flow decoder, unbiased_v4 gate, Best-1, and ONNX bundle."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import cv2
import numpy as np
import pytest

from fiber_analyzer import (
    PipelineConfig,
    QualityConfig,
    __version__,
    analyze_field,
    infer_sample_name,
    select_best1_per_sample,
)
from fiber_analyzer.flow_decoder import decode_flows_cpu_2x_to_full
from fiber_analyzer.quality import evaluate_unbiased_v4
from fiber_analyzer.segment import DEFAULT_ONNX_META, DEFAULT_ONNX_MODEL

REPO_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_IMAGE = REPO_ROOT / "examples" / "sample_cross_section.png"


def test_version_and_bundled_onnx_assets() -> None:
    assert __version__ == "0.2.0"
    assert DEFAULT_ONNX_MODEL.is_file()
    assert DEFAULT_ONNX_META.is_file()
    assert DEFAULT_ONNX_MODEL.stat().st_size > 1_000_000


def test_flow_decoder_separates_two_synthetic_fibers() -> None:
    """Two radial inward flow basins decode into two clean full-res instances."""
    h2, w2 = 128, 128
    dp = np.zeros((2, h2, w2), dtype=np.float32)
    cp = np.full((h2, w2), -5.0, dtype=np.float32)
    yy, xx = np.mgrid[0:h2, 0:w2].astype(np.float32)

    for cy, cx in ((64.0, 40.0), (64.0, 88.0)):
        dy = cy - yy
        dx = cx - xx
        dist = np.hypot(dy, dx)
        inside = dist <= 18.0
        cp[inside] = 6.0
        norm = np.maximum(dist, 1e-6)
        dp[0, inside] = dy[inside] / norm[inside]
        dp[1, inside] = dx[inside] / norm[inside]

    mask_full, cp_full = decode_flows_cpu_2x_to_full(dp, cp, full_shape=(256, 256))
    assert mask_full.shape == (256, 256)
    assert cp_full.shape == (256, 256)
    labels = sorted(int(v) for v in np.unique(mask_full) if v > 0)
    assert len(labels) == 2


def test_unbiased_v4_gate_levels() -> None:
    """Level 2 catches low-cp/blur, Level 3 catches partial blur, Level 4 catches mosaic seam."""
    h, w = 256, 512
    gray = np.full((h, w), 40, dtype=np.uint8)
    mask = np.zeros((h, w), dtype=np.uint16)
    cp = np.full((h, w), -5.0, dtype=np.float32)

    # Fiber 1: sharp bright disk on dark background -> MUST PASS
    cv2.circle(gray, (80, 128), 40, 200, -1)
    cv2.circle(mask, (80, 128), 40, 1, -1)
    cv2.circle(cp, (80, 128), 40, 6.0, -1)

    # Fiber 2: low cellprob -> caught by Level 2 (bad_blur)
    cv2.circle(gray, (200, 128), 40, 200, -1)
    cv2.circle(mask, (200, 128), 40, 2, -1)
    cv2.circle(cp, (200, 128), 40, 2.0, -1)

    # Fiber 3: interior sharp horizontal seam -> caught by Level 4 (bad_grip_b)
    cv2.circle(gray, (320, 128), 40, 200, -1)
    cv2.circle(mask, (320, 128), 40, 3, -1)
    cv2.circle(cp, (320, 128), 40, 6.0, -1)
    gray[128:158, 295:345] = 120  # sharp horizontal intensity jump >= 14 across 50px

    # Fiber 4: half-edge smoothly defocused (no sharp interior seam) -> caught by Level 3
    disk = np.full((120, 120), 40, dtype=np.float32)
    cv2.circle(disk, (60, 60), 40, 200.0, -1)
    flat_defocus = np.full((120, 120), 140.0, dtype=np.float32)
    alpha = np.clip((np.arange(120, dtype=np.float32) - 45.0) / 30.0, 0.0, 1.0)[None, :]
    patch = np.clip(disk * alpha + flat_defocus * (1.0 - alpha), 0, 255).astype(np.uint8)
    gray[68:188, 380:500] = patch
    cv2.circle(mask, (440, 128), 40, 4, -1)
    cv2.circle(cp, (440, 128), 40, 6.0, -1)

    res = evaluate_unbiased_v4(gray, mask, cp, QualityConfig(backend="unbiased_v4"))
    assert res.backend == "unbiased_v4"
    assert 1 not in (res.bad_blur | res.bad_grip_a | res.bad_grip_b)
    assert 2 in res.bad_blur
    assert 3 in res.bad_grip_b
    assert 4 in res.bad_grip_a
    assert res.quality_flag is not None


def test_infer_sample_name_and_best1_selection() -> None:
    assert infer_sample_name("1114-1 20X 2") == "1114-1"
    assert infer_sample_name("1118-1_20X_(2)") == "1118-1"
    assert infer_sample_name("0911-3_p1") == "0911-3"
    assert infer_sample_name("1114-3 20X") == "1114-3"

    # Best-1 must pick lowest excl_rate, NOT lowest area_cv_pct!
    results = [
        {
            "sample": "S1 20X",
            "sample_group": "S1",
            "status": "accepted",
            "excl_rate": 0.25,
            "usable_area_fraction": 0.90,
            "n_kept_fibers": 1500,
            "summary": {"area_cv_pct": 5.0},
        },
        {
            "sample": "S1 20X 2",
            "sample_group": "S1",
            "status": "accepted",
            "excl_rate": 0.12,
            "usable_area_fraction": 0.70,
            "n_kept_fibers": 900,
            "summary": {"area_cv_pct": 12.0},
        },
        {
            "sample": "S1 20X 3",
            "sample_group": "S1",
            "status": "rejected_insufficient_usable_area",
            "excl_rate": 0.01,
            "usable_area_fraction": 0.10,
            "n_kept_fibers": 0,
            "summary": None,
        },
    ]
    best = select_best1_per_sample(results)
    assert len(best) == 1
    assert best[0]["sample"] == "S1 20X 2"


@pytest.mark.skipif(
    importlib.util.find_spec("onnxruntime") is None,
    reason="onnxruntime not installed in current venv",
)
def test_onnx_unbiased_v4_end_to_end(tmp_path: Path) -> None:
    cfg = PipelineConfig(
        segment_backend="onnx",
        quality=QualityConfig(backend="unbiased_v4"),
    )
    prov = analyze_field(SAMPLE_IMAGE, tmp_path / "onnx_out", cfg, sample_name="sample_onnx")
    assert prov["status"] in ("accepted", "rejected_insufficient_usable_area")
    assert (tmp_path / "onnx_out" / "overlay.png").is_file()
    assert (tmp_path / "onnx_out" / "provenance.json").is_file()
