"""Configuration dataclasses for the fiber cross-section analysis pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal


@dataclass(slots=True)
class CalibrationConfig:
    """Spatial calibration and physical fiber scale limits."""

    px_per_um: float = 6.8
    expected_diam_px: float = 64.0
    max_diam_um: float = 18.0


@dataclass(slots=True)
class QualityConfig:
    """Quality gating parameters (physics tiles, unbiased_v4 4-level gate, CNN, or none)."""

    backend: Literal["physics", "unbiased_v4", "cnn", "none"] = "physics"
    tile_size: int = 256
    min_usable_area_fraction: float = 0.20
    # Legacy physics tile thresholds
    min_laplacian_var: float = 80.0
    min_tenengrad: float = 40.0
    min_contrast: float = 25.0
    # unbiased_v4 Level 1 (256px tile gate)
    v4_tile_min_fg_frac: float = 0.15
    v4_tile_min_cellprob: float = 3.5
    v4_tile_min_edge_snr: float = 1.25
    v4_tile_min_border_grad: float = 6.5
    # unbiased_v4 Level 2 (per-instance blur baseline)
    v4_inst_min_cellprob: float = 3.5
    v4_inst_min_border_grad: float = 6.0
    v4_inst_min_edge_snr: float = 1.15
    # unbiased_v4 Level 3 (Grip A: 8-sector boundary clarity)
    v4_grip_a_min_sector: float = 4.0
    v4_grip_a_min_weak2_mean: float = 5.5
    # unbiased_v4 Level 4 (Grip B: interior mosaic/seam)
    v4_grip_b_max_seam_px: float = 15.0
    v4_grip_b_dark_drop: float = 35.0
    v4_grip_b_max_dark_frac: float = 0.42
    v4_grip_b_max_step_p99: float = 42.0
    # Optional TileNet CNN checkpoint
    cnn_model_path: Path | None = None
    cnn_threshold: float = 0.99
    cnn_input_size: int = 96


@dataclass(slots=True)
class RoiConfig:
    """KDTree local-density sample ROI detection parameters."""

    neighbor_radius_mult: float = 2.6
    min_neighbors: int = 12
    min_cluster_fibers: float = 20.0
    min_cluster_ratio: float = 0.03
    downsample_scale: int = 4


@dataclass(slots=True)
class FragmentConfig:
    """Geometric rules for filtering incomplete fragments and suspected split pairs."""

    min_area_ratio: float = 0.45
    soft_area_ratio: float = 0.75
    mad_k: float = 3.0
    min_circularity: float = 0.82
    max_aspect_ratio: float = 1.5
    pair_max_single_ratio: float = 0.80
    pair_sum_min_ratio: float = 0.70
    pair_sum_max_ratio: float = 1.30
    pair_gap_ratio: float = 0.12
    pair_min_touch_ratio: float = 0.25
    pair_min_solidity: float = 0.88
    pair_max_aspect: float = 1.65
    pair_high_conf_small_ratio: float = 0.35
    allow_pair_merge: bool = False


@dataclass(slots=True)
class PipelineConfig:
    """Top-level configuration aggregating all pipeline stages."""

    calibration: CalibrationConfig = field(default_factory=CalibrationConfig)
    quality: QualityConfig = field(default_factory=QualityConfig)
    roi: RoiConfig = field(default_factory=RoiConfig)
    fragments: FragmentConfig = field(default_factory=FragmentConfig)
    segment_backend: Literal["watershed", "onnx", "cellpose"] = "watershed"
    onnx_model_path: Path | None = None
    onnx_threads: int = 0
    cellpose_model: str = "cpsam_v2"
    gpu: bool = False
    invert: bool = False
    clahe: bool = False
    tails_count: int = 5
    select_best1: bool = False
    check_overlap: bool = False
