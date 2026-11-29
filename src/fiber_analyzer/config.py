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
    """256px tile quality gating parameters."""

    backend: Literal["physics", "cnn", "none"] = "physics"
    tile_size: int = 256
    min_usable_area_fraction: float = 0.20
    min_laplacian_var: float = 80.0
    min_tenengrad: float = 40.0
    min_contrast: float = 25.0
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
    segment_backend: Literal["watershed", "cellpose"] = "watershed"
    cellpose_model: str = "cpsam_v2"
    gpu: bool = False
    invert: bool = False
    clahe: bool = False
    tails_count: int = 5
