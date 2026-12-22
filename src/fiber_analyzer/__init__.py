"""Public API for fiber-section-analyzer."""

from .batch_select import detect_sift_overlaps, infer_sample_name, select_best1_per_sample
from .config import (
    CalibrationConfig,
    FragmentConfig,
    PipelineConfig,
    QualityConfig,
    RoiConfig,
)
from .pipeline import analyze_batch, analyze_field

__version__ = "0.2.0"

__all__ = [
    "CalibrationConfig",
    "FragmentConfig",
    "PipelineConfig",
    "QualityConfig",
    "RoiConfig",
    "__version__",
    "analyze_batch",
    "analyze_field",
    "detect_sift_overlaps",
    "infer_sample_name",
    "select_best1_per_sample",
]
