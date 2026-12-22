"""Command-line interface for fiber-section-analyzer."""

from __future__ import annotations

import argparse
from pathlib import Path

from .config import CalibrationConfig, PipelineConfig, QualityConfig
from .pipeline import analyze_batch, analyze_field


def _add_shared_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--out", type=Path, required=True, help="Output directory")
    parser.add_argument(
        "--segment-backend",
        choices=["watershed", "onnx", "cellpose"],
        default="watershed",
        help="Instance segmentation backend (default: watershed)",
    )
    parser.add_argument(
        "--quality-backend",
        choices=["physics", "unbiased_v4", "cnn", "none"],
        default="physics",
        help="Quality gating backend (default: physics)",
    )
    parser.add_argument(
        "--onnx-model",
        type=Path,
        default=None,
        help="Custom .onnx model path (defaults to bundled fiber_20x_student.onnx)",
    )
    parser.add_argument(
        "--onnx-threads",
        type=int,
        default=0,
        help="ORT CPU intra-op thread count (0 = runtime default)",
    )
    parser.add_argument("--cnn-model", type=Path, default=None, help="Path to TileNet .pt weights")
    parser.add_argument("--cellpose-model", default="cpsam_v2", help="Cellpose model name or path")
    parser.add_argument("--px-per-um", type=float, default=6.8, help="Calibration scale in px/um")
    parser.add_argument("--diam-px", type=float, default=64.0, help="Expected fiber diameter in px")
    parser.add_argument(
        "--max-diam-um", type=float, default=18.0, help="Upper diameter cutoff in um (<=0 disables)"
    )
    parser.add_argument("--gpu", action="store_true", help="Enable CUDA for Cellpose")
    parser.add_argument("--invert", action="store_true", help="Invert grayscale polarity")
    parser.add_argument("--clahe", action="store_true", help="Apply CLAHE for segmentation only")
    parser.add_argument("--tails", type=int, default=5, help="Extreme fibers per tail to review")
    parser.add_argument(
        "--best1",
        action="store_true",
        help="Batch mode: select 1 lowest-excl_rate field per sample into best1_summary.csv",
    )
    parser.add_argument(
        "--check-overlap",
        action="store_true",
        help="Batch mode: run same-scale SIFT overlap screening into overlap_pairs.json",
    )


def _config_from_args(args: argparse.Namespace) -> PipelineConfig:
    return PipelineConfig(
        calibration=CalibrationConfig(
            px_per_um=args.px_per_um,
            expected_diam_px=args.diam_px,
            max_diam_um=args.max_diam_um,
        ),
        quality=QualityConfig(
            backend=args.quality_backend,
            cnn_model_path=args.cnn_model,
        ),
        segment_backend=args.segment_backend,
        onnx_model_path=args.onnx_model,
        onnx_threads=args.onnx_threads,
        cellpose_model=args.cellpose_model,
        gpu=args.gpu,
        invert=args.invert,
        clahe=args.clahe,
        tails_count=args.tails,
        select_best1=args.best1,
        check_overlap=args.check_overlap,
    )


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="fiber-analyze",
        description="Automated fiber cross-section segmentation, gating, and statistical analysis.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_parser = subparsers.add_parser("run", help="Analyze a single cross-section image")
    run_parser.add_argument("image", type=Path, help="Input image (.tif/.png/.jpg)")
    run_parser.add_argument("--sample", default=None, help="Sample identifier in output summary")
    _add_shared_args(run_parser)

    batch_parser = subparsers.add_parser("batch", help="Analyze a directory of images")
    batch_parser.add_argument("input_dir", type=Path, help="Directory of cross-section images")
    _add_shared_args(batch_parser)

    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint."""
    parser = build_parser()
    args = parser.parse_args(argv)
    cfg = _config_from_args(args)

    if args.command == "run":
        prov = analyze_field(args.image, args.out, cfg, sample_name=args.sample)
        print(
            f"[{prov['status']}] sample={prov['sample']} "
            f"raw={prov.get('n_raw_instances', 0)} kept={prov.get('n_kept_fibers', 0)}"
        )
        return 0

    results = analyze_batch(args.input_dir, args.out, cfg)
    accepted = sum(r["status"] == "accepted" for r in results)
    print(f"[batch] processed={len(results)} accepted={accepted} -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
