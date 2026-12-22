"""End-to-end single-field and batch analysis orchestration."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image

from .batch_select import detect_sift_overlaps, infer_sample_name, select_best1_per_sample
from .config import PipelineConfig
from .fragments import filter_fragments
from .io import list_images, load_grayscale, load_rgb, preprocess_grayscale
from .quality import evaluate_quality, fully_inside_quality, image_border_labels
from .roi import compute_sample_roi
from .segment import DEFAULT_ONNX_MODEL, segment_image_with_prob
from .stats import (
    build_tails_manifest,
    compute_border_margin_px,
    render_overlay,
    render_tails_review,
    summarize_fibers,
)


def _save_rgb_png(path: Path, rgb: np.ndarray) -> None:
    Image.fromarray(rgb).save(path, format="PNG")


def _serialize_config(cfg: PipelineConfig) -> dict[str, object]:
    data = asdict(cfg)
    if cfg.quality.cnn_model_path is not None:
        data["quality"]["cnn_model_path"] = str(cfg.quality.cnn_model_path)
    if cfg.onnx_model_path is not None:
        data["onnx_model_path"] = str(cfg.onnx_model_path)
    return data


def _create_onnx_session(cfg: PipelineConfig) -> Any | None:
    if cfg.segment_backend != "onnx":
        return None
    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise ImportError(
            "ONNX backend requires onnxruntime. "
            'Install it with: pip install -e ".[onnx]"'
        ) from exc
    model_path = Path(cfg.onnx_model_path) if cfg.onnx_model_path else DEFAULT_ONNX_MODEL
    if not model_path.is_file():
        raise FileNotFoundError(f"ONNX model not found: {model_path}")
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    if cfg.onnx_threads > 0:
        opts.intra_op_num_threads = cfg.onnx_threads
        opts.inter_op_num_threads = 1
    return ort.InferenceSession(
        str(model_path), sess_options=opts, providers=["CPUExecutionProvider"]
    )


def analyze_field(
    image_path: Path,
    out_dir: Path,
    cfg: PipelineConfig | None = None,
    *,
    sample_name: str | None = None,
    sample_group: str | None = None,
    onnx_session: Any | None = None,
) -> dict[str, object]:
    """Run full cross-section segmentation, gating, filtering, and reporting on one image."""
    cfg = cfg or PipelineConfig()
    image_path = Path(image_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sample = sample_name or image_path.stem
    group = sample_group or infer_sample_name(sample)

    rgb = load_rgb(image_path)
    gray_raw = load_grayscale(image_path)
    # Red line: never apply CLAHE to the physical quality-gating grayscale image
    gray_gate = preprocess_grayscale(gray_raw, invert=cfg.invert, clahe=False)
    gray_seg = preprocess_grayscale(gray_raw, invert=cfg.invert, clahe=cfg.clahe)

    mask, props_df, cellprob = segment_image_with_prob(
        gray_seg,
        backend=cfg.segment_backend,
        expected_diam_px=cfg.calibration.expected_diam_px,
        px_per_um=cfg.calibration.px_per_um,
        onnx_model_path=cfg.onnx_model_path,
        onnx_threads=cfg.onnx_threads,
        onnx_session=onnx_session,
        cellpose_model=cfg.cellpose_model,
        gpu=cfg.gpu,
    )

    quality_res = evaluate_quality(gray_gate, cfg.quality, mask=mask, cellprob=cellprob)
    audit_df = props_df.copy()

    bad_blur = quality_res.bad_blur
    bad_grip_a = quality_res.bad_grip_a
    bad_grip_b = quality_res.bad_grip_b
    bad_quality_set = bad_blur | bad_grip_a | bad_grip_b

    if audit_df.empty:
        audit_df["exclusion_reason"] = []
        audit_df["paired_labels"] = []
        audit_df["included"] = []
        audit_df.to_csv(out_dir / "audit.csv", index=False, encoding="utf-8-sig")
        roi_empty = np.zeros(mask.shape, dtype=bool)
        _save_rgb_png(
            out_dir / "overlay.png",
            render_overlay(rgb, mask, set(), roi_empty, quality_res.quality_mask),
        )
        provenance = {
            "sample": sample,
            "sample_group": group,
            "image_path": str(image_path),
            "status": "rejected_no_instances",
            "n_raw_instances": 0,
            "n_kept_fibers": 0,
            "usable_area_fraction": round(quality_res.usable_area_fraction, 4),
            "excl_blur": 0,
            "excl_a": 0,
            "excl_b": 0,
            "excl_total": 0,
            "excl_rate": 0.0,
            "config": _serialize_config(cfg),
        }
        (out_dir / "provenance.json").write_text(
            json.dumps(provenance, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return provenance

    raw_cnt = int(len(audit_df))
    excl_total = len(bad_quality_set)
    excl_rate = excl_total / max(raw_cnt, 1)

    inside_quality = fully_inside_quality(
        mask, quality_res.quality_mask, audit_df["label"].to_numpy()
    )
    margin_px = compute_border_margin_px(audit_df)
    border_labels = image_border_labels(mask, margin_px=margin_px)
    on_border = audit_df["label"].isin(border_labels).to_numpy()

    eligible_pre_roi = inside_quality & ~on_border
    pre_roi_df = audit_df[eligible_pre_roi].copy()

    max_diam_px = (
        cfg.calibration.max_diam_um * cfg.calibration.px_per_um
        if cfg.calibration.max_diam_um > 0
        else None
    )

    if not quality_res.passes_gate or pre_roi_df.empty:
        roi_mask = np.zeros(mask.shape, dtype=bool)
        reasons = np.where(~inside_quality, "unusable_or_boundary_tile", "image_border")
        if quality_res.passes_gate and pre_roi_df.empty:
            status = "rejected_no_eligible_fibers"
        else:
            status = "rejected_insufficient_usable_area"
        audit_df["exclusion_reason"] = reasons
        audit_df["paired_labels"] = ""
        audit_df["included"] = False
        kept_df = audit_df.iloc[0:0]
        pairs: list[dict[str, object]] = []
        frag_meta: dict[str, float | int] = {}
    else:
        centers = pre_roi_df[["centroid_x", "centroid_y"]].to_numpy(dtype=float)
        diams_px = pre_roi_df["equiv_diam_px"].to_numpy(dtype=float)
        roi_mask, in_roi = compute_sample_roi(
            centers, diams_px, mask.shape, cfg.roi, max_diameter_px=max_diam_px
        )
        size_ok = (
            pre_roi_df["equiv_diam_um"].le(cfg.calibration.max_diam_um).to_numpy()
            if cfg.calibration.max_diam_um > 0
            else np.ones(len(pre_roi_df), dtype=bool)
        )
        q_ok = ~pre_roi_df["label"].isin(bad_quality_set).to_numpy()
        frag_input = pre_roi_df[in_roi & size_ok & q_ok].copy()
        frag_df, pairs, frag_meta = filter_fragments(frag_input, mask, cfg.fragments)

        frag_reason_map = dict(
            zip(frag_df["label"].to_numpy(), frag_df["fragment_reason"].to_numpy(), strict=True)
        )
        frag_pair_map = dict(
            zip(frag_df["label"].to_numpy(), frag_df["paired_labels"].to_numpy(), strict=True)
        )
        roi_map = dict(zip(pre_roi_df["label"].to_numpy(), in_roi, strict=True))
        size_map = dict(zip(pre_roi_df["label"].to_numpy(), size_ok, strict=True))

        final_reasons: list[str] = []
        final_pairs: list[str] = []
        for idx, row in enumerate(audit_df.itertuples()):
            lbl = int(row.label)
            if not inside_quality[idx]:
                final_reasons.append("unusable_or_boundary_tile")
                final_pairs.append("")
            elif on_border[idx]:
                final_reasons.append("image_border")
                final_pairs.append("")
            elif lbl in bad_blur:
                final_reasons.append("blur_or_low_conf")
                final_pairs.append("")
            elif lbl in bad_grip_a:
                final_reasons.append("grip_a_partial_blur")
                final_pairs.append("")
            elif lbl in bad_grip_b:
                final_reasons.append("grip_b_mosaic_seam")
                final_pairs.append("")
            elif not roi_map.get(lbl, False):
                final_reasons.append("outside_dense_sample")
                final_pairs.append("")
            elif not size_map.get(lbl, False):
                final_reasons.append("oversize")
                final_pairs.append("")
            else:
                reason = str(frag_reason_map.get(lbl, ""))
                final_reasons.append(reason if reason else "keep")
                final_pairs.append(str(frag_pair_map.get(lbl, "")))

        audit_df["exclusion_reason"] = final_reasons
        audit_df["paired_labels"] = final_pairs
        audit_df["included"] = audit_df["exclusion_reason"].eq("keep")
        kept_df = audit_df[audit_df["included"]].copy()
        status = "accepted" if len(kept_df) >= 2 else "rejected_insufficient_fibers"

    audit_df.to_csv(out_dir / "audit.csv", index=False, encoding="utf-8-sig")
    kept_labels = set(kept_df["label"].astype(int).tolist())
    _save_rgb_png(
        out_dir / "overlay.png",
        render_overlay(rgb, mask, kept_labels, roi_mask, quality_res.quality_mask),
    )

    # Tails review strictly samples from final measured/kept_df (zero border half-fibers)
    tails_manifest = build_tails_manifest(kept_df, k=cfg.tails_count)
    (out_dir / "tails_review.json").write_text(
        json.dumps(tails_manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    _save_rgb_png(
        out_dir / "tails_review.png",
        render_tails_review(rgb, mask, kept_df, k=cfg.tails_count),
    )

    summary_row: dict[str, object] | None = None
    if status == "accepted":
        summary_row = summarize_fibers(kept_df, sample_name=sample)
        summary_row["sample_group"] = group
        summary_row["usable_area_fraction"] = round(quality_res.usable_area_fraction, 4)
        summary_row["excl_blur"] = len(bad_blur)
        summary_row["excl_a"] = len(bad_grip_a)
        summary_row["excl_b"] = len(bad_grip_b)
        summary_row["excl_total"] = excl_total
        summary_row["excl_rate"] = round(excl_rate, 4)
        pd.DataFrame([summary_row]).to_csv(
            out_dir / "summary.csv", index=False, encoding="utf-8-sig"
        )

    provenance = {
        "sample": sample,
        "sample_group": group,
        "image_path": str(image_path),
        "status": status,
        "image_shape": list(mask.shape),
        "n_raw_instances": raw_cnt,
        "n_kept_fibers": int(len(kept_df)),
        "usable_area_fraction": round(quality_res.usable_area_fraction, 4),
        "roi_area_fraction": round(float(roi_mask.mean()), 4),
        "excl_blur": len(bad_blur),
        "excl_a": len(bad_grip_a),
        "excl_b": len(bad_grip_b),
        "excl_total": excl_total,
        "excl_rate": round(excl_rate, 4),
        "border_margin_px": margin_px,
        "suspected_split_pairs": pairs,
        "fragment_stats": frag_meta,
        "summary": summary_row,
        "config": _serialize_config(cfg),
    }
    (out_dir / "provenance.json").write_text(
        json.dumps(provenance, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return provenance


def analyze_batch(
    input_dir: Path,
    out_dir: Path,
    cfg: PipelineConfig | None = None,
) -> list[dict[str, object]]:
    """Run ``analyze_field`` across all images in a directory and aggregate summaries."""
    cfg = cfg or PipelineConfig()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    images = list_images(Path(input_dir))

    if cfg.check_overlap:
        overlaps = detect_sift_overlaps(images)
        (out_dir / "overlap_pairs.json").write_text(
            json.dumps(overlaps, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    onnx_session = _create_onnx_session(cfg)
    results: list[dict[str, object]] = []
    summaries: list[dict[str, object]] = []
    for img_path in images:
        field_out = out_dir / img_path.stem
        prov = analyze_field(
            img_path,
            field_out,
            cfg,
            sample_name=img_path.stem,
            onnx_session=onnx_session,
        )
        results.append(prov)
        if prov.get("summary") is not None:
            summaries.append(prov["summary"])  # type: ignore[arg-type]

    if summaries:
        pd.DataFrame(summaries).to_csv(
            out_dir / "batch_summary.csv", index=False, encoding="utf-8-sig"
        )

    if cfg.select_best1:
        best1_results = select_best1_per_sample(results)
        best1_rows = [r["summary"] for r in best1_results if r.get("summary") is not None]
        if best1_rows:
            pd.DataFrame(best1_rows).to_csv(
                out_dir / "best1_summary.csv", index=False, encoding="utf-8-sig"
            )
    return results
