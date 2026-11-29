"""End-to-end single-field and batch analysis orchestration."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from .config import PipelineConfig
from .fragments import filter_fragments
from .io import list_images, load_grayscale, load_rgb, preprocess_grayscale
from .quality import evaluate_quality, fully_inside_quality, image_border_labels
from .roi import compute_sample_roi
from .segment import segment_image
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
    return data


def analyze_field(
    image_path: Path,
    out_dir: Path,
    cfg: PipelineConfig | None = None,
    *,
    sample_name: str | None = None,
) -> dict[str, object]:
    """Run full cross-section segmentation, gating, filtering, and reporting on one image."""
    cfg = cfg or PipelineConfig()
    image_path = Path(image_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sample = sample_name or image_path.stem

    rgb = load_rgb(image_path)
    gray_raw = load_grayscale(image_path)
    gray = preprocess_grayscale(gray_raw, invert=cfg.invert, clahe=cfg.clahe)

    mask, props_df = segment_image(
        gray,
        backend=cfg.segment_backend,
        expected_diam_px=cfg.calibration.expected_diam_px,
        px_per_um=cfg.calibration.px_per_um,
        cellpose_model=cfg.cellpose_model,
        gpu=cfg.gpu,
    )

    quality_res = evaluate_quality(gray, cfg.quality)
    audit_df = props_df.copy()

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
            "status": "rejected_no_instances",
            "usable_area_fraction": round(quality_res.usable_area_fraction, 4),
            "config": _serialize_config(cfg),
        }
        (out_dir / "provenance.json").write_text(
            json.dumps(provenance, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return provenance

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
        roi_pass = in_roi & size_ok
        frag_input = pre_roi_df[roi_pass].copy()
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
        pd.DataFrame([summary_row]).to_csv(
            out_dir / "summary.csv", index=False, encoding="utf-8-sig"
        )

    provenance = {
        "sample": sample,
        "image_path": str(image_path),
        "status": status,
        "image_shape": list(mask.shape),
        "n_raw_instances": int(len(audit_df)),
        "n_kept_fibers": int(len(kept_df)),
        "usable_area_fraction": round(quality_res.usable_area_fraction, 4),
        "roi_area_fraction": round(float(roi_mask.mean()), 4),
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

    results: list[dict[str, object]] = []
    summaries: list[dict[str, object]] = []
    for img_path in images:
        field_out = out_dir / img_path.stem
        prov = analyze_field(img_path, field_out, cfg, sample_name=img_path.stem)
        results.append(prov)
        if prov.get("summary") is not None:
            summaries.append(prov["summary"])  # type: ignore[arg-type]

    if summaries:
        pd.DataFrame(summaries).to_csv(
            out_dir / "batch_summary.csv", index=False, encoding="utf-8-sig"
        )
    return results
