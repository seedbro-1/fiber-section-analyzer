"""End-to-end smoke test on the anonymized sample cross-section image."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from fiber_analyzer import PipelineConfig, analyze_field

REPO_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_IMAGE = REPO_ROOT / "examples" / "sample_cross_section.png"


def test_end_to_end_smoke(tmp_path: Path) -> None:
    """Running the default pipeline produces valid summaries, overlays, and tail reviews."""
    out_dir = tmp_path / "smoke_out"
    prov = analyze_field(SAMPLE_IMAGE, out_dir, PipelineConfig(), sample_name="sample_01")

    expected_files = [
        "summary.csv",
        "audit.csv",
        "overlay.png",
        "tails_review.png",
        "tails_review.json",
        "provenance.json",
    ]
    for filename in expected_files:
        assert (out_dir / filename).is_file(), f"Missing output artifact: {filename}"

    assert prov["status"] == "accepted"
    assert prov["n_kept_fibers"] >= 50

    summary = pd.read_csv(out_dir / "summary.csv")
    assert len(summary) == 1
    row = summary.iloc[0]
    assert int(row["n_fibers"]) == prov["n_kept_fibers"]
    assert 20.0 <= float(row["area_mean_um2"]) <= 200.0
    assert 5.0 <= float(row["equiv_diam_mean_um"]) <= 16.0

    tails = json.loads((out_dir / "tails_review.json").read_text(encoding="utf-8"))
    assert 1 <= len(tails) <= 10
    for item in tails:
        assert item["verdict"] == "pending"
        assert "valid" in item["allowed_verdicts"]
        assert item["tail_group"] in ("smallest", "largest")
