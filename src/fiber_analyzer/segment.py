"""Instance segmentation backends (watershed, zero-PyTorch ONNX CPU, optional Cellpose)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from skimage import measure
from skimage.feature import peak_local_max
from skimage.segmentation import watershed

from .flow_decoder import decode_flows_cpu_2x_to_full

DEFAULT_ONNX_MODEL = Path(__file__).resolve().parent / "models" / "fiber_20x_student.onnx"
DEFAULT_ONNX_META = Path(__file__).resolve().parent / "models" / "model_meta.json"

PROPS_COLUMNS = [
    "label",
    "area_px",
    "area_um2",
    "equiv_diam_px",
    "equiv_diam_um",
    "centroid_x",
    "centroid_y",
    "major_axis_px",
    "minor_axis_px",
    "aspect_ratio",
    "perimeter_px",
    "circularity",
]


def extract_properties(mask: np.ndarray, px_per_um: float) -> pd.DataFrame:
    """Compute standardized per-instance morphology features from a labeled mask."""
    if px_per_um <= 0 or not math.isfinite(px_per_um):
        raise ValueError(f"px_per_um must be positive and finite, got {px_per_um}")

    rows: list[dict[str, float | int]] = []
    for prop in measure.regionprops(mask):
        area_px = float(prop.area)
        if area_px <= 0:
            continue
        y0, x0, y1, x1 = prop.bbox
        sub = (mask[y0:y1, x0:x1] == prop.label).astype(np.uint8)
        contours, _ = cv2.findContours(sub, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if contours:
            perimeter_px = float(cv2.arcLength(max(contours, key=cv2.contourArea), True))
        else:
            perimeter_px = float(prop.perimeter)
        circularity = (
            min(1.0, 4.0 * math.pi * area_px / (perimeter_px**2)) if perimeter_px > 0 else 0.0
        )
        major = float(prop.axis_major_length)
        minor = float(prop.axis_minor_length)
        aspect_ratio = major / max(minor, 1e-6)
        equiv_diam_px = 2.0 * math.sqrt(area_px / math.pi)
        area_um2 = area_px / (px_per_um**2)
        equiv_diam_um = equiv_diam_px / px_per_um
        rows.append(
            {
                "label": int(prop.label),
                "area_px": area_px,
                "area_um2": area_um2,
                "equiv_diam_px": equiv_diam_px,
                "equiv_diam_um": equiv_diam_um,
                "centroid_x": float(prop.centroid[1]),
                "centroid_y": float(prop.centroid[0]),
                "major_axis_px": major,
                "minor_axis_px": minor,
                "aspect_ratio": aspect_ratio,
                "perimeter_px": perimeter_px,
                "circularity": circularity,
            }
        )
    if not rows:
        return pd.DataFrame(columns=PROPS_COLUMNS)
    return pd.DataFrame(rows, columns=PROPS_COLUMNS)


def _relabel_filtered(mask: np.ndarray, min_area_px: float) -> np.ndarray:
    """Remove tiny regions and pack remaining instance labels sequentially starting at 1."""
    if mask.max() == 0:
        return np.zeros(mask.shape, dtype=np.uint16)
    counts = np.bincount(mask.ravel())
    keep = np.flatnonzero(counts >= min_area_px)
    keep = keep[keep != 0]
    if keep.size == 0:
        return np.zeros(mask.shape, dtype=np.uint16)
    remap = np.zeros(counts.size, dtype=np.int32)
    remap[keep] = np.arange(1, keep.size + 1, dtype=np.int32)
    relabeled = remap[mask]
    dtype = np.uint16 if keep.size < 65535 else np.int32
    return relabeled.astype(dtype)


def _normalize_p01_p99(gray_2x: np.ndarray) -> np.ndarray:
    """Normalize 2x uint8 grayscale image using full-image P01-P99 percentiles."""
    p01, p99 = np.percentile(gray_2x[::2, ::2], [1.0, 99.0])
    span = max(float(p99 - p01), 1.0)
    return ((gray_2x.astype(np.float32) - float(p01)) / span).astype(np.float32)


def segment_watershed(
    gray: np.ndarray,
    expected_diam_px: float = 64.0,
    px_per_um: float = 6.8,
) -> tuple[np.ndarray, pd.DataFrame]:
    """Segment bright fiber cross sections using CLAHE + Otsu + distance-transform watershed."""
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    blurred = cv2.GaussianBlur(enhanced, (5, 5), 0)
    _, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    fg = ndi.binary_fill_holes(binary > 0)

    # Auto-flip polarity if foreground dominates >70% (bright background / dark fibers)
    if float(fg.mean()) > 0.70:
        fg = ndi.binary_fill_holes(binary == 0)

    dist = ndi.distance_transform_edt(fg)
    min_dist = max(8, round(0.35 * expected_diam_px))
    thresh_abs = max(4.0, 0.15 * expected_diam_px)
    coords = peak_local_max(dist, min_distance=min_dist, threshold_abs=thresh_abs, labels=fg)

    markers = np.zeros(dist.shape, dtype=np.int32)
    for idx, (row, col) in enumerate(coords, start=1):
        markers[row, col] = idx

    if coords.shape[0] == 0:
        raw_mask = np.zeros(gray.shape, dtype=np.uint16)
    else:
        raw_mask = watershed(-dist, markers, mask=fg)

    min_area_px = 0.10 * math.pi * (expected_diam_px / 2.0) ** 2
    mask = _relabel_filtered(raw_mask, min_area_px=min_area_px)
    props = extract_properties(mask, px_per_um=px_per_um)
    return mask, props


def _load_onnx_meta(model_path: Path) -> dict[str, Any]:
    candidate = model_path.with_name("model_meta.json")
    meta_path = candidate if candidate.is_file() else DEFAULT_ONNX_META
    if meta_path.is_file():
        return json.loads(meta_path.read_text(encoding="utf-8"))
    return {}


def segment_onnx(
    gray: np.ndarray,
    px_per_um: float = 6.8,
    *,
    model_path: Path | None = None,
    intra_op_threads: int = 0,
    session: Any | None = None,
) -> tuple[np.ndarray, pd.DataFrame, np.ndarray]:
    """Segment fiber cross sections using the distilled MiniCellposeNet ONNX model on CPU.

    Zero PyTorch / Cellpose dependency. Returns ``(mask_full, props_df, cellprob_full)``.
    """
    resolved_model = Path(model_path) if model_path is not None else DEFAULT_ONNX_MODEL
    meta = _load_onnx_meta(resolved_model)
    input_name = str(meta.get("input_name", "input"))
    output_name = str(meta.get("output_name", "output"))
    pad_multiple = int(meta.get("pad_multiple", 16))
    dec_params = dict(meta.get("decoder_params", {}))

    if session is None:
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise ImportError(
                "ONNX backend requires onnxruntime. "
                'Install it with: pip install -e ".[onnx]"'
            ) from exc
        if not resolved_model.is_file():
            raise FileNotFoundError(f"ONNX model not found: {resolved_model}")
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if intra_op_threads > 0:
            opts.intra_op_num_threads = intra_op_threads
            opts.inter_op_num_threads = 1
        session = ort.InferenceSession(
            str(resolved_model), sess_options=opts, providers=["CPUExecutionProvider"]
        )

    h_full, w_full = gray.shape
    gray_2x = cv2.resize(
        gray, (max(1, w_full // 2), max(1, h_full // 2)), interpolation=cv2.INTER_AREA
    )
    norm = _normalize_p01_p99(gray_2x)
    h2, w2 = norm.shape
    pad_h = (pad_multiple - h2 % pad_multiple) % pad_multiple
    pad_w = (pad_multiple - w2 % pad_multiple) % pad_multiple
    if pad_h > 0 or pad_w > 0:
        padded = cv2.copyMakeBorder(norm, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT)
    else:
        padded = norm

    inp = padded[None, None, :, :].astype(np.float32)
    out = session.run([output_name], {input_name: inp})[0][0, :, :h2, :w2]
    dp_2x = out[:2].astype(np.float32)
    cp_2x = out[2].astype(np.float32)

    mask_full, cp_full = decode_flows_cpu_2x_to_full(
        dp_2x,
        cp_2x,
        full_shape=(h_full, w_full),
        cellprob_threshold=float(dec_params.get("cellprob_threshold", 0.0)),
        niter=int(dec_params.get("niter", 32)),
        linear_steps=int(dec_params.get("linear_steps", 16)),
        step_scale=float(dec_params.get("step_scale", 0.2)),
        min_size_2x=int(dec_params.get("min_size_2x", 12)),
        min_area_full=int(dec_params.get("min_area_full", 50)),
        smooth_sigma=float(dec_params.get("smooth_sigma", 1.30)),
        smooth_thresh=float(dec_params.get("smooth_thresh", 0.485)),
    )
    props = extract_properties(mask_full, px_per_um=px_per_um)
    return mask_full, props, cp_full


def _build_cellpose_model(model_name: str, gpu: bool) -> tuple[str, Any]:
    """Construct a Cellpose 3.x or 4.x model instance lazily."""
    try:
        import cellpose
    except ImportError as exc:
        raise ImportError(
            "Cellpose backend requires optional dependencies. "
            'Install them with: pip install -e ".[cellpose]"'
        ) from exc

    classic_cls = getattr(cellpose, "Cellpose", None)
    if classic_cls is not None:
        try:
            return "classic", classic_cls(model_type=model_name, gpu=gpu)
        except TypeError:
            return "classic", classic_cls(model_type=model_name)

    from cellpose import models as cp_models

    names = list(getattr(cp_models, "MODEL_NAMES", []))
    resolved = model_name if (Path(model_name).is_file() or model_name in names) else "cpsam_v2"
    try:
        return "v4", cp_models.CellposeModel(gpu=gpu, pretrained_model=resolved, use_bfloat16=False)
    except TypeError:
        return "v4", cp_models.CellposeModel(gpu=gpu, pretrained_model=resolved)


def segment_cellpose(
    gray: np.ndarray,
    expected_diam_px: float = 64.0,
    px_per_um: float = 6.8,
    *,
    model_name: str = "cpsam_v2",
    gpu: bool = False,
) -> tuple[np.ndarray, pd.DataFrame, np.ndarray | None]:
    """Segment fiber cross sections using Cellpose (supports 3.x and 4.x APIs)."""
    kind, model = _build_cellpose_model(model_name=model_name, gpu=gpu)
    cellprob: np.ndarray | None = None
    if kind == "classic":
        img = gray.astype(np.float32) / 255.0
        masks, flows, _, _ = model.eval(img, diameter=expected_diam_px, channels=[0, 0])
    else:
        masks, flows, _ = model.eval(gray, diameter=expected_diam_px, batch_size=1)
    if isinstance(flows, (list, tuple)) and len(flows) >= 3 and flows[2] is not None:
        cellprob = np.asarray(flows[2], dtype=np.float32)
    mask = masks.astype(np.uint16 if int(masks.max()) < 65535 else np.int32)
    props = extract_properties(mask, px_per_um=px_per_um)
    return mask, props, cellprob


def segment_image_with_prob(
    gray: np.ndarray,
    *,
    backend: str = "watershed",
    expected_diam_px: float = 64.0,
    px_per_um: float = 6.8,
    onnx_model_path: Path | None = None,
    onnx_threads: int = 0,
    onnx_session: Any | None = None,
    cellpose_model: str = "cpsam_v2",
    gpu: bool = False,
) -> tuple[np.ndarray, pd.DataFrame, np.ndarray | None]:
    """Dispatch instance segmentation and also return full-res cellprob when available."""
    if backend == "watershed":
        mask, props = segment_watershed(
            gray, expected_diam_px=expected_diam_px, px_per_um=px_per_um
        )
        return mask, props, None
    if backend == "onnx":
        return segment_onnx(
            gray,
            px_per_um=px_per_um,
            model_path=onnx_model_path,
            intra_op_threads=onnx_threads,
            session=onnx_session,
        )
    if backend == "cellpose":
        return segment_cellpose(
            gray,
            expected_diam_px=expected_diam_px,
            px_per_um=px_per_um,
            model_name=cellpose_model,
            gpu=gpu,
        )
    raise ValueError(f"Unknown segmentation backend: {backend}")


def segment_image(
    gray: np.ndarray,
    *,
    backend: str = "watershed",
    expected_diam_px: float = 64.0,
    px_per_um: float = 6.8,
    onnx_model_path: Path | None = None,
    onnx_threads: int = 0,
    cellpose_model: str = "cpsam_v2",
    gpu: bool = False,
) -> tuple[np.ndarray, pd.DataFrame]:
    """Dispatch instance segmentation to the selected backend."""
    mask, props, _ = segment_image_with_prob(
        gray,
        backend=backend,
        expected_diam_px=expected_diam_px,
        px_per_um=px_per_um,
        onnx_model_path=onnx_model_path,
        onnx_threads=onnx_threads,
        cellpose_model=cellpose_model,
        gpu=gpu,
    )
    return mask, props
