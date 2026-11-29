"""Image loading, normalization, and preprocessing utilities."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import tifffile
from PIL import Image

SUPPORTED_EXTENSIONS = (".tif", ".tiff", ".png", ".jpg", ".jpeg")


def _read_raw_array(path: Path) -> np.ndarray:
    """Read an image file into a NumPy array without relying on ASCII-only paths."""
    suffix = path.suffix.lower()
    if suffix in (".tif", ".tiff"):
        return tifffile.imread(str(path))
    with Image.open(path) as img:
        return np.asarray(img)


def _to_uint8(arr: np.ndarray) -> np.ndarray:
    """Convert arbitrary numeric image arrays cleanly to uint8."""
    if arr.dtype == np.uint8:
        return np.ascontiguousarray(arr)
    lo = float(arr.min())
    hi = float(arr.max())
    if hi > lo:
        scaled = (arr.astype(np.float32) - lo) / (hi - lo) * 255.0
    else:
        scaled = np.zeros(arr.shape, dtype=np.float32)
    return np.ascontiguousarray(np.clip(scaled, 0, 255).astype(np.uint8))


def load_rgb(path: Path) -> np.ndarray:
    """Load an image file as an 8-bit RGB array of shape (H, W, 3)."""
    raw = _read_raw_array(Path(path))
    if raw.ndim == 2:
        gray = _to_uint8(raw)
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    if raw.ndim == 3:
        if raw.shape[-1] == 1:
            return cv2.cvtColor(_to_uint8(raw[..., 0]), cv2.COLOR_GRAY2RGB)
        if raw.shape[-1] == 3:
            return _to_uint8(raw)
        if raw.shape[-1] == 4:
            return _to_uint8(raw[..., :3])
        # Multi-page stack: take first frame
        return load_rgb_from_array(raw[0])
    raise ValueError(f"Unsupported image shape {raw.shape} for {path}")


def load_rgb_from_array(frame: np.ndarray) -> np.ndarray:
    """Convert a 2D or 3-channel single frame into 8-bit RGB."""
    if frame.ndim == 2:
        return cv2.cvtColor(_to_uint8(frame), cv2.COLOR_GRAY2RGB)
    if frame.ndim == 3 and frame.shape[-1] >= 3:
        return _to_uint8(frame[..., :3])
    raise ValueError(f"Unsupported frame shape: {frame.shape}")


def load_grayscale(path: Path) -> np.ndarray:
    """Load an image file as an 8-bit 2D grayscale array of shape (H, W)."""
    raw = _read_raw_array(Path(path))
    if raw.ndim == 3:
        if raw.shape[-1] in (3, 4):
            rgb = _to_uint8(raw[..., :3])
            return np.ascontiguousarray(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY))
        if raw.shape[-1] == 1:
            raw = raw[..., 0]
        else:
            raw = raw[0]
    if raw.ndim != 2:
        raise ValueError(f"Cannot convert image of shape {raw.shape} to 2D grayscale: {path}")
    return _to_uint8(raw)


def preprocess_grayscale(
    gray: np.ndarray, *, invert: bool = False, clahe: bool = False
) -> np.ndarray:
    """Apply optional polarity inversion and local contrast enhancement."""
    out = gray.copy()
    if invert:
        out = 255 - out
    if clahe:
        grid_x = max(2, round(out.shape[1] / 64))
        grid_y = max(2, round(out.shape[0] / 64))
        enhancer = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(grid_x, grid_y))
        out = enhancer.apply(out)
    return np.ascontiguousarray(out)


def list_images(path: Path) -> list[Path]:
    """Resolve a single image path or a directory into a sorted list of image paths."""
    target = Path(path)
    if target.is_dir():
        files = [
            f
            for f in sorted(target.iterdir())
            if f.is_file() and f.suffix.lower() in SUPPORTED_EXTENSIONS
        ]
        if not files:
            raise FileNotFoundError(f"No supported images found in {target}")
        return files
    if not target.is_file():
        raise FileNotFoundError(f"Image path does not exist: {target}")
    if target.suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported image extension: {target.suffix}")
    return [target]
