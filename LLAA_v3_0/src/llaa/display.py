"""DICOM-aware grayscale presentation without modifying source pixel data."""

from __future__ import annotations

import numpy as np


def _first_number(value):
    if value is None:
        return None
    if isinstance(value, (list, tuple, np.ndarray)):
        return float(value[0]) if len(value) else None
    # pydicom MultiValue behaves like a list but is not necessarily a list.
    try:
        if not isinstance(value, (str, bytes)):
            return float(value[0])
    except (TypeError, IndexError, KeyError):
        pass
    return float(value)


def dicom_display_uint8(pixels: np.ndarray, metadata: dict) -> np.ndarray:
    """Apply modality transform, DICOM windowing and photometric polarity.

    The returned array is presentation-only. The input array is never modified
    and must remain the source for registration, measurements and exports.
    """
    raw = np.asarray(pixels)
    if raw.ndim != 2:
        raise ValueError("Display expects a single 2D grayscale image.")

    x = raw.astype(np.float64)
    slope = float(metadata.get("rescale_slope", 1.0))
    intercept = float(metadata.get("rescale_intercept", 0.0))
    x = x * slope + intercept

    center = _first_number(metadata.get("window_center"))
    width = _first_number(metadata.get("window_width"))
    function = str(metadata.get("voi_lut_function") or "LINEAR").upper()

    if center is not None and width is not None:
        if function == "SIGMOID":
            if width <= 0:
                raise ValueError("DICOM SIGMOID window width must be positive.")
            z = np.clip(-4.0 * (x - center) / width, -80.0, 80.0)
            y = 255.0 / (1.0 + np.exp(z))
        elif function == "LINEAR_EXACT":
            if width <= 0:
                raise ValueError("DICOM LINEAR_EXACT window width must be positive.")
            y = ((x - center) / width + 0.5) * 255.0
        else:  # DICOM default LINEAR
            if width < 1:
                raise ValueError("DICOM LINEAR window width must be at least 1.")
            if width == 1:
                y = np.where(x <= center - 0.5, 0.0, 255.0)
            else:
                low = center - 0.5 - (width - 1.0) / 2.0
                high = center - 0.5 + (width - 1.0) / 2.0
                y = (x - (center - 0.5)) / (width - 1.0) * 255.0 + 127.5
                y = np.where(x <= low, 0.0, np.where(x > high, 255.0, y))
    else:
        # Without a DICOM VOI window, use the full stored-value domain rather
        # than per-image percentile stretching, which changes image appearance.
        bits = int(metadata.get("bits_stored") or (raw.dtype.itemsize * 8))
        signed = int(metadata.get("pixel_representation") or 0) == 1
        if signed:
            stored_low, stored_high = -(2 ** (bits - 1)), 2 ** (bits - 1) - 1
        else:
            stored_low, stored_high = 0, 2**bits - 1
        a = stored_low * slope + intercept
        b = stored_high * slope + intercept
        low, high = min(a, b), max(a, b)
        if high <= low:
            y = np.zeros_like(x)
        else:
            y = (x - low) * (255.0 / (high - low))

    y = np.clip(y, 0.0, 255.0)
    photo = str(metadata.get("photometric_interpretation") or "MONOCHROME2").upper()
    presentation_shape = str(metadata.get("presentation_lut_shape") or "").upper()
    invert = presentation_shape == "INVERSE" if presentation_shape else photo == "MONOCHROME1"
    if invert:
        y = 255.0 - y
    return np.rint(y).astype(np.uint8)


def raster_display_uint8(pixels: np.ndarray) -> np.ndarray:
    """Raster images are already decoded to display grayscale by Pillow."""
    arr = np.asarray(pixels)
    if arr.ndim != 2:
        raise ValueError("Display expects a single 2D grayscale image.")
    if arr.dtype == np.uint8:
        return arr
    info = np.iinfo(arr.dtype) if np.issubdtype(arr.dtype, np.integer) else None
    if info is not None:
        return np.rint((arr.astype(np.float64) - info.min) * 255.0 / (info.max - info.min)).astype(np.uint8)
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return np.zeros(arr.shape, dtype=np.uint8)
    low, high = float(finite.min()), float(finite.max())
    if high <= low:
        return np.zeros(arr.shape, dtype=np.uint8)
    return np.rint(np.clip((arr - low) * 255.0 / (high - low), 0, 255)).astype(np.uint8)
