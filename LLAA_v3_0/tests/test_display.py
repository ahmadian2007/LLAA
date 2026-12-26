import numpy as np

from llaa.display import dicom_display_uint8


def test_monochrome2_uses_dicom_window_without_percentile_stretch():
    pixels = np.array([[0, 64, 128, 192, 255]], dtype=np.uint8)
    shown = dicom_display_uint8(
        pixels,
        {
            "modality": "DX",
            "photometric_interpretation": "MONOCHROME2",
            "bits_stored": 8,
            "pixel_representation": 0,
            "window_center": [128],
            "window_width": [256],
            "voi_lut_function": "LINEAR",
        },
    )
    assert shown[0, 0] == 0
    assert shown[0, -1] == 255
    assert np.all(np.diff(shown[0]) > 0)


def test_monochrome1_reverses_presentation_polarity_only():
    pixels = np.array([[0, 255]], dtype=np.uint8)
    metadata = {
        "photometric_interpretation": "MONOCHROME1",
        "bits_stored": 8,
        "pixel_representation": 0,
    }
    shown = dicom_display_uint8(pixels, metadata)
    assert shown.tolist() == [[255, 0]]


def test_presentation_lut_shape_takes_precedence_over_photometric_default():
    pixels = np.array([[0, 255]], dtype=np.uint8)
    metadata = {
        "photometric_interpretation": "MONOCHROME1",
        "presentation_lut_shape": "IDENTITY",
        "bits_stored": 8,
        "pixel_representation": 0,
    }
    shown = dicom_display_uint8(pixels, metadata)
    assert shown.tolist() == [[0, 255]]


def test_rescale_slope_intercept_are_applied_before_windowing():
    pixels = np.array([[0, 100]], dtype=np.uint16)
    shown = dicom_display_uint8(
        pixels,
        {
            "photometric_interpretation": "MONOCHROME2",
            "bits_stored": 16,
            "pixel_representation": 0,
            "rescale_slope": 2,
            "rescale_intercept": -100,
            "window_center": [0],
            "window_width": [200],
        },
    )
    assert shown.tolist() == [[0, 255]]


def test_without_window_uses_stored_value_range_not_per_image_percentiles():
    pixels = np.array([[100, 200]], dtype=np.uint16)
    shown = dicom_display_uint8(
        pixels,
        {
            "photometric_interpretation": "MONOCHROME2",
            "bits_stored": 12,
            "pixel_representation": 0,
        },
    )
    assert shown.tolist() == [[6, 12]]
