"""Numerical parity checks for the ETRO SimpleITK preprocessing contract."""
from __future__ import annotations

import numpy as np
import SimpleITK as sitk

from llaa.ai.sgr_research import _resize


def _upstream_resample(array, size_xy, spacing_xy):
    # Direct equivalent of ETRO Functions/PreProcessing.py:
    # get_new_spacing() followed by resample_image() with B-spline interpolation.
    height, width = array.shape
    image = sitk.GetImageFromArray(array.astype(np.float32))
    image.SetSpacing(tuple(float(v) for v in spacing_xy))
    out_w, out_h = size_xy
    new_spacing = [
        (width * spacing_xy[0]) / out_w,
        (height * spacing_xy[1]) / out_h,
    ]
    output_size = [
        int(round(width * spacing_xy[0] / new_spacing[0])),
        int(round(height * spacing_xy[1] / new_spacing[1])),
    ]
    resampler = sitk.ResampleImageFilter()
    resampler.SetOutputSpacing(new_spacing)
    resampler.SetSize(output_size)
    resampler.SetOutputDirection(image.GetDirection())
    resampler.SetOutputOrigin(image.GetOrigin())
    resampler.SetTransform(sitk.Transform())
    resampler.SetDefaultPixelValue(0)
    resampler.SetInterpolator(sitk.sitkBSpline)
    return sitk.GetArrayFromImage(resampler.Execute(image))


def test_sgr_resize_matches_upstream_simpleitk_for_anisotropic_pixels():
    yy, xx = np.mgrid[0:137, 0:83]
    image = (xx * 1.7 + yy * 0.63 + np.sin(xx / 7.0) * 12).astype(np.float32)
    spacing_xy = (0.31, 0.72)
    expected = _upstream_resample(image, (140, 230), spacing_xy)
    actual = _resize(image, (140, 230), spacing_xy)
    assert actual.shape == (230, 140)
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-5)


def test_sgr_resize_preserves_upstream_crop_sampling_for_non_square_roi():
    yy, xx = np.mgrid[0:91, 0:203]
    crop = ((xx * 0.9) + (yy * 2.1)).astype(np.float32)
    expected = _upstream_resample(crop, (512, 512), (0.18, 0.44))
    actual = _resize(crop, (512, 512), (0.18, 0.44))
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-5)
