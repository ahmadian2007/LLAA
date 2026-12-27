from __future__ import annotations

import pytest

from llaa.ai.sgr_roi_validation import select_bilateral_rois


def _box(x1, y1, x2, y2):
    return (float(x1), float(y1), float(x2), float(y2))


def test_roi_selection_rejects_high_score_hip_at_knee_level():
    candidates = {
        "hip": [
            (0.99, _box(2050, 3780, 2500, 4450)),  # false right hip near knee
            (0.72, _box(2050, 350, 2500, 900)),    # anatomically plausible right hip
            (0.91, _box(450, 350, 900, 900)),
        ],
        "diaphysis": [
            (0.88, _box(450, 1450, 900, 2450)),
            (0.86, _box(2050, 1450, 2500, 2450)),
        ],
        "knee": [
            (0.90, _box(450, 3600, 900, 4450)),
            (0.89, _box(2050, 3600, 2500, 4450)),
        ],
        "ankle": [
            (0.87, _box(450, 6800, 900, 7250)),
            (0.85, _box(2050, 6800, 2500, 7250)),
        ],
    }
    selected, diagnostics = select_bilateral_rois(
        candidates, image_width=2936, image_height=7375
    )
    assert selected["image_right"]["hip"] == _box(2050, 350, 2500, 900)
    assert diagnostics["selected"]["image_right"]["hip"]["center_y"] < diagnostics["selected"]["image_right"]["knee"]["center_y"]


def test_roi_selection_fails_closed_when_no_valid_hip_knee_order_exists():
    candidates = {
        "hip": [(0.9, _box(450, 3800, 900, 4450)), (0.9, _box(2050, 3800, 2500, 4450))],
        "diaphysis": [(0.9, _box(450, 1450, 900, 2450)), (0.9, _box(2050, 1450, 2500, 2450))],
        "knee": [(0.9, _box(450, 3600, 900, 4450)), (0.9, _box(2050, 3600, 2500, 4450))],
        "ankle": [(0.9, _box(450, 6800, 900, 7250)), (0.9, _box(2050, 6800, 2500, 7250))],
    }
    with pytest.raises(ValueError, match="No anatomically ordered bilateral ROI set"):
        select_bilateral_rois(candidates, image_width=2936, image_height=7375)
