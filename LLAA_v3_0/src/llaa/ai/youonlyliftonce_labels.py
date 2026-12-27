"""Label-index conventions for the YouOnlyLiftOnce provider and LLAA overlays."""

from __future__ import annotations

import numpy as np

# The upstream JSON converter writes BGR PNG masks (blue background,
# green femur, red tibia); its Dataset then reads the PNG with PIL as RGB.
# Therefore the checkpoint channels are 0=tibia, 1=femur, 2=background.
PROVIDER_CLASS_TIBIA = 0
PROVIDER_CLASS_FEMUR = 1
PROVIDER_CLASS_BACKGROUND = 2

# LLAA overlay encoding is intentionally background=0, femur=1, tibia=2.
CLASS_BACKGROUND = 0
CLASS_FEMUR = 1
CLASS_TIBIA = 2


def provider_to_llaa_labels(predicted: np.ndarray) -> np.ndarray:
    """Map upstream PIL/RGB channel classes to LLAA overlay classes."""
    labels = np.zeros(predicted.shape, dtype=np.uint8)
    labels[predicted == PROVIDER_CLASS_BACKGROUND] = CLASS_BACKGROUND
    labels[predicted == PROVIDER_CLASS_FEMUR] = CLASS_FEMUR
    labels[predicted == PROVIDER_CLASS_TIBIA] = CLASS_TIBIA
    return labels
