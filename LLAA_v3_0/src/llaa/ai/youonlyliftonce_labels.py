"""Explicit mapping from YouOnlyLiftOnce provider channels to LLAA mask labels.

Upstream json2mask writes BGR colour masks and its Dataset reads those PNGs
through PIL as RGB. Consequently provider argmax channels are 0=tibia,
1=femur, 2=background. LLAA's stable mask encoding is 0=background,
1=femur, 2=tibia.
"""
from __future__ import annotations

import numpy as np

_PROVIDER_TO_LLAA = np.array([2, 1, 0], dtype=np.uint8)


def provider_to_llaa_labels(provider_labels: np.ndarray) -> np.ndarray:
    """Map provider class indices to LLAA labels without changing array shape."""
    labels = np.asarray(provider_labels)
    if labels.size and (int(labels.min()) < 0 or int(labels.max()) >= len(_PROVIDER_TO_LLAA)):
        raise ValueError("Provider mask contains a class index outside the expected 0..2 range.")
    return _PROVIDER_TO_LLAA[labels.astype(np.uint8, copy=False)]
