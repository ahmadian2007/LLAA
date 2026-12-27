from __future__ import annotations

import numpy as np
import pytest


def test_preprocessing_returns_two_model_sized_halves():
    pytest.importorskip("cv2")
    pytest.importorskip("torch")
    from llaa.ai.bone_segmentation_research import _prepare_halves

    image = np.tile(np.arange(256, dtype=np.uint8), (512, 1))
    halves, metadata = _prepare_halves(image)
    assert len(halves) == 2
    assert halves[0].shape == (1024, 128)
    assert halves[1].shape == (1024, 128)
    assert metadata["source_shape"] == [512, 256]
    assert metadata["resized_shape"] == [512, 256]
    assert metadata["vertical_padding"] == [256, 256]
    # The first half retains left-to-right intensity order; the second is flipped.
    middle_row = 256 + 100
    assert halves[0][middle_row, 0] < halves[0][middle_row, -1]
    assert halves[1][middle_row, 0] > halves[1][middle_row, -1]


def test_preprocessing_rejects_images_that_would_be_cropped_vertically():
    pytest.importorskip("cv2")
    from llaa.ai.bone_segmentation_research import _prepare_halves

    with pytest.raises(ValueError, match="refusing to crop anatomy"):
        _prepare_halves(np.zeros((5000, 256), dtype=np.uint8))


def test_unet_architecture_has_three_output_classes():
    torch = pytest.importorskip("torch")
    from llaa.ai.youonlyliftonce_unet import YouOnlyLiftOnceUNet

    model = YouOnlyLiftOnceUNet()
    model.eval()
    with torch.inference_mode():
        output = model(torch.zeros((1, 1, 1024, 128)))
    assert tuple(output.shape) == (1, 3, 1024, 128)
