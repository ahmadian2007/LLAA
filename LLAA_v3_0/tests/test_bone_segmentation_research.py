from __future__ import annotations

import numpy as np
import pytest


def _prepare_halves():
    pytest.importorskip("cv2")
    pytest.importorskip("torch")
    from llaa.ai.bone_segmentation_research import _prepare_halves
    return _prepare_halves


def test_preprocessing_returns_two_model_sized_halves():
    prepare = _prepare_halves()
    image = np.tile(np.arange(256, dtype=np.uint8), (512, 1))
    halves, metadata = prepare(image)
    assert len(halves) == 2
    assert halves[0].shape == (1024, 128)
    assert halves[1].shape == (1024, 128)
    assert metadata["source_shape"] == [512, 256]
    assert metadata["resized_shape"] == [512, 256]
    assert metadata["vertical_padding"] == [256, 256]
    middle_row = 256 + 100
    assert halves[0][middle_row, 0] < halves[0][middle_row, -1]
    assert halves[1][middle_row, 0] > halves[1][middle_row, -1]


def test_preprocessing_rejects_images_that_would_be_cropped_vertically():
    prepare = _prepare_halves()
    with pytest.raises(ValueError, match="refusing to crop anatomy"):
        prepare(np.zeros((5000, 256), dtype=np.uint8))


def test_provider_channel_order_is_mapped_to_llaa_overlay_classes():
    pytest.importorskip("torch")
    from llaa.ai.bone_segmentation_research import _provider_to_llaa_labels

    # The upstream JSON converter writes BGR masks, then the Dataset reads
    # them with PIL as RGB: channel 0=tibia, 1=femur, 2=background.
    provider = np.array([[0, 1, 2, 0, 1, 2]], dtype=np.uint8)
    llaa = _provider_to_llaa_labels(provider)
    assert llaa.tolist() == [[2, 1, 0, 2, 1, 0]]


def test_unet_architecture_has_three_output_classes():
    torch = pytest.importorskip("torch")
    from llaa.ai.youonlyliftonce_unet import YouOnlyLiftOnceUNet

    model = YouOnlyLiftOnceUNet()
    model.eval()
    with torch.inference_mode():
        output = model(torch.zeros((1, 1, 1024, 128)))
    assert tuple(output.shape) == (1, 3, 1024, 128)
