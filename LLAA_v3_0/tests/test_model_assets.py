from __future__ import annotations

import os
from pathlib import Path

from llaa.ai.model_assets import (
    ETRO_FILES,
    default_models_dir,
    resolve_etro_weight_paths,
)


def _make_etro_layout(root: Path) -> Path:
    weights = root / "Weights"
    for relative in ETRO_FILES.values():
        path = weights / relative.removeprefix("Weights/")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"test-checkpoint")
    return weights


def test_etro_resolver_accepts_model_root_and_weights_root(tmp_path):
    weights = _make_etro_layout(tmp_path)
    assert resolve_etro_weight_paths(tmp_path)["roi"] == (
        weights / "ROI_Detection" / "fll_detection_joints.pth"
    )
    assert resolve_etro_weight_paths(weights)["femur"] == (
        weights / "Segmentation" / "Femur" / "Best_Segmentation_Femur.pth"
    )


def test_etro_resolver_rejects_incomplete_checkpoint_set(tmp_path):
    (tmp_path / "Weights").mkdir()
    try:
        resolve_etro_weight_paths(tmp_path)
    except FileNotFoundError as exc:
        assert "checkpoint set is incomplete" in str(exc)
    else:
        raise AssertionError("Incomplete ETRO checkpoint set was accepted")


def test_model_cache_directory_can_be_overridden(monkeypatch, tmp_path):
    target = tmp_path / "private-model-cache"
    monkeypatch.setenv("LLAA_MODELS_DIR", str(target))
    assert default_models_dir() == target


def test_bundled_youonlyliftonce_model_definition_exists():
    vendor_dir = Path(__file__).resolve().parents[1] / "third_party" / "youonlyliftonce"
    assert (vendor_dir / "model.py").is_file()
