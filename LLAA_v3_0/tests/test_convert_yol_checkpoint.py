from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest


def test_converter_uses_bundled_upstream_definition(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    project = Path(__file__).resolve().parents[1]
    vendor = project / "third_party" / "youonlyliftonce"
    converter = project / "tools" / "convert_yol_checkpoint.py"
    sys.path.insert(0, str(vendor))
    try:
        import model as upstream_model
        original = upstream_model.UNet(features=[4, 8])
        source = tmp_path / "trusted_upstream_model.pth"
        target = tmp_path / "converted_state_dict.pth"
        torch.save(original, source)
    finally:
        sys.path.remove(str(vendor))
        sys.modules.pop("model", None)

    completed = subprocess.run(
        [
            sys.executable, str(converter),
            "--input", str(source),
            "--output", str(target),
            "--trust-pickle",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    state = torch.load(target, map_location="cpu", weights_only=True)
    assert state
    assert all(torch.is_tensor(value) for value in state.values())
    assert "final_conv.weight" in state
