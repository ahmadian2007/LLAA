"""Convert an authorized upstream whole-model checkpoint to a tensor-only state dict.

This is a one-time migration utility. Whole-model torch.load with
weights_only=False can execute code embedded in the checkpoint. It therefore
requires an explicit --trust-pickle acknowledgement and a trusted upstream
source checkout containing model.py. The LLAA desktop application never uses
this unsafe loading mode.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch


def _extract_state_dict(value):
    if isinstance(value, torch.nn.Module):
        return value.state_dict()
    if isinstance(value, dict):
        for key in ("state_dict", "model_state_dict"):
            candidate = value.get(key)
            if isinstance(candidate, dict):
                return candidate
        if value and all(torch.is_tensor(item) for item in value.values()):
            return value
    raise TypeError("Checkpoint does not contain a PyTorch model or tensor state_dict.")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="Authorized upstream .pth file")
    parser.add_argument("--output", required=True, type=Path, help="Output tensor-only state dict")
    bundled_model_dir = (
        Path(__file__).resolve().parents[1] / "third_party" / "youonlyliftonce"
    )
    parser.add_argument(
        "--upstream-source-dir", type=Path, default=bundled_model_dir,
        help="Trusted source directory containing model.py (defaults to LLAA's bundled, permission-cleared adapter)",
    )
    parser.add_argument(
        "--trust-pickle", action="store_true",
        help="Acknowledge that loading the whole-model pickle can execute embedded code",
    )
    args = parser.parse_args()

    if not args.input.is_file():
        parser.error(f"Input checkpoint does not exist: {args.input}")
    if not (args.upstream_source_dir / "model.py").is_file():
        parser.error("upstream-source-dir must contain the authorized upstream model.py")
    if not args.trust_pickle:
        parser.error(
            "Refusing whole-model pickle loading. Only pass --trust-pickle for the "
            "authorized checkpoint obtained directly from the trusted model provider."
        )

    sys.path.insert(0, str(args.upstream_source_dir.resolve()))
    # Deliberately isolated to this explicit conversion tool; never used by LLAA inference.
    checkpoint = torch.load(args.input, map_location="cpu", weights_only=False)
    state = _extract_state_dict(checkpoint)
    tensor_state = {
        str(key): value.detach().cpu().contiguous()
        for key, value in state.items()
        if torch.is_tensor(value)
    }
    if len(tensor_state) != len(state):
        raise TypeError("State dict contains non-tensor entries; refusing partial conversion.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(tensor_state, args.output)
    print(f"Exported {len(tensor_state)} tensors to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
