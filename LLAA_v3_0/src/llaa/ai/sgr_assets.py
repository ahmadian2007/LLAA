"""User-triggered downloader for ETRO-MIT SGR research checkpoints.

The model weights are CC BY-NC-SA 4.0. They are research-only and are not
validated for clinical use. Downloading is optional and never includes patient data.
"""
from __future__ import annotations

from pathlib import Path

from llaa.ai.model_assets import default_models_dir

SGR_REPO_ID = "samador7/sgr-lnd-det-v1"
SGR_WEIGHT_RELATIVE_PATHS = {
    "roi": "ROI_Detection/fll_detection_joints_cv_5_31.pth",
    "hip": "Femur/Best_Run_ep100_bs8_lr1e-05_a0.2.pth",
    "knee": "Knee/Best_Run_ep100_bs8_lr1e-05_a0.2.pth",
    "ankle": "Ankle/Best_Run_ep100_bs8_lr1e-05_a0.2.pth",
    "diaphysis": "Diaphysis/Best_DiceCELoss_lr1e5.pth",
}


def resolve_sgr_weights(weights_dir: str | Path) -> dict[str, Path]:
    root = Path(weights_dir).expanduser()
    paths = {key: root / relative for key, relative in SGR_WEIGHT_RELATIVE_PATHS.items()}
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError("Incomplete SGR checkpoint set. Missing:\n  " + "\n  ".join(missing))
    return paths


def download_sgr_weights(destination: str | Path | None = None) -> Path:
    """Download only the five SGR checkpoints; return the local Weights directory."""
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise RuntimeError(
            'Install the optional downloader with: py -3.14 -m pip install -e ".[ai-research]"'
        ) from exc
    target = Path(destination) if destination else default_models_dir() / "sgr-lnd-det-v1"
    target.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=SGR_REPO_ID,
        allow_patterns=[f"Weights/{path}" for path in SGR_WEIGHT_RELATIVE_PATHS.values()],
        local_dir=str(target),
    )
    weights_dir = target / "Weights"
    resolve_sgr_weights(weights_dir)
    return weights_dir
