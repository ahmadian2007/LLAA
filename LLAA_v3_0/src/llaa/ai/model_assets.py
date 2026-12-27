"""Local model-asset management for optional research backends.

All downloads are explicitly user-triggered from the LLAA research-model UI.
Patient images are never uploaded. Model files are stored outside the repository.
"""
from __future__ import annotations

import hashlib
import os
import shutil
import sys
import urllib.request
from pathlib import Path

ETRO_REPO_ID = "samador7/sgm-lnd-det-v1"
ETRO_FILES = {
    "roi": "Weights/ROI_Detection/fll_detection_joints.pth",
    "femur": "Weights/Segmentation/Femur/Best_Segmentation_Femur.pth",
    "knee": "Weights/Segmentation/Knee/Best_Segmentation_Knee.pth",
    "ankle": "Weights/Segmentation/Ankle/Best_Segmentation_Ankle.pth",
}
ETRO_SHA256 = {
    "roi": "ac0e38e6a212f767e2b6b0521d8a689f179481af56c86e1acc1b31fe06a5612e",
    "femur": "9045440d39877231904500fa49265d3dd723b4cf7e850fbe6cf7587ce0a18173",
    "knee": "84ec3fa4fb88df535deaeaaffc32f86aa63f869a76af306b3fa9bb152ebba4bc",
    "ankle": "e3f9e7ebef6b2c0512ccd804c9b52673d8af71f17fb8ea483d42908d2b665d46",
}
YOLO_UPSTREAM_URLS = (
    (
        "https://anu365-my.sharepoint.com/:u:/g/personal/"
        "u7150030_anu_edu_au/EYLouhWPc4dGioWkMuCVkA8Bm4jM09wNI_qoloC1wtoTPw?e=IrTCa3",
        "exp_1_128x1024_dc_model.pth",
    ),
    (
        "https://raw.githubusercontent.com/YouOnlyLiftOnce/"
        "Bone-Segmentation-and-Knee-Alignment-Analysis/master/"
        "exp_1_128x1024_dc_b%3D8_model.pth",
        "exp_1_128x1024_dc_b=8_model.pth",
    ),
)


def default_models_dir() -> Path:
    """Return a per-user model cache outside the source tree."""
    override = os.environ.get("LLAA_MODELS_DIR")
    if override:
        return Path(override).expanduser()
    if os.name == "nt":
        base = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData/Local"))
    else:
        base = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local/share"))
    return base / "LLAA" / "models"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_etro_weight_paths(root: str | Path) -> dict[str, Path]:
    """Accept either the folder containing Weights/ or the Weights/ folder itself."""
    selected = Path(root).expanduser()
    weights_dirs = (
        [selected] if selected.name.lower() == "weights"
        else [selected / "Weights", selected]
    )
    for weights_dir in weights_dirs:
        paths = {
            key: weights_dir / relative.split("/", 1)[1]
            for key, relative in ETRO_FILES.items()
        }
        if all(path.is_file() for path in paths.values()):
            return paths
    expected = "\n".join(f"  {relative}" for relative in ETRO_FILES.values())
    raise FileNotFoundError(
        f"ETRO checkpoint set is incomplete under {selected}. Expected these files "
        f"relative to the selected Weights directory:\n{expected}"
    )


def validate_etro_weights(root: str | Path) -> dict[str, Path]:
    paths = resolve_etro_weight_paths(root)
    failures = []
    for key, path in paths.items():
        actual = _sha256(path)
        expected = ETRO_SHA256[key]
        if actual.lower() != expected.lower():
            failures.append(f"{path.name}: SHA-256 {actual}, expected {expected}")
    if failures:
        raise ValueError("ETRO checkpoint verification failed:\n" + "\n".join(failures))
    return paths


def download_etro_weights(destination: str | Path | None = None) -> dict[str, Path]:
    """Download only the four required ETRO Lnd-Sgm weights and verify hashes."""
    target = Path(destination) if destination else default_models_dir() / "etro-lnd-sgm"
    target.mkdir(parents=True, exist_ok=True)
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise RuntimeError(
            'The optional Hugging Face downloader is missing. Install LLAA with the '
            'ai-research extra: py -3.14 -m pip install -e ".[ai-research]".'
        ) from exc
    snapshot_download(
        repo_id=ETRO_REPO_ID,
        allow_patterns=list(ETRO_FILES.values()),
        local_dir=str(target),
    )
    return validate_etro_weights(target)


def download_yol_checkpoint(destination: str | Path | None = None) -> Path:
    """Download an upstream YouOnlyLiftOnce checkpoint to the local model cache.

    The original README's SharePoint link is tried first. If it is unavailable,
    use the alternate checkpoint committed in the upstream GitHub repository.
    The returned filename records which provider artifact was acquired.
    """
    folder = Path(destination) if destination else default_models_dir() / "youonlyliftonce"
    folder.mkdir(parents=True, exist_ok=True)
    errors = []
    for url, filename in YOLO_UPSTREAM_URLS:
        target = folder / filename
        if target.is_file() and target.stat().st_size > 1024:
            with target.open("rb") as cached:
                cached_signature = cached.read(4)
            if cached_signature in (
                b"PK\\x03\\x04", b"\\x80\\x02", b"\\x80\\x03",
                b"\\x80\\x04", b"\\x80\\x05",
            ):
                return target
            target.unlink()
        temporary = target.with_suffix(target.suffix + ".download")
        request = urllib.request.Request(
            url, headers={"User-Agent": "LLAA-research-model-setup/3.0"}
        )
        try:
            with urllib.request.urlopen(request, timeout=90) as response, temporary.open("wb") as out:
                content_type = response.headers.get("Content-Type", "")
                out.write(response.read(4))
                shutil.copyfileobj(response, out)
            if temporary.stat().st_size < 1024:
                raise RuntimeError("Provider returned an unexpectedly small file.")
            with temporary.open("rb") as stream:
                signature = stream.read(4)
            if signature not in (
                b"PK\x03\x04", b"\x80\x02", b"\x80\x03",
                b"\x80\x04", b"\x80\x05",
            ):
                raise RuntimeError(
                    "Provider response is not a recognized PyTorch checkpoint "
                    f"(Content-Type: {content_type or 'unknown'})."
                )
            temporary.replace(target)
            return target
        except Exception as exc:
            temporary.unlink(missing_ok=True)
            errors.append(f"{filename}: {exc}")
    raise RuntimeError(
        "Could not download a YouOnlyLiftOnce checkpoint from either upstream location. "
        "The SharePoint share may require access, and the GitHub raw download may be blocked. "
        "Select the original provider checkpoint manually.\n" + "\n".join(errors)
    )


def convert_yol_checkpoint(source: str | Path, destination: str | Path | None = None) -> Path:
    """Run the isolated, explicit-trust converter using LLAA's bundled upstream model.py."""
    source_path = Path(source).expanduser().resolve()
    if not source_path.is_file():
        raise FileNotFoundError(source_path)
    output = Path(destination) if destination else (
        default_models_dir() / "youonlyliftonce" / "youonlyliftonce_llaa_state_dict.pth"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    converter = Path(__file__).resolve().parents[3] / "tools" / "convert_yol_checkpoint.py"
    if not converter.is_file():
        # Installed/source-tree fallback.
        converter = Path(__file__).resolve().parents[2] / "tools" / "convert_yol_checkpoint.py"
    command = [
        sys.executable, str(converter), "--input", str(source_path),
        "--output", str(output), "--trust-pickle",
    ]
    import subprocess
    completed = subprocess.run(command, capture_output=True, text=True, check=False)
    if completed.returncode:
        raise RuntimeError(
            "Checkpoint conversion failed.\n"
            + (completed.stdout or "")
            + (completed.stderr or "")
        )
    return output
