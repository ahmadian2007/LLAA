# LLAA 3.0 — rewrite track

LLAA 3.0 is a clean, offline-first rewrite for full-length standing AP lower-limb radiographs. The v2.1 application is retained on its original branch as a reference; v3.0 does not depend on v2.1 internals.

## Design principles

- Local-only patient data, inference, annotations, measurements and exports.
- Immutable source images with explicit pixel, patient-plane, calibrated and mosaic coordinate frames.
- DICOM geometry and calibration provenance are preserved rather than reduced to PixelSpacing.
- Stitching returns source-to-mosaic transforms and quality diagnostics; it never hides a failed registration with blending.
- AI is an optional suggestion provider. It cannot approve or overwrite radiologist landmarks.
- Measurement formulas and landmark semantics are owned and versioned by LLAA.
- Third-party code, weights and datasets are incorporated only where their license and validation status permit.

## Current implementation status

This is the initial v3.0 integrated foundation. It includes:
- DICOM and common raster image import;
- DICOM metadata/calibration records and image-plane coordinate mapping;
- constrained feature-based two-or-more exposure sequential stitching with source-to-mosaic transforms, overlap masks and quality diagnostics;
- click-to-place manual landmarks with source-pixel retention, calibration-aware local coordinates and JSON annotation export;
- preliminary MAD and unsigned HKA included-angle preview, blocked on mosaics and unverified calibration;
- optional local ETRO ROI detection and region-specific U-Net landmark suggestions, with first-run Hugging Face weight download, SHA-256 verification, and research-only acknowledgement (weights are cached outside Git);
- optional YouOnlyLiftOnce femur/tibia segmentation, with first-run upstream checkpoint retrieval, one-time explicitly confirmed pickle-to-state-dict conversion, and local-only inference;
- a desktop GUI for loading, viewing, stitching, manual annotation, research inference and preliminary measurement preview.

It is a development prototype, not a clinically validated medical device. Stitching and measurement outputs require radiologist review and independent clinical validation.

## Install (Windows, Python 3.14)

Create a virtual environment and install:

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e ".[dev,stitching,ai-research]"
python -m llaa
```

The standard Windows launcher installs the optional AI research runtime (including PyTorch, TorchVision, OpenCV, and Hugging Face Hub) because these model integrations are part of the requested workflow. The first model run downloads only the model assets; no patient images are uploaded. Large checkpoint files are stored under the per-user LLAA model cache, not committed to Git. If a dependency does not yet publish a compatible Python 3.14 wheel for your Windows setup, use the project's documented supported interpreter rather than silently changing the launcher. SimpleITK is used for image geometry/resampling; the current feature matcher is an optional OpenCV component.

## License and external material

LLAA v3.0's original code is maintained in this repository. No GPL-only source, non-commercial research weights, or unlicensed research code is copied into the runtime. ETRO-MIT weights are not bundled; their model license is CC BY-NC-SA 4.0 and the authors mark them research-only/not for clinical use. The MSK-Rad GPL-3.0 implementation is used as a published-method reference only. See `docs/TECHNOLOGY_AUDIT_AND_INTEGRATION_BLUEPRINT.md` on the v2.1-development branch for the source audit and acquisition decisions.

## Safety

Do not use unverified calibration for millimetre-valued results. Do not treat a visually plausible mosaic as proof of geometric accuracy. A failed/uncertain stitch must be reviewed or rejected. AI predictions are suggestions only.
