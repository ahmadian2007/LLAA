# Lower Limb Alignment Analyzer (LLAA) — v2.1 development

Windows research prototype for full-length standing AP lower-limb alignment analysis. This is a development branch based on the v2.0 foundation, not a validated medical device.

## Technology audit

The open-source technology survey, pinned repository revisions, license decisions, DICOM geometry/calibration policy, landmark compatibility analysis and proposed integration sequence are documented in [docs/TECHNOLOGY_AUDIT_AND_INTEGRATION_BLUEPRINT.md](docs/TECHNOLOGY_AUDIT_AND_INTEGRATION_BLUEPRINT.md). No third-party model weights or new runtime dependencies have been added as part of that audit.

## Windows startup

1. Install **Python 3.14 (64-bit)** and ensure the Python launcher (`py`) can locate it.
2. Double-click `Start_LLAA.bat`.
3. The PowerShell launcher applies a process-scoped execution-policy bypass, creates or validates `.venv` using Python 3.14, activates it, installs requirements and launches LLAA.

If the existing `.venv` was created with another Python minor version, delete that environment folder and restart. The launcher deliberately refuses to silently reuse an incompatible environment.

Manual PowerShell equivalent (from this folder):

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
py -3.14 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python main.py
```

## Current workflow

- Open one radiograph, or use **Stitch 2–3 exposures** to select exposures in proximal-to-distal order.
- Stitching uses feature-based partial-affine registration with conservative limits. It refuses low-confidence or implausible registration rather than forcing alignment.
- Before a proposed stitched image becomes active, a review dialog displays each source exposure and the proposed panorama, registration metrics, and explicit accept/reject controls.
- After image acceptance, select Edit landmarks, place/correct landmarks, then Finish / Lock before calculating and exporting measurements.
- Export annotated PNG with a measurement footer, clean PNG, or editable DOCX report.

## Stitching limitations

- 2–3 overlapping exposures are supported by the current registration engine.
- Estimated translation, rotation, scale, overlap and registration confidence are calculated.
- Scale changes outside ±2%, rotations beyond 3°, low-confidence matches, and implausible overlap are rejected.
- Feather blending affects the overlap; no local/non-rigid warping is performed.
- DICOM PixelSpacing is carried forward only when all exposures have consistent spacing within 1%. This consistency check does **not** establish patient-space calibration. Review Pixel Spacing against Imager Pixel Spacing and calibration metadata before reporting millimetres.
- **Manual transform correction is not yet available.** The visual review dialog permits inspection and rejection, but does not allow dragging exposures or adjusting transforms.
- No representative clinical CR/DR stitching validation set is included. Synthetic tests do not establish clinical stitching accuracy.

## Measurement and export

- Measurement calculations use the deterministic geometry module and preserve separate DICOM row/column spacing.
- MAD is reported in millimetres only when physical calibration and a valid medial/lateral joint-line orientation are available.
- Exported angle callouts have been enlarged and changed to white text with dark outlines. JLCA receives a larger export arc, but exact medial joint-line anchoring still requires review.
- Review laterality, landmark placement, calibration, angle conventions and reference ranges before accepting results.

## Offline-first AI direction

- No trained model is shipped in this branch yet; landmark AI remains a placeholder.
- An open-source reuse assessment of SGR and AlignmentNet is documented in [docs/OPEN_SOURCE_REUSE_ASSESSMENT.md](docs/OPEN_SOURCE_REUSE_ASSESSMENT.md). The 2025 SGR-family weight release includes segmentation, heatmap, coordinate regression, SGR and ROI detector checkpoints. We will benchmark U-Net segmentation first, based on the paper's comparative results, with SGR and the other methods as comparators.
- These CC BY-NC-SA 4.0 weights are explicitly research-only and must not be used for diagnostic or medical decision-making. They may be evaluated only in a separated local research mode; radiologist review does not change their license or model-card restrictions. They will not be included in a clinical or commercial release without separate authorization and license review. AlignmentNet remains a methodological reference rather than a Windows runtime dependency.
- Patient images, annotations, inference, training data and measurement calculations are intended to remain local.
- The initial AI role is landmark suggestion only. A radiologist must review and approve every suggestion.
- Stitching and landmark-detection models will be separate components with independent validation.

## Tests

Run:

```powershell
python -m unittest discover -s tests -v
```

Tests must be run on the target Windows/Python 3.14 environment before relying on this build. No Windows GUI execution or clinical-image validation is claimed by this repository update.

## Clinical safety

This software is a research prototype and is not a validated medical device. Stitching may fail on low-texture, collimated, rotated, differently exposed or geometrically incompatible radiographs. A radiologist must independently verify image geometry, overlap anatomy, laterality, calibration, landmarks and measurements. Do not use this software as the sole basis for diagnosis or surgical planning.


## Expanded stitching integration direction

Two complementary external approaches have now been assessed:
- [Automated-X-ray-Stitching](https://github.com/shivamd2502/Automated-X-ray-Stitching): SIFT/FLANN + RANSAC and a ground-truth benchmark. Its repository has no declared license, so no source code is copied.
- [biomedia-mira/stitching](https://github.com/biomedia-mira/stitching): Apache-2.0 physical-coordinate multi-station resampling. Its geometry/provenance design is a stronger foundation when DICOM origin, orientation and spacing are trustworthy.

The intended LLAA architecture is validated DICOM geometry placement when a compatible common acquisition frame is established, constrained feature registration as a guarded fallback, and SIFT/FLANN as a research comparator. Image Position/Orientation and Frame of Reference metadata must not be assumed to prove that sequential projection exposures can be placed without geometric distortion. These backends are not yet integrated into the runtime; see the detailed assessment for compatibility and validation gates.
