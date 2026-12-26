# Lower Limb Alignment Analyzer (LLAA) v2.0 foundation

Windows research prototype. This release adds a modular foundation, conservative 2–3 exposure stitching, repaired zoom, and measurement-inclusive image export. It is not a validated medical device.

## Windows startup
1. Install Python 3.11 64-bit.
2. Double-click `Start_LLAA.bat`. It launches PowerShell with a process-scoped execution-policy bypass, creates/activates `.venv`, installs requirements, and starts LLAA.

Manual PowerShell equivalent (run from this folder):
```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python main.py
```

## Stitching workflow
- Choose `Stitch 2–3 exposures`; select files in proximal-to-distal order.
- The algorithm estimates a conservative partial-affine transform from overlapping image features.
- Scale changes beyond ±2%, rotations beyond 3°, low-confidence matches, and implausible overlap are rejected.
- Feather blending affects only the overlap region; no local/non-rigid warping is performed.
- DICOM PixelSpacing is carried forward only when all exposures have consistent spacing within 1%. Otherwise physical calibration is withheld.
- Inspect the whole image and overlap regions before landmark placement. No radiograph test set was available for this build; synthetic tests do not establish clinical stitching accuracy.

## Export
- `Export annotated PNG + measurements`: landmarks, axes and labels on the image, plus a separate footer with available values.
- `Export clean image`: original radiograph without annotations.
- Labels have no opaque black backing. The report image embedded in DOCX includes the measurement footer.

## Zoom/navigation
- Wheel zoom is pointer-centred; toolbar zoom buttons work; Fit/Reset returns to full image.
- Zoom is clamped to 0.04×–20×. Middle-button drag pans. Landmark editing remains controlled by Edit/Finish.

## Tests
Run `python -m unittest discover -s tests -v`. Tests include existing measurement geometry and synthetic stitching checks.

## Clinical safety and limitations
- AI detection remains a placeholder; no trained model is shipped.
- Stitching is feature-based and may fail on low-texture, collimated, rotated, differently exposed or substantially distorted radiographs. Failure is preferred over forced alignment.
- Real CR/DR stitching, calibration preservation, Windows GUI interactions, and measurement validity require testing with representative local data and acquisition systems.
- A radiologist must verify image geometry, landmarks, laterality, calibration and measurements. Do not use as the sole basis for diagnosis or surgical planning.
