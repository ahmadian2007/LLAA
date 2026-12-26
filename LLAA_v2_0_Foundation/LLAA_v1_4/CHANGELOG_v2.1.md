# LLAA v2.1 development changelog

This branch is the v2.1 development line. The v2.0 baseline on `main` is unchanged.

## Implemented in this development pass

- Added a visible **Stitch 2–3 exposures** action to the main toolbar.
- Added an explicit accept/reject decision before a proposed stitched panorama is installed as the active image. Rejecting discards the proposal and leaves the current image untouched.
- The approval prompt reports registration confidence, inlier count, rotation, scale, overlap fraction and translation for each registered exposure.
- Improved exported angle callout visibility: larger white text with a dark outline and thicker/larger white arcs. JLCA receives a larger arc radius to make the joint-line angle easier to see.
- Updated the PowerShell launcher to require Python 3.14, create the virtual environment with that interpreter, reject a pre-existing environment built with another Python minor version, and retain process-scoped execution-policy bypass before activation.

## Known gaps — not represented as complete

- The stitching approval currently presents numerical registration details but does not yet provide the requested visual side-by-side exposure and overlap inspection workspace or manual alignment adjustment controls.
- The stitching algorithm remains feature-based partial-affine registration. It is not clinically validated and does not correct acquisition distortion without supported calibration data.
- The current export JLCA placement is improved in size but still needs targeted clinical review of anchoring to the medial distal-femoral and proximal-tibial joint-line markers. The interactive canvas JLCA styling/position also needs corresponding work.
- No local AI model, training pipeline, or annotation dataset manager is shipped yet. AI remains suggestion-only by design; the manual workflow remains the functional path.
- Python 3.14 dependency installation and GUI execution have not been verified on a Windows machine in this development environment.

## Required verification

1. Run unit tests with Python 3.14 on Windows.
2. Exercise 2- and 3-exposure stitching with representative CR/DR images, including low-texture and mismatched acquisitions.
3. Confirm reject leaves the prior active image, calibration and landmarks unchanged.
4. Confirm acceptance resets old landmarks and exposes the panorama only after approval.
5. Verify calibration across image dimensions and DICOM row/column PixelSpacing.
6. Review exported and interactive annotations at full resolution for overlap with anatomy.
7. Perform independent radiologist review and geometric validation before any clinical use.
