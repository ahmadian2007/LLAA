# LLAA 3.0 integration status

## Incorporated into the rewrite

- **SimpleITK**: declared as the physical image geometry/resampling foundation. The first implementation currently uses LLAA-owned coordinate transforms; a dedicated SimpleITK resampling backend remains to be connected and verified on Windows/Python 3.14.
- **MSK-Rad paper methodology**: informs landmark/axis semantics, but no GPL-3.0 code is copied.
- **Lee et al. 2024**: informs canonical landmark distinctions; no code or dataset copied.
- **Pittsburgh CPAK**: human-in-the-loop review and training-workflow concepts inform the rewrite; no cloud code copied.
- **ETRO-MIT Lnd-Sgm/SGR**: optional local AI provider boundary is prepared. No weights are bundled because the weights are CC BY-NC-SA 4.0 and explicitly research-only/not for clinical use. A model adapter requires a separate compatibility and license decision.
- **DICOM**: image position, orientation, frame UID, PixelSpacing, ImagerPixelSpacing and calibration metadata are retained in domain records.
- **Stitching**: initial two-image constrained similarity registration uses SIFT/ORB + RANSAC and records the source-to-mosaic matrices and diagnostics. It does not use a projective homography.

## Not yet complete

- Multi-exposure sequencing and global optimization.
- DICOM metadata-driven placement for compatible acquisitions.
- SimpleITK resampling implementation and Windows wheel verification.
- Manual landmark editing UI and report/export template.
- Full LLAA measurement suite with clinically approved signed conventions and calibration gating.
- ETRO model preprocessing/adapter and legal research-mode separation.
- DICOM SEG/structured annotation persistence.
- Patient-level dataset curation, audit history and validation datasets.
- Installer/package build and end-to-end Windows testing.

The application must remain labelled a research/development prototype until these items are implemented and independently validated.
