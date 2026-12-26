# LLAA v2.1 development changelog

This branch is the v2.1 development line. The v2.0 baseline on `main` is unchanged.

## Technology audit and integration blueprint

- Verified the `v2.1-development` baseline at `14117e9c29535ed552bf69db24a68643589e7498`; `main` remained unchanged. The baseline CI run passed the current geometry/annotation tests on Windows and Ubuntu with Python 3.14.
- Added `docs/TECHNOLOGY_AUDIT_AND_INTEGRATION_BLUEPRINT.md`, documenting the code inventory, upstream revisions/licenses, component decisions, DICOM geometry/calibration policy, landmark compatibility, proposed architecture, and validation sequence.
- Recommended SimpleITK as the core physical-geometry/resampling/registration dependency, subject to a Windows/Python 3.14 installation test. Biomedia stitching is retained as a design reference, not a direct C++ dependency.
- Identified the MSK-Rad whole-leg repository's current location (`infinite-imaging/whole-leg-radiographs`) and GPL-3.0 license at the cited `v0.1.0` tag; use its paper methodology as a reference rather than copying its source into LLAA.
- Classified ETRO-MIT Lnd-Sgm/SGR as isolated research benchmarks only because the code and pretrained weights have different licenses and the weights are explicitly research-only/not clinically validated. Pittsburgh CPAK is a training/review workflow reference; no inference checkpoint is committed and its hosted inference architecture is not suitable for LLAA's offline workflow.
- Flagged a calibration/geometry gap: LLAA must distinguish Pixel Spacing from Imager Pixel Spacing and preserve Image Position/Orientation and calibration metadata before reporting millimetres or placing exposures in a common frame.
- Verified the initial ETRO segmentation/ROI checkpoint inventory from Hugging Face and recorded four SHA-256 hashes in the integration blueprint. These files remain research-only CC BY-NC-SA 4.0 artifacts; no weights were downloaded or added to LLAA.
- Refined the Lee et al. 2024 assessment: its landmark definitions closely match LLAA's canonical points, but the study used single-exposure AP radiographs and excluded several difficult cases (including overlapping bones, hardware and unclear outlines). Its reported validation cannot be assumed to cover stitched studies; the Zenodo archive license still requires direct inspection.
- Checked the DICOM REG helper repository `brianmanderson/RegisteringImages`: its inspected revision is GPL-3.0, so it is reference-only unless LLAA explicitly accepts the copyleft terms or obtains separate permission.
- No application source code, model weights, or runtime dependencies were changed or added in this audit commit.

## Open-source reuse assessment

- Evaluated ETRO-MIT/LowerLimbMalalignment-SGR and NikonPic/AlignmentNet against LLAA's offline Windows/Python 3.14 architecture, anatomical landmark schema, calibration requirements, licensing, model availability, and clinical-safety constraints.
- Recorded the reusable SGR two-stage ROI + region-specific segmentation-guided coordinate-regression architecture, but excluded its research-only CC BY-NC-SA 4.0 pretrained weights from any clinical/distributable LLAA build.
- Recorded AlignmentNet's multi-scale/multi-task and segmentation-assisted landmark-refinement concepts as references; did not add its legacy Detectron2/Tesseract stack or slope-based angle code to LLAA.
- Added a staged integration plan and exact upstream revision references in `docs/OPEN_SOURCE_REUSE_ASSESSMENT.md`. No new runtime dependency or upstream source file was copied.

## Calculation audit and first correction

- Cross-checked LLAA's measurement definitions against AlignmentNet's 2024 paper and established radiographic alignment references. Corrected MAD to measure the perpendicular distance from the hip-to-ankle (Mikulicz) line to the **center of the proximal tibial joint line**, rather than to the tibial interspinous-groove landmark. The latter remains a distinct landmark used for the tibial mechanical axis. MAD now requires the actual tibial joint-line endpoints and valid physical calibration; it is no longer inferred from a femoral joint line.
- Added bilateral regression tests proving that moving the interspinous-groove landmark does not change MAD, while moving the tibial joint-line center does. Updated the report and export notes to state the reference point.
- This is a targeted correction, not a blanket adoption of AlignmentNet's calculations. HKA/TFA and JLCA sign conventions vary across published sources; LLAA's current signs remain explicitly labelled (+ varus / − valgus for mechanical deviation; + medial / − lateral for JLCA) pending selection of one documented reporting standard and comparison against reference cases.

## Research-model direction update

- User authorized using research-only pretrained weights in a separated development/evaluation workflow. The 2025 SGR-family Hugging Face release `samador7/sgm-lnd-det-v1` advertises U-Net segmentation, heatmap, coordinate regression, SGR and ROI-detection checkpoints. The 2025 benchmark reported optimized segmentation as the strongest method on its own dataset, so segmentation is now the first candidate to evaluate; SGR remains a comparator rather than an assumed winner.
- These weights are CC BY-NC-SA 4.0 and explicitly research-only, not for diagnostic or medical-decision use. Radiologist review does not waive those restrictions. The planned integration is an optional local/offline research package only, not a clinical inference path or default dependency. Checkpoint availability, exact revision, file hashes, safe loading and crop-to-original transforms must be verified before importing artifacts.

## Implemented in this development pass

- Added a visible **Stitch 2–3 exposures** action to the main toolbar.
- Added a visual review dialog showing each source exposure and the proposed panorama, plus an explicit accept/reject decision before the panorama becomes active. Rejecting discards the proposal and leaves the current image untouched.
- The approval prompt reports registration confidence, inlier count, rotation, scale, overlap fraction and translation for each registered exposure.
- Reworked lower-limb angle geometry around explicit proximal/distal and medial/lateral landmark semantics. The calculation now receives laterality and reports signed mechanical tibiofemoral deviation (+ varus / − valgus), signed JLCA (+ medial convergence / − lateral convergence), and signed MAD (+ medial / − lateral).
- Calculated mLDFA/aLDFA as femoral lateral angles using proximal-directed femoral axes and medial-to-lateral distal-femoral joint-line vectors; calculated mMPTA/aMPTA as tibial medial angles using distal-directed tibial axes and lateral-to-medial proximal-tibial joint-line vectors. Anisotropic DICOM PixelSpacing is applied before angle calculation when available.
- Added bilateral geometry tests for neutral alignment, varus/valgus direction, isolated femoral/tibial angular changes, JLCA direction, MAD direction, calibration and laterality.
- Added shared angle-annotation geometry used by both the editable canvas and exported raster. Callout rays now follow the same anatomical vectors as the numerical measurements; aTFA uses its lateral supplementary sector and HKA shows the included angle with signed deviation.
- Repositioned JLCA at the medial distal-femoral/proximal-tibial joint-line endpoints. mLDFA/aLDFA and mMPTA/aMPTA are anchored at their respective axis/joint-line intersections; HKA, aTFA and aMFA callouts are placed near the knee region.
- Added collision-aware label placement for landmark and angle labels in the editable canvas, exported PNG and DOCX-embedded image. Measurement summaries remain in a separate footer outside the radiographic field.
- Added a Python 3.14 Windows/Linux CI workflow that compiles the application modules and runs geometry, annotation-layout and existing stitching unit tests. The first complete run passed on both operating systems (17 tests); the syntax-compilation step was added immediately afterward.
- Updated the PowerShell launcher to require Python 3.14, create the virtual environment with that interpreter, reject a pre-existing environment built with another Python minor version, and retain process-scoped execution-policy bypass before activation.

## Known gaps — not represented as complete

- The visual review workspace does not yet provide manual alignment adjustment controls.
- The stitching algorithm remains feature-based partial-affine registration. It is not clinically validated and does not correct acquisition distortion without supported calibration data.
- Collision-aware placement is heuristic; dense anatomy, unusually small images, extreme deformity or many closely spaced landmarks may still require visual review and layout refinement.
- Signed conventions are explicitly documented in the software, but must be confirmed against the institution's preferred clinical reporting convention before use.
- No local AI model, training pipeline, or annotation dataset manager is shipped yet. AI remains suggestion-only by design; the manual workflow remains the functional path.
- Python 3.14 dependency installation and GUI execution have not been verified on a Windows machine in this development environment.

## Required verification

1. Run unit tests with Python 3.14 on Windows.
2. Exercise 2- and 3-exposure stitching with representative CR/DR images, including low-texture and mismatched acquisitions.
3. Confirm reject leaves the prior active image, calibration and landmarks unchanged.
4. Confirm acceptance resets old landmarks and exposes the panorama only after approval.
5. Verify calibration across image dimensions and DICOM row/column PixelSpacing.
6. Review exported and interactive annotations at full resolution for overlap with anatomy and confirm the arc sector represents the reported angle.
7. Perform independent radiologist review and geometric validation before any clinical use.


## Additional stitching-resource audit (2026-12-26)

- Reviewed [shivamd2502/Automated-X-ray-Stitching](https://github.com/shivamd2502/Automated-X-ray-Stitching), inspected revision `418a7b153e06219bbccd25cef3fd4ba49062c8db`. Its SIFT/FLANN/Lowe-ratio + RANSAC homography + feather-blending pipeline, stage visualizations, and split/restitch evaluation are useful research references. The repository currently declares no license, so its code/assets are not copied; an LLAA-owned implementation or written permission is required. Projective warping is not accepted as a clinical measurement transform without distortion validation.
- Reviewed [biomedia-mira/stitching](https://github.com/biomedia-mira/stitching), Apache-2.0. Its physical origin/spacing/orientation model, common-world-grid resampling, overlap masks and provenance concepts are highly relevant. The existing C++/ITK/Boost application is an older 3D multi-station tool, not a drop-in 2D long-leg solution.
- Updated the integration architecture: DICOM physical-coordinate placement first when metadata are trustworthy; current constrained ORB/partial-affine as a guarded fallback; independent SIFT/FLANN as a research comparator; explicit radiologist review; full source-to-mosaic transform and calibration provenance.
- No upstream code or pretrained weights from these two stitching repositories have been added to the runtime yet. Implementation must preserve anatomy and physical coordinates; a seamless-looking result is not sufficient.
