# LLAA 3.0 integration status

Updated: 2026-12-27

## Integrated in the rewrite branch

- **New independent application package:** `src/llaa`, with a PySide6 desktop shell; the v2.1 code remains untouched on its own branch.
- **DICOM/raster ingestion:** retains raw pixel arrays, Pixel Spacing, Imager Pixel Spacing, calibration type/description, Image Position/Orientation, FrameOfReferenceUID, modality/rescale metadata and source identity.
- **Calibration gating:** millimetre conversion is blocked when calibration evidence is indeterminate. A Pixel Spacing value alone is not treated as proof of calibration.
- **SimpleITK adapter:** represents DICOM image planes as one-slice 3D images, preserving 3D patient-space origin and direction cosines.
- **Multi-exposure stitching:** sequential two-or-more-image feature registration with similarity transforms, source-to-final-mosaic transform composition, valid-pixel masks, overlap ratio, inlier coverage and error diagnostics. No projective homography is used. Overlap is not feather-blended; source images remain immutable.
- **Mosaic export provenance:** exports a display TIFF plus a JSON sidecar containing source IDs, calibration states, source-to-mosaic transforms and registration diagnostics.
- **Measurement primitives:** MAD uses the tibial joint-line midpoint; angle calculations require consistent calibrated coordinates. HKA is currently an unsigned included angle, not a final signed varus/valgus metric.
- **Manual annotation:** the GUI has image-side and canonical-landmark selectors, click-to-place/update, source pixel-coordinate retention, automatic local-plane mm conversion only when calibration is marked verified, and JSON export of manual points plus unapproved AI suggestions.
- **Measurement preview:** manually accepted, calibrated points can produce a preliminary MAD and unsigned HKA included-angle preview. The UI blocks measurements on mosaics and unverified calibration; MAD laterality/sign and final clinical metric definitions are explicitly unresolved.
- **ETRO-MIT Lnd-Sgm research adapter:** optional offline ROI detector + VGG16-U-Net segmentation pipeline; SHA-256 verification; safe `weights_only=True` loading; no ImageNet downloads; 512×512 ROI preprocessing; model-specific output landmarks remain unapproved suggestions. GUI entry requires explicit research-only acknowledgement.
- **ETRO-MIT SGR research adapter:** separate selectable offline pipeline with ROI detection, hip/knee/ankle segmentation-guided coordinate regression, and femoral-diaphysis segmentation. The upstream-compatible model graphs use `weights=None` / `weights_backbone=None`, load local state dicts with `weights_only=True`, and record checkpoint SHA-256 values. A user-confirmed Hugging Face downloader stores weights outside the repository. Only hip centre and ankle midpoint are mapped to canonical suggestion keys; knee and shaft outputs remain model-specific. Explicit non-commercial research-only acknowledgement is required.
- **ETRO ROI validation/debugging:** Both SGR and Lnd-Sgm now retain multiple class-specific ROI candidates and select bilateral sets jointly using hip → diaphysis → knee → ankle vertical ordering and cross-leg separation. Impossible combinations fail closed instead of being passed to landmark heads. Full valid candidate boxes, scores, selected boxes, and failure diagnostics are retained in the inference log.
- **SGR input/output diagnostics:** Logs now include source dimensions, spacing, photometric/rescale metadata, global intensity range/percentiles, per-region crop input ranges, raw 512px coordinate regressions, and segmentation-channel probability statistics. These diagnostics are intended to compare LLAA inference against upstream behavior; they do not establish model accuracy.
- **Upstream reference audit (2026-12-27):** Compared the SGR and Lnd-Sgm README, Main.py, Functions/PreProcessing.py, Functions/ReadImages.py, ROI detector, SGR model wrapper, and ROI crop/coordinate utilities. Both projects globally rescale DICOM intensities to [0,255], resample to 1400×4200 using SimpleITK physical spacing and B-spline interpolation, crop class ROIs in SimpleITK index coordinates, then independently resample each crop to 512×512 and map predictions back through physical coordinates. LLAA's array/index mapping is algebraically equivalent for identity-direction 2D image planes, but still requires numerical parity testing against the upstream SimpleITK path on representative DICOMs.
- **Third-party notices:** ETRO source code Apache-2.0 and Ternaus decoder-block MIT notices are included. Research weights are not bundled.
- **CI:** Windows and Ubuntu, Python 3.14, install and unit-test workflow.

## Important limits (not yet complete)

- The new stitching engine is an initial feature-based prototype. It is not clinically validated, and sequential composition may accumulate drift. It does not yet solve a global multi-image optimization problem or use DICOM metadata for automatic station placement.
- The current GUI supports loading, viewing, stitching, export, click-to-place manual landmarks, and research-only ETRO suggestions. Manual points can be re-placed to update a selected key and exported with their pixel/calibrated coordinate frame. Drag-to-edit handles, annotation adjudication/history, and clinical measurement reporting are not yet complete.
- ETRO model weights are CC BY-NC-SA 4.0, research-only and explicitly not for diagnosis/clinical decisions. The adapter requires all four local checkpoint files with exact hashes. It has not yet been executed against the checkpoints in this branch.
- SGR model weights are separately CC BY-NC-SA 4.0 and non-commercial/research-only. The adapter requires five local checkpoints; their SHA-256 values are recorded at runtime but no upstream checksum list is claimed. Full checkpoint-level inference, Windows runtime compatibility, and performance validation remain pending.
- ETRO channel semantics are deliberately retained as model-specific keys. The adapter does not automatically equate its single knee center with LLAA's distinct femoral and tibial knee centers or assign medial/lateral joint-line endpoints.
- The model was trained for its own full-leg image/ROI pipeline. No claim is made that its performance transfers to LLAA acquisitions, stitched mosaics, hardware, severe deformity or local patient populations.
- The PyTorch/torchvision optional extra and Windows wheel compatibility must be verified by installing and running the model on the target machine.
- The Lee 2024 code archive remains a follow-up candidate; it is not copied into this branch.
- Patient-level annotation storage, adjudication, dataset versioning, model fine-tuning, DICOM SEG, report export, packaging and independent clinical validation remain future work.

## Explicit non-integration decisions

- No GPL-3.0 MSK-Rad code or GPL-3.0 DICOM REG helper code is copied.
- No unlicensed code from the X-ray stitching repository or YouOnlyLiftOnce repository is copied.
- No CC BY-NC-SA model weights are bundled.
- No cloud API, cloud inference or external patient-image upload is used.
- AI predictions never silently replace radiologist-approved landmarks.


## Automated CPAK U-Net research adapter (2026-12-27)

- Added an independent local adapter for [pitt-cic/Automated-CPAK-Measurement](https://github.com/pitt-cic/Automated-CPAK-Measurement), reproducing its MIT-licensed eight-output U-Net graph without importing its AWS application.
- Maps femoral head, femoral knee, tibial knee, ankle, and the four upper/lower inner/outer joint-line outputs to LLAA canonical keys. Mapping follows the upstream annotation convention that "inner" means toward the body centre. For DICOM, the adapter fails closed unless ImageOrientationPatient matches the expected frontal laterality (increasing columns toward patient-left; rows toward feet); raster inputs carry an explicit standard-presentation assumption. All outputs remain pixel-frame, unreviewed suggestions; point definitions must still be checked against LLAA's reviewed annotation protocol.
- Reproduces the upstream bilateral split, left-leg horizontal flip, PIL bilinear resize, /255 normalization, heatmap clamp and hard-argmax extraction. Uses LLAA's DICOM-aware presentation transform (or raster grayscale) before the model's PNG-like preprocessing; this is a deliberate compatibility approximation, not proven parity with the upstream training images.
- Checkpoint loading uses `torch.load(weights_only=True)`, records SHA-256, reads architecture dimensions from the training checkpoint args, and performs strict state-dict loading. No model weights are bundled or downloaded; user must select a checkpoint. Upstream repository currently has no published checkpoint in its tracked model directories.
- Added coordinate mapping tests for both image halves, flip-back, source offsets, output shape, and review-state safety.
- **Limitations:** no real checkpoint available to test model graph/checkpoint compatibility or prediction quality; upstream test metric implementation uses assumed image dimensions and reports pixel errors, so its public 1.8 mm claim is not independently reproduced here. No clinical validation. Odd image widths are rejected because upstream training/inference assumes equal-width halves. Cloud backend is not reused.
