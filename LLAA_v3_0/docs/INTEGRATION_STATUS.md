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


## YouOnlyLiftOnce end-to-end pipeline audit (2026-12-27)

The supplied `YouOnlyLiftOnce/Bone-Segmentation-and-Knee-Alignment-Analysis` repository is the same source already used by LLAA's YouOnlyLiftOnce segmentation adapter; it is not a new independent model. Its upstream repository contains the modified U-Net, the alternate `exp_1_128x1024_dc_b=8_model.pth` checkpoint, sample OAI images/masks, and the morphological post-processing code. There is no repository LICENSE file. The user has separately confirmed permission from the rights holder for LLAA's use and modification of the source; retain that permission record and do not infer dataset redistribution rights from it.

### What LLAA reuses today
- U-Net topology and three-class output, with a state-dict-only local inference path.
- Bilateral split, second-half horizontal flip, resize to 256 px total width, unilateral 128 px crops, vertical padding to 1024 px and CLAHE.
- Provider channel semantics reconstructed from `json2mask.py` (OpenCV BGR mask write) plus `dataset.py` (PIL RGB mask read): output channel 0=tibia, 1=femur, 2=background. LLAA remaps this explicitly to its stable mask encoding.
- Source-grid restoration, per-checkpoint SHA-256 provenance, CPU/CUDA inference and unreviewed segmentation overlay.

### Why the upstream morphology/HKA code is not ported as a clinical landmark provider
- Femoral-head localization selects a maximum-inscribed-circle point inside a bounding-box-percentage ROI. It does not segment or identify the femoral head contour explicitly; the ROI can include non-head femoral structures or be displaced by unusual anatomy, cropping, implants or segmentation errors.
- Femoral/tibial knee and ankle points are selected from intersections between a single first-degree polynomial fitted to bone contour pixels and the mask contour. The fitting procedure trims a fixed fraction of contour *points*, not a defined anatomical shaft region, and is sensitive to contour density, disconnected components, segmentation defects and deformity.
- The resulting points are extrema along the image row axis, not direct identifications of the femoral intercondylar notch, tibial interspinous groove, tibial joint-line midpoint or ankle plafond. It does not supply LLAA's medial/lateral joint-line endpoints or proximal/distal shaft landmarks.
- The HKA function operates on pixel vectors without using DICOM PixelSpacing or patient-space direction cosines. This can produce angular bias when pixel spacing is anisotropic or image geometry is oblique. It also lacks explicit guards for zero-length vectors and a clamped cosine argument.
- The validation script selects the SIDE==1/right-side ground-truth dictionary for its comparison and reports summary error statistics and a paired t-test; a non-significant paired t-test is not an agreement analysis. It does not establish bilateral performance, calibration robustness or clinical validity for LLAA.
- Therefore LLAA currently uses this project for dense femur/tibia segmentation only. Do not silently convert its morphology-derived points into canonical landmarks or use its HKA output in reports.

### Recommended next use
Use the segmentation as an anatomical prior for a separately implemented, geometry-aware landmark proposal stage. Candidate extraction should use connected-component and contour quality checks, anatomical ROI constraints, patient-space coordinates, and explicit abstention when the head/knee/ankle region is ambiguous. Keep the current radiologist review workflow. Evaluate each landmark independently against a local, adjudicated reference set before enabling it in automatic placement.


## Local model training scaffold (2026-12-27)

- Added a local JSONL annotation manifest loader with source-image SHA-256, DICOM display loading, and capture of PixelSpacing, ImagePositionPatient, ImageOrientationPatient, FrameOfReferenceUID, photometric interpretation and SeriesInstanceUID when present.
- Only annotations explicitly marked radiologist_reviewed are accepted. Partial annotations are supported; unlabelled keypoint channels are masked from the training loss. AI suggestions and unreviewed labels are rejected.
- Added deterministic patient-level train/validation/test splitting to prevent longitudinal or bilateral image leakage between partitions.
- Added a first LLAA-native 24-keypoint bilateral heatmap baseline and local PyTorch training script. Checkpoints record manifest hash, per-image source hashes and geometry, patient split membership, training history and held-out test metrics.
- Added unit tests for manifest validation, rejection of unreviewed/unknown labels, patient-level split isolation, and aspect-preserving coordinate transforms.
- This is a new baseline architecture, not fine-tuning of CPAK, SGR, ETRO or YouOnlyLiftOnce. Their architectures, label conventions and preprocessing differ and need separate adapters and validated checkpoints.
- No training run has been performed: no verified, licensed, radiologist-reviewed image/landmark dataset has yet been supplied or placed in a local manifest. CI has not yet reported a run for these new commits. The training script is an initial research scaffold; augmentation, calibrated physical/angle metrics, external validation and production inference integration remain outstanding.


## LLRFormer gated dataset preparation (2026-12-27)

- Reviewed the dataset card and the upstream LLRFormer repository implementation. The cohort is arranged as LabelMe JSON annotations paired with JPEG/PNG images in train/val/test and optional external folders; point shapes use their single coordinate and circle shapes use the first (centre) coordinate.
- Added an annotation inventory script and a conservative importer requiring an explicit source-label-to-LLAA mapping and a separate pseudonymous image-stem-to-patient-ID CSV.
- Import preserves the dataset's declared train/validation/test/external partitions and rejects patient leakage. Training split logic now honours declared source partitions instead of randomly re-splitting them.
- Imported labels are marked source_annotated_pending_adjudication and are deliberately rejected by the training loader. A radiologist must verify the source label ontology, laterality/image-side mapping, and point positions before labels can be certified for LLAA training.
- Source labels are not assumed to be equivalent to LLAA's canonical landmarks. Only explicit, one-to-one mappings to the 12 LLAA landmark types per side are permitted. Unmapped labels remain ignored and are inventoried.
- Dataset files remain local; no gated files were downloaded by LLAA or uploaded. The dataset card lists license as other, so permitted research, commercial, and redistribution use must be confirmed from the accepted terms and authors.
- Dataset images are JPEG/PNG and do not provide original DICOM geometry; this cohort can support pixel-coordinate pretraining only unless independent physical calibration metadata is available.
- No training run has occurred yet. Access acceptance is confirmed by the user, but the dataset files have not been supplied to the local runtime and no reviewed manifest exists.
