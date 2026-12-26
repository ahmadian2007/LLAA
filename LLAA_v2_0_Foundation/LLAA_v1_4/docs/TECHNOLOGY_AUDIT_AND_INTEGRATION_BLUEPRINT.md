# LLAA Technology Audit and Integration Blueprint

**Audit date:** 2026-12-26  
**Target branch:** `v2.1-development`  
**Baseline commit:** `14117e9c29535ed552bf69db24a68643589e7498`  
**Scope:** Stitching, DICOM geometry/calibration, lower-limb measurements, AI landmark detection, segmentation, annotation/review, and Windows/offline integration.

> This is a technical reuse and validation assessment, not a clinical validation report or legal opinion. Repository revisions below were inspected on the audit date. Before redistributing third-party components, re-check the exact license files and all model/data terms.

## 1. Executive decision

Do not replace LLAA wholesale and do not start a new feature implementation until the geometry/calibration contract and stitching acceptance tests are specified.

The recommended direction is:

1. **Adopt SimpleITK as a core geometry/resampling/registration dependency**, subject to a Windows Python 3.14 installation test. Keep LLAA-owned coordinate/provenance types and measurement formulas.
2. **Redesign stitching as a geometry-first, constrained-registration pipeline.** Use DICOM geometry only when the metadata and acquisition geometry are demonstrably compatible. Use image registration as a guarded fallback. Do not use unconstrained homography or seam blending as a source of measurement geometry.
3. **Use ETRO-MIT Lnd-Sgm as the first isolated research benchmark**, not as a clinical feature. Its inference code is Apache-2.0, but its model weights are CC BY-NC-SA 4.0 and explicitly research-only/not clinically validated.
4. **Use MSK-Rad's published paper and anatomical methodology as a reference, not its GPL-3.0 source code.** Its methods are relevant, but direct code incorporation would introduce copyleft obligations that are not appropriate to assume for LLAA.
5. **Use Pittsburgh CPAK as a human-in-the-loop and training-pipeline reference.** It is MIT-licensed, but its checked-in inference implementation is cloud-oriented and the repository does not contain a trained inference checkpoint.
6. **Keep the current Qt/Python application and manual-review workflow.** Do not port the UI to React just to reuse another project's interface.
7. **Build the radiologist-reviewed annotation and dataset infrastructure before any model can influence clinical workflow.** AI remains suggestion-only, with explicit acceptance/editing and complete provenance.

No application source code or model weights were changed or integrated as part of this audit.

## 2. LLAA baseline and code inventory

### 2.1 Repository state

- Repository: https://github.com/ahmadian2007/LLAA
- Development branch: `v2.1-development`
- Baseline HEAD: `14117e9c29535ed552bf69db24a68643589e7498`
- Main branch at baseline: `efb182c667394b599d68342e5918e941f1336b0f`
- Branch comparison: development is 53 commits ahead of main, zero behind.
- The latest GitHub Actions run for the baseline completed successfully on both `ubuntu-latest` and `windows-latest`, using Python 3.14. Both jobs compiled application modules and passed the current geometry/annotation test suite.

This CI result confirms the current automated tests pass. It does not validate clinical accuracy, real-world stitching, all GUI workflows, or the complete packaged Windows installation.

### 2.2 Existing modules

The current codebase already separates stitching, image I/O, measurement geometry, annotation geometry, landmark definitions, the application interface, reporting and tests. Retain this modular foundation.

Key observations from source inspection:

- `llaa/stitching.py` currently uses feature matching and a RANSAC partial-affine transform between the accumulated panorama and the next image. It applies overlap checks and blending, but does not establish a common DICOM physical coordinate frame or maintain a complete per-source transform/provenance record.
- `llaa/image_io.py` returns image pixels and limited spacing metadata. It does not retain the complete DICOM spatial/calibration context required by the proposed geometry model.
- `llaa/geometry.py` applies spacing to pixel coordinates but does not represent the full DICOM image-plane direction and origin transform.
- The current scale/calibration path can use Pixel Spacing without first determining whether it represents calibrated patient-space spacing or detector-plane spacing.
- AI is currently an interface/placeholder, not an integrated trained model.
- Existing synthetic tests are useful regression tests but are not a substitute for a clinical stitching test set.

### 2.3 Baseline issues to carry into the next build

**Priority 0 — measurement integrity**

1. Preserve original pixel values separately from display-windowed images. Display conversion to 8-bit must not destroy the source image used for measurements or model preprocessing.
2. Preserve DICOM `PixelSpacing`, `ImagerPixelSpacing`, `PixelSpacingCalibrationType`, `PixelSpacingCalibrationDescription`, `ImagePositionPatient`, `ImageOrientationPatient`, `FrameOfReferenceUID`, image dimensions, modality/rescale information, and relevant acquisition geometry when present.
3. Represent pixel-to-physical mapping as a full transform, not just independent row/column scale factors.
4. Track calibration provenance and status explicitly. Do not label distances in millimetres as verified merely because a Pixel Spacing value exists.
5. Keep pixel coordinates, patient/image-plane coordinates, calibrated measurement coordinates, and mosaic coordinates distinct.

**Priority 1 — stitching**

1. Keep each original exposure immutable.
2. Record the transform from every source image to the mosaic, including transform family, parameters, residual/error, overlap support, and validation status.
3. Preserve valid-pixel masks and overlap diagnostics.
4. Never let blending hide a geometric mismatch.
5. Support partial overlap, variable exposure, acquisition order changes, and more than two images.
6. A failed or uncertain registration must stop automatic measurement and request manual review; it must not silently produce a plausible-looking mosaic.

**Priority 2 — AI and review**

1. Use a stable model interface that returns candidate landmarks, confidence/quality indicators, model identifier, weight hash, preprocessing specification, and coordinate frame.
2. AI predictions must not overwrite approved landmarks.
3. All accepted/editable landmarks must retain author, timestamp, source model, original prediction, and edit history.
4. Preserve LLAA's explicit landmark semantics; never infer that similarly named landmarks from another repository are equivalent.

## 3. DICOM geometry and calibration policy

### 3.1 DICOM image-plane geometry

The DICOM Image Plane Module defines the pixel array in a three-dimensional patient coordinate system using Pixel Spacing, Image Orientation (Patient), and Image Position (Patient). Image Position identifies the center of the first transmitted pixel; Image Orientation supplies the direction cosines for the row and column axes.

Reference: https://dicom.nema.org/medical/dicom/current/output/chtml/part03/sect_c.7.6.2.html

LLAA should retain and use this information where valid. However, the presence of these tags or a matching Frame of Reference UID is not, by itself, proof that sequential projection exposures can be placed together without distortion. Before metadata-driven placement, LLAA must establish that the images share a compatible acquisition/coordinate model. Source-detector geometry, patient motion, station movement, magnification, and detector geometry may affect the relationship between exposures.

**Decision:** implement a geometry-first path with strict compatibility checks, not a rule that blindly places every exposure from Image Position/Orientation alone. If the coordinate model is incomplete or inconsistent, fall back to constrained image registration or manual alignment and mark the resulting calibration accordingly.

### 3.2 Pixel spacing is not automatically verified patient calibration

DICOM distinguishes:

- **Pixel Spacing (0028,0030):** spacing in the patient between pixel centers.
- **Imager Pixel Spacing (0018,1164):** spacing measured at the detector housing.
- **Pixel Spacing Calibration Type (0028,0A02)** and **Description (0028,0A04):** describe correction/calibration, including GEOMETRY or FIDUCIAL cases.

The standard explains that uncorrected Pixel Spacing may equal Imager Pixel Spacing; if the values differ, magnification correction or calibration has been applied. If calibration type and comparison spacing are absent, it may not be possible to determine whether correction was performed.

References:
- https://dicom.nema.org/Medical/dicom/current/output/chtml/part03/sect_10.7.html
- https://dicom.nema.org/medical/dicom/current/output/chtml/part03/sect_c.7.6.2.html

**Required LLAA calibration states:**

- `verified_dicom_calibration`: adequate calibration evidence is present and passes consistency checks.
- `manual_fiducial_calibration`: operator has calibrated against a known fiducial, with its location and assumptions recorded.
- `unverified_spacing`: spacing exists but its patient-space calibration status is indeterminate.
- `unavailable`: no usable calibration exists.

The application must display the status and provenance. Millimetre-valued outputs must be withheld or clearly marked unverified when calibration is not established. Angular measurements also need correct image geometry: anisotropic spacing and direction cosines must be handled before angles are computed.

## 4. Repository-by-repository reuse assessment

Pinned revisions are the inspected repository heads unless a release tag is explicitly stated.

| Candidate | Inspected revision / license | Technical value | Decision |
|---|---|---|---|
| [SimpleITK](https://github.com/SimpleITK/SimpleITK) | `fb5177811d4eb8f9cefd638b327870fc58f327ff`; Apache-2.0 | Image origin, spacing, direction, physical-point transforms, resampling, registration, segmentation; mature cross-platform toolkit | **Adopt as a core dependency**, after Windows/Python 3.14 packaging test |
| [Biomedia stitching](https://github.com/biomedia-mira/stitching) | `d31242797e0438c5de7f5fc69b14697f71c090d5`; Apache-2.0 | Multi-station stitching architecture, physical-coordinate domains, resampling, valid-pixel masks and overlap handling | **Adapt concepts only.** Legacy C++/ITK/Boost stack is not a suitable direct dependency |
| [MSK-Rad whole-leg-radiographs](https://github.com/infinite-imaging/whole-leg-radiographs/tree/v0.1.0) | Tag `v0.1.0`, commit `19f366c7e85a70c0ae19b4734717cbf402f5803c`; GPL-3.0 | Published full-leg segmentation and anatomical landmark methodology | **Research/clinical-method reference only.** Do not copy code into LLAA without an explicit decision to accept GPL obligations or separate permission |
| [ETRO-MIT Lnd-Sgm](https://github.com/ETRO-MIT/LowerLimbMalalignment-Lnd-Sgm) | `d882c9263d7fa1ba96aa9508c5508d1b9f4e1220`; code Apache-2.0 | ROI-based hip/knee/ankle localization; U-Net segmentation, heatmap and coordinate methods; SimpleITK-aware preprocessing/postprocessing | **Benchmark in an isolated research environment.** Research-only models; no clinical deployment |
| [ETRO-MIT SGR](https://github.com/ETRO-MIT/LowerLimbMalalignment-SGR) | `64b292e6398803082e0bd7535774efa2792c6a4b`; code Apache-2.0 | Two-stage ROI and segmentation-guided coordinate regression; useful comparator | **Benchmark only**, secondary to Lnd-Sgm segmentation |
| [ETRO model weights](https://huggingface.co/samador7/sgm-lnd-det-v1) | Model card declares CC BY-NC-SA 4.0 | Pretrained weights for hip, knee and ankle localization methods | **Research-only acquisition.** Do not bundle in a clinical/commercial build; verify exact files, revision and SHA-256 before use |
| [Pittsburgh Automated CPAK](https://github.com/pitt-cic/Automated-CPAK-Measurement) | `c37c582f000c98da9573540a1b7f71d2f3793d57`; MIT | U-Net training pipeline, manual/model-assisted annotation, draggable landmark review, annotated export | **Adapt workflow and training ideas.** No trained checkpoint is committed; inference path is AWS/cloud-oriented and must not be used as-is |
| [YouOnlyLiftOnce segmentation](https://github.com/YouOnlyLiftOnce/Bone-Segmentation-and-Knee-Alignment-Analysis) | `0a9c587362010589bc73670454b080f942a90beb`; no repository license found | U-Net bone segmentation and morphology-based HKA extraction; external checkpoint link | **Do not copy code or use checkpoint** until explicit license/permission is obtained. Dependencies are old (e.g. PyTorch 1.9.0) |
| [RayEmb](https://github.com/Pragyanstha/rayemb) | `1b8efa7ba84e6bfff0f3b54cafe8a0130a3171cd`; MIT | Arbitrary X-ray landmark detection using 2D–3D correspondences, PnP/RANSAC and differentiable DRR | **Defer.** Primarily CT-to-X-ray registration, not the current 2D full-leg landmark problem; CUDA-oriented setup |
| [Lee et al. 2024 code](https://doi.org/10.5281/zenodo.10838061) | Paper states code is publicly available for unrestricted access/use; exact archive license/revision not yet independently inspected | SegNet/VGG16-based bone-region segmentation and detailed anatomical landmark extraction; 404 development cases plus 30 external cases | **High-priority methodological reference.** Map its landmark definitions to LLAA; inspect archive contents, exact license and dependencies before code reuse |
| [Automated-X-ray-Stitching](https://github.com/shivamd2502/Automated-X-ray-Stitching) | Revision previously inspected: `418a7b153e06219bbccd25cef3fd4ba49062c8db`; no declared license | SIFT/FLANN/RANSAC homography and feather blending; research comparator | **Do not copy code** without license. Use only as an independently implemented algorithm comparator |
| [RegisteringImages](https://github.com/brianmanderson/RegisteringImages) | `7548b5892f31e275c2784a15c40fe6ebb4ea4241`; GPL-3.0 | DICOM Spatial Registration REG transform handling with SimpleITK | **Reference only; do not copy code** into LLAA without accepting GPL obligations. Implement against the DICOM standard or seek separate permission |
| [BoneFinder](https://bone-finder.com/) | Research/non-commercial access requires application; commercial terms separate | Statistical shape-model bone contour and landmark placement | **Optional research/contact lead**, not an open-source dependency |

### 4.1 SimpleITK

SimpleITK is the strongest reusable technical foundation. It provides the physical image model and registration/resampling operations LLAA currently lacks. It is Apache-2.0 and actively maintained.

For Python 3.14, SimpleITK's stable-ABI wheels from 2.5.0 onward are reported as forward-compatible with standard CPython 3.14; verify the exact selected release on the target Windows installation before pinning it.

References:
- https://github.com/SimpleITK/SimpleITK
- https://github.com/SimpleITK/SimpleITK/issues/2549
- https://pypi.org/project/simpleitk/

Use SimpleITK to implement image geometry and registration primitives. Keep LLAA's own domain layer responsible for source image identity, transform provenance, calibration state, coordinate conversion, and clinical acceptance.

### 4.2 Biomedia stitching

The repository demonstrates useful multi-station concepts: common physical output domains, resampling into a shared grid, overlap masks and explicit overlap policies. Its code is Apache-2.0, but the README documents a legacy C++ stack involving Eigen, Boost and older ITK versions. It is not a drop-in Windows/Python 3.14 solution.

**Reuse the design concepts, not the executable or build stack.** Reimplement the necessary geometry-aware behavior with SimpleITK and LLAA-owned transform/provenance objects.

### 4.3 MSK-Rad methodology

The MSK-Rad repository is the most useful reference for complete bone-based axis construction. The paper describes:
- femoral head center from a circle fitted to the mediocranial femoral head contour;
- femoral and tibial anatomical axes from least-squares shaft contour fits;
- joint-surface lines fitted to the articulating surfaces;
- knee center based on the femoral and tibial joint-surface line centers;
- ankle center from the distal tibial joint-surface line after excluding the malleoli.

The paper's reported validation is valuable, but does not establish that its algorithm will generalize to LLAA's images. Its code is GPL-3.0, so LLAA should use the paper's published definitions as a methodological reference and independently implement any required logic after clinical review.

Paper: https://doi.org/10.1148/ryai.2020200198

### 4.4 ETRO-MIT model family and weight restrictions

The Lnd-Sgm pipeline is a useful candidate for controlled research benchmarking. It uses ROI detection followed by region-specific landmark localization. For segmentation/heatmap models, the output consists of 1 hip landmark, 5 knee landmarks, and 2 ankle landmarks per leg. The five knee outputs comprise femoral joint-line endpoints, tibial joint-line endpoints, and one knee center. The two ankle outputs define an ankle line from which a midpoint can be calculated.

This is **not a one-to-one match** for LLAA's landmark taxonomy:
- ETRO supplies one knee center, whereas LLAA preserves separate femoral and tibial knee landmarks.
- ETRO does not directly provide LLAA's two femoral shaft points and two tibial shaft points.
- Its joint-line endpoints can be compared with LLAA's distal femoral and proximal tibial joint-line endpoints only after confirming medial/lateral orientation and point semantics.

The model card states that inputs are cropped joint ROIs resampled to 512×512 and replicated to three channels. That preprocessing and inverse coordinate mapping must be reproduced exactly for a valid benchmark. The repository README says Python 3.9.12 and pins PyTorch 2.2.2/torchvision 0.17.2; this is not LLAA's Python 3.14 environment.

**Proposed handling:** create a separate local research environment for reproducibility, or test a carefully versioned ONNX export. The model weights remain subject to CC BY-NC-SA 4.0 and the authors' research-only/no-clinical-use limitation even if converted to another runtime format. Never include these weights in the ordinary LLAA distribution.

Sources:
- https://github.com/ETRO-MIT/LowerLimbMalalignment-Lnd-Sgm
- https://github.com/ETRO-MIT/LowerLimbMalalignment-SGR
- https://huggingface.co/samador7/sgm-lnd-det-v1



#### ETRO weight-file inventory (verified metadata)

The Hugging Face model card and file pages were inspected on 2026-12-26. The segmentation checkpoint files and ROI detector are present; the following SHA-256 values are published by the Hugging Face Xet file pages. Their upload commit is shown as verified `ae74a76`. Pin these exact files and verify hashes after local download; do not download the full multi-model repository by default.

| Artifact | Size | SHA-256 |
|---|---:|---|
| `Weights/Segmentation/Femur/Best_Segmentation_Femur.pth` | 129 MB | `9045440d39877231904500fa49265d3dd723b4cf7e850fbe6cf7587ce0a18173` |
| `Weights/Segmentation/Knee/Best_Segmentation_Knee.pth` | 129 MB | `84ec3fa4fb88df535deaeaaffc32f86aa63f869a76af306b3fa9bb152ebba4bc` |
| `Weights/Segmentation/Ankle/Best_Segmentation_Ankle.pth` | 129 MB | `e3f9e7ebef6b2c0512ccd804c9b52673d8af71f17fb8ea483d42908d2b665d46` |
| `Weights/ROI_Detection/fll_detection_joints.pth` | 166 MB | `ac0e38e6a212f767e2b6b0521d8a689f179481af56c86e1acc1b31fe06a5612e` |

The repository is multi-gigabyte and also contains separate Heatmap, Regression and SGR weights. Only the four files above are the initial segmentation/ROI benchmark subset. All remain CC BY-NC-SA 4.0 research-only artifacts. The hashes establish file identity, not clinical suitability or integrity of the upstream training process.

Model card and file pages:
- https://huggingface.co/samador7/sgm-lnd-det-v1
- https://huggingface.co/samador7/sgm-lnd-det-v1/tree/main/Weights/Segmentation
- https://huggingface.co/samador7/sgm-lnd-det-v1/tree/main/Weights/ROI_Detection

### 4.5 Pittsburgh CPAK

The MIT-licensed repository has reusable ideas for:
- eight-point-per-leg annotation and review;
- draggable model suggestions with automatic recalculation;
- a training and model-conversion pipeline;
- visible annotated export.

However, its repository has no trained inference weights committed. Its cloud inference implementation accepts an image, splits it at the image midpoint, resizes each half to a fixed tensor size and calls an AWS-hosted endpoint. This is not suitable for LLAA's offline-first architecture and may be unreliable when the patient is not centered exactly at the image midpoint.

The angle helper functions are useful as examples, not as a clinical reference implementation. LLAA should retain its own validated vector geometry and laterality-aware signed conventions.

### 4.5a Lee et al. 2024 — strong landmark-definition reference, limited acquisition scope

The paper's manual reference definitions are unusually close to LLAA's canonical landmarks: femoral head center, femoral intercondylar notch, tibial spine midpoint, distal femoral condyle endpoints, proximal tibial plateau endpoints, and mid-malleolar ankle center. Its automated method uses femoral-head circle fitting, segmentation-derived joint landmarks and bone surface-line endpoints. This is a valuable source for reviewing the exact LLAA landmark taxonomy and the distinction between the femoral notch, tibial spine midpoint and joint-line endpoints.

The study analyzed 404 radiographs from one institution and 30 external radiographs from another. Critically, these were **single AP exposures**, not stitched multi-station studies. Cases with overlapping bones, metal, unclear bone outlines, severe osteoarthritis (K-L grade 4), intra-articular fracture and post-traumatic deformity were excluded from the relevant development cohort. Its performance therefore cannot be assumed for stitched images, hardware, severe deformity or difficult positioning.

The reported external validation ICC range was 0.7126–0.9695. The code-availability statement says the source is publicly available for unrestricted access/use, but LLAA still needs to inspect the Zenodo archive itself for the exact license, revision, dependencies and file contents before copying code. The underlying dataset is not freely available and requires institutional approvals.

References:
- https://doi.org/10.1038/s41598-024-57887-1
- https://doi.org/10.5281/zenodo.10838061

### 4.6 Candidates not suitable for direct reuse

- **YouOnlyLiftOnce:** no explicit license, old dependency stack, and a checkpoint hosted externally without a verified license. Do not use code or weights until permission is resolved.
- **Automated-X-ray-Stitching:** no declared license. Do not copy source code. Its homography approach is not acceptable as the default quantitative transform.
- **RayEmb:** technically interesting but targets arbitrary 2D–3D correspondences and CT-to-X-ray registration. It is not a priority for current LLAA functionality.
- **BoneFinder:** may be worth contacting for research access, but its research license is non-commercial and does not meet the requirements of a generally reusable software dependency.

## 5. Landmark and measurement compatibility

LLAA's current explicit landmark model must remain the canonical application schema:

`hip`, `femoral_knee`, `tibial_knee`, `ankle`,  
`femur_shaft_prox`, `femur_shaft_dist`,  
`tibia_shaft_prox`, `tibia_shaft_dist`,  
`df_med`, `df_lat`, `tp_med`, `tp_lat`.

Do not collapse these into generic "knee center", "ankle point", or "axis" fields.

| LLAA landmark / structure | Candidate source | Compatibility |
|---|---|---|
| Femoral head center | MSK-Rad; ETRO; Pittsburgh | Conceptually comparable; method and ROI preprocessing must be checked |
| Femoral and tibial knee centers | Pittsburgh | Explicitly distinct outputs; useful comparator |
| Knee center | ETRO Lnd-Sgm | Only one center; cannot be copied into both LLAA knee-center fields |
| Distal femoral joint-line endpoints | ETRO; Pittsburgh; Lee 2024 | Potentially compatible after medial/lateral and endpoint convention checks |
| Proximal tibial joint-line endpoints | ETRO; Pittsburgh; Lee 2024 | Potentially compatible after medial/lateral and endpoint convention checks |
| Ankle center | Pittsburgh; ETRO ankle line midpoint | Comparable only after verifying the model's ankle-line semantics |
| Femoral/tibial shaft-axis points | MSK-Rad segmentation methodology; manual review | Not directly supplied by the eight-point Pittsburgh or eight-landmark ETRO outputs |
| Bone contours/shaft fitting | MSK-Rad; YouOnlyLiftOnce | Methodologically useful; source-code/license constraints apply |

### 5.1 Measurement conventions that must not be conflated

- The tibial interspinous groove can define the tibial mechanical-axis landmark; it is not the MAD reference point.
- MAD uses the tibial joint-line midpoint `(tp_med + tp_lat) / 2` as its knee reference under the current LLAA convention.
- Femoral and tibial knee centers remain separate landmarks.
- Ankle center is not interchangeable with distal tibial shaft center.
- mLDTA requires the distal tibial joint line and talar center; it cannot be derived reliably from an ankle center alone.
- Shaft axes and joint-surface lines must retain their own point definitions.
- Preserve current signed conventions and verify left/right mirroring explicitly. Do not import another repository's sign convention silently.

Every metric should have a written definition specifying its input landmarks, vector direction, reference plane, laterality rule, sign convention, unit, and calibration requirement. The clinical definitions should be approved before changing formulas.

## 6. Recommended LLAA architecture

### 6.1 Core domain layer

Create or formalize a small LLAA-owned geometry domain:

- `SourceImage`: immutable pixels, dimensions, modality, acquisition identifiers, DICOM metadata, display transform.
- `ImageGeometry`: spacing, origin, direction, pixel-to-physical transform, coordinate-frame identity and validation state.
- `CalibrationRecord`: source, method, value, fiducial details, uncertainty/assumptions, operator and timestamp.
- `ImageTransform`: source-to-mosaic transform, transform family, parameters, residuals, support region, and acceptance state.
- `Landmark`: semantic key, coordinate frame, coordinate values, confidence, source model/manual author, status and history.
- `MeasurementResult`: formula/version, source landmarks, units, calibration provenance, quality flags and approval state.

Use SimpleITK for the underlying image transforms and resampling, but do not expose its objects as the entire application data model.

### 6.2 Stitching pipeline

Recommended order:

1. Read and preserve each original exposure and all relevant DICOM metadata.
2. Validate orientation, spacing, origin, frame identity, pixel calibration and acquisition compatibility.
3. If a valid common geometry is established, place/resample into a common physical grid.
4. Otherwise estimate a constrained image transform using overlap anatomy and robust diagnostics.
5. Prefer translation/rigid models when supported by acquisition geometry. Allow scale or affine degrees of freedom only when physically justified and validated.
6. Do not use unrestricted projective homography for quantitative measurement.
7. Calculate overlap support, residual error, local disagreement and confidence.
8. Present the alignment and diagnostics for operator review when uncertainty exceeds validated limits.
9. Preserve every source-to-mosaic transform and valid-pixel mask.
10. Blend only for display after geometric acceptance. Keep the unblended source images and seam diagnostics available.

A mosaic must be considered unsuitable for quantitative analysis when geometric compatibility or registration confidence is inadequate.

### 6.3 AI pipeline

- First benchmark ETRO segmentation/heatmap models in a separate research environment.
- Compare them against a simple LLAA baseline and manual radiologist annotations.
- Keep the model interface independent of PyTorch so the final local runtime can use an approved engine (e.g. ONNX Runtime) without tying the desktop app to training dependencies.
- Verify model files, hashes, source revisions, preprocessing and license before downloading or executing.
- Use only local model files and local inference. No image upload or remote API calls.
- Store AI output as unapproved suggestions. Require explicit radiologist acceptance/editing.
- Keep model confidence separate from clinical acceptance.

### 6.4 Annotation and dataset infrastructure

Before model training or clinical inference:

- Store annotations in a versioned, structured local format.
- Preserve original images and transforms; never train on a resampled mosaic without storing the transform back to source coordinates.
- Record annotator identity, timestamps, landmark definitions and corrections.
- Support independent adjudication and consensus labels.
- Split datasets at patient level, never image level.
- Separate training, validation, internal test and external test data.
- Keep patient data local and de-identified under the applicable institutional governance process.

## 7. Validation and acceptance plan

### 7.1 Stitching validation

Create a de-identified, locally stored validation set with known or adjudicated alignment. Include:

- partial overlaps spanning low, medium and high overlap;
- two- and three-exposure studies;
- both acquisition orders;
- exposure and contrast differences;
- repeated structures and low-texture regions;
- patient positioning differences and anatomical deformation;
- anisotropic spacing;
- rotated/flipped direction cosines;
- missing, inconsistent or contradictory DICOM metadata;
- known synthetic transforms for deterministic round-trip tests;
- images with metalwork, obesity, severe deformity and occluding devices.

Measure:
- transform parameter error on synthetic cases;
- landmark displacement in source/mosaic coordinates;
- local overlap residual and seam disagreement;
- scale/rotation/shear introduced by registration;
- downstream changes in MAD and angular measurements;
- failure detection and manual-review rate.

Do not accept an algorithm based solely on a visually smooth seam.

### 7.2 AI/measurement validation

Evaluate every candidate model on the same patient-level held-out cases against radiologist-reviewed references.

Report:
- landmark error in millimetres only when calibration is verified; otherwise report pixels and mark calibration status;
- per-landmark mean/median error and distribution;
- angular MAE/RMSE and signed bias;
- MAD error and limits of agreement;
- ICC and Bland–Altman analysis;
- rates within prespecified 2/3/5 mm and angular tolerances selected with clinical input;
- left/right and sign-convention failures;
- failure rate, confidence calibration and cases requiring manual correction;
- performance by image quality, hardware, deformity and acquisition site.

Internal paper results are not a substitute for independent external validation on LLAA data.

## 8. Implementation order after this audit

| Order | Work package | Exit condition |
|---|---|---|
| 0 | Lock measurement definitions and calibration states | Written clinical definitions and unit/provenance rules approved |
| 1 | Add complete DICOM geometry/calibration model and tests | Pixel-to-physical transforms and calibration status pass synthetic tests |
| 2 | Rebuild stitching around geometry-first and constrained registration | Partial-overlap and known-transform suite passes; uncertainty causes safe failure |
| 3 | Complete annotation and local dataset infrastructure | Reproducible, patient-level, radiologist-reviewed dataset |
| 4 | Run isolated ETRO and Lee/Pittsburgh comparisons | Reproducible benchmark with model hashes and documented licenses |
| 5 | Integrate approved AI suggestions into manual review | No prediction can silently overwrite accepted landmarks |
| 6 | Clinical verification, export and packaging | Independent validation, audit trail and Windows offline test complete |

## 9. Immediate next actions

The audit identifies the following work as the next safe engineering sequence:

1. Inspect and document LLAA's exact current DICOM reader and measurement call paths in more detail, including all calibration and coordinate-frame assumptions.
2. Write the DICOM geometry/calibration tests before modifying the reader.
3. Build a small SimpleITK compatibility proof on Windows with Python 3.14, covering origin, direction, spacing, resampling and point round trips.
4. Complete the Lee 2024 Zenodo archive/license review and verify the exact ETRO model files and SHA-256 hashes.
5. Design the stitching acceptance test set and transform/provenance schema.
6. Only then implement the geometry/stitching changes on `v2.1-development`.

**No AI model should be treated as clinically usable, and no new stitching algorithm should replace the existing one, until its validation and fallback behavior are demonstrated.**
