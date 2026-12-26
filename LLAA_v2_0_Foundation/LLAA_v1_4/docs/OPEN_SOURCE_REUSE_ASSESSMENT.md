# Open-source reuse assessment: lower-limb alignment

Assessment date: 2026-12-26  
LLAA target: `v2.1-development`  
Purpose: reuse existing research and engineering rather than rebuilding established methods, while protecting LLAA's landmark semantics, image geometry, offline workflow, and radiologist review.

## Executive decision

| Project | Useful contribution | License / asset constraints | LLAA decision |
|---|---|---|---|
| [ETRO-MIT/LowerLimbMalalignment-SGR](https://github.com/ETRO-MIT/LowerLimbMalalignment-SGR) | Full-length leg ROI detection; region-specific SGR landmark models; diaphysis segmentation; SimpleITK physical-coordinate transforms; end-to-end inference example | Python source: Apache-2.0. Published pretrained weights: CC BY-NC-SA 4.0 and explicitly research-only / not validated for clinical use. | **Preferred research architecture and first model-evaluation candidate.** Reuse/adapt Apache-licensed source with attribution and notices. Do not bundle, redistribute, or use the published weights in a clinical/commercial LLAA release. Seek a separate written license and clinical-use authorization before any such use. |
| [NikonPic/AlignmentNet](https://github.com/NikonPic/AlignmentNet) | Multi-scale/multi-task detection design; detailed segmentation/keypoint taxonomy; segmentation-assisted landmark refinement; ruler/OCR research; evaluation workflow | Repository declares CC BY 4.0. No trained weights, datasets, or model category JSONs are present in the inspected Git tree. Detectron2 setup is a poor fit for a supported Windows desktop deployment. | **Reference implementation, not a direct dependency.** Reuse ideas and compare annotation taxonomy. Any copied/adapted code requires CC BY attribution, change notices, and license-link compliance; obtain legal review before incorporating code into distributed software. |

No new dependency or third-party source file is added to LLAA's runtime in this assessment commit.

## 1. ETRO-MIT Segmentation-Guided Coordinate Regression (SGR)

Inspected upstream revision: `64b292e6398803082e0bd7535774efa2792c6a4b` (main).

### What is reusable

The upstream pipeline is a useful blueprint for the first LLAA AI milestone:

1. Detect bilateral hip, diaphysis, knee, and ankle regions on a full-length radiograph using Faster R-CNN.
2. Crop and resample local anatomical regions.
3. Apply region-specific landmark models. SGR combines U-Net probability maps with a VGG-16 coordinate-regression branch.
4. Segment the femoral diaphysis separately.
5. Transform local crop predictions back into the original image/physical coordinate frame.
6. Export landmark coordinates and derived measurements.

The code uses SimpleITK image geometry and physical-point transforms. This is particularly relevant to LLAA's requirement that crop/resize operations must not silently corrupt original-image coordinates or calibration.

The published model outputs described by the source are:
- Hip/femoral head: one point.
- Knee: two distal femoral condyle points, two proximal tibial plateau points, and one central knee point.
- Ankle: two points.
- Diaphysis: one segmentation-derived point per leg.

The ROI detector and four regional models provide a practical starting point for a staged local inference adapter. The region-based approach also reduces the need to run a single very large network over the entire high-resolution radiograph.

### Landmark compatibility limits

The model output is not a drop-in replacement for LLAA's current manual landmark schema:

- The single central knee point does not independently represent both LLAA's **femoral knee centre** (intercondylar notch) and **tibial knee centre** (interspinous groove).
- The two femoral condyle and two tibial plateau endpoints must be mapped to LLAA's medial/lateral endpoint keys using image orientation and validated semantics. They must not be assigned by array order alone.
- The two ankle points are not automatically equivalent to LLAA's talus/tibial-plafond ankle centre. Any midpoint derivation needs a documented definition and validation.
- The diaphysis segmentation produces a single derived point, not the two independently defined proximal/distal shaft-centre landmarks required for LLAA's anatomical shaft axis. A different sampling strategy or an additional model output is needed.
- The ROI/crop coordinate transforms must be adapted to LLAA's image orientation, anisotropic spacing, DICOM direction cosines, and stitching provenance. Do not copy the upstream resampling pipeline without geometry tests.

Therefore SGR can propose a subset of LLAA landmarks, but cannot currently populate the entire LLAA schema without additional model outputs and carefully reviewed mapping.

### Licensing and clinical-use gate

- The repository's Python source is Apache License 2.0. If source is copied or modified, retain required copyright/license notices and document modifications.
- The upstream README explicitly says active maintenance is not guaranteed. Pin any future integration to a reviewed commit and maintain an LLAA-owned compatibility/test layer.
- The model card identifies the published `.pth` weights as **CC BY-NC-SA 4.0**. This is non-commercial and share-alike; it is not an appropriate default asset for a potentially commercial or distributable clinical application.
- Although the model card and download script describe pretrained weights, the publicly inspected Hugging Face repository file listing did not expose the referenced `.pth` files in its visible tree. Confirm that the artifacts are actually downloadable, complete, and checksum-verifiable before planning an evaluation.
- The model card explicitly says the weights are for research only and must not be used for diagnostic or medical decision-making. It also says the models have not been clinically validated.
- The weights are hosted separately on Hugging Face. A source-code license does not change the separate model-weight license.

**Decision:** We may adapt the Apache-licensed model architecture and inference utilities as a research engineering starting point. Do not package or rely on the published weights for clinical operation. Before any local research evaluation with those weights, confirm institutional non-commercial authorization and dataset/privacy approvals. Before clinical or commercial use, obtain a separate written license and perform independent clinical validation.

### Compatibility

The upstream README says Python 3.9.12 and its requirements pin torch 2.2.2, torchvision 0.17.2, NumPy 1.26.4, SimpleITK 2.4.0, and other packages. Those pins should not be copied into LLAA's Python 3.14 environment. Current PyTorch releases support Python 3.14 on Windows, but the upstream checkpoint architecture and inference pipeline must be tested against a current compatible torch/torchvision pair. Keep AI dependencies optional and isolated from the core manual application.

## 2. NikonPic AlignmentNet

Inspected upstream revision: `c6e6c4ddb7a7f37f962604477e5f0c9a9cab4159` (main).

### What is reusable as design knowledge

AlignmentNet is valuable for its richer anatomical representation and segmentation-assisted landmark refinement:

- It defines separate anatomical categories for hip, femur, tibial regions, fibula, talus/ankle, shaft-axis regions, and additional structures.
- Its femoral and tibial centreline construction uses multiple paired anatomical points rather than assuming a single landmark is sufficient.
- Its refinement helpers can move a predicted keypoint toward a nearby segmentation contour, subject to a movement limit.
- It includes research code for multi-scale/multi-task detection and external angle/landmark evaluation.
- It includes an OCR-based ruler-detection experiment.

These are useful ideas for LLAA's future annotation schema and quality-control layer. In particular, segmentation can help flag a coordinate that is inconsistent with the visible bone boundary; it should be a suggestion or quality flag, not an automatic overwrite of a radiologist-approved landmark.

### Why it is not a direct runtime dependency

- The inspected Git tree contains source files, but no trained model weights, training images, or `jsons/categories` model assets described in the README. A usable pretrained inference package is therefore not available from this repository snapshot.
- The documented stack includes Detectron2, PyTorch, OpenCV, and Tesseract. Detectron2's installation documentation describes Linux/macOS source installation, making it a poor fit for LLAA's supported Windows-first deployment without substantial porting/build work.
- The OCR calibration code contains a hard-coded Tesseract executable path and a fallback pixel-to-mm factor. LLAA must never use a guessed/default scale as physical calibration. Calibration must come from verified DICOM geometry or an explicitly reviewed calibration object.
- The angle helper code uses slope/intercept line representations in places; vertical or near-vertical lines need special handling. LLAA's vector-based, side-aware deterministic geometry remains the authoritative calculation engine.

### Licensing

The repository declares Creative Commons Attribution 4.0 International (CC BY 4.0). If LLAA copies or adapts its code, retain creator/copyright/license information, link the license, identify modifications, and do not imply endorsement. CC BY 4.0 is not a software-specific license; obtain legal review before incorporating code into a distributed application. The paper and the source repository should be cited when its methods inform LLAA.

**Decision:** Use AlignmentNet as a methodological comparator and source of candidate segmentation/keypoint concepts. Do not add Detectron2, Tesseract, or copied angle-calculation code to LLAA's core.

## 3. LLAA integration design

The current `llaa/ai_detector.py` is deliberately a placeholder and the manual workflow remains authoritative. The following adapter contract is the target for future model integration:

### Model input
- A local, accepted full-length image plus explicit image geometry and calibration metadata.
- Original image dimensions, orientation/direction, row/column spacing, and any accepted stitching transform/provenance.
- Region crops may be generated internally, but every crop must retain a reversible transform to the original image coordinate frame.

### Model output
Each suggestion must carry:
- LLAA semantic landmark key (never an ambiguous array index).
- Original-image pixel coordinate.
- Optional physical coordinate only when the original image's valid physical transform is known.
- Per-landmark confidence/uncertainty.
- Model identifier/version, preprocessing version, ROI/crop transform, and inference timestamp.
- A status of **suggested**, never automatically accepted.

### Review workflow
1. The model proposes landmarks and confidence values.
2. LLAA displays proposals distinctly from manually placed/approved landmarks.
3. The radiologist accepts, rejects, or edits each proposal.
4. Only approved coordinates enter the normal deterministic geometry engine.
5. The accepted coordinates, model version, edits, and reviewer decision are recorded in local provenance.
6. No AI component directly predicts or overwrites HKA, MAD, mLDFA, mMPTA, JLCA, or other reported measurements.

### Staged implementation

**Stage 0 — completed by this assessment:** source/asset/license review and landmark compatibility mapping.

**Stage 1 — adapter and data contract:** keep the manual application independent of PyTorch; define typed landmark proposals, confidence, coordinate-frame metadata, and review state. Add tests for crop-to-original coordinate transforms and rejection of malformed/out-of-bounds predictions.

**Stage 2 — SGR research prototype:** create an optional local model plugin based on the Apache-licensed SGR architecture. Do not bundle the CC BY-NC-SA weights in LLAA. Use either institution-owned appropriately licensed training data/weights or obtain separate upstream authorization. Add the missing femoral/tibial knee distinction and two-point shaft-axis outputs.

**Stage 3 — comparative model evaluation:** use AlignmentNet's richer segmentation/keypoint taxonomy as a comparator when designing the local annotation dataset. Consider contour-assisted quality flags and multi-scale region-specific models without importing Detectron2 into the production runtime.

**Stage 4 — independent validation:** patient-level train/validation/test splits; fixed independent test set; localization error in millimetres; percentages within 2/3/5 mm; measurement agreement; failure rate; confidence calibration; and subgroup analysis. Keep all patient data, annotation, training, and inference local.

## 4. Dependencies and reuse policy

- Do not add PyTorch, torchvision, Detectron2, SimpleITK, Tesseract, or Hugging Face download clients to the base LLAA requirements solely because an upstream repository uses them.
- Keep optional AI dependencies isolated and pinned only after Windows/Python 3.14 installation and inference tests.
- Do not download model weights at application startup. Any permitted model package must be installed locally, versioned, checksum-verified, and usable fully offline.
- Do not reuse any upstream dataset or model weights without reviewing its separate license and provenance.
- Preserve upstream notices and cite the relevant papers in LLAA's third-party notices when code or models are actually incorporated.
- A repository's public availability is not proof of clinical validation, dataset availability, model-weight redistribution rights, or commercial-use permission.

## References

1. Sanchez SA, Van Overschelde P, Vandemeulebroucke J. *Segmentation-guided coordinate regression for robust landmark detection on X-rays: application to automated assessment of lower limb alignment.* IEEE Access. 2024;12:61484–61497. https://doi.org/10.1109/ACCESS.2024.3394895. Source: https://github.com/ETRO-MIT/LowerLimbMalalignment-SGR
2. Wilhelm NJ et al. *Multicentric development and validation of a multi-scale and multi-task deep learning model for comprehensive lower extremity alignment analysis.* Artificial Intelligence in Medicine. 2024;150:102843. https://doi.org/10.1016/j.artmed.2024.102843. Source: https://github.com/NikonPic/AlignmentNet
3. 2025 pretrained model-weight repository and model card (segmentation, heatmap, coordinate regression, SGR, and ROI detector; CC BY-NC-SA 4.0; research-only): https://huggingface.co/samador7/sgm-lnd-det-v1
4. Detectron2 installation guidance: https://github.com/facebookresearch/detectron2/blob/main/INSTALL.md
5. PyTorch Windows/Python installation guidance: https://pytorch.org/get-started/locally/



## 5. Calculation-engine audit — first correction

The 2024 AlignmentNet paper defines MAD as the distance between the Mikulicz (hip-to-ankle mechanical) line and the **center of the tibial joint line**. LLAA previously measured the offset from its separately defined tibial knee/interspinous-groove landmark. These are not interchangeable anatomical reference points. The interspinous groove remains the tibial mechanical-axis landmark; the proximal tibial joint-line midpoint is the MAD reference point.

LLAA's first correction therefore computes signed MAD as the perpendicular distance from the hip-to-ankle line to the midpoint of the medial and lateral proximal tibial joint-line endpoints. Positive remains medial and negative lateral, according to the ordered tibial joint-line endpoints. MAD is withheld unless both tibial joint-line endpoints and valid physical calibration are present. A regression test verifies that moving the interspinous-groove point alone does not alter MAD, while moving the joint-line center does.

This correction is supported by AlignmentNet's published measurement definition and by standard descriptions of mechanical-axis deviation. It does not mean that all AlignmentNet post-processing formulas should be copied. In particular, published sources use differing signed conventions for mechanical tibiofemoral deviation and JLCA. LLAA currently reports mechanical deviation as positive varus / negative valgus and JLCA as positive medial / negative lateral convergence. Those signs must be treated as an explicit LLAA reporting convention, not a universal convention. Before changing them, compare the actual directed rays and arc sectors against a set of independently measured reference radiographs.

Additional calculation items for the next audit:
- Confirm that the HKA construction uses the intended femoral mechanical-axis endpoint (intercondylar notch) and tibial mechanical-axis endpoint (interspinous groove), while keeping those landmarks distinct.
- Verify that mLDFA/aLDFA and mMPTA/aMPTA use the correct medial/lateral sectors for both mirrored limbs, including steep and near-vertical joint lines.
- Add an explicit distal tibial joint line/talar center construction before reporting mLDTA; do not infer an ankle joint line from the current ankle-center point.
- Validate aTFA and aMFA against the exact landmark placement and angle convention in the chosen clinical reference standard.
- Preserve image geometry through DICOM orientation and any accepted stitching transform; spacing-only scaling is not a substitute for a complete coordinate-frame contract when the image has been reoriented or stitched.
- Build a reference-case suite with radiologist-approved landmarks and independently verified angle values. Synthetic tests alone cannot establish clinical correctness.



## 6. Research-only pretrained model package — approved direction

The user has explicitly authorized including research-only pretrained weights in LLAA's development and evaluation work, in addition to using the upstream architectures as references. This approval does not change the upstream license or model-card restrictions.

### Newly verified 2025 weight release

The currently visible Hugging Face model card is **samador7/sgm-lnd-det-v1** (note the repository slug is `sgm`, not `sgr`). It provides weights for four landmark-localization approaches — image segmentation, heatmap regression, coordinate regression, and segmentation-guided coordinate regression — plus a Faster R-CNN ROI detector. It lists hip (1 landmark), knee (5 landmarks), and ankle (2 landmarks) models. Inputs are region crops resized to 512×512 and replicated to three channels; outputs are crop-coordinate probability maps or coordinates that must be transformed back to the original image frame. The repository card says crop preprocessing and downstream alignment metric computation are not implemented in the weight repository itself.

The associated 2025 IEEE Access benchmark compared these approaches and reported that optimized U-Net segmentation performed best in its evaluation (median landmark error 1.16 mm [IQR 1.50 mm]), ahead of heatmap regression (1.19 mm [1.61 mm]), SGR (1.47 mm [1.67 mm]), and coordinate regression (3.11 mm [2.87 mm]). This is a reason to benchmark the segmentation weights first rather than assuming SGR is the best model. These are results on the authors' dataset and protocol, not a guarantee of performance on LLAA or a different hospital population.

### License and permitted separation

The weight repository declares CC BY-NC-SA 4.0. Its model card states that the weights are research-only, are not clinically validated, and must not be used for diagnostic or medical decision-making. Radiologist review is required for LLAA's research annotations and any future clinical validation, but human review does not override the weight license or the model-card restriction.

Therefore:
- Add the upstream checkpoints to an **optional, isolated, local research/evaluation package**, not the base LLAA install and not a clinical inference workflow.
- Research mode may run controlled landmark-localization experiments on appropriately authorized, anonymized data; record model, checkpoint hash, preprocessing, crop transform, outputs, and radiologist adjudication. Do not present outputs as clinical recommendations or use them to make patient-care decisions.
- Keep the existing manual/approved LLAA workflow independent. No research model may silently replace landmarks, measurements, or radiologist decisions.
- Do not redistribute or bundle the CC BY-NC-SA weights in a distributed/commercial LLAA build without a separate license review and authorization. Preserve attribution, license, source URL, and required share-alike notices for any permitted derivative.
- Do not upload patient images or training data to Hugging Face or any cloud service. Download checkpoints only as an explicit developer action, verify exact files, sizes, SHA-256 hashes, and model compatibility, then store locally for offline operation.
- Treat PyTorch `.pth` files as untrusted serialized artifacts: load state dictionaries with restricted/weights-only loading where supported; never enable arbitrary pickle loading merely to make a checkpoint load. Verify the upstream model code and checkpoint key structure before inference.

### Updated model evaluation order

1. **U-Net segmentation weights** — first candidate based on the 2025 benchmark. Compare probability thresholding and centroid extraction against the authors' protocol; preserve probability maps for review.
2. **Heatmap regression weights** — comparator for spatial probability outputs and centroid strategies.
3. **SGR weights** — comparator for segmentation-guided coordinate regression; assess whether it improves robustness on difficult/low-contrast landmarks.
4. **Coordinate regression weights** — baseline/comparator, not presumed best.
5. **ROI detector weights** — evaluate crop proposals separately; manual ROI/crop review remains available.
6. Compare each method on exactly the same patient-level held-out cases and crops. Report per-landmark localization error in mm, median/IQR, 2/3/5 mm success rates, failed/missing detections, laterality errors, and downstream angle error versus radiologist-adjudicated reference points. Keep the final test cohort untouched until model and preprocessing choices are frozen.

### Integration gate

Before adding checkpoint files to the repository or release package, fetch the exact Hugging Face repository tree and individual artifacts, record pinned revision and SHA-256, confirm all required model files exist, reproduce the reference preprocessing, and demonstrate crop-to-original coordinate round-trip tests. Do not infer the availability of checkpoint files from a model-card description alone.


## 4. Radiograph stitching resources

Two additional repositories were inspected on 2026-12-26. They address complementary stitching scenarios and should inform separate registration backends rather than be forced into one algorithm.

### 4.1 Automated-X-ray-Stitching

Repository: [shivamd2502/Automated-X-ray-Stitching](https://github.com/shivamd2502/Automated-X-ray-Stitching)  
Inspected revision: `418a7b153e06219bbccd25cef3fd4ba49062c8db`  
Repository reports no declared license.

**Useful methods and assets**
- SIFT feature detection, FLANN nearest-neighbour matching and Lowe ratio filtering.
- RANSAC homography estimation, expanded-canvas projection and overlap feather blending.
- Match/inlier diagnostics, per-stage visualizations and explicit rejection of implausibly large projected canvases.
- Ground-truth split-and-restitch tests in both input orders, including controlled exposure changes.
- SSIM, VIF, UIQI, coverage and runtime benchmarking; tests include a real sample pair and synthetic split/reconstruction.

**Important limitations**
- Its benchmark authors explicitly describe the split benchmark as controlled/easy: pixel-exact crops without perspective change, small web images, and a dataset containing both X-rays and MRI. Its reported scores are not clinical validation and should not be treated as expected LLAA performance.
- A projective homography can introduce spatially varying scale/shear and distort anatomy. It is not automatically suitable for a measurement-preserving radiograph mosaic.
- Histogram equalization is appropriate for feature matching only; source intensities should remain unchanged for final image composition.
- Feather blending can hide a seam but cannot prove anatomical continuity or geometric correctness.
- The repository has no declared license. Do not copy its source code or redistribute its assets until the author supplies a license or written permission. The underlying published methods may be independently implemented, with attribution to the paper/repository, subject to legal review.

**LLAA decision**
- Independently implement SIFT/FLANN matching as an optional research comparator, not as the default clinical registration method.
- Restrict any projective model to an isolated experimental path with explicit distortion diagnostics; do not silently feed its output to clinical measurement.
- Reuse the evaluation concepts (both input orders, known-transform synthetic tests, stage visualizations and ground-truth metrics) through LLAA-owned code and test fixtures.
- Do not use the upstream sample images as patient data or infer clinical performance from its benchmark.

### 4.2 biomedia-mira/stitching

Repository: [biomedia-mira/stitching](https://github.com/biomedia-mira/stitching)  
Default branch: `master`; inspected source snapshot on 2026-12-26.  
License: Apache License 2.0.

**Useful methods and assets**
- Represents images with physical origin, voxel/pixel spacing and image-to-world/world-to-image direction transforms.
- Computes image extents in physical/world coordinates, builds a common output domain and resamples each station into that domain.
- Tracks valid-pixel masks/counts and supports either first-valid-sample placement or averaging where stations overlap.
- Uses ITK image IO, including DICOM series support, and includes explicit image/world coordinate conversion and resampling primitives.
- Its README cites Lavdas et al., *Machine learning in whole-body MRI: experiences and challenges from an applied study using multicentre data* (Clinical Radiology, 2019).

**Important limitations**
- This is a C++ command-line tool for multi-station whole-body scans, not a ready-made 2D long-leg radiograph application.
- Its build depends on ITK, Eigen and Boost, with README instructions centered on older ITK/Boost versions. Directly importing the whole C++ stack would add substantial Windows/Python 3.14 packaging burden.
- The main stitching implementation constructs its station layout along the z-axis and assumes the images' physical metadata describe a compatible common world frame. That assumption must be checked for each DICOM acquisition type and vendor.
- It does not supply a clinical long-leg radiograph validation dataset or radiologist-reviewed alignment reference.
- Its physical-coordinate resampling is more relevant to LLAA's geometry requirements than pixel-only panorama construction, but the code must not be used as evidence that any particular acquisition's DICOM geometry is correct.

**LLAA decision**
- Adopt the physical-image model as the preferred architecture when trustworthy DICOM ImagePositionPatient, ImageOrientationPatient and PixelSpacing are available and mutually consistent.
- Build an LLAA-native Python/SimpleITK physical-placement backend with explicit geometry validation, source-to-output transforms, valid masks and provenance. Do not add the complete legacy C++/ITK/Boost application as a mandatory dependency.
- Preserve the original image intensity data; use nearest-neighbour interpolation for masks/labels and a documented intensity interpolation for images.
- If physical geometry is missing or inconsistent, do not invent station offsets. Offer feature-based registration only as a separately identified fallback/research proposal, with calibration withheld until independently verified.
- Apache-2.0 code may be adapted if needed, retaining copyright/license notices and marking modifications.

### 4.3 Unified LLAA stitching architecture

The repositories motivate a multi-backend design behind one stable interface:

1. **Physical-coordinate placement (preferred when DICOM geometry is trustworthy):** derive placement from DICOM origin, orientation and spacing; validate common frame, orientation, spacing and projected overlap; resample into a common output grid.
2. **Constrained feature registration (current LLAA conservative path):** ORB + partial affine with strict scale/rotation/inlier/overlap guards; retain as a fallback proposal, not proof of correct physical geometry.
3. **SIFT/FLANN research comparator:** independently implemented matching and RANSAC diagnostics for difficult or low-texture comparisons. Projective homography remains research-only until distortion and measurement error are bounded on radiologist-adjudicated cases.
4. **Radiologist review:** display all source exposures, overlap masks, transform diagnostics and provenance; require explicit acceptance. A visual acceptance step does not validate geometry.
5. **Geometry/provenance record:** retain each source image's original metadata, transform into mosaic coordinates, interpolation, overlap/blending policy, calibration status, and warnings. Any landmark placed on the mosaic must be traceable back to source coordinates.

**Critical acceptance criteria**
- Never use alpha blending or local warping to conceal a geometric mismatch.
- Never infer missing DICOM origin/spacing from image appearance or assume equal spacing solely because two PixelSpacing values match.
- Keep registration and blending separate: the transform is the geometry; blending is display composition.
- Test transform round trips (source pixel → physical → mosaic pixel → source pixel), anisotropic spacing, rotated/flipped direction cosines, unequal image sizes, both input orders, partial overlap, no overlap, exposure changes and deliberately inconsistent metadata.
- Measure landmark and downstream angle displacement before/after stitching against a radiologist-reviewed reference. SSIM/UIQI alone are insufficient.
- Preserve the unmodified source exposures and make the stitched image's derived status unmistakable in the UI and export.

These are integration decisions and implementation gates, not a claim that the new backends are already implemented or clinically validated.
