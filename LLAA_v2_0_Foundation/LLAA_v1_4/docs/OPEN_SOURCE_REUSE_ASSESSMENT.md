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
3. SGR model card and weight license: https://huggingface.co/samador7/sgr-lnd-det-v1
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

