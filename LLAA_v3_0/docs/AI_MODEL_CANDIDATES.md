# LLAA AI model candidates and integration decision

Last reviewed: 2026-12-27

This document distinguishes **bone-contour segmentation**, **landmark heatmap segmentation**, and **general X-ray foundation models**. They are different tasks and must not be described as interchangeable.

## Executive decision

1. Keep the existing ETRO-MIT Lnd-Sgm adapter as the first available research comparator. It is already wired into LLAA under **AI research → Run ETRO Lnd-Sgm (research only)**.
2. Do not treat ETRO's landmark probability maps as femur/tibia bone masks. They are small landmark-target probability maps.
3. Do not run the ETRO full-length pipeline on individual proximal/middle/distal station exposures or on an LLAA mosaic. Its published input is a frontal full-length lower-limb radiograph with both legs visible.
4. The YouOnlyLiftOnce modified U-Net is now being integrated as an optional local research-only femur/tibia segmentation backend after the user confirmed permission to use, modify, and integrate the model and code. Its checkpoint is not bundled; use a state-dict export and preserve local checkpoint provenance.
5. For station ordering on separate exposures, none of the reviewed pretrained models is demonstrated to classify isolated proximal, middle, and distal stations reliably. A station-specific dataset and validation set will be required.

## Candidate 1 — ETRO-MIT lower-limb landmark segmentation (already integrated)

- Code: https://github.com/ETRO-MIT/LowerLimbMalalignment-Lnd-Sgm
- Weights: https://huggingface.co/samador7/sgm-lnd-det-v1
- Paper: Sanchez et al., *Optimization and benchmarking of image segmentation for improved landmark detection in lower limb X-rays*, IEEE Access, 2025, DOI: 10.1109/ACCESS.2025.3572342.
- Capabilities: Faster R-CNN ROI detection; VGG16-U-Net probability maps for one hip landmark, five knee landmarks, and two ankle landmarks; alternative heatmap, coordinate-regression, and SGR checkpoints are also published.
- Reported result: optimized segmentation had median landmark error 1.21 mm (IQR 1.60 mm) in the paper's cross-validation evaluation. This is a research result on the authors' dataset, not a performance guarantee on LLAA images.
- Input constraint: full-length frontal lower-limb radiographs, both legs visible; ROI detection and landmark models expect the upstream crop/resampling pipeline.
- License: inference code Apache-2.0; pretrained weights CC BY-NC-SA 4.0. Research-only; upstream explicitly says not validated for clinical or commercial use. The weight license is non-commercial and share-alike.
- LLAA status: adapter exists in `src/llaa/ai/etro_research.py`; architecture in `etro_unet.py`; setup instructions in `ETRO_MODEL_SETUP.md`. Weights are not bundled, are hash-checked locally, and predictions remain unapproved.
- Important distinction: these are landmark heat/probability maps, not dense anatomical contours of the entire femur and tibia.

## Candidate 2 — YouOnlyLiftOnce modified U-Net bone segmentation (adapter and UI integrated; checkpoint validation pending)

- Repository: https://github.com/YouOnlyLiftOnce/Bone-Segmentation-and-Knee-Alignment-Analysis
- Model checkpoint referenced by upstream README: `exp_1_128x1024_dc_model.pth` (external SharePoint download).
- Task: femur and tibia contour segmentation on long-leg X-rays, followed by morphology-based axis/landmark extraction.
- Data: OAI 12-month radiographs for training and OAI 36-month images for HKA validation, according to the repository README.
- Reported internal test metrics in its README: Dice 0.972 and mIoU 0.980. These are author-reported results; the test-set composition and external generalization must be independently assessed.
- Input: code/checkpoint naming indicates a 128 × 1024 long-leg image pipeline. It is not demonstrated for isolated short station exposures.
- Compatibility: original environment uses PyTorch 1.9.0, torchvision 0.10.0, older NumPy/OpenCV/Pillow. The inference script calls CUDA directly and uses whole-model `torch.load`; this is not safe or compatible as-is with LLAA's Python 3.14/offline-first runtime. A safe state-dict export and an independently implemented adapter would be needed.
- License/permission: the public repository has no LICENSE file. The user has confirmed complete permission from the rights holder for use, modification, and LLAA integration. Retain the written permission/provenance record and verify any third-party dataset restrictions before redistribution.
- LLAA integration: a separate local adapter and U-Net architecture are being added. The adapter accepts only a safe `state_dict` checkpoint, uses no cloud calls, restores the masks to original source-pixel coordinates, and keeps outputs as unreviewed segmentation overlays. The upstream whole-model pickle is intentionally not loaded by the application.

## Candidate 3 — Raylytic / Tübingen full-leg segmentation and landmark pipeline

- Paper: Erne et al., *Automated Artificial Intelligence-Based Assessment of Lower Limb Alignment Validated on Weight-Bearing Pre- and Postoperative Full-Leg Radiographs*, Diagnostics 2022, DOI: 10.3390/diagnostics12112679.
- Task: Mask R-CNN segmentation of femur, fibula, tibia, talus and implants; region-specific U-Net landmark models.
- Dataset described: 202 unilateral AP full-leg radiographs for segmentation, plus separate region-specific landmark datasets; externally validated on pre- and postoperative full-leg images.
- Public weights/code: no downloadable model weights or implementation identified in the reviewed public article/repository search.
- Recommendation: a strong research reference and potential author-contact candidate, but not currently an installable model.

## Candidate 4 — SKELEX musculoskeletal X-ray foundation model

- Code: https://github.com/skhoha/SKELEX
- Weights: https://huggingface.co/skhoha/SKELEX
- Task: masked-autoencoder pretraining on musculoskeletal radiographs; provides image representations/reconstruction and anomaly maps.
- Not a ready-made bone segmentation or lower-limb station classifier. It would require downstream annotation and fine-tuning.
- Recommendation: consider later as an encoder for a station classifier or segmentation model if its exact checkpoint license and redistribution terms are suitable. Not the first model to add for current stitching tests.

## Recommended LLAA testing plan

### Phase A — use what is already available
- Run ETRO only on a complete, native full-length AP lower-limb radiograph (not on separate station images and not on a stitched result).
- Keep all outputs in a separate research overlay; no auto-approval and no measurement substitution.
- Record model/checkpoint SHA-256, preprocessing parameters, source image ID, software version, device, and inference errors.

### Phase B — obtain permission for dense bone segmentation
- Contact the YouOnlyLiftOnce authors for written permission, checkpoint provenance, and clarification of the model/data license.
- If permission is not granted, do not integrate that checkpoint.
- If permission is granted, build a separate local adapter and preserve original pixel geometry. First test on full-length images matching its training format.

### Phase C — station-specific anatomy model
For the user's multi-exposure workflow, create a small radiologist-reviewed dataset labelled by exposure station: proximal (pelvis/hip), middle (knee), distal (ankle), plus uncertain/partial coverage. Train/evaluate a station classifier or ROI/segmentation detector using patient-level splits. Keep confidence and an abstain/unknown class. The classifier should propose order only; the user can correct it.

### Safety and provenance
- Never upload patient radiographs to a cloud inference endpoint.
- Never let AI silently reorder, stitch, approve landmarks, or authorize measurements.
- Validate on held-out local cases and compare against radiologist-reviewed labels.
- Do not use any of these research models for clinical decisions without the appropriate clinical validation and regulatory pathway.
