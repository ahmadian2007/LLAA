# LLAA AI model candidates and integration decision

Last reviewed: 2026-12-27 (expanded pretrained-model availability review)

This document distinguishes **bone-contour segmentation**, **landmark heatmap segmentation**, and **general X-ray foundation models**. They are different tasks and must not be described as interchangeable.

## Executive decision

1. Keep the existing ETRO-MIT Lnd-Sgm adapter as the first available research comparator. It is already wired into LLAA under **AI research → Run ETRO Lnd-Sgm (research only)**.
2. Do not treat ETRO's landmark probability maps as femur/tibia bone masks. They are small landmark-target probability maps.
3. Do not run the ETRO full-length pipeline on individual proximal/middle/distal station exposures or on an LLAA mosaic. Its published input is a frontal full-length lower-limb radiograph with both legs visible.
4. The pitt-cic Automated-CPAK U-Net architecture is integrated as an optional local eight-landmark provider; its upstream repository does not include a pretrained checkpoint, so checkpoint provenance and licensing must be verified separately.
5. The YouOnlyLiftOnce modified U-Net is integrated as an optional local research-only femur/tibia segmentation backend after the user confirmed permission to use, modify, and integrate the model and code. Its checkpoint is not bundled; use a state-dict export and preserve local checkpoint provenance.
6. For station ordering on separate exposures, none of the reviewed pretrained models is demonstrated to classify isolated proximal, middle, and distal stations reliably. A station-specific dataset and validation set will be required.

## Candidate 1 — ETRO-MIT lower-limb landmark segmentation (already integrated)

- Code: https://github.com/ETRO-MIT/LowerLimbMalalignment-Lnd-Sgm
- Weights: https://huggingface.co/samador7/sgm-lnd-det-v1
- Paper: Sanchez et al., *Optimization and benchmarking of image segmentation for improved landmark detection in lower limb X-rays*, IEEE Access, 2025, DOI: 10.1109/ACCESS.2025.3572342.
- Capabilities: Faster R-CNN ROI detection; VGG16-U-Net probability maps for one hip landmark, five knee landmarks, and two ankle landmarks; alternative heatmap, coordinate-regression, and SGR checkpoints are also published.
- Reported result: optimized segmentation had median landmark error 1.21 mm (IQR 1.60 mm) in the paper's cross-validation evaluation. This is a research result on the authors' dataset, not a performance guarantee on LLAA images.
- Input constraint: full-length frontal lower-limb radiographs, both legs visible; ROI detection and landmark models expect the upstream crop/resampling pipeline.
- License: inference code Apache-2.0; pretrained weights CC BY-NC-SA 4.0. Research-only; upstream explicitly says not validated for clinical or commercial use. The weight license is non-commercial and share-alike.
- LLAA status: adapter exists in `src/llaa/ai/etro_research.py`; architecture in `etro_unet.py`; `src/llaa/ai/model_assets.py` now downloads the four required files from Hugging Face into the per-user model cache and verifies their SHA-256 hashes. The UI accepts either the model root or the `Weights` folder. Weights remain outside Git; predictions remain unapproved.
- Important distinction: these are landmark heat/probability maps, not dense anatomical contours of the entire femur and tibia.

## Candidate 2 — ETRO-MIT SGR family (public pretrained weights; integration candidate)

- Code: https://github.com/ETRO-MIT/LowerLimbMalalignment-SGR
- Weights: https://huggingface.co/samador7/sgr-lnd-det-v1
- Paper: Sanchez et al., *Segmentation-guided coordinate regression for robust landmark detection on X-rays: application to automated assessment of lower limb alignment*, IEEE Access 2024, DOI: 10.1109/ACCESS.2024.3394895.
- Available trained components: Faster R-CNN ROI detector (hip, femoral diaphysis, knee, ankle); hip, knee and ankle landmark models for segmentation probability maps, heatmap regression, coordinate regression and SGR; a femoral-diaphysis segmentation model.
- Output schema: hip 1 landmark, knee 5 landmarks, ankle 2 landmarks. The model card documents 512×512 crops and 3-channel inputs; outputs are crop-coordinate probability maps or landmark coordinates that must be transformed back to original-image coordinates.
- License: inference source Apache-2.0; pretrained weights CC BY-NC-SA 4.0. Preserve attribution and share-alike terms; non-commercial restriction applies. Research-only and explicitly not clinically validated by the authors.
- Compatibility cautions: upstream uses Python 3.9.12, PyTorch 2.2.2, Torchvision 0.17.2 and SimpleITK. LLAA recreates the model graphs with network-pretrained initialization disabled and loads the complete local checkpoints. Preprocessing and source-pixel coordinate restoration are implemented in the adapter; exact compatibility with the checkpoint files and newer TorchVision remains subject to checkpoint-level tests.
- LLAA status: a separate local SGR provider is now implemented in `src/llaa/ai/sgr_research.py`, with an explicit optional downloader in `src/llaa/ai/sgr_assets.py` and a provider choice in the Auto-place workflow. It builds upstream-compatible ROI/SGR/diaphysis model graphs with `weights=None` / `weights_backbone=None`, loads local state dictionaries only, and records the actual checkpoint SHA-256 values. No runtime ImageNet download is performed. The integration has unit tests for per-ROI coordinate transforms and safe semantic mapping; checkpoint-level inference still requires the actual weights and must be validated on representative LLAA studies.


### SGR output mapping policy in LLAA

The upstream SGR pipeline returns a femoral-head centre, five knee outputs (two femoral-condyle line endpoints, two tibial-plateau line endpoints, and one generic knee centre), two ankle-line endpoints, and one caudal-most femoral-diaphysis mask midpoint per leg. It does **not** provide two distinct femoral/tibial knee centres or both proximal/distal shaft points required by LLAA's canonical schema. It also does not provide a validated medial/lateral label for each endpoint in LLAA's image-side coordinate convention.

LLAA therefore maps only the upstream femoral-head centre to the canonical `hip` key and the midpoint of the two ankle endpoints to canonical `ankle`. Knee and diaphysis outputs remain editable provider-specific suggestions. They are never duplicated into both `femoral_knee` and `tibial_knee`, and are never silently assigned to `df_med`, `df_lat`, `tp_med`, `tp_lat`, or shaft landmarks. All outputs have `SUGGESTED` review status and must be reviewed/edited before they can participate in calculations.

## Candidate 3 — pitt-cic Automated-CPAK eight-landmark U-Net (adapter integrated; checkpoint unavailable)

- Repository: https://github.com/pitt-cic/Automated-CPAK-Measurement
- Task: U-Net heatmap regression for eight landmarks per leg: femoral head centre, femoral knee centre, tibial knee centre, ankle centre, and four medial/lateral femoral/tibial joint-line endpoints.
- Dataset and reported results: the README reports training on more than 300 manually annotated OAI long-leg radiographs, approximately 1.8 mm mean keypoint error, and less than 1° MAE for LDFA/MPTA. These are author-reported claims; the checked-in evaluation script scales pixel errors using assumed average image dimensions rather than each DICOM's physical spacing, and does not reproduce the reported angle MAE.
- Input: each leg is cropped from one bilateral frontal radiograph, resized to 384 × 2688, left leg flipped for orientation normalization, converted to grayscale and divided by 255. The model emits eight heatmaps at half resolution; upstream inference uses hard argmax.
- License: repository source code MIT. No pretrained checkpoint is tracked in the upstream repository's model directories; a separate weights license and training-data permission must be confirmed before using any externally supplied checkpoint.
- LLAA integration: `src/llaa/ai/cpak_research.py` reproduces the upstream U-Net graph and local inference pipeline. The UI offers CPAK as a separate Auto-place provider and loads a user-selected checkpoint using `torch.load(weights_only=True)`; no cloud API or automatic download is used. It maps the eight points to LLAA canonical keys as unreviewed suggestions, records checkpoint SHA-256, rejects odd-width input and checks DICOM ImageOrientationPatient against the expected frontal laterality. The DICOM-aware display transform is a deliberate preprocessing approximation, not verified parity with upstream OAI PNGs.
- Validation status: coordinate mapping and orientation safeguards have unit tests; no checkpoint was available for strict state-dict loading or inference validation. Do not treat the reported accuracy as transferable to LLAA images.

## Candidate 4 — YouOnlyLiftOnce modified U-Net bone segmentation (adapter and UI integrated; checkpoint validation pending)

- Repository: https://github.com/YouOnlyLiftOnce/Bone-Segmentation-and-Knee-Alignment-Analysis
- Model checkpoint referenced by upstream README: `exp_1_128x1024_dc_model.pth` (SharePoint link currently access-denied on verification). The upstream GitHub repository also commits an alternate `exp_1_128x1024_dc_b=8_model.pth` checkpoint, which LLAA uses as a fallback and records distinctly in provenance.
- Task: femur and tibia contour segmentation on long-leg X-rays, followed by morphology-based axis/landmark extraction.
- Data: OAI 12-month radiographs for training and OAI 36-month images for HKA validation, according to the repository README.
- Reported internal test metrics in its README: Dice 0.972 and mIoU 0.980. These are author-reported results; the test-set composition and external generalization must be independently assessed.
- Input: code/checkpoint naming indicates a 128 × 1024 long-leg image pipeline. It is not demonstrated for isolated short station exposures.
- Compatibility: original environment uses PyTorch 1.9.0, torchvision 0.10.0, older NumPy/OpenCV/Pillow. The inference script calls CUDA directly and loads a whole-model pickle. LLAA's adapter uses a local CPU/CUDA device and a tensor-only state dict. The bundled compatibility definition in `third_party/youonlyliftonce/model.py` lets the one-time converter deserialize the trusted upstream checkpoint without requiring a separate clone.
- License/permission: the public repository has no LICENSE file. The user has confirmed complete permission from the rights holder for use, modification, and LLAA integration. Retain the written permission/provenance record and verify any third-party dataset restrictions before redistribution.
- LLAA integration: the local adapter and U-Net architecture are integrated. On first use, LLAA attempts the provider's checkpoint download; if successful, it asks for explicit trust confirmation and converts the upstream serialized model once to a tensor-only state dict. Later inference uses `torch.load(weights_only=True)` only, no network access, restores masks to original source-pixel coordinates, and keeps outputs as unreviewed overlays. Large weights stay in the per-user model cache, not Git.
- Post-processing audit: the upstream `landmarks.py` and `hka_validation.py` are not ported. Their head localization is a bounding-box/maximum-inscribed-circle heuristic; knee/ankle points are contour intersections with a single polynomial shaft fit; HKA is computed in pixels without DICOM spacing/direction. The validation script compares only its SIDE==1/right-side dictionary and a paired t-test does not establish measurement agreement. See the end-to-end audit in `INTEGRATION_STATUS.md`.

## Candidate 5 — Raylytic / Tübingen full-leg segmentation and landmark pipeline

- Paper: Erne et al., *Automated Artificial Intelligence-Based Assessment of Lower Limb Alignment Validated on Weight-Bearing Pre- and Postoperative Full-Leg Radiographs*, Diagnostics 2022, DOI: 10.3390/diagnostics12112679.
- Task: Mask R-CNN segmentation of femur, fibula, tibia, talus and implants; region-specific U-Net landmark models.
- Dataset described: 202 unilateral AP full-leg radiographs for segmentation, plus separate region-specific landmark datasets; externally validated on pre- and postoperative full-leg images.
- Public weights/code: no downloadable model weights or implementation identified in the reviewed public article/repository search.
- Recommendation: a strong research reference and potential author-contact candidate, but not currently an installable model.

## Candidate 6 — SKELEX musculoskeletal X-ray foundation model

- Code: https://github.com/skhoha/SKELEX
- Weights: https://huggingface.co/skhoha/SKELEX
- Task: masked-autoencoder pretraining on musculoskeletal radiographs; provides image representations/reconstruction and anomaly maps.
- Not a ready-made bone segmentation or lower-limb station classifier. It would require downstream annotation and fine-tuning.
- License: CC BY-NC-ND 4.0 for code/model weights. The weights are publicly available, but the NoDerivatives condition makes adapted/fine-tuned downstream use or redistribution unsuitable without separate permission. Do not integrate it into a modified LLAA task model unless the rights holder grants additional permission.
- Recommendation: keep it in the research inventory only. It is not a ready-made segmentation or alignment model and is not suitable for current stitching tests.

## Recommended LLAA testing plan

### Phase A — use what is already available
- Run ETRO only on a complete, native full-length AP lower-limb radiograph (not on separate station images and not on a stitched result).
- Keep all outputs in a separate research overlay; no auto-approval and no measurement substitution.
- Record model/checkpoint SHA-256, preprocessing parameters, source image ID, software version, device, and inference errors.

### Phase B — validate dense bone segmentation
- Use the LLAA first-run setup to obtain the upstream YouOnlyLiftOnce checkpoint and convert it to a tensor-only state dict (or select an already downloaded provider checkpoint).
- Test the local adapter on complete bilateral full-length AP images matching the training format; compare femur/tibia masks against radiologist-reviewed local labels.

### Phase C — integrate ETRO-MIT SGR
- Implement the published ROI detector and region-specific landmark heads as a separate optional backend.
- Download checkpoints only from the authors' Hugging Face repository after the user explicitly initiates a local download; validate exact file SHA-256 hashes and keep model assets in the per-user cache.
- Reproduce the authors' crop/resampling/intensity pipeline and invert every crop/resize transform back to the original source pixel coordinate system.
- Keep SGR probability maps and coordinates as suggestions; require radiologist review before any landmark is accepted.
- Verify no network download occurs during model construction/inference and test CPU-only operation.

### Phase D — station-specific anatomy model
For the user's multi-exposure workflow, create a small radiologist-reviewed dataset labelled by exposure station: proximal (pelvis/hip), middle (knee), distal (ankle), plus uncertain/partial coverage. Train/evaluate a station classifier or ROI/segmentation detector using patient-level splits. Keep confidence and an abstain/unknown class. The classifier should propose order only; the user can correct it.

### Safety and provenance
- Never upload patient radiographs to a cloud inference endpoint.
- Never let AI silently reorder, stitch, approve landmarks, or authorize measurements.
- Validate on held-out local cases and compare against radiologist-reviewed labels.
- Do not use any of these research models for clinical decisions without the appropriate clinical validation and regulatory pathway.


## Additional availability checks (not currently LLAA backends)

- **YARLA (Tack et al., 2021):** a YOLOv4 ROI detector plus ResNet landmark regressors for full-leg radiographs. The paper reports strong research performance, but no official public inference repository or downloadable trained checkpoint was identified in this review. Contact the authors if a checkpoint is desired. See https://doi.org/10.1016/j.cmpb.2021.106080.
- **SNUH enhanced full-leg model (Kim et al., 2023):** trained on more than 10,000 radiographs and uses region-specific hip/knee/ankle keypoint models. A public paper is available, but no official public pretrained checkpoint was identified. Potential author-contact candidate: https://doi.org/10.1186/s43019-023-00209-y.
- **2026 two-stage YOLOv8 framework:** Jiang et al. report 28 landmarks and 18 alignment parameters on 1,062 full-leg radiographs. The paper is recent (December 2026); no public model weights or implementation were identified in this review. Potential author-contact candidate: https://doi.org/10.1007/s10278-026-02548-0.
- **Lateral-knee YOLO instance segmentation:** a public trained model exists, but it targets lateral knee radiographs and femoral condyles/patella/tibia, not bilateral standing AP full-length alignment. Exclude from the LLAA Lower Limb model list because its view/task mismatch is substantial.


## Stitching assistance and model boundaries

The current pretrained full-length models are not used to register separate proximal, middle and distal exposures. Their documented input is a complete bilateral full-length radiograph; applying them to isolated stations would be an unsupported domain shift and could create false confidence in a stitch.

The desktop workflow now includes an adjacent **Review stitch pairs** view. It presents each consecutive exposure pair and the edge bands used by the constrained station matcher (bottom of the proximal exposure and top of the distal exposure). This is a radiologist/operator visual QA aid, not an automatic overlap detector. Stitching is blocked if the anatomical ordering prompt is cancelled.

Registration priority remains:
1. Use DICOM patient-plane geometry only when all required geometry is present and internally consistent.
2. Otherwise use constrained pairwise similarity registration on the confirmed adjacent exposure order.
3. Reject a join when registration diagnostics fail; do not force a mosaic or treat feature-based placement as clinical measurement geometry.

Future AI assistance for station classification or anatomy-guided registration requires a dedicated, radiologist-reviewed station dataset and patient-level validation. The current ETRO and YouOnlyLiftOnce models are not validated for this purpose.
