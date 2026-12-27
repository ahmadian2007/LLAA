# LLAA local model training (research workflow)

## What is in this first training scaffold

The module src/llaa/ai/training_data.py validates a local JSONL annotation manifest, refuses AI-generated/unreviewed labels, reads DICOM or lossless raster images, records available DICOM geometry, computes source-image hashes, and makes deterministic patient-level splits.

The script tools/train_landmarks.py trains a compact bilateral 24-keypoint heatmap model using PyTorch. It writes a local checkpoint with the manifest hash, patient IDs per split, training history, and held-out test metrics. No image or model data is uploaded.

This is a new LLAA baseline model, not a fine-tuned CPAK/SGR/YouOnlyLiftOnce checkpoint. Those models have different architectures, label conventions and preprocessing. Fine-tuning them requires dataset-specific adapters and a verified checkpoint/label mapping; do not load this baseline checkpoint into those providers.

## Manifest

Create one JSON object per image in UTF-8 JSONL. Paths are relative to the manifest file. Coordinates are zero-based (x, y) in the original image pixel grid.

Example (illustrative values only; not real patient data):

```json
{
  "image": "images/case_001.dcm",
  "image_id": "local-study-001-image-1",
  "patient_id": "pseudonymous-patient-001",
  "annotation_status": "radiologist_reviewed",
  "annotation_version": "llaa-landmarks-v1",
  "reviewer_id": "reviewer-pseudonym",
  "landmarks": {
    "image_left.hip": [1210.0, 320.0],
    "image_left.femoral_knee": [1185.0, 3550.0],
    "image_left.tibial_knee": [1188.0, 3575.0],
    "image_left.ankle": [1200.0, 6900.0],
    "image_right.hip": [2450.0, 315.0],
    "image_right.femoral_knee": [2460.0, 3540.0],
    "image_right.tibial_knee": [2455.0, 3570.0],
    "image_right.ankle": [2440.0, 6910.0]
  },
  "geometry": {
    "pixel_spacing_mm": [0.15, 0.15],
    "calibration_status": "recorded_unverified"
  }
}
```

The example intentionally omits shaft and joint-line landmarks. Partial annotations are allowed; missing output channels are masked from the loss. Do not invent coordinates for unlabelled points.

Allowed keypoint names for each of image_left and image_right:
hip, femoral_knee, tibial_knee, ankle, femur_shaft_prox, femur_shaft_dist, tibia_shaft_prox, tibia_shaft_dist, df_med, df_lat, tp_med, tp_lat.

## Run locally

Install the research extra and development tools in the LLAA environment:

```powershell
cd LLAA_v3_0
py -3.14 -m pip install -e ".[ai-research,dev]"
py -3.14 tools/train_landmarks.py --manifest data/annotations/train.jsonl --output "$env:LOCALAPPDATA\LLAA\models\llaa_landmarks.pt" --epochs 60 --batch-size 1
```

The model runs on CUDA when available (or CPU otherwise). Start with batch size 1 on high-resolution images. Training is local; checkpoints are written outside the repository in the example command.

## Data governance and quality gates

- Use only images for which local storage and research/training use are authorized. Remove direct identifiers and keep the re-identification key outside LLAA.
- patient_id must be a stable pseudonymous patient-level identifier, not a study or image identifier. All exams from one patient must remain in one split.
- Labels must be reviewed by a radiologist against the current LLAA landmark definitions. The loader rejects suggested, unreviewed, or other non-reviewed statuses.
- Store source DICOMs unchanged. Preserve pixel spacing, orientation, position, frame of reference, acquisition/study identifiers needed for traceability, and a source hash in a secured local dataset record. Never treat pixel spacing alone as proof of calibration.
- Confirm image orientation/laterality and the image-left/image-right convention before annotating. Do not use the CPAK inner/outer convention as a substitute without adjudication.
- Do not use a model's own predictions as ground truth. If AI-assisted annotation is used, a radiologist must explicitly verify and accept each point before export to the training manifest.
- The current script is an experimental baseline. It reports heatmap-space pixel error, not mm error or clinical agreement. It does not yet implement augmentation, cross-validation, calibration-aware physical metrics, segmentation loss, or independent external validation.
- Never use the resulting checkpoint for autonomous clinical decisions. Model suggestions remain reviewable and calculations remain in LLAA's deterministic measurement engine.

## Current blockers before meaningful training

No verified dataset has yet been placed in the repository or local training manifest. The candidate full-length datasets identified so far have access/licensing and annotation-definition questions that must be resolved first (AAI Lab Rad Lower Limb, the 36-keypoint implant cohort, OAI, and MOST). Do not download or train on restricted data until terms and approvals are confirmed.

Next engineering steps: add importer adapters for each approved dataset, adjudicate its landmark ontology against LLAA's definitions, build source-geometry round-trip tests, add clinically meaningful mm/angle metrics, and then fine-tune compatible upstream networks individually. Stitching requires its own paired-overlap dataset and registration-quality targets; it is not trained by this landmark script.
