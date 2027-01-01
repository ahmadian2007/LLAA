# LLAA local model training (research workflow)

## What is in this first training scaffold

The module src/llaa/ai/training_data.py validates a local JSONL annotation manifest, refuses AI-generated/unreviewed labels, reads DICOM or lossless raster images, records available DICOM geometry, computes source-image hashes, and makes deterministic patient-level splits.

The script tools/train_landmarks.py trains a compact bilateral 24-keypoint heatmap model using PyTorch. Landmark heatmaps use a spatial-distribution cross-entropy objective rather than plain pixelwise MSE, which is vulnerable to the large background-to-landmark imbalance. The checkpoint records the manifest hash, patient IDs per split, training history, held-out test metrics, and (when supplied) a separately evaluated external cohort. The external cohort is never used for model selection. No image or model data is uploaded.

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


## Import the accepted LLRFormer dataset

Dataset source: https://huggingface.co/datasets/YANG1568279/full_length_lower_limb_radiographs_with_metallic_implants

After accepting the dataset conditions on Hugging Face, download and extract it locally. Do not put the 2.77 GB dataset into Git. Expected structure:
- data/train/images and data/train/annotations
- data/val/images and data/val/annotations
- data/test/images and data/test/annotations
- optional data/external/external/images and data/external/external/annotations

First inventory the labels; this does not alter source files:

```powershell
py -3.14 tools/inspect_llrformer_dataset.py --root "D:\LLRFormerData" --output "$env:LOCALAPPDATA\LLAA\dataset-audit\llrformer-label-inventory.json"
```

The public dataset card describes LabelMe point and circle shapes and says the first circle coordinate is its centre. It does not expose a complete, unambiguous anatomical label ontology in the card, and its access terms are separate from its `other` license label. LLAA therefore does not guess the 36-label order, anatomical laterality, or mapping to canonical landmarks.

Prepare two files after inspecting the actual annotations:
1. A label-map JSON object mapping each exact source LabelMe label to one LLAA keypoint name (e.g. `image_left.hip`) or `null` to ignore it. Only map landmarks whose anatomy and image-side convention have been verified. No two source labels may map to the same LLAA keypoint in one image.
2. A patient-map CSV with columns `image_stem,patient_id`. Use stable pseudonymous patient IDs; do not assume one image equals one patient.

Then create a source manifest:

```powershell
py -3.14 tools/import_llrformer_labelme.py --root "D:\LLRFormerData" --label-map "D:\LLRFormerData\llaa-label-map.json" --patient-map "D:\LLRFormerData\patient-map.csv" --output "$env:LOCALAPPDATA\LLAA\dataset-audit\llrformer-source.jsonl"
```

The importer preserves the source's train/validation/test/external split and rejects patient leakage across declared splits. Training uses train for optimization, validation for checkpoint selection, test for the ordinary held-out result, and external only for a separate final evaluation. It marks imported labels as `source_annotated_pending_adjudication`; the training loader intentionally refuses these until a radiologist has reviewed the mapping and coordinates against LLAA's definitions and the manifest has been explicitly adjudicated. Do not simply change the status string without performing that review.

The importer currently maps only the 12 LLAA canonical landmark types per side. The source dataset has 36 keypoints; non-mapped labels are inventoried and ignored, not silently coerced into a different LLAA landmark. This makes the initial transfer-learning subset conservative and auditable.

Important: the source images are JPEG/PNG and do not contain original DICOM geometry. Do not infer millimetres or clinical calibration from image dimensions. Use this dataset for pixel-coordinate landmark pretraining only unless independent physical calibration metadata is available and validated.
