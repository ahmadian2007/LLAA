# YouOnlyLiftOnce bone segmentation — LLAA setup

This optional backend is for local, non-clinical research evaluation only. The user has confirmed permission for LLAA to use, modify, and integrate the upstream code/model.

## Automatic setup (recommended)

1. Install the optional research dependencies from `LLAA_v3_0`:

   ```powershell
   py -3.14 -m pip install -e ".[ai-research,dev]"
   ```

2. Open one complete bilateral frontal full-length radiograph.
3. Select **AI research → Run YouOnlyLiftOnce bone segmentation (research only)**.
4. On first use, LLAA tries the upstream README's SharePoint checkpoint link. That share is currently returning an access-denied page in independent verification, so LLAA automatically falls back to the alternate 29.7 MB checkpoint committed in the upstream GitHub repository (`exp_1_128x1024_dc_b=8_model.pth`) if the SharePoint download fails. The exact checkpoint filename and SHA-256 are retained in provenance. Files are stored in:

   ```
   %LOCALAPPDATA%\\LLAA\\models\\youonlyliftonce\\
   ```

5. The upstream checkpoint is a serialized PyTorch model, not a tensor-only state dictionary. LLAA asks for explicit confirmation before its one-time converter deserializes this trusted provider file. Conversion uses the bundled, permission-cleared `third_party/youonlyliftonce/model.py` and writes a tensor-only checkpoint named `youonlyliftonce_llaa_state_dict.pth`.
6. Subsequent runs load the converted state dictionary with `weights_only=True`; no pickle deserialization or network access is used during inference.

If the SharePoint link is unavailable, the application lets you select the original upstream `.pth` file from disk. You do not need to clone the upstream repository or locate its `model.py` separately. You may also place an already converted state dictionary at the path above.

## What it predicts

The modified U-Net predicts three classes:

| Class | Meaning |
|---|---|
**Upstream checkpoint channel order** (as reconstructed from its mask-generation and Dataset code):

| Provider output channel | Meaning |
|---|---|
| 0 | Tibia |
| 1 | Femur |
| 2 | Background |

LLAA explicitly remaps these to its own overlay encoding:

| LLAA overlay label | Meaning |
|---|---|
| 0 | Background |
| 1 | Femur |
| 2 | Tibia |

This distinction matters: the upstream `train.py` contains a contradictory inline comment about the class order. The actual `json2mask.py` writes blue-background/green-femur/red-tibia masks with OpenCV, and `dataset.py` loads them through PIL as RGB. That makes the trained channel order 0=tibia, 1=femur, 2=background. LLAA follows the data-generation path, not the contradictory comment.

LLAA displays class 1 in green and class 2 in orange. It does not derive or approve landmarks, calculate angles, or authorize stitching.

## Input limitations

- Use one complete bilateral, frontal long-leg radiograph matching the source project's training format.
- Do not use isolated proximal/middle/distal station exposures, a stitched mosaic, or a unilateral crop.
- The upstream preprocessing resizes the full image to 256 px wide, splits it into two 128 px unilateral halves, flips the second half horizontally, pads vertically to 1024 px, and applies CLAHE (clip limit 1.0, 8×8 tiles).
- LLAA restores the predicted labels to the original source pixel grid using nearest-neighbour interpolation and records preprocessing/checkpoint metadata.
- If the resized height would exceed 1024 px, LLAA refuses to crop the anatomy.

## Security and checkpoint provenance

The original upstream inference script calls `torch.load` on a whole-model pickle. Loading a pickle can execute embedded Python code. LLAA never does this during ordinary inference. The one-time conversion tool requires the application's explicit confirmation and uses only the official provider checkpoint. Do not convert files from untrusted sources.

The converted checkpoint SHA-256, source image ID/name, input dimensions, preprocessing parameters, class map, device, and coordinate frame are recorded in the inference metadata/log. The original source image is unchanged.

## Research validation

The upstream README reports test Dice 0.972 and mIoU 0.980. These are author-reported results on the upstream test set, not LLAA performance estimates. Compare masks against radiologist-reviewed local labels using patient-level held-out cases and report per-bone Dice/IoU, boundary distance, failure rate, and performance by image type, hardware, and acquisition protocol. This integration is not clinically validated.

Upstream repository: https://github.com/YouOnlyLiftOnce/Bone-Segmentation-and-Knee-Alignment-Analysis

This optional backend is for local, non-clinical research evaluation only.

## What it predicts

The model is a modified U-Net trained on unilateral crops from bilateral long-leg radiographs. Its three output classes are:

| Class | Meaning |
|---|---|
| 0 | Background |
| 1 | Femur |
| 2 | Tibia |

LLAA displays class 1 in green and class 2 in orange. It does not derive or approve landmarks, calculate angles, or authorize stitching.

## Input limitations

- Use one complete bilateral, frontal long-leg radiograph matching the source project's training format.
- Do not use isolated proximal/middle/distal station exposures, a stitched mosaic, or a unilateral crop.
- The upstream preprocessing resizes the full image to 256 px wide, splits it into two 128 px unilateral halves, flips the second half horizontally, pads vertically to 1024 px, and applies CLAHE (clip limit 1.0, 8×8 tiles).
- LLAA restores the predicted labels to the original source pixel grid using nearest-neighbour interpolation and records preprocessing/checkpoint metadata.
- If the resized height would exceed 1024 px, LLAA refuses to crop the anatomy.

## Install

From the LLAA project folder:

```powershell
py -3.14 -m pip install -e ".[ai-research,dev]"
```

This optional extra installs local PyTorch, Torchvision, and OpenCV. Model inference does not access the network.

## Prepare a safe checkpoint

The upstream inference script loads a serialized Python model object. LLAA intentionally does **not** load that pickle in the desktop application. Use the one-time converter to create a tensor-only state dictionary from the authorized upstream checkpoint.

From the LLAA project folder, with the optional research dependencies installed:

```powershell
py -3.14 tools/convert_yol_checkpoint.py `
  --input "C:\path\to\exp_1_128x1024_dc_model.pth" `
  --output "C:\path\to\youonlyliftonce_llaa_state_dict.pth" `
  --upstream-source-dir "C:\path\to\Bone-Segmentation-and-Knee-Alignment-Analysis" `
  --trust-pickle
```

**Security warning:** `--trust-pickle` is required because the original checkpoint serializes a Python model object. Loading such a file can execute embedded code. Use this converter only with the authorized checkpoint obtained directly from the trusted provider, and run it locally. The LLAA desktop application itself always uses `torch.load(weights_only=True)` and rejects whole-model pickle files.

If the provider can supply a state-dict checkpoint directly, use that instead and do not use the converter. LLAA accepts a raw state dict or a dictionary containing `state_dict` / `model_state_dict`; incompatible keys or architectures are rejected. Keep the written permission/provenance record with the checkpoint.

## Run

1. Open exactly one complete bilateral full-length radiograph in LLAA.
2. Select **AI research → Run YouOnlyLiftOnce bone segmentation (research only)**.
3. Confirm the research-only warning.
4. Select `youonlyliftonce_llaa_state_dict.pth`.
5. Inspect the green femur and orange tibia masks with the overlay checkbox.
6. Use **AI research → Export current bone mask (PNG + JSON)** to save the 8-bit class map and its provenance sidecar for offline evaluation.

The original exposure is unchanged. The mask remains a separate unreviewed research result; it is not converted into manual landmarks or used by measurement calculations.

## Provenance and validation

LLAA records the checkpoint SHA-256, source image ID/name, input dimensions, preprocessing parameters, class map, device, and coordinate frame in the inference metadata/log. The mask is restored to the original source pixel grid.

The upstream README reports test Dice 0.972 and mIoU 0.980. These are author-reported results on the upstream test set, not LLAA performance estimates. Before considering further use, compare masks with radiologist-reviewed local annotations using patient-level held-out cases and report per-bone Dice/IoU, boundary distance, failure rate, and performance by image type, hardware, and acquisition protocol. This research integration is not clinically validated.
