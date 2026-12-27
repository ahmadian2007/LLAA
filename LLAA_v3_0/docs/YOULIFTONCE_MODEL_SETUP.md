# YouOnlyLiftOnce bone segmentation — LLAA setup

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

The upstream inference script loads a serialized Python model object. LLAA intentionally does **not** load that pickle in the desktop application. Ask the checkpoint provider to export a plain state dictionary using the same upstream model architecture:

```python
import torch

# Run in the provider's original, trusted environment after loading the
# authorized checkpoint with the provider's original model.py available.
model = torch.load("exp_1_128x1024_dc_model.pth", map_location="cpu")  # PyTorch 1.9 upstream environment
state = {key: value.detach().cpu() for key, value in model.state_dict().items()}
torch.save(state, "youonlyliftonce_llaa_state_dict.pth")
```

The exported file contains tensors only. Keep the original authorized checkpoint unchanged and retain the permission/provenance record. Do not send patient radiographs or checkpoints to cloud inference services.

If the provider can supply a state-dict checkpoint directly, use that instead. In PyTorch 2.6+, loading a whole-model checkpoint for this one-time export may require `weights_only=False`; use it only for the authorized checkpoint from the trusted provider, in an isolated conversion environment. Never enable that option in LLAA. LLAA accepts a raw state dict or a dictionary containing `state_dict` / `model_state_dict`; incompatible keys or architectures are rejected.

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
