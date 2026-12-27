# ETRO Lnd-Sgm research model setup

This is an optional, non-clinical research integration. The model card labels the pretrained weights **CC BY-NC-SA 4.0, research-only, not for diagnosis or clinical decisions**. Do not use the weights in a clinical workflow or redistribute them as part of LLAA.

## Automatic setup (recommended)

1. Install the optional research dependencies from the `LLAA_v3_0` directory:

   ```powershell
   py -3.14 -m pip install -e ".[ai-research]"
   ```

2. Open one complete bilateral full-length AP radiograph.
3. Select **AI research → Run ETRO Lnd-Sgm (research only)** and accept the research/non-commercial warning.
4. On first use, LLAA offers to download the four required checkpoints from the official Hugging Face model repository. They are stored outside the repository in:

   ```
   %LOCALAPPDATA%\\LLAA\\models\\etro-lnd-sgm\\Weights\\
   ```

5. LLAA verifies all four SHA-256 hashes before loading the models. The download is a one-time model-asset operation; patient images are never uploaded.

You do not need to clone the ETRO repository, run its original downloader, or manually enter checkpoint paths.

## Existing weights / manual location

The model loader accepts either the folder containing `Weights` or the `Weights` folder itself. The expected files are:

```text
Weights/
  ROI_Detection/
    fll_detection_joints.pth
  Segmentation/
    Femur/
      Best_Segmentation_Femur.pth
    Knee/
      Best_Segmentation_Knee.pth
    Ankle/
      Best_Segmentation_Ankle.pth
```

If automatic download is unavailable, choose the folder containing these files in the LLAA prompt. LLAA checks the expected hashes and rejects missing, mismatched, or wrong-model files.

## Checkpoint SHA-256

| Checkpoint | SHA-256 |
|---|---|
| ROI detector | `ac0e38e6a212f767e2b6b0521d8a689f179481af56c86e1acc1b31fe06a5612e` |
| Femur segmentation | `9045440d39877231904500fa49265d3dd723b4cf7e850fbe6cf7587ce0a18173` |
| Knee segmentation | `84ec3fa4fb88df535deaeaaffc32f86aa63f869a76af306b3fa9bb152ebba4bc` |
| Ankle segmentation | `e3f9e7ebef6b2c0512ccd804c9b52673d8af71f17fb8ea483d42908d2b665d46` |

## Model/input constraints and review

- Run only on one complete bilateral frontal full-length lower-limb radiograph, not separate proximal/middle/distal stations and not an LLAA stitched mosaic.
- The adapter uses the documented 1400×4200 ROI-detection input and 512×512 joint crops. Local acquisition compatibility still requires validation.
- Outputs use model-specific landmark channel keys. They are not automatically mapped to LLAA's canonical landmarks, and no suggestion is accepted automatically.
- The ETRO code is Apache-2.0; pretrained weights are CC BY-NC-SA 4.0. The non-commercial and share-alike terms apply to the weights.
- The model is research-only and has not been validated on LLAA data or for clinical decisions.

Upstream: https://github.com/ETRO-MIT/LowerLimbMalalignment-Lnd-Sgm
Weights: https://huggingface.co/samador7/sgm-lnd-det-v1

This is an optional, non-clinical research integration. The model card labels the pretrained weights **CC BY-NC-SA 4.0, research-only, not for diagnosis or clinical decisions**. Do not use the weights in a clinical workflow or redistribute them as part of LLAA.

## 1. Install the optional runtime

From the `LLAA_v3_0` directory, in the Python 3.14 environment:

```powershell
pip install -e ".[ai-research]"
```

This installs PyTorch and TorchVision locally. The LLAA adapter disables all ImageNet/backbone downloads and performs inference on the local CPU or available CUDA device.

## 2. Obtain the four model files yourself

Open the upstream model repository and review its current model card and terms:

https://huggingface.co/samador7/sgm-lnd-det-v1

Download only these files, preserving the folder structure:

```text
Weights/
  ROI_Detection/
    fll_detection_joints.pth
  Segmentation/
    Femur/
      Best_Segmentation_Femur.pth
    Knee/
      Best_Segmentation_Knee.pth
    Ankle/
      Best_Segmentation_Ankle.pth
```

The adapter intentionally does not download weights or contact Hugging Face. This keeps patient images and inference offline and lets the user inspect the model terms before acquisition.

## 3. Verify SHA-256

In PowerShell, run `Get-FileHash -Algorithm SHA256 <file>` on each checkpoint. Expected hashes:

| Checkpoint | SHA-256 |
|---|---|
| ROI detector | `ac0e38e6a212f767e2b6b0521d8a689f179481af56c86e1acc1b31fe06a5612e` |
| Femur segmentation | `9045440d39877231904500fa49265d3dd723b4cf7e850fbe6cf7587ce0a18173` |
| Knee segmentation | `84ec3fa4fb88df535deaeaaffc32f86aa63f869a76af306b3fa9bb152ebba4bc` |
| Ankle segmentation | `e3f9e7ebef6b2c0512ccd804c9b52673d8af71f17fb8ea483d42908d2b665d46` |

LLAA checks these hashes again before loading. A mismatch stops inference.

## 4. Run from LLAA

1. Open exactly one full-length radiograph in LLAA. The current adapter does not accept a stitched mosaic or a multi-exposure series.
2. Select **AI research → Run ETRO Lnd-Sgm (research only)**.
3. Read and explicitly accept the research-only warning.
4. Select the directory containing the `Weights` folder.
5. Review the ROI boxes and yellow landmark suggestions.

The adapter produces model-specific channel keys. It does **not** automatically map the ETRO single knee-center output to LLAA's separate femoral and tibial knee centers, and it does not assign medial/lateral endpoint semantics without validation. Suggestions remain unapproved and are never substituted for manual landmarks.

## 5. Important compatibility limits

- Upstream inference was developed with older PyTorch/TorchVision versions. LLAA adapts the architecture for a modern optional runtime, but strict checkpoint loading and actual predictions still need to be verified against these exact checkpoint files on the target Windows computer.
- The model's preprocessing expects its original full-leg image/ROI conventions. LLAA's adapter follows the documented 1400×4200 ROI-detection input and 512×512 joint crops, but local acquisition compatibility is not established.
- The model has not been validated on LLAA data, LLAA stitched mosaics, or the user's local patient population.
- This is a research comparison tool, not a clinical AI feature.
