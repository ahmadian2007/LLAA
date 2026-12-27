# Third-party notices and integration record

This file records third-party components used or adapted by LLAA 3.0. Third-party licenses remain applicable to their respective components.

## ETRO-MIT LowerLimbMalalignment-Lnd-Sgm

- Source: https://github.com/ETRO-MIT/LowerLimbMalalignment-Lnd-Sgm
- Inspected revision: `d882c9263d7fa1ba96aa9508c5508d1b9f4e1220`
- License: Apache License 2.0; complete license text in `third_party/licenses/ETRO_MIT_Lnd_Sgm_APACHE_2.0.txt`.
- Adapted component: VGG16 encoder / U-Net segmentation architecture and model pipeline concepts in `src/llaa/ai/etro_unet.py` and `src/llaa/ai/etro_research.py`.
- Changes: architecture adapter uses `weights=None` to prevent network downloads, loads only locally supplied checkpoints with `weights_only=True`, verifies SHA-256 and preserves outputs as suggestions.
- The upstream pretrained model weights are **not** Apache-licensed source code. Their separate license is CC BY-NC-SA 4.0 and their model card states research-only / not for diagnosis or clinical decisions. They are not included in this repository.

## ETRO-MIT LowerLimbMalalignment-SGR

- Source: https://github.com/ETRO-MIT/LowerLimbMalalignment-SGR
- Inspected revision: upstream `main` tree at commit `64b292e6398803082e0bd7535774efa2792c6a4b`.
- License: Apache License 2.0 for source code; the Apache license text is included in `third_party/licenses/ETRO_MIT_Lnd_Sgm_APACHE_2.0.txt` (same standard license text; distinct upstream project attribution).
- Adapted component: ROI detector, U-Net / SGR coordinate-regression model graph and femoral-diaphysis segmentation architecture in `src/llaa/ai/sgr_research.py`.
- Changes: model construction explicitly uses `weights=None` and `weights_backbone=None`; inference loads local checkpoint state dictionaries with `weights_only=True`. No ImageNet or other network weight download occurs during model construction or inference.
- Pretrained checkpoints are separately licensed CC BY-NC-SA 4.0, not Apache-2.0. They are downloaded only after user confirmation, are not bundled in Git, and are explicitly restricted to non-commercial research. LLAA records SHA-256 values at load time but does not claim upstream-published checksum verification.
- Clinical status: upstream states research-only and not validated for clinical use. Outputs are unreviewed suggestions; LLAA maps only the upstream femoral-head centre to `hip` and ankle-line midpoint to `ankle`. Knee endpoints/centre and femoral-diaphysis output remain provider-specific candidates pending radiologist-validated semantic mapping.

## Ternaus robot-surgery-segmentation decoder blocks

- Source: https://github.com/ternaus/robot-surgery-segmentation
- Inspected revision: `1d181572647a585477f142a2906b735246276715`
- License: MIT; complete license text in `third_party/licenses/Ternaus_robot_surgery_segmentation_MIT.txt`.
- Adapted component: convolution/ReLU and decoder-block structure used by the ETRO Lnd-Sgm and SGR U-Net architecture adapters.
- Changes: names and implementation are encapsulated in LLAA's model adapter; no upstream pretrained weights are included.

## Runtime dependencies

- SimpleITK: Apache-2.0.
- NumPy: BSD 3-Clause.
- pydicom: MIT.
- Pillow: HPND/PIL license.
- PySide6: LGPLv3 option selected for the application; binary redistribution must comply with Qt/PySide LGPL terms and notices.
- OpenCV headless Python package: MIT wrapper / Apache-2.0 OpenCV; transitive binary components retain their own licenses.
- PyTorch and TorchVision: BSD-style licenses; installed only through the optional `ai-research` extra.

## Reviewed but not copied

- MSK-Rad whole-leg-radiographs: GPL-3.0.
- brianmanderson/RegisteringImages: GPL-3.0.
- Pittsburgh Automated CPAK: MIT; architecture/workflow ideas only.
- Lee et al. 2024 Zenodo source: archive license and code have not yet been independently verified.
- Automated-X-ray-Stitching and YouOnlyLiftOnce projects: no usable repository license identified during audit.
