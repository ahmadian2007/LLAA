# Third-party model code notice

## YouOnlyLiftOnce modified U-Net definition

- Upstream project: https://github.com/YouOnlyLiftOnce/Bone-Segmentation-and-Knee-Alignment-Analysis
- Upstream file: `model.py`
- Bundled path: `third_party/youonlyliftonce/model.py`
- Purpose: compatibility support for one-time conversion of the upstream serialized PyTorch checkpoint into a tensor-only state dictionary.
- Changes: removed the optional `torchsummary` import; retained the upstream module/class names, parameter names, and forward topology needed for checkpoint deserialization.
- Permission: the LLAA project owner has confirmed that the rights holder granted complete permission to use, modify, and integrate the model and code. Keep the written permission/provenance record with the project.
- Scope: this notice does not grant rights to the upstream training data or third-party datasets. Do not redistribute those datasets.
- Security: this definition is used only by the explicit one-time checkpoint converter. The LLAA inference application does not deserialize whole-model pickle checkpoints.

The upstream repository did not provide a public LICENSE file at the time of integration. The permission confirmation is the basis for this integration; retain it with project records.
