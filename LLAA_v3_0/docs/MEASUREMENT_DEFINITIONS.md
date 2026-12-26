# LLAA v3.0 measurement restoration notes

## Status

The current branch restores a **research-preview geometry engine** for manually accepted landmarks. It is not clinically validated and must not be used as the sole basis for diagnosis or treatment decisions.

## Coordinate and calibration policy

- Landmark coordinates remain attached to their source exposure.
- DICOM PixelSpacing is used to correct row/column anisotropy before angle geometry.
- When PixelSpacing exists but calibration evidence is unverified, angle values are provisional. Distances are labelled `unverified_spacing_units`, never mm.
- Millimetre-valued lengths and MAD require verified DICOM calibration or accepted manual-fiducial calibration.
- If PixelSpacing is absent, the GUI blocks angle calculations because pixel aspect ratio is unknown.
- Stitched-mosaic measurements remain blocked until source-to-mosaic physical geometry is validated.
- Unapproved AI suggestions cannot be used.

## Required landmarks

| Landmark | Definition |
|---|---|
| hip | Femoral head centre; preferably fitted from an adjustable circle |
| femoral_knee | Femoral mechanical knee centre / intercondylar notch |
| tibial_knee | Tibial mechanical knee centre / interspinous groove |
| ankle | Ankle centre at the tibial plafond/talar dome reference |
| femur_shaft_prox, femur_shaft_dist | Proximal and distal femoral medullary-canal midpoints |
| tibia_shaft_prox, tibia_shaft_dist | Proximal and distal tibial medullary-canal midpoints |
| df_med, df_lat | Medial and lateral distal femoral joint-line endpoints |
| tp_med, tp_lat | Medial and lateral proximal tibial joint-line endpoints |

Femoral and tibial knee centres are intentionally separate. Anatomical and mechanical axes are never interchangeable.

## Current outputs

- HKA included angle and signed mechanical tibiofemoral deviation.
- mLDFA, mMPTA, aLDFA, aMPTA.
- Signed and unsigned JLCA.
- Anatomical tibiofemoral angle (aTFA).
- Anatomical-mechanical femoral angle (aMFA).
- MAD signed distance from the hip-ankle mechanical axis to the proximal tibial joint-line midpoint.
- Femoral and tibial mechanical segment lengths.
- Hip-to-distal-femoral-joint midpoint and proximal-tibial-joint midpoint-to-ankle projected lengths. These are labelled joint-to-joint projected lengths, not full curved bone lengths.

## Explicitly not yet implemented

- mLDTA: requires validated distal tibial joint-line and talar shoulder landmarks.
- CORA and CPAK classification: requires independently validated definitions, landmark semantics and sign conventions.
- Clinical report approval and clinical accuracy claims.
- Measurement on feature-registered mosaics.

## Sign conventions

- Mechanical TFA deviation: positive varus, negative valgus.
- JLCA: positive medial convergence, negative lateral convergence.
- MAD: positive medial, negative lateral.

Image-left/image-right must be confirmed against patient laterality before signed values are interpreted. The current GUI selection is an image-side designation, not an automatic patient-side determination.

## Stitching safeguards

Pairwise registration with near-identity transformation, at least 98% overlap and less than 2% new valid-pixel contribution is rejected as a suspicious duplicate/wrong-station match. This catches the failure pattern in which different acquisition stations are falsely aligned almost pixel-for-pixel. Registration acceptance remains separate from anatomical or physical geometry validation.

## Validation still required

Before clinical use, compare the implementation against independently annotated, calibrated full-length standing radiographs; establish inter-/intra-observer agreement; validate mirrored right/left cases, known varus/valgus cases, anisotropic spacing, projection and rotation effects, and each landmark definition. Synthetic unit tests are software checks, not clinical validation.
