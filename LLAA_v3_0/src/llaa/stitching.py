"""Constrained multi-exposure stitching. No projective homography is used.

The current implementation uses pairwise similarity transforms and preserves
source-to-mosaic matrices. It is an initial engineering prototype, not a
validated clinical stitching algorithm.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from llaa.domain import (
    CalibrationRecord, CalibrationStatus, ImageGeometry, ImageTransform,
    SourceImage, StitchResult,
)

try:
    import cv2
except ImportError:
    cv2 = None


def _normalise_for_features(image: np.ndarray) -> np.ndarray:
    x = image.astype(np.float32)
    lo, hi = np.percentile(x, (1, 99))
    if hi <= lo:
        raise ValueError("Image has insufficient intensity variation for feature matching.")
    return np.clip((x - lo) * (255.0 / (hi - lo)), 0, 255).astype(np.uint8)


def _homogeneous(matrix: np.ndarray) -> np.ndarray:
    return np.vstack((np.asarray(matrix, dtype=float), [0.0, 0.0, 1.0]))


def _suspicious_duplicate_registration(
    overlap_ratio: float, new_coverage_ratio: float, tx: float, ty: float,
    rotation_degrees: float, scale: float,
) -> bool:
    """Flag near-identity full-overlap matches that add no new station coverage."""
    near_identity = (
        abs(float(tx)) < 3.0 and abs(float(ty)) < 3.0
        and abs(float(rotation_degrees)) < 0.05
        and abs(float(scale) - 1.0) < 0.002
    )
    return overlap_ratio >= 0.98 and new_coverage_ratio < 0.02 and near_identity


def stitch_pair(
    base: SourceImage,
    moving: SourceImage,
    *,
    min_matches: int = 12,
    min_inliers: int = 10,
    max_rotation_deg: float = 2.0,
    max_scale_deviation: float = 0.015,
    max_median_error_px: float = 3.0,
    min_overlap_ratio: float = 0.005,
    min_inlier_coverage: float = 0.0005,
    station_mode: bool = False,
) -> StitchResult:
    if cv2 is None:
        raise RuntimeError("Install the stitching extra: pip install -e '.[stitching]'.")
    a = _normalise_for_features(base.pixels)
    b = _normalise_for_features(moving.pixels)
    detector = cv2.SIFT_create(nfeatures=6000) if hasattr(cv2, "SIFT_create") else cv2.ORB_create(nfeatures=8000)
    norm = cv2.NORM_L2 if hasattr(cv2, "SIFT_create") else cv2.NORM_HAMMING
    mask_a_valid = np.ones(a.shape, np.uint8) * 255 if base.valid_mask is None else (base.valid_mask.astype(np.uint8) * 255)
    mask_b_valid = np.ones(b.shape, np.uint8) * 255 if moving.valid_mask is None else (moving.valid_mask.astype(np.uint8) * 255)
    matcher = cv2.BFMatcher(norm)
    selected_edge_pair = None

    if station_mode:
        # Sequential DX stations overlap at opposing ends. Whole-frame matching
        # can lock onto repeated detector texture; restrict correspondences to
        # bottom-to-top or top-to-bottom edge bands instead.
        edge_fraction = 0.40
        candidates = []
        attempt_diagnostics = []
        # SeriesNumber-sorted lower-limb DX stations are expected to progress
        # superior-to-inferior in image coordinates: the base station's bottom
        # overlaps the moving station's top. Do not let a high-scoring reverse
        # edge match create a spatially inverted or anatomically incorrect join.
        for base_edge, moving_edge in (("bottom", "top"),):
            mask_a_in, mask_b_in = mask_a_valid.copy(), mask_b_valid.copy()
            if base_edge == "bottom":
                mask_a_in[:int(a.shape[0] * (1.0 - edge_fraction)), :] = 0
            else:
                mask_a_in[int(a.shape[0] * edge_fraction):, :] = 0
            if moving_edge == "top":
                mask_b_in[int(b.shape[0] * edge_fraction):, :] = 0
            else:
                mask_b_in[:int(b.shape[0] * (1.0 - edge_fraction)), :] = 0
            kp_a, des_a = detector.detectAndCompute(a, mask_a_in)
            kp_b, des_b = detector.detectAndCompute(b, mask_b_in)
            attempt = {
                "base_edge": base_edge, "moving_edge": moving_edge,
                "base_keypoints": len(kp_a), "moving_keypoints": len(kp_b),
            }
            if des_a is None or des_b is None:
                attempt["rejection"] = "missing_descriptors"
                attempt_diagnostics.append(attempt)
                continue
            matches = matcher.knnMatch(des_b, des_a, k=2)
            good_candidate = [m[0] for m in matches if len(m) >= 2 and m[0].distance < 0.72 * m[1].distance]
            attempt["ratio_test_matches"] = len(good_candidate)
            if len(good_candidate) < min_matches:
                attempt["rejection"] = f"matches_below_minimum_{min_matches}"
                attempt_diagnostics.append(attempt)
                continue
            src_candidate = np.float32([kp_b[m.queryIdx].pt for m in good_candidate])
            dst_candidate = np.float32([kp_a[m.trainIdx].pt for m in good_candidate])
            mat, inlier = cv2.estimateAffinePartial2D(
                src_candidate, dst_candidate, method=cv2.RANSAC,
                ransacReprojThreshold=3.0, maxIters=10000,
                confidence=0.999, refineIters=20,
            )
            if mat is None or inlier is None:
                attempt["rejection"] = "ransac_transform_unavailable"
                attempt_diagnostics.append(attempt)
                continue
            inlier = inlier.ravel().astype(bool)
            count = int(inlier.sum())
            attempt["ransac_inliers"] = count
            if count < min_inliers:
                attempt["rejection"] = f"inliers_below_minimum_{min_inliers}"
                attempt_diagnostics.append(attempt)
                continue
            projected = cv2.transform(src_candidate.reshape(-1, 1, 2), mat).reshape(-1, 2)
            errors = np.linalg.norm(projected[inlier] - dst_candidate[inlier], axis=1)
            median_error_candidate = float(np.median(errors))
            rotation_candidate = float(math.degrees(math.atan2(mat[1, 0], mat[0, 0])))
            scale_candidate = float(math.sqrt(abs(np.linalg.det(mat[:, :2])))
            )
            attempt.update({
                "median_reprojection_error_px": round(median_error_candidate, 4),
                "translation_xy_px": [round(float(mat[0, 2]), 2), round(float(mat[1, 2]), 2)],
                "rotation_degrees": round(rotation_candidate, 4),
                "scale": round(scale_candidate, 6),
            })
            geometry_failures = []
            if float(mat[1, 2]) < 0.20 * min(a.shape[0], b.shape[0]):
                geometry_failures.append("vertical_translation_below_station_minimum")
            if abs(rotation_candidate) > max_rotation_deg:
                geometry_failures.append("rotation_limit_exceeded")
            if abs(scale_candidate - 1.0) > max_scale_deviation:
                geometry_failures.append("scale_limit_exceeded")
            if median_error_candidate > max_median_error_px:
                geometry_failures.append("reprojection_error_limit_exceeded")
            if geometry_failures:
                attempt["rejection"] = geometry_failures
                attempt_diagnostics.append(attempt)
                continue
            si, di = src_candidate[inlier], dst_candidate[inlier]
            # Inlier coverage is deliberately evaluated again in the common
            # acceptance block below. Keep weak-but-computable candidates so
            # the UI can report their overlap and coverage diagnostics instead
            # of replacing useful failure data with a generic exception.
            moving_edge_support = (
                np.mean(si[:, 1] < b.shape[0] * edge_fraction)
                if moving_edge == "top"
                else np.mean(si[:, 1] > b.shape[0] * (1.0 - edge_fraction))
            )
            base_edge_support = (
                np.mean(di[:, 1] > a.shape[0] * (1.0 - edge_fraction))
                if base_edge == "bottom"
                else np.mean(di[:, 1] < a.shape[0] * edge_fraction)
            )
            attempt["moving_edge_support"] = round(float(moving_edge_support), 4)
            attempt["base_edge_support"] = round(float(base_edge_support), 4)
            if moving_edge_support < 0.85 or base_edge_support < 0.85:
                attempt["rejection"] = "inliers_not_concentrated_in_expected_overlap_bands"
                attempt_diagnostics.append(attempt)
                continue
            attempt["accepted_as_candidate"] = True
            attempt_diagnostics.append(attempt)
            candidates.append((
                count / max(median_error_candidate, 0.25), mat, inlier,
                good_candidate, src_candidate, dst_candidate, (base_edge, moving_edge),
            ))
        if not candidates:
            raise RuntimeError(
                "No credible top-to-bottom station overlap was found. The expected "
                "bottom edge of the upper exposure did not register reliably to the "
                "top edge of the lower exposure. Confirm station order or use manual alignment. "
                f"Attempt diagnostics: {attempt_diagnostics}"
            )
        candidates.sort(key=lambda candidate: candidate[0], reverse=True)
        _, matrix, inlier_mask, good, src, dst, selected_edge_pair = candidates[0]
    else:
        kp_a, des_a = detector.detectAndCompute(a, mask_a_valid)
        kp_b, des_b = detector.detectAndCompute(b, mask_b_valid)
        if des_a is None or des_b is None:
            raise RuntimeError("Insufficient image features; manual alignment is required.")
        pairs = matcher.knnMatch(des_b, des_a, k=2)
        good = [pair[0] for pair in pairs if len(pair) >= 2 and pair[0].distance < 0.72 * pair[1].distance]
        if len(good) < min_matches:
            raise RuntimeError(f"Only {len(good)} feature matches; minimum is {min_matches}.")
        src = np.float32([kp_b[m.queryIdx].pt for m in good])
        dst = np.float32([kp_a[m.trainIdx].pt for m in good])
        matrix, inlier_mask = cv2.estimateAffinePartial2D(
            src, dst, method=cv2.RANSAC, ransacReprojThreshold=3.0,
            maxIters=10000, confidence=0.999, refineIters=20,
        )
        if matrix is None or inlier_mask is None:
            raise RuntimeError("Constrained similarity registration failed.")
    inliers = inlier_mask.ravel().astype(bool)
    count = int(inliers.sum())
    projected = cv2.transform(src.reshape(-1, 1, 2), matrix).reshape(-1, 2)
    errors = np.linalg.norm(projected[inliers] - dst[inliers], axis=1)
    median_error = float(np.median(errors)) if len(errors) else float("inf")
    linear = matrix[:, :2]
    scale = float(math.sqrt(abs(np.linalg.det(linear))))
    rotation = float(math.degrees(math.atan2(linear[1, 0], linear[0, 0])))
    h, w = base.pixels.shape
    hm, wm = moving.pixels.shape
    base_support = np.ones((h, w), np.uint8) if base.valid_mask is None else base.valid_mask.astype(np.uint8)
    moving_support = np.ones((hm, wm), np.uint8) if moving.valid_mask is None else moving.valid_mask.astype(np.uint8)
    src_in = src[inliers]
    dst_in = dst[inliers]
    coverage_moving = float(cv2.contourArea(cv2.convexHull(src_in.reshape(-1, 1, 2)))) / max(hm * wm, 1)
    coverage_base = float(cv2.contourArea(cv2.convexHull(dst_in.reshape(-1, 1, 2)))) / max(h * w, 1)
    inlier_coverage = min(coverage_moving, coverage_base)

    corners = np.array([[0, 0], [wm, 0], [wm, hm], [0, hm]], dtype=np.float32).reshape(-1, 1, 2)
    moved_corners = cv2.transform(corners, matrix).reshape(-1, 2)
    all_corners = np.vstack((np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=float), moved_corners))
    min_xy = np.floor(all_corners.min(axis=0)).astype(int)
    max_xy = np.ceil(all_corners.max(axis=0)).astype(int)
    offset_h = np.array([[1.0, 0.0, -min_xy[0]], [0.0, 1.0, -min_xy[1]], [0.0, 0.0, 1.0]], dtype=float)
    shifted = offset_h @ _homogeneous(matrix)
    out_w, out_h = (max_xy - min_xy).tolist()
    if out_w <= 0 or out_h <= 0 or out_w * out_h > 6 * (h * w + hm * wm):
        raise RuntimeError("Registration produced an implausible mosaic canvas; manual review required.")
    warped = cv2.warpAffine(moving.pixels, shifted[:2], (out_w, out_h))
    base_shifted = cv2.warpAffine(base.pixels, offset_h[:2], (out_w, out_h))
    mask_a = cv2.warpAffine(base_support, offset_h[:2], (out_w, out_h), flags=cv2.INTER_NEAREST)
    mask_b = cv2.warpAffine(moving_support, shifted[:2], (out_w, out_h), flags=cv2.INTER_NEAREST)
    valid_a, valid_b = mask_a > 0, mask_b > 0
    overlap = int(np.logical_and(valid_a, valid_b).sum())
    overlap_ratio = overlap / max(min(int(valid_a.sum()), int(valid_b.sum())), 1)
    # No feather blending: the base exposure remains visible in overlap so a
    # mismatch cannot be concealed by smoothing the seam.
    mosaic = np.where(valid_a, base_shifted, warped).astype(np.float32)
    inlier_coverage_ok = inlier_coverage >= min_inlier_coverage
    # A near-identity transform with virtually complete overlap contributes no
    # new station coverage. This is a common false-positive when repeated detector
    # texture or anatomy is matched across separate acquisition stations.
    new_coverage_ratio = float(np.logical_and(valid_b, ~valid_a).sum()) / max(int(valid_b.sum()), 1)
    near_identity = (
        abs(float(matrix[0, 2])) < 3.0
        and abs(float(matrix[1, 2])) < 3.0
        and abs(rotation) < 0.05
        and abs(scale - 1.0) < 0.002
    )
    suspicious_duplicate = _suspicious_duplicate_registration(
        overlap_ratio, new_coverage_ratio, matrix[0, 2], matrix[1, 2], rotation, scale
    )
    accepted = (
        count >= min_inliers
        and median_error <= max_median_error_px
        and abs(rotation) <= max_rotation_deg
        and abs(scale - 1.0) <= max_scale_deviation
        and overlap_ratio >= min_overlap_ratio
        and inlier_coverage_ok
        and not suspicious_duplicate
    )
    moving_transform = ImageTransform(
        moving.source_id, tuple(tuple(float(v) for v in row) for row in shifted[:2]),
        "opencv_similarity_ransac", accepted, count, median_error, scale, rotation,
        "Image-registration estimate; not proof of physical calibration.",
    )
    base_transform = ImageTransform(
        base.source_id, tuple(tuple(float(v) for v in row) for row in offset_h[:2]),
        "mosaic_canvas_translation", True, 0, 0.0, 1.0, 0.0,
    )
    return StitchResult(
        mosaic, np.logical_or(valid_a, valid_b), [base_transform, moving_transform], accepted,
        {
            "good_matches": len(good), "inliers": count, "overlap_pixels": overlap,
            "overlap_ratio_of_smaller_valid_image": overlap_ratio,
            "median_reprojection_error_px": median_error, "inlier_coverage": inlier_coverage,
            "scale": scale, "rotation_degrees": rotation,
            "measurement_geometry_verified": False,
            "new_coverage_ratio_of_moving_image": new_coverage_ratio,
            "near_identity_transform": near_identity,
            "suspicious_duplicate_or_wrong_station": suspicious_duplicate,
            "station_mode": station_mode,
            "selected_overlap_edges": selected_edge_pair,
            "acceptance_note": (
                "Rejected: near-identity registration with almost complete overlap adds no meaningful new coverage."
                if suspicious_duplicate else
                "Registration estimate accepted by engineering thresholds; anatomical/physical geometry remains unverified."
                if accepted else
                "Rejected: one or more registration quality gates failed (inlier count, spatial coverage, overlap, transform, or reprojection error)."
            ),
        },
    )




def _patient_plane_geometry_available(images: list[SourceImage]) -> bool:
    """Return whether every exposure has enough DICOM geometry for direct mapping."""
    return all(
        image.geometry.has_patient_plane()
        and image.geometry.pixel_spacing is not None
        and image.geometry.frame_of_reference_uid
        for image in images
    )


def _stitch_sequence_from_patient_geometry(
    images: list[SourceImage],
    *,
    min_adjacent_overlap_ratio: float = 0.02,
    min_new_coverage_ratio: float = 0.01,
    max_orientation_difference_deg: float = 1.0,
    max_plane_separation_mm: float = 5.0,
) -> StitchResult:
    """Build a common mosaic from DICOM patient-plane coordinates.

    This avoids feature matching entirely when all exposures share a DICOM
    FrameOfReferenceUID and compatible ImagePosition/Orientation/PixelSpacing.
    Pixel coordinates are mapped through patient-space millimetres into the
    first exposure's pixel basis. No deformable or projective transform is used.
    """
    if cv2 is None:
        raise RuntimeError("Install the stitching extra: pip install -e '.[stitching]'.")

    reference = images[0]
    ref_geometry = reference.geometry
    ref_spacing = np.asarray(ref_geometry.pixel_spacing, dtype=float)
    ref_position = np.asarray(ref_geometry.image_position_patient, dtype=float)
    ref_orientation = np.asarray(ref_geometry.image_orientation_patient, dtype=float)
    ref_u = ref_orientation[:3]
    ref_v = ref_orientation[3:]
    ref_normal = np.cross(ref_u, ref_v)
    ref_normal /= np.linalg.norm(ref_normal)
    ref_col_spacing, ref_row_spacing = float(ref_spacing[1]), float(ref_spacing[0])

    if ref_col_spacing <= 0 or ref_row_spacing <= 0:
        raise RuntimeError("DICOM PixelSpacing must be positive for physical-geometry stitching.")

    frame_uid = ref_geometry.frame_of_reference_uid
    source_matrices: list[np.ndarray] = []
    orientation_tolerance = math.cos(math.radians(max_orientation_difference_deg))

    for image in images:
        geometry = image.geometry
        if geometry.frame_of_reference_uid != frame_uid:
            raise RuntimeError(
                "DICOM geometry stitching requires one shared FrameOfReferenceUID; "
                "the exposures belong to different or unspecified patient coordinate frames."
            )
        spacing = np.asarray(geometry.pixel_spacing, dtype=float)
        position = np.asarray(geometry.image_position_patient, dtype=float)
        orientation = np.asarray(geometry.image_orientation_patient, dtype=float)
        if np.any(spacing <= 0):
            raise RuntimeError(f"{image.path.name}: DICOM PixelSpacing is not positive.")
        u, v = orientation[:3], orientation[3:]
        u_norm, v_norm = float(np.linalg.norm(u)), float(np.linalg.norm(v))
        if (
            not np.isclose(u_norm, 1.0, atol=1e-3)
            or not np.isclose(v_norm, 1.0, atol=1e-3)
            or abs(float(np.dot(u, v))) > 1e-3
        ):
            raise RuntimeError(
                f"{image.path.name}: ImageOrientationPatient direction cosines "
                "are not orthonormal."
            )
        normal = np.cross(u, v)
        normal_norm = float(np.linalg.norm(normal))
        if normal_norm <= 1e-8:
            raise RuntimeError(f"{image.path.name}: invalid ImageOrientationPatient.")
        normal /= normal_norm
        if (
            abs(float(np.dot(u, ref_u))) < orientation_tolerance
            or abs(float(np.dot(v, ref_v))) < orientation_tolerance
            or abs(float(np.dot(normal, ref_normal))) < orientation_tolerance
        ):
            raise RuntimeError(
                f"{image.path.name}: image orientation differs by more than "
                f"{max_orientation_difference_deg:.1f}° from the reference exposure."
            )
        plane_distance = abs(float(np.dot(position - ref_position, ref_normal)))
        if plane_distance > max_plane_separation_mm:
            raise RuntimeError(
                f"{image.path.name}: patient-plane separation is {plane_distance:.1f} mm "
                f"(limit {max_plane_separation_mm:.1f} mm)."
            )

        # DICOM: IPP is the centre of pixel (row=0, column=0).
        # x is column, y is row. The first IOP triplet is the direction of
        # increasing column; the second is the direction of increasing row.
        delta = position - ref_position
        matrix = np.array([
            [
                spacing[1] * float(np.dot(u, ref_u)) / ref_col_spacing,
                spacing[0] * float(np.dot(v, ref_u)) / ref_col_spacing,
                float(np.dot(delta, ref_u)) / ref_col_spacing,
            ],
            [
                spacing[1] * float(np.dot(u, ref_v)) / ref_row_spacing,
                spacing[0] * float(np.dot(v, ref_v)) / ref_row_spacing,
                float(np.dot(delta, ref_v)) / ref_row_spacing,
            ],
        ], dtype=float)
        source_matrices.append(matrix)

    all_corners = []
    for image, matrix in zip(images, source_matrices):
        rows, cols = image.pixels.shape
        corners = np.array(
            [[0, 0], [cols - 1, 0], [cols - 1, rows - 1], [0, rows - 1]],
            dtype=np.float32,
        ).reshape(-1, 1, 2)
        all_corners.append(cv2.transform(corners, matrix).reshape(-1, 2))
    stacked_corners = np.vstack(all_corners)
    min_xy = np.floor(stacked_corners.min(axis=0)).astype(int)
    max_xy = np.ceil(stacked_corners.max(axis=0)).astype(int)
    out_w, out_h = (max_xy - min_xy + 1).tolist()
    total_source_pixels = sum(int(image.pixels.size) for image in images)
    if out_w <= 0 or out_h <= 0 or out_w * out_h > 6 * total_source_pixels:
        raise RuntimeError("DICOM geometry produced an implausible mosaic canvas.")

    offset = np.array([
        [1.0, 0.0, -float(min_xy[0])],
        [0.0, 1.0, -float(min_xy[1])],
        [0.0, 0.0, 1.0],
    ])
    shifted_matrices = [offset @ _homogeneous(matrix) for matrix in source_matrices]

    mosaic = np.zeros((out_h, out_w), dtype=np.float32)
    occupied = np.zeros((out_h, out_w), dtype=bool)
    transforms: list[ImageTransform] = []
    per_image_masks: list[np.ndarray] = []
    for image, shifted in zip(images, shifted_matrices):
        support = (
            np.ones(image.pixels.shape, dtype=np.uint8)
            if image.valid_mask is None
            else image.valid_mask.astype(np.uint8)
        )
        warped = cv2.warpAffine(
            image.pixels.astype(np.float32), shifted[:2], (out_w, out_h),
            flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0,
        )
        warped_mask = cv2.warpAffine(
            support, shifted[:2], (out_w, out_h),
            flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0,
        ) > 0
        # Keep earlier acquisition pixels in overlap. This avoids blending
        # away a registration discrepancy and gives deterministic seam ownership.
        take = warped_mask & ~occupied
        mosaic[take] = warped[take]
        occupied |= warped_mask
        per_image_masks.append(warped_mask)
        transforms.append(ImageTransform(
            image.source_id,
            tuple(tuple(float(v) for v in row) for row in shifted[:2]),
            "dicom_patient_plane_geometry",
            True, 0, 0.0, float(math.sqrt(abs(np.linalg.det(shifted[:2, :2])))),
            float(math.degrees(math.atan2(shifted[1, 0], shifted[0, 0]))),
            "Mapped from ImagePositionPatient, ImageOrientationPatient and PixelSpacing; "
            "requires independent DICOM geometry and calibration validation.",
        ))

    pair_diagnostics = []
    for index in range(1, len(images)):
        previous_mask = per_image_masks[index - 1]
        current_mask = per_image_masks[index]
        overlap_pixels = int(np.logical_and(previous_mask, current_mask).sum())
        smaller_area = max(min(int(previous_mask.sum()), int(current_mask.sum())), 1)
        overlap_ratio = overlap_pixels / smaller_area
        # New coverage is measured against all earlier exposures, not just
        # the immediately preceding one.
        earlier_union = np.logical_or.reduce(per_image_masks[:index])
        new_coverage_ratio = float(np.logical_and(current_mask, ~earlier_union).sum()) / max(
            int(current_mask.sum()), 1
        )
        pair_ok = (
            overlap_ratio >= min_adjacent_overlap_ratio
            and new_coverage_ratio >= min_new_coverage_ratio
        )
        pair_diagnostics.append({
            "base_source_id": images[index - 1].source_id,
            "moving_source_id": images[index].source_id,
            "overlap_pixels": overlap_pixels,
            "overlap_ratio_of_smaller_valid_image": overlap_ratio,
            "new_coverage_ratio_of_moving_image": new_coverage_ratio,
            "accepted": pair_ok,
            "registration_method": "dicom_patient_plane_geometry",
        })
        if not pair_ok:
            raise RuntimeError(
                f"DICOM geometry check failed between exposures {index} and {index + 1}: "
                f"overlap={overlap_ratio:.3f}, new coverage={new_coverage_ratio:.3f}. "
                "Check acquisition order, patient positioning and DICOM geometry."
            )

    return StitchResult(
        mosaic, occupied, transforms, True,
        {
            "registration_method": "dicom_patient_plane_geometry",
            "pair_diagnostics": pair_diagnostics,
            "source_count": len(images),
            "transformed_source_ids": [image.source_id for image in images],
            "measurement_geometry_verified": False,
            "physical_geometry_source": "DICOM patient-plane metadata",
            "note": (
                "Geometric placement used DICOM patient coordinates. This does not by itself "
                "validate detector calibration, projection consistency, image quality or clinical measurement suitability."
            ),
        },
    )


def stitch_sequence(images: list[SourceImage]) -> StitchResult:
    """Stitch exposures in acquisition order, preferring DICOM patient geometry.

    When DICOM geometry is unavailable, register each adjacent original-image
    pair independently and compose the resulting source transforms. This avoids
    repeatedly detecting features on an already resampled/accumulated mosaic.
    """
    if len(images) < 2:
        raise ValueError("At least two exposures are required.")
    # The caller supplies anatomically confirmed proximal-to-distal order.
    # SeriesNumber is intentionally not allowed to reorder the study here:
    # acquisition systems may assign it in either direction or reuse values.
    if _patient_plane_geometry_available(images):
        return _stitch_sequence_from_patient_geometry(images)

    # Pairwise registration on the original exposures limits error propagation
    # and makes each failed transition explicit.
    global_matrices = [np.eye(3, dtype=float)]
    pair_diagnostics = []
    source_quality = [None]
    for index in range(1, len(images)):
        station_mode = (
            images[index - 1].metadata.get("modality") == "DX"
            and images[index].metadata.get("modality") == "DX"
        )
        pair = stitch_pair(images[index - 1], images[index], station_mode=station_mode)
        pair_diagnostics.append({
            **pair.diagnostics,
            "base_source_id": images[index - 1].source_id,
            "moving_source_id": images[index].source_id,
        })
        if not pair.accepted:
            raise RuntimeError(
                f"Registration failed between exposures {index} and {index + 1}. "
                f"Diagnostics: {pair.diagnostics}"
            )
        base_transform = next(
            t for t in pair.transforms if t.source_id == images[index - 1].source_id
        )
        moving_transform = next(
            t for t in pair.transforms if t.source_id == images[index].source_id
        )
        base_to_pair = _homogeneous(np.asarray(base_transform.matrix_source_to_mosaic))
        moving_to_pair = _homogeneous(np.asarray(moving_transform.matrix_source_to_mosaic))
        moving_to_base = np.linalg.inv(base_to_pair) @ moving_to_pair
        global_matrices.append(global_matrices[-1] @ moving_to_base)
        source_quality.append(moving_transform)

    # Determine one final canvas from every original image's composed transform.
    all_corners = []
    for image, global_matrix in zip(images, global_matrices):
        rows, cols = image.pixels.shape
        corners = np.array(
            [[0, 0], [cols - 1, 0], [cols - 1, rows - 1], [0, rows - 1]],
            dtype=np.float32,
        ).reshape(-1, 1, 2)
        all_corners.append(cv2.transform(corners, global_matrix[:2]).reshape(-1, 2))
    stacked = np.vstack(all_corners)
    min_xy = np.floor(stacked.min(axis=0)).astype(int)
    max_xy = np.ceil(stacked.max(axis=0)).astype(int)
    out_w, out_h = (max_xy - min_xy + 1).tolist()
    total_pixels = sum(int(image.pixels.size) for image in images)
    if out_w <= 0 or out_h <= 0 or out_w * out_h > 6 * total_pixels:
        raise RuntimeError("Pairwise registration produced an implausible mosaic canvas.")

    offset = np.array([
        [1.0, 0.0, -float(min_xy[0])],
        [0.0, 1.0, -float(min_xy[1])],
        [0.0, 0.0, 1.0],
    ])
    mosaic = np.zeros((out_h, out_w), dtype=np.float32)
    occupied = np.zeros((out_h, out_w), dtype=bool)
    transforms = []
    for image, global_matrix, quality in zip(images, global_matrices, source_quality):
        final_matrix = offset @ global_matrix
        support = (
            np.ones(image.pixels.shape, dtype=np.uint8)
            if image.valid_mask is None else image.valid_mask.astype(np.uint8)
        )
        warped = cv2.warpAffine(
            image.pixels.astype(np.float32), final_matrix[:2], (out_w, out_h),
            flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0,
        )
        warped_mask = cv2.warpAffine(
            support, final_matrix[:2], (out_w, out_h),
            flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0,
        ) > 0
        take = warped_mask & ~occupied
        mosaic[take] = warped[take]
        occupied |= warped_mask
        linear = final_matrix[:2, :2]
        transforms.append(ImageTransform(
            image.source_id,
            tuple(tuple(float(v) for v in row) for row in final_matrix[:2]),
            "pairwise_opencv_similarity_composed",
            True,
            0 if quality is None else quality.inlier_count,
            0.0 if quality is None else quality.median_reprojection_error_px,
            float(math.sqrt(abs(np.linalg.det(linear)))),
            float(math.degrees(math.atan2(linear[1, 0], linear[0, 0]))),
            "Composed from independently registered adjacent original exposures; "
            "per-pair quality is retained; not a verified physical measurement transform.",
        ))

    return StitchResult(
        mosaic, occupied, transforms, True,
        {
            "registration_method": "adjacent_pairwise_opencv_similarity",
            "pair_diagnostics": pair_diagnostics,
            "source_count": len(images),
            "transformed_source_ids": [image.source_id for image in images],
            "measurement_geometry_verified": False,
            "sequential_registration_drift_not_independently_optimized": True,
            "note": (
                "Adjacent original exposures were registered independently and transforms composed. "
                "Feature-based registration remains a display/research estimate and is not approved for clinical measurement."
            ),
        },
    )
