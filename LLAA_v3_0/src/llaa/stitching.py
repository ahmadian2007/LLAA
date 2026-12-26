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
    min_overlap_ratio: float = 0.04,
    min_inlier_coverage: float = 0.002,
) -> StitchResult:
    if cv2 is None:
        raise RuntimeError("Install the stitching extra: pip install -e '.[stitching]'.")
    a = _normalise_for_features(base.pixels)
    b = _normalise_for_features(moving.pixels)
    detector = cv2.SIFT_create(nfeatures=6000) if hasattr(cv2, "SIFT_create") else cv2.ORB_create(nfeatures=8000)
    norm = cv2.NORM_L2 if hasattr(cv2, "SIFT_create") else cv2.NORM_HAMMING
    mask_a_in = None if base.valid_mask is None else (base.valid_mask.astype(np.uint8) * 255)
    mask_b_in = None if moving.valid_mask is None else (moving.valid_mask.astype(np.uint8) * 255)
    kp_a, des_a = detector.detectAndCompute(a, mask_a_in)
    kp_b, des_b = detector.detectAndCompute(b, mask_b_in)
    if des_a is None or des_b is None:
        raise RuntimeError("Insufficient image features; manual alignment is required.")
    matcher = cv2.BFMatcher(norm)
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
            "acceptance_note": (
                "Rejected: near-identity registration with almost complete overlap adds no meaningful new coverage."
                if suspicious_duplicate else
                "Registration estimate accepted by engineering thresholds; anatomical/physical geometry remains unverified."
            ),
        },
    )


def stitch_sequence(images: list[SourceImage]) -> StitchResult:
    """Sequentially stitch two or more exposures and compose source transforms."""
    if len(images) < 2:
        raise ValueError("At least two exposures are required.")
    if len(images) == 2:
        pair = stitch_pair(images[0], images[1])
        pair.diagnostics = {
            **pair.diagnostics,
            "pair_diagnostics": [dict(pair.diagnostics)],
            "measurement_geometry_verified": False,
        }
        return pair

    first = images[0]
    h, w = first.pixels.shape
    current_pixels = first.pixels.astype(np.float32)
    current_mask = np.ones((h, w), dtype=bool)
    transforms = [
        ImageTransform(first.source_id, ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
                       "identity_initial_canvas", True, 0, 0.0, 1.0, 0.0)
    ]
    pair_diagnostics = []
    accepted = True

    for image in images[1:]:
        rows, cols = current_pixels.shape
        geometry = ImageGeometry(
            rows, cols, None, None, None, None,
            CalibrationRecord(CalibrationStatus.UNAVAILABLE, "derived_mosaic"),
        )
        accumulated = SourceImage(
            "llaa_accumulated_mosaic", Path("<accumulated-mosaic>"),
            current_pixels, geometry, {"derived": True}, current_mask,
        )
        pair = stitch_pair(accumulated, image)
        base_matrix = _homogeneous(np.asarray(pair.transforms[0].matrix_source_to_mosaic))
        composed = []
        for prior in transforms:
            matrix = base_matrix @ _homogeneous(np.asarray(prior.matrix_source_to_mosaic))
            composed.append(ImageTransform(
                prior.source_id,
                tuple(tuple(float(v) for v in row) for row in matrix[:2]),
                f"composed:{prior.method}", prior.accepted and pair.accepted,
                prior.inlier_count, prior.median_reprojection_error_px,
                prior.scale, prior.rotation_degrees,
                "Composed source-to-final-mosaic transform; inspect per-pair diagnostics.",
            ))
        new_transform = next(t for t in pair.transforms if t.source_id == image.source_id)
        composed.append(new_transform)
        transforms = composed
        current_pixels, current_mask = pair.pixels, pair.valid_mask
        pair_diagnostics.append(pair.diagnostics)
        accepted = accepted and pair.accepted
        if not pair.accepted:
            break

    return StitchResult(
        current_pixels, current_mask, transforms, accepted,
        {"pair_diagnostics": pair_diagnostics, "measurement_geometry_verified": False,
         "sequential_registration_drift_not_independently_optimized": True},
    )
