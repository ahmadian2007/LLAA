"""Constrained two-exposure stitching. No projective homography is used."""

from __future__ import annotations

import math
import numpy as np

from llaa.domain import ImageTransform, SourceImage, StitchResult

try:
    import cv2
except ImportError:  # Optional until the stitching extra is installed.
    cv2 = None


def _normalise_for_features(image: np.ndarray) -> np.ndarray:
    x = image.astype(np.float32)
    lo, hi = np.percentile(x, (1, 99))
    if hi <= lo:
        raise ValueError("Image has insufficient intensity variation for feature matching.")
    x = np.clip((x - lo) * (255.0 / (hi - lo)), 0, 255).astype(np.uint8)
    return x


def stitch_pair(base: SourceImage, moving: SourceImage, *, min_matches: int = 12,
                min_inliers: int = 10, max_rotation_deg: float = 2.0,
                max_scale_deviation: float = 0.015, max_median_error_px: float = 3.0) -> StitchResult:
    if cv2 is None:
        raise RuntimeError("Install the stitching extra: pip install -e '.[stitching]'.")
    a = _normalise_for_features(base.pixels)
    b = _normalise_for_features(moving.pixels)
    detector = cv2.SIFT_create(nfeatures=6000) if hasattr(cv2, "SIFT_create") else cv2.ORB_create(nfeatures=8000)
    norm = cv2.NORM_L2 if hasattr(cv2, "SIFT_create") else cv2.NORM_HAMMING
    kp_a, des_a = detector.detectAndCompute(a, None)
    kp_b, des_b = detector.detectAndCompute(b, None)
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
    if matrix is None:
        raise RuntimeError("Constrained similarity registration failed.")
    inliers = inlier_mask.ravel().astype(bool)
    count = int(inliers.sum())
    projected = cv2.transform(src.reshape(-1, 1, 2), matrix).reshape(-1, 2)
    errors = np.linalg.norm(projected[inliers] - dst[inliers], axis=1)
    median_error = float(np.median(errors)) if len(errors) else float("inf")
    linear = matrix[:, :2]
    scale = float(math.sqrt(abs(np.linalg.det(linear))))
    rotation = float(math.degrees(math.atan2(linear[1, 0], linear[0, 0])))
    accepted = count >= min_inliers and median_error <= max_median_error_px and abs(rotation) <= max_rotation_deg and abs(scale - 1.0) <= max_scale_deviation
    h, w = base.pixels.shape
    hm, wm = moving.pixels.shape
    corners = np.array([[0, 0], [wm, 0], [wm, hm], [0, hm]], dtype=np.float32).reshape(-1, 1, 2)
    moved_corners = cv2.transform(corners, matrix).reshape(-1, 2)
    all_corners = np.vstack((np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=float), moved_corners))
    min_xy = np.floor(all_corners.min(axis=0)).astype(int)
    max_xy = np.ceil(all_corners.max(axis=0)).astype(int)
    offset_h = np.array([[1.0, 0.0, -min_xy[0]], [0.0, 1.0, -min_xy[1]], [0.0, 0.0, 1.0]], dtype=float)
    offset = offset_h[:2]
    shifted = offset_h @ np.vstack((matrix, [0, 0, 1]))
    out_w, out_h = (max_xy - min_xy).tolist()
    warped = cv2.warpAffine(moving.pixels, shifted[:2], (out_w, out_h))
    base_shifted = cv2.warpAffine(base.pixels, offset, (out_w, out_h))
    mask_a = cv2.warpAffine(np.ones((h, w), np.uint8), offset, (out_w, out_h))
    mask_b = cv2.warpAffine(np.ones((hm, wm), np.uint8), shifted[:2], (out_w, out_h))
    # Keep overlap visible as a diagnostic average; original images and transforms remain authoritative.
    denom = mask_a.astype(np.float32) + mask_b.astype(np.float32)
    mosaic = np.divide(base_shifted.astype(np.float32) * mask_a + warped.astype(np.float32) * mask_b,
                       np.maximum(denom, 1), dtype=np.float32).astype(np.float32)
    overlap = int(np.logical_and(mask_a > 0, mask_b > 0).sum())
    transform = ImageTransform(
        moving.source_id, tuple(tuple(float(v) for v in row) for row in shifted[:2]),
        "opencv_similarity_ransac", accepted, count, median_error, scale, rotation,
        "Transform is an image-registration estimate, not proof of physical calibration.",
    )
    base_transform = ImageTransform(
        base.source_id, tuple(tuple(float(v) for v in row) for row in offset),
        "mosaic_canvas_translation", True, 0, 0.0, 1.0, 0.0,
    )
    return StitchResult(mosaic, np.logical_or(mask_a, mask_b), [base_transform, transform], accepted,
                        {"good_matches": len(good), "inliers": count, "overlap_pixels": overlap,
                         "median_reprojection_error_px": median_error, "scale": scale,
                         "rotation_degrees": rotation, "measurement_geometry_verified": False})
