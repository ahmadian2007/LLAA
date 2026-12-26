"""Conservative 2–3 exposure radiograph stitching.

Uses feature-based partial-affine registration. It deliberately rejects uncertain
or implausible transforms instead of forcing a visually smooth but geometrically
unreliable reconstruction. Research prototype; validate with local CR/DR systems.
"""
from __future__ import annotations
import cv2
import numpy as np


class StitchError(RuntimeError):
    pass


def _gray(image):
    a = np.asarray(image)
    if a.ndim == 2:
        return a.astype(np.uint8)
    if a.ndim == 3 and a.shape[2] == 3:
        return cv2.cvtColor(a.astype(np.uint8), cv2.COLOR_RGB2GRAY)
    raise StitchError("Images must be grayscale or RGB arrays.")


def _register(reference, moving):
    g1, g2 = _gray(reference), _gray(moving)
    orb = cv2.ORB_create(nfeatures=7000, scaleFactor=1.2, nlevels=8,
                         edgeThreshold=15, fastThreshold=7)
    k1, d1 = orb.detectAndCompute(g1, None)
    k2, d2 = orb.detectAndCompute(g2, None)
    if d1 is None or d2 is None or len(k1) < 12 or len(k2) < 12:
        raise StitchError("Insufficient detectable overlap features; manual review required.")
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    pairs = matcher.knnMatch(d2, d1, k=2)  # moving -> reference
    good = [m for pair in pairs if len(pair) == 2 for m, n in [pair] if m.distance < 0.72*n.distance]
    if len(good) < 12:
        raise StitchError(f"Insufficient reliable feature matches ({len(good)}).")
    src = np.float32([k2[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst = np.float32([k1[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    affine, inliers = cv2.estimateAffinePartial2D(
        src, dst, method=cv2.RANSAC, ransacReprojThreshold=3.0,
        maxIters=5000, confidence=0.995, refineIters=20)
    if affine is None or inliers is None:
        raise StitchError("Registration failed; no defensible geometric transform found.")
    n_in = int(inliers.sum())
    ratio = n_in / max(len(good), 1)
    a, b = float(affine[0, 0]), float(affine[1, 0])
    scale = float(np.hypot(a, b))
    rotation = float(np.degrees(np.arctan2(b, a)))
    tx, ty = float(affine[0, 2]), float(affine[1, 2])
    # Conservative guardrails: reject meaningful magnification differences or
    # rotations instead of silently rescaling anatomy.
    if n_in < 10 or ratio < 0.28:
        raise StitchError(f"Low registration confidence ({n_in} inliers; {ratio:.0%}).")
    if not 0.98 <= scale <= 1.02:
        raise StitchError(f"Estimated scale change {scale:.4f} is outside ±2%; stitching refused.")
    if abs(rotation) > 3.0:
        raise StitchError(f"Estimated rotation {rotation:.2f}° exceeds 3°; review acquisition geometry.")
    return affine, {"matches": len(good), "inliers": n_in, "inlier_ratio": ratio,
                    "scale": scale, "rotation_deg": rotation,
                    "translation_px": [tx, ty],
                    "confidence": min(1.0, ratio * min(n_in / 35.0, 1.0))}


def stitch_exposures(images, pixel_spacings=None):
    """Stitch 2 or 3 RGB/grayscale exposures in supplied proximal-to-distal order.

    Returns (RGB panorama, metadata). Pixel spacing is preserved only when all
    supplied values agree within 1%; otherwise an explicit calibration warning
    is returned and no combined spacing is asserted.
    """
    if not 2 <= len(images) <= 3:
        raise StitchError("Select exactly 2 or 3 overlapping exposures.")
    arrays = [np.asarray(im) for im in images]
    if pixel_spacings:
        known = [s for s in pixel_spacings if s is not None]
        if len(known) != len(images):
            spacing_ok = False
        else:
            flat = [np.asarray(s, dtype=float).reshape(-1) for s in known]
            spacing_ok = all(len(x) == len(flat[0]) and np.allclose(x, flat[0], rtol=0.01, atol=1e-6) for x in flat[1:])
    else:
        spacing_ok = False
    panorama = arrays[0].copy()
    reports = []
    for index, moving in enumerate(arrays[1:], start=2):
        affine, report = _register(panorama, moving)
        h1, w1 = panorama.shape[:2]
        h2, w2 = moving.shape[:2]
        corners1 = np.float32([[0,0],[w1,0],[w1,h1],[0,h1]]).reshape(-1,1,2)
        corners2 = cv2.transform(np.float32([[0,0],[w2,0],[w2,h2],[0,h2]]).reshape(-1,1,2), affine)
        allc = np.concatenate([corners1, corners2], axis=0).reshape(-1,2)
        minx, miny = np.floor(allc.min(axis=0)).astype(int)
        maxx, maxy = np.ceil(allc.max(axis=0)).astype(int)
        width, height = int(maxx-minx), int(maxy-miny)
        if width <= 0 or height <= 0 or width*height > 500_000_000:
            raise StitchError("Computed panorama bounds are invalid or too large.")
        offset = np.array([[1,0,-minx],[0,1,-miny]], dtype=np.float64)
        t1 = offset
        offset_h = np.vstack([offset, [0.0, 0.0, 1.0]])
        affine_h = np.vstack([affine, [0.0, 0.0, 1.0]])
        t2 = (offset_h @ affine_h)[:2, :]
        canvas1 = cv2.warpAffine(panorama, t1, (width,height))
        canvas2 = cv2.warpAffine(moving, t2, (width,height))
        mask1 = cv2.warpAffine(np.ones((h1,w1),np.uint8), t1, (width,height)) > 0
        mask2 = cv2.warpAffine(np.ones((h2,w2),np.uint8), t2, (width,height)) > 0
        overlap = mask1 & mask2
        overlap_fraction = float(overlap.sum() / max(min(mask1.sum(), mask2.sum()), 1))
        if overlap_fraction < 0.05 or overlap_fraction > 0.85:
            raise StitchError(f"Exposure {index}: overlap fraction {overlap_fraction:.1%} is implausible; check image order/overlap.")
        # Feather blend only within overlap; geometry is not locally warped.
        dist1 = cv2.distanceTransform(mask1.astype(np.uint8), cv2.DIST_L2, 3).astype(np.float32)
        dist2 = cv2.distanceTransform(mask2.astype(np.uint8), cv2.DIST_L2, 3).astype(np.float32)
        weights = dist1 + dist2 + 1e-6
        if panorama.ndim == 2:
            blended = (canvas1.astype(np.float32)*dist1 + canvas2.astype(np.float32)*dist2)/weights
            out = np.where(mask1 & mask2, blended, np.where(mask1, canvas1, canvas2))
        else:
            w1a, w2a = dist1[...,None], dist2[...,None]
            blended = (canvas1.astype(np.float32)*w1a + canvas2.astype(np.float32)*w2a)/weights[...,None]
            out = np.where((mask1 & mask2)[...,None], blended,
                           np.where(mask1[...,None], canvas1, canvas2))
        panorama = np.clip(out, 0, 255).astype(np.uint8)
        report.update({"exposure": index, "overlap_fraction": overlap_fraction})
        reports.append(report)
    metadata = {"exposure_count": len(images), "pairwise": reports,
                "overall_confidence": min(r["confidence"] for r in reports),
                "pixel_spacing_preserved": bool(spacing_ok),
                "calibration_warning": None if spacing_ok else
                    "Input PixelSpacing is missing or inconsistent; verify calibration before physical measurements."}
    if spacing_ok:
        metadata["pixel_spacing"] = pixel_spacings[0]
    return panorama, metadata
