"""Anatomical consistency checks for ETRO Faster R-CNN ROI candidates.

The upstream detector returns class-wise detections ordered by confidence; its
reference filter simply takes the first two boxes per class. LLAA retains more
candidates and selects a bilateral set only when the four regions are in
plausible proximal-to-distal order. This is a conservative QC gate, not a
replacement detector or a clinically validated anatomical classifier.
"""
from __future__ import annotations

from itertools import product
from math import isfinite, log


REGIONS = ("hip", "diaphysis", "knee", "ankle")


class ROISelectionError(ValueError):
    """ROI selection failure carrying complete detector candidate diagnostics."""

    def __init__(self, message: str, diagnostics: dict):
        super().__init__(message)
        self.diagnostics = diagnostics


def select_bilateral_rois(
    candidates: dict[str, list[tuple[float, tuple[float, float, float, float]]]],
    *,
    image_width: int,
    image_height: int,
    max_candidates_per_side: int = 12,
) -> tuple[dict[str, dict[str, tuple[float, float, float, float]]], dict]:
    """Select high-scoring left/right ROI sets satisfying anatomical order.

    Candidate boxes use source-image xyxy pixels. Image-left/right are strictly
    image-coordinate sides, not patient laterality. If no valid bilateral
    combination exists, fail closed and return diagnostics in the exception.
    """
    if image_width <= 0 or image_height <= 0:
        raise ValueError("Invalid source image dimensions.")

    side_options: dict[str, list[tuple[float, dict[str, tuple[float, float, float, float]]]]] = {}
    diagnostics: dict = {
        "candidate_counts": {}, "candidate_boxes": {}, "selected": {}, "rejections": [],
        "selection_policy": "bilateral_joint_anatomical_order",
    }

    for side, is_left in (("image_left", True), ("image_right", False)):
        pools = {}
        for region in REGIONS:
            raw = candidates.get(region, [])
            valid = []
            for score, box in raw:
                x1, y1, x2, y2 = map(float, box)
                cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
                if not all(isfinite(v) for v in (score, x1, y1, x2, y2)):
                    continue
                if not (0 <= x1 < x2 <= image_width and 0 <= y1 < y2 <= image_height):
                    continue
                if (x2 - x1) < image_width * 0.015 or (y2 - y1) < image_height * 0.005:
                    continue
                if (cx < image_width / 2.0) != is_left:
                    continue
                valid.append((float(score), (x1, y1, x2, y2)))
            valid.sort(key=lambda item: item[0], reverse=True)
            pools[region] = valid[:max_candidates_per_side]
            diagnostics["candidate_counts"][f"{side}.{region}"] = len(valid)
            diagnostics["candidate_boxes"][f"{side}.{region}"] = [
                {
                    "score": round(score, 6),
                    "xyxy_source_pixels": [round(v, 2) for v in box],
                    "center_xy": [
                        round((box[0] + box[2]) / 2.0, 2),
                        round((box[1] + box[3]) / 2.0, 2),
                    ],
                }
                for score, box in valid
            ]

        if any(not pools[region] for region in REGIONS):
            side_options[side] = []
            diagnostics["rejections"].append(f"{side}: missing one or more region candidates on its image half")
            continue

        combinations = []
        for items in product(*(pools[r] for r in REGIONS)):
            chosen = {region: items[i][1] for i, region in enumerate(REGIONS)}
            centers = {
                region: (box[1] + box[3]) / 2.0
                for region, box in chosen.items()
            }
            # The diaphysis ROI should lie between the proximal hip and knee
            # regions; knee and ankle must be distinctly distal to the hip.
            if not (centers["hip"] < centers["diaphysis"] < centers["knee"] < centers["ankle"]):
                continue
            if centers["knee"] - centers["hip"] < image_height * 0.06:
                continue
            if centers["ankle"] - centers["knee"] < image_height * 0.06:
                continue
            score = sum(log(max(items[i][0], 1e-8)) for i in range(len(REGIONS)))
            combinations.append((score, chosen))
        combinations.sort(key=lambda item: item[0], reverse=True)
        side_options[side] = combinations[:32]
        if not combinations:
            diagnostics["rejections"].append(
                f"{side}: no candidate combination satisfies hip < diaphysis < knee < ankle"
            )

    if not side_options["image_left"] or not side_options["image_right"]:
        raise ROISelectionError(
            "No anatomically ordered bilateral ROI set.", diagnostics
        )

    paired = []
    for left_score, left in side_options["image_left"]:
        for right_score, right in side_options["image_right"]:
            separated = True
            for region in REGIONS:
                lx = (left[region][0] + left[region][2]) / 2.0
                rx = (right[region][0] + right[region][2]) / 2.0
                if rx - lx < image_width * 0.10:
                    separated = False
                    break
            if separated:
                paired.append((left_score + right_score, left, right))
    if not paired:
        raise ROISelectionError(
            "No laterally separated bilateral ROI pair.", diagnostics
        )

    paired.sort(key=lambda item: item[0], reverse=True)
    _, left, right = paired[0]
    selected = {"image_left": left, "image_right": right}
    diagnostics["selected"] = {
        side: {
            region: {
                "xyxy": [round(v, 2) for v in box],
                "center_y": round((box[1] + box[3]) / 2.0, 2),
                "center_x": round((box[0] + box[2]) / 2.0, 2),
                "width": round(box[2] - box[0], 2),
                "height": round(box[3] - box[1], 2),
            }
            for region, box in selected[side].items()
        }
        for side in selected
    }
    diagnostics["valid_bilateral_combinations"] = len(paired)
    return selected, diagnostics
