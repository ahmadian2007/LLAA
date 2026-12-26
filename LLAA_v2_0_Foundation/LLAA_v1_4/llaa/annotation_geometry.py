"""Shared geometry and collision-aware placement for angle annotations.

The interactive canvas and exported raster use these same anatomical anchors,
rays and labels so the displayed arc is tied to the reported measurement.
"""
import math


def line_intersection(a, b, c, d):
    x1, y1 = a
    x2, y2 = b
    x3, y3 = c
    x4, y4 = d
    den = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
    if abs(den) < 1e-8:
        return None
    det1 = x1 * y2 - y1 * x2
    det2 = x3 * y4 - y3 * x4
    return (
        (det1 * (x3 - x4) - (x1 - x2) * det2) / den,
        (det1 * (y3 - y4) - (y1 - y2) * det2) / den,
    )


def angle_annotation_specs(points, values, side):
    """Return anatomically anchored angle callouts for one limb."""
    p = points
    specs = []

    def add(key, line1, line2, ray1, ray2, label=None, radius=34):
        required = (*line1, *line2, ray1, ray2)
        if not all(name in p for name in required):
            return
        vertex = line_intersection(p[line1[0]], p[line1[1]],
                                   p[line2[0]], p[line2[1]])
        value = values.get(key)
        if vertex is None or value is None:
            return
        specs.append({
            "key": key, "vertex": vertex, "ray1": p[ray1], "ray2": p[ray2],
            "label": label or f"{key.replace('_deg', '')}: {value:.1f}°",
            "value": value, "radius": radius,
        })

    # Joint-level angle is deliberately placed at the medial joint-line ends,
    # matching the conventional JLCA presentation and the LLAA requirement.
    if all(k in p for k in ("df_med", "df_lat", "tp_med", "tp_lat")):
        value = values.get("JLCA_signed_deg")
        if value is not None:
            vertex = ((p["df_med"][0] + p["tp_med"][0]) / 2.0,
                      (p["df_med"][1] + p["tp_med"][1]) / 2.0)
            dfv = (p["df_lat"][0] - p["df_med"][0],
                   p["df_lat"][1] - p["df_med"][1])
            tpv = (p["tp_lat"][0] - p["tp_med"][0],
                   p["tp_lat"][1] - p["tp_med"][1])
            ray1 = (vertex[0] + dfv[0], vertex[1] + dfv[1])
            ray2 = (vertex[0] + tpv[0], vertex[1] + tpv[1])
            direction = values.get("JLCA_direction") or ""
            specs.append({
                "key": "JLCA_signed_deg", "vertex": vertex,
                "ray1": ray1, "ray2": ray2,
                "label": f"JLCA: {abs(value):.1f}° {direction}",
                "value": value, "radius": 27,
            })

    add("mLDFA_deg", ("hip", "femoral_knee"), ("df_med", "df_lat"),
        "hip", "df_lat", radius=36)
    add("aLDFA_deg", ("femur_shaft_prox", "femur_shaft_dist"),
        ("df_med", "df_lat"), "femur_shaft_prox", "df_lat", radius=43)
    add("mMPTA_deg", ("tibial_knee", "ankle"), ("tp_med", "tp_lat"),
        "ankle", "tp_med", radius=36)
    add("aMPTA_deg", ("tibia_shaft_prox", "tibia_shaft_dist"),
        ("tp_med", "tp_lat"), "tibia_shaft_dist", "tp_med", radius=43)
    # aMFA is displayed close to the distal femur, but the rays are translated
    # from their true origins so their directions exactly match the calculation.
    if all(k in p for k in ("femur_shaft_prox", "femur_shaft_dist",
                            "hip", "femoral_knee")):
        value = values.get("aMFA_deg")
        if value is not None:
            vertex = p["femoral_knee"]
            specs.append({
                "key": "aMFA_deg", "vertex": vertex,
                "ray1": (vertex[0] + p["femur_shaft_prox"][0] - p["femur_shaft_dist"][0],
                         vertex[1] + p["femur_shaft_prox"][1] - p["femur_shaft_dist"][1]),
                "ray2": p["hip"], "label": f"aMFA: {value:.1f}°",
                "value": value, "radius": 32,
            })

    # aTFA is the lateral (supplementary) angle: proximal femoral ray and
    # distal tibial ray, translated to the knee region for a local annotation.
    if all(k in p for k in ("femur_shaft_prox", "femur_shaft_dist",
                            "tibia_shaft_prox", "tibia_shaft_dist")):
        value = values.get("aTFA_lateral_deg")
        if value is not None:
            vertex = ((p["femur_shaft_dist"][0] + p["tibia_shaft_prox"][0]) / 2.0,
                      (p["femur_shaft_dist"][1] + p["tibia_shaft_prox"][1]) / 2.0)
            specs.append({
                "key": "aTFA_lateral_deg", "vertex": vertex,
                "ray1": (vertex[0] + p["femur_shaft_prox"][0] - p["femur_shaft_dist"][0],
                         vertex[1] + p["femur_shaft_prox"][1] - p["femur_shaft_dist"][1]),
                "ray2": (vertex[0] + p["tibia_shaft_dist"][0] - p["tibia_shaft_prox"][0],
                         vertex[1] + p["tibia_shaft_dist"][1] - p["tibia_shaft_prox"][1]),
                "label": f"aTFA: {value:.1f}°", "value": value, "radius": 48,
            })

    # Mechanical HKA is shown at the knee region using the two clinically
    # distinct knee centres. The arc is the included angle; the label also
    # reports its signed deviation (positive varus, negative valgus).
    if all(k in p for k in ("hip", "femoral_knee", "tibial_knee", "ankle")):
        deviation = values.get("Mechanical_TFA_deviation_deg")
        included = values.get("HKA_included_angle_deg")
        if deviation is not None and included is not None:
            vertex = ((p["femoral_knee"][0] + p["tibial_knee"][0]) / 2.0,
                      (p["femoral_knee"][1] + p["tibial_knee"][1]) / 2.0)
            direction = "varus" if deviation > 0.05 else "valgus" if deviation < -0.05 else "neutral"
            specs.append({
                "key": "Mechanical_TFA_deviation_deg", "vertex": vertex,
                "ray1": (vertex[0] + p["hip"][0] - p["femoral_knee"][0],
                         vertex[1] + p["hip"][1] - p["femoral_knee"][1]),
                "ray2": (vertex[0] + p["ankle"][0] - p["tibial_knee"][0],
                         vertex[1] + p["ankle"][1] - p["tibial_knee"][1]),
                "label": f"HKA: {included:.1f}° ({abs(deviation):.1f}° {direction})",
                "value": included, "radius": 52,
            })
    return specs


def _overlap_area(a, b):
    left = max(a[0], b[0])
    top = max(a[1], b[1])
    right = min(a[2], b[2])
    bottom = min(a[3], b[3])
    return max(0.0, right - left) * max(0.0, bottom - top)


def place_label(anchor, width, height, occupied=(), bounds=None, preferred_angle=0.0):
    """Choose a label rectangle that avoids existing labels where possible.

    Rectangles are (left, top, right, bottom). Bounds use the same format.
    A small clearance is included to avoid labels touching one another.
    """
    directions = [preferred_angle]
    for offset in (math.pi / 4, -math.pi / 4, math.pi / 2, -math.pi / 2,
                   math.pi, 3 * math.pi / 4, -3 * math.pi / 4):
        directions.append(preferred_angle + offset)
    best = None
    best_score = float("inf")
    for distance in (58.0, 82.0, 108.0, 138.0, 172.0):
        for angle in directions:
            cx = anchor[0] + distance * math.cos(angle)
            cy = anchor[1] + distance * math.sin(angle)
            rect = (cx - width / 2, cy - height / 2,
                    cx + width / 2, cy + height / 2)
            padded = (rect[0]-4, rect[1]-4, rect[2]+4, rect[3]+4)
            score = sum(_overlap_area(padded, other) for other in occupied)
            if bounds is not None:
                l, t, r, b = bounds
                overflow = (max(0.0, l - rect[0]) + max(0.0, rect[2] - r) +
                            max(0.0, t - rect[1]) + max(0.0, rect[3] - b))
                score += overflow * (width + height + 100.0)
            # Favor close labels and penalize even small collisions strongly.
            score += distance * 0.02
            if score < best_score:
                best, best_score = rect, score
            if score <= distance * 0.02 + 1e-6:
                return rect
    return best
