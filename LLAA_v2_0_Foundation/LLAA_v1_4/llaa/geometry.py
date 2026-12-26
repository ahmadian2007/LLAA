"""Lower-limb alignment geometry with physically calibrated signed MAD."""
import math
import numpy as np


def _spacing(scale):
    """Return (row_mm_per_px, column_mm_per_px), or None."""
    if scale is None:
        return None
    if isinstance(scale, (tuple, list, np.ndarray)):
        if len(scale) != 2:
            return None
        row, col = float(scale[0]), float(scale[1])
    else:
        row = col = float(scale)
    if row <= 0 or col <= 0:
        return None
    return row, col


def _physical_points(points, scale):
    spacing = _spacing(scale)
    if spacing is None:
        return {k: np.asarray(v, dtype=float) for k, v in points.items()}
    row, col = spacing
    return {k: np.asarray((v[0] * col, v[1] * row), dtype=float)
            for k, v in points.items()}


def vec_angle(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0 or nb == 0:
        return None
    return math.degrees(math.acos(float(np.clip(np.dot(a, b)/(na*nb), -1, 1))))


def line_angle(p1, p2, q1, q2):
    ang = vec_angle(np.asarray(p2, float)-p1, np.asarray(q2, float)-q1)
    return None if ang is None else min(ang, 180-ang)


def _angle_if(points, a, b, c, d):
    if all(k in points for k in (a, b, c, d)):
        return line_angle(points[a], points[b], points[c], points[d])
    return None


def _length(points, a, b):
    if a not in points or b not in points:
        return None
    return float(np.linalg.norm(points[a] - points[b]))


def _signed_mad(points, physical, spacing):
    """Positive medial, negative lateral; medial/lateral comes from drawn joint-line endpoints."""
    required = ("hip", "ankle", "tibial_knee")
    if not all(k in physical for k in required) or spacing is None:
        return None
    # Prefer the proximal tibial joint line, otherwise use the distal femoral line.
    if all(k in physical for k in ("tp_med", "tp_lat")):
        medial, lateral = physical["tp_med"], physical["tp_lat"]
    elif all(k in physical for k in ("df_med", "df_lat")):
        medial, lateral = physical["df_med"], physical["df_lat"]
    else:
        return None
    lateral_vec = lateral - medial
    norm = float(np.linalg.norm(lateral_vec))
    if norm < 1e-8:
        return None
    medial_unit = -lateral_vec / norm

    hip, ankle, knee = physical["hip"], physical["ankle"], physical["tibial_knee"]
    axis = ankle - hip
    denom = float(np.dot(axis, axis))
    if denom < 1e-10:
        return None
    # Orthogonal projection of tibial knee centre onto the whole-limb mechanical axis.
    t = float(np.dot(knee - hip, axis) / denom)
    axis_point = hip + t * axis
    # Positive if the mechanical axis lies medial to the knee centre.
    return float(np.dot(axis_point - knee, medial_unit))


def calculate_side(p, scale=None):
    spacing = _spacing(scale)
    physical = _physical_points(p, scale)
    out = {}
    femur_axis = ("femur_shaft_prox", "femur_shaft_dist")
    tibia_axis = ("tibia_shaft_prox", "tibia_shaft_dist")
    df_line = ("df_med", "df_lat")
    tp_line = ("tp_med", "tp_lat")

    fem_mech = ("hip", "femoral_knee") if all(k in physical for k in ("hip", "femoral_knee")) else None
    tib_mech = ("tibial_knee", "ankle") if all(k in physical for k in ("tibial_knee", "ankle")) else None

    if fem_mech and tib_mech:
        included = vec_angle(physical["hip"]-physical["femoral_knee"],
                             physical["ankle"]-physical["tibial_knee"])
        out["HKA_included_angle_deg"] = included
        out["Mechanical_TFA_deviation_deg"] = None if included is None else 180.0-included
    else:
        out["HKA_included_angle_deg"] = None
        out["Mechanical_TFA_deviation_deg"] = None

    out["mLDFA_deg"] = _angle_if(physical, "hip", "femoral_knee", *df_line) if fem_mech else None
    out["mMPTA_deg"] = _angle_if(physical, "tibial_knee", "ankle", *tp_line) if tib_mech else None
    out["aLDFA_deg"] = _angle_if(physical, *femur_axis, *df_line)
    out["aMPTA_deg"] = _angle_if(physical, *tibia_axis, *tp_line)
    out["JLCA_unsigned_deg"] = _angle_if(physical, *df_line, *tp_line)

    if all(k in physical for k in (*femur_axis, *tibia_axis)):
        acute = line_angle(physical[femur_axis[0]], physical[femur_axis[1]],
                           physical[tibia_axis[0]], physical[tibia_axis[1]])
        out["aTFA_lateral_deg"] = None if acute is None else 180.0-acute
    else:
        out["aTFA_lateral_deg"] = None

    out["aMFA_deg"] = (_angle_if(physical, *femur_axis, "hip", "femoral_knee")
                       if fem_mech else None)

    out["MAD_signed_mm"] = _signed_mad(p, physical, spacing)
    out["Femoral_length_mm"] = _length(physical, "hip", "femoral_knee") if fem_mech and spacing else None
    out["Tibial_length_mm"] = _length(physical, "tibial_knee", "ankle") if tib_mech and spacing else None

    required = ("hip", "femoral_knee", "tibial_knee", "ankle", *femur_axis, *tibia_axis, *df_line, *tp_line)
    out["missing_landmarks"] = [k for k in required if k not in p]
    out["MAD_note"] = (
        "MAD sign: positive = medial; negative = lateral. Direction is derived from the medial-to-lateral "
        "orientation of the drawn joint line. MAD is withheld without physical calibration and a valid "
        "joint-line orientation."
    )
    return out


def calculate_all(points, scale=None):
    return {s: calculate_side(points.get(s, {}), scale) for s in ("Right", "Left")}
