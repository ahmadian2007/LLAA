"""Lower-limb alignment geometry using explicit anatomical orientation.

Image coordinates are converted to physical x/y coordinates before angles are
calculated when calibration is available. The semantic direction of each
landmark pair is defined in landmarks.py: shaft axes proximal->distal and
joint lines medial->lateral.
"""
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


def _unit(vector):
    vector = np.asarray(vector, dtype=float)
    length = float(np.linalg.norm(vector))
    if length < 1e-10:
        return None
    return vector / length


def _wrap_degrees(angle):
    """Wrap an angle to [-180, 180)."""
    return (float(angle) + 180.0) % 360.0 - 180.0


def _signed_vector_angle(a, b):
    """Signed shortest angle from vector a to b in image coordinates."""
    ua, ub = _unit(a), _unit(b)
    if ua is None or ub is None:
        return None
    cross = float(ua[0] * ub[1] - ua[1] * ub[0])
    dot = float(np.clip(np.dot(ua, ub), -1.0, 1.0))
    return math.degrees(math.atan2(cross, dot))


def vec_angle(a, b):
    """Unsigned included angle between two vectors (0-180 degrees)."""
    signed = _signed_vector_angle(a, b)
    return None if signed is None else abs(signed)


def line_angle(p1, p2, q1, q2):
    """Acute, unoriented angle between two infinite lines (0-90 degrees)."""
    angle = vec_angle(np.asarray(p2, float) - p1,
                      np.asarray(q2, float) - q1)
    return None if angle is None else min(angle, 180.0 - angle)


def _line_vector(points, first, second):
    if first not in points or second not in points:
        return None
    return np.asarray(points[second], float) - np.asarray(points[first], float)


def _lateral_joint_angle(axis_proximal_ray, joint_medial_to_lateral, side):
    """Lateral angle between a proximal-directed limb axis and joint line.

    The side normalization makes the same clinical lateral sector positive on
    both limbs, despite mirrored medial-to-lateral directions in the image.
    """
    side_factor = -1.0 if str(side).lower() == "right" else 1.0
    signed = _signed_vector_angle(axis_proximal_ray, joint_medial_to_lateral)
    if signed is None:
        return None
    return (side_factor * signed) % 360.0

def _medial_joint_angle(axis_distal_ray, joint_lateral_to_medial, side):
    """Medial angle between a distal-directed tibial axis and joint line."""
    side_factor = -1.0 if str(side).lower() == "right" else 1.0
    signed = _signed_vector_angle(axis_distal_ray, joint_lateral_to_medial)
    if signed is None:
        return None
    return (side_factor * signed) % 360.0


def _angle_between_lines(points, a, b, c, d):
    va = _line_vector(points, a, b)
    vb = _line_vector(points, c, d)
    if va is None or vb is None:
        return None
    return line_angle((0, 0), va, (0, 0), vb)


def _length(points, a, b):
    if a not in points or b not in points:
        return None
    return float(np.linalg.norm(points[a] - points[b]))


def _signed_mad(physical, spacing):
    """Perpendicular MAD from the Mikulicz line to tibial joint-line center.

    Positive means the mechanical axis lies medial to the center of the
    proximal tibial joint line; negative means lateral. Physical calibration
    and the actual proximal tibial joint-line endpoints are required.
    """
    required = ("hip", "ankle", "tp_med", "tp_lat")
    if not all(k in physical for k in required) or spacing is None:
        return None
    medial, lateral = physical["tp_med"], physical["tp_lat"]
    lateral_vec = lateral - medial
    medial_unit = _unit(-lateral_vec)
    if medial_unit is None:
        return None
    joint_center = (medial + lateral) / 2.0
    hip, ankle = physical["hip"], physical["ankle"]
    axis = ankle - hip
    denom = float(np.dot(axis, axis))
    if denom < 1e-10:
        return None
    t = float(np.dot(joint_center - hip, axis) / denom)
    axis_point = hip + t * axis
    return float(np.dot(axis_point - joint_center, medial_unit))


def calculate_side(p, scale=None, side="Right"):
    """Calculate conventional lower-limb angles for one explicitly identified side.

    Signed conventions:
      * Mechanical_TFA_deviation_deg: positive varus, negative valgus.
      * JLCA_signed_deg: positive medial convergence, negative lateral convergence.
      * MAD_signed_mm: positive medial, negative lateral.
    """
    spacing = _spacing(scale)
    physical = _physical_points(p, scale)
    out = {}
    femur_axis = ("femur_shaft_prox", "femur_shaft_dist")
    tibia_axis = ("tibia_shaft_prox", "tibia_shaft_dist")
    df_line = ("df_med", "df_lat")
    tp_line = ("tp_med", "tp_lat")
    side_factor = -1.0 if str(side).lower() == "right" else 1.0

    fem_mech = all(k in physical for k in ("hip", "femoral_knee"))
    tib_mech = all(k in physical for k in ("tibial_knee", "ankle"))

    # HKA: compare the proximal femoral ray with the distal tibial ray.
    # Their origins remain the separately defined femoral and tibial knee centres.
    if fem_mech and tib_mech:
        fem_proximal = physical["hip"] - physical["femoral_knee"]
        tib_distal = physical["ankle"] - physical["tibial_knee"]
        included = vec_angle(fem_proximal, tib_distal)
        signed = _signed_vector_angle(fem_proximal, tib_distal)
        deviation = None if signed is None else side_factor * _wrap_degrees(signed - 180.0)
        out["HKA_included_angle_deg"] = included
        out["Mechanical_TFA_deviation_deg"] = deviation
        out["Mechanical_alignment"] = (
            "varus" if deviation is not None and deviation > 0.05 else
            "valgus" if deviation is not None and deviation < -0.05 else
            "neutral" if deviation is not None else None
        )
    else:
        out["HKA_included_angle_deg"] = None
        out["Mechanical_TFA_deviation_deg"] = None
        out["Mechanical_alignment"] = None

    df_vec = _line_vector(physical, *df_line)
    tp_vec = _line_vector(physical, *tp_line)
    fem_mech_prox = (physical["hip"] - physical["femoral_knee"]) if fem_mech else None
    tib_mech_dist = (physical["ankle"] - physical["tibial_knee"]) if tib_mech else None
    fem_anat_prox = (physical["femur_shaft_prox"] - physical["femur_shaft_dist"]
                     if all(k in physical for k in femur_axis) else None)
    tib_anat_dist = (physical["tibia_shaft_dist"] - physical["tibia_shaft_prox"]
                     if all(k in physical for k in tibia_axis) else None)

    out["mLDFA_deg"] = (_lateral_joint_angle(fem_mech_prox, df_vec, side)
                        if fem_mech_prox is not None and df_vec is not None else None)
    tp_medial_ray = _line_vector(physical, "tp_lat", "tp_med")
    out["mMPTA_deg"] = (_medial_joint_angle(tib_mech_dist, tp_medial_ray, side)
                        if tib_mech_dist is not None and tp_medial_ray is not None else None)
    out["aLDFA_deg"] = (_lateral_joint_angle(fem_anat_prox, df_vec, side)
                        if fem_anat_prox is not None and df_vec is not None else None)
    out["aMPTA_deg"] = (_medial_joint_angle(tib_anat_dist, tp_medial_ray, side)
                        if tib_anat_dist is not None and tp_medial_ray is not None else None)

    # Joint-line convergence is signed by the change in separation from medial
    # to lateral. Positive means the joint lines converge medially.
    if df_vec is not None and tp_vec is not None:
        jlca = _signed_vector_angle(df_vec, tp_vec)
        out["JLCA_signed_deg"] = None if jlca is None else side_factor * jlca
        out["JLCA_unsigned_deg"] = None if jlca is None else abs(jlca)
        out["JLCA_direction"] = (
            "medial convergence" if out["JLCA_signed_deg"] is not None and out["JLCA_signed_deg"] > 0.05 else
            "lateral convergence" if out["JLCA_signed_deg"] is not None and out["JLCA_signed_deg"] < -0.05 else
            "parallel / negligible" if out["JLCA_signed_deg"] is not None else None
        )
    else:
        out["JLCA_signed_deg"] = None
        out["JLCA_unsigned_deg"] = None
        out["JLCA_direction"] = None

    if fem_anat_prox is not None and tib_anat_dist is not None:
        acute = line_angle((0, 0), fem_anat_prox, (0, 0), tib_anat_dist)
        out["aTFA_lateral_deg"] = None if acute is None else 180.0 - acute
    else:
        out["aTFA_lateral_deg"] = None

    if fem_anat_prox is not None and fem_mech_prox is not None:
        out["aMFA_deg"] = vec_angle(fem_anat_prox, fem_mech_prox)
    else:
        out["aMFA_deg"] = None

    out["MAD_signed_mm"] = _signed_mad(physical, spacing)
    out["Femoral_length_mm"] = _length(physical, "hip", "femoral_knee") if fem_mech and spacing else None
    out["Tibial_length_mm"] = _length(physical, "tibial_knee", "ankle") if tib_mech and spacing else None

    required = ("hip", "femoral_knee", "tibial_knee", "ankle", *femur_axis,
                *tibia_axis, *df_line, *tp_line)
    out["missing_landmarks"] = [k for k in required if k not in p]
    out["MAD_note"] = (
        "MAD is the perpendicular distance from the hip-to-ankle mechanical axis to the " 
        "center of the proximal tibial joint line; positive = medial, negative = lateral. " 
        "Requires physical calibration. "
        "Mechanical TFA sign: positive = varus; negative = valgus. JLCA sign: positive = "
        "medial convergence; negative = lateral convergence."
    )
    out["angle_convention_note"] = (
        "mLDFA/aLDFA are lateral angles using proximal-directed femoral axes and "
        "medial-to-lateral joint-line endpoints. mMPTA/aMPTA are medial angles using "
        "distal-directed tibial axes and lateral-to-medial joint-line endpoints. Verify "
        "landmark endpoint semantics."
    )
    return out


def calculate_all(points, scale=None):
    return {s: calculate_side(points.get(s, {}), scale, side=s)
            for s in ("Right", "Left")}
