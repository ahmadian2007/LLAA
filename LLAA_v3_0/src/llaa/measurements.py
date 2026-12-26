"""Lower-limb alignment measurements; provisional results are explicitly labelled."""
from __future__ import annotations
import math
import numpy as np
from llaa.domain import CalibrationStatus, CoordinateFrame, Landmark, Measurement, ReviewStatus

CANONICAL_LANDMARKS = (
    "hip", "femoral_knee", "tibial_knee", "ankle", "femur_shaft_prox",
    "femur_shaft_dist", "tibia_shaft_prox", "tibia_shaft_dist",
    "df_med", "df_lat", "tp_med", "tp_lat",
)

def _p(points, key):
    value = points[key]
    if isinstance(value, Landmark):
        if value.status not in {ReviewStatus.ACCEPTED, ReviewStatus.EDITED}:
            raise ValueError(f"{key} is not accepted; review the AI suggestion first.")
        return np.array([value.x, value.y], dtype=float)
    return np.asarray(value, dtype=float)

def _unit(v):
    n = float(np.linalg.norm(v))
    if not np.isfinite(n) or n < 1e-9:
        raise ValueError("A required axis or joint-line segment has zero/invalid length.")
    return np.asarray(v, dtype=float) / n

def _signed_angle(a, b):
    a, b = _unit(a), _unit(b)
    return math.degrees(math.atan2(float(a[0]*b[1]-a[1]*b[0]),
                                   float(np.clip(np.dot(a,b),-1.0,1.0))))

def _acute_line_angle(a,b):
    v=abs(_signed_angle(a,b))
    return min(v,180.0-v)

def _sector_angle(axis_ray,joint_ray,side):
    value=((-1.0 if str(side).lower()=="right" else 1.0)*_signed_angle(axis_ray,joint_ray))%360.0
    return min(value,360.0-value)

def _length(a,b):
    return float(np.linalg.norm(np.asarray(a)-np.asarray(b)))

def _mad(points, medial_unit):
    hip,ankle=points["hip"],points["ankle"]
    center=(points["tp_med"]+points["tp_lat"])/2.0
    axis=ankle-hip
    denom=float(np.dot(axis,axis))
    if denom<1e-9: raise ValueError("Hip-to-ankle mechanical axis has zero length.")
    t=float(np.dot(center-hip,axis)/denom)
    return float(np.dot(hip+t*axis-center,medial_unit))

def calculate_side(points, spacing=None, side="Right", pixel_preview=False, calibration_verified=False):
    """Calculate angles from named landmarks. spacing is (row_mm, column_mm)."""
    required=("hip","femoral_knee","tibial_knee","ankle","femur_shaft_prox",
              "femur_shaft_dist","tibia_shaft_prox","tibia_shaft_dist",
              "df_med","df_lat","tp_med","tp_lat")
    missing=[k for k in required if k not in points]
    raw={k:(np.asarray(value.pixel_coordinates, dtype=float)
            if isinstance(value, Landmark) and value.pixel_coordinates is not None
            else _p(points, k))
         for k, value in points.items()}
    if spacing is not None:
        row_mm,col_mm=map(float,spacing)
        if not(np.isfinite(row_mm) and np.isfinite(col_mm) and row_mm>0 and col_mm>0):
            raise ValueError("PixelSpacing must contain two positive finite values.")
        p={k:np.array([v[0]*col_mm,v[1]*row_mm]) for k,v in raw.items()}
        corrected=True
    elif pixel_preview:
        p=raw
        corrected=False
    else:
        raise ValueError("No PixelSpacing: pixel aspect ratio is unknown.")
    out={"missing_landmarks":missing,"angle_geometry":"spacing_corrected" if corrected else "pixel_only_assumption"}
    if missing:
        out["blocked_reason"]="Missing landmarks: "+", ".join(missing)
        return out
    side_factor=-1.0 if str(side).lower()=="right" else 1.0
    fem_mech=p["hip"]-p["femoral_knee"]
    tib_mech=p["ankle"]-p["tibial_knee"]
    fem_anat=p["femur_shaft_prox"]-p["femur_shaft_dist"]
    tib_anat=p["tibia_shaft_dist"]-p["tibia_shaft_prox"]
    df_line=p["df_lat"]-p["df_med"]
    tp_line=p["tp_lat"]-p["tp_med"]
    hka_signed=((_signed_angle(fem_mech,tib_mech)-180.0+180.0)%360.0)-180.0
    out["HKA_included_angle_deg"]=abs(_signed_angle(fem_mech,tib_mech))
    out["Mechanical_TFA_deviation_deg"]=side_factor*hka_signed
    out["Mechanical_alignment"]=("varus" if out["Mechanical_TFA_deviation_deg"]>0.05 else
                                 "valgus" if out["Mechanical_TFA_deviation_deg"]< -0.05 else "neutral")
    out["mLDFA_deg"]=_sector_angle(fem_mech,df_line,side)
    out["aLDFA_deg"]=_sector_angle(fem_anat,df_line,side)
    out["mMPTA_deg"]=_sector_angle(tib_mech,-tp_line,side)
    out["aMPTA_deg"]=_sector_angle(tib_anat,-tp_line,side)
    jlca=_signed_angle(df_line,tp_line)
    out["JLCA_signed_deg"]=side_factor*jlca
    out["JLCA_unsigned_deg"]=abs(jlca)
    out["JLCA_direction"]=("medial convergence" if out["JLCA_signed_deg"]>0.05 else
                           "lateral convergence" if out["JLCA_signed_deg"]< -0.05 else "parallel / negligible")
    out["aTFA_lateral_deg"]=180.0-_acute_line_angle(fem_anat,tib_anat)
    out["aMFA_deg"]=abs(_signed_angle(fem_anat,fem_mech))
    distal_required=("dt_med","dt_lat","talar_dome_center")
    if all(k in p for k in distal_required):
        distal_axis=p["tibial_knee"]-p["talar_dome_center"]
        distal_joint_line=p["dt_lat"]-p["dt_med"]
        out["mLDTA_deg"]=_sector_angle(distal_axis,distal_joint_line,side)
        out["talar_to_ankle_center_offset"]=_length(p["talar_dome_center"],p["ankle"])
        if out["talar_to_ankle_center_offset"] > 5.0:
            out.setdefault("quality_flags",[]).append(
                "Talar dome centre differs from ankle centre by more than 5 coordinate units; review distal reference."
            )
    else:
        out["mLDTA_deg"]=None
        out["mLDTA_missing_landmarks"]=[k for k in distal_required if k not in p]
    out["MAD_signed"]=_mad(p,_unit(p["tp_med"]-p["tp_lat"]))
    out["MAD_unit"]="mm" if calibration_verified else ("unverified_spacing_units" if corrected else "pixels")
    df_center=(p["df_med"]+p["df_lat"])/2.0
    tp_center=(p["tp_med"]+p["tp_lat"])/2.0
    out["Femoral_mechanical_length"]=_length(p["hip"],p["femoral_knee"])
    out["Tibial_mechanical_length"]=_length(p["tibial_knee"],p["ankle"])
    out["Femoral_joint_to_joint_length"]=_length(p["hip"],df_center)
    out["Tibial_joint_to_joint_length"]=_length(tp_center,p["ankle"])
    out["Femoral_anatomical_length_projected"] = out["Femoral_joint_to_joint_length"]
    out["Tibial_anatomical_length_projected"] = out["Tibial_joint_to_joint_length"]
    out["length_unit"]="mm" if calibration_verified else ("unverified_spacing_units" if corrected else "pixels")
    out["conventions"]={"Mechanical_TFA_deviation":"positive varus; negative valgus",
        "JLCA_signed":"positive medial convergence; negative lateral convergence",
        "MAD_signed":"positive medial; negative lateral","laterality":str(side)}
    out["quality_flags"]=["Research preview only; not validated for clinical decisions.",
        "Confirm image-left/right corresponds to patient laterality before interpreting signed results."]
    if not corrected: out["quality_flags"].append("Pixel-space only: pixel aspect ratio unknown; angle values may be geometrically distorted.")
    return out

def calculate_mad(landmarks: dict[str,Landmark], calibration: CalibrationStatus) -> Measurement:
    required={"hip","ankle","tp_med","tp_lat"}
    if not required.issubset(landmarks): raise ValueError(f"MAD requires {sorted(required)}.")
    frames={landmarks[k].frame for k in required}
    if len(frames)!=1 or CoordinateFrame.MOSAIC in frames: raise ValueError("MAD requires one non-mosaic source-image frame.")
    if any(landmarks[k].status not in {ReviewStatus.ACCEPTED,ReviewStatus.EDITED} for k in required):
        raise ValueError("Unapproved AI suggestions cannot be used for measurements.")
    p={k:_p(landmarks,k) for k in required}
    value=_mad(p,_unit(p["tp_med"]-p["tp_lat"]))
    calibrated=calibration in {CalibrationStatus.VERIFIED_DICOM,CalibrationStatus.MANUAL_FIDUCIAL} and frames=={CoordinateFrame.CALIBRATED}
    return Measurement("MAD",value,"mm" if calibrated else "coordinate_units",
        "Signed perpendicular distance of hip-ankle mechanical axis from proximal tibial joint-line midpoint; positive medial.",
        calibration,False,[] if calibrated else ["Provisional only; not a calibrated millimetre result."])

def calculate_hka(landmarks: dict[str,Landmark], calibration: CalibrationStatus) -> Measurement:
    required={"hip","femoral_knee","tibial_knee","ankle"}
    if not required.issubset(landmarks): raise ValueError(f"HKA requires {sorted(required)}.")
    frames={landmarks[k].frame for k in required}
    if len(frames)!=1 or CoordinateFrame.MOSAIC in frames: raise ValueError("HKA requires one non-mosaic source-image frame.")
    if CoordinateFrame.PIXEL in frames:
        raise ValueError("Raw pixel HKA is blocked; use calculate_side with DICOM PixelSpacing to correct pixel aspect ratio.")
    if any(landmarks[k].status not in {ReviewStatus.ACCEPTED,ReviewStatus.EDITED} for k in required):
        raise ValueError("Unapproved AI suggestions cannot be used for measurements.")
    p={k:_p(landmarks,k) for k in required}
    value=abs(_signed_angle(p["hip"]-p["femoral_knee"],p["ankle"]-p["tibial_knee"]))
    calibrated=calibration in {CalibrationStatus.VERIFIED_DICOM,CalibrationStatus.MANUAL_FIDUCIAL} and frames=={CoordinateFrame.CALIBRATED}
    return Measurement("HKA_included_angle",value,"degrees",
        "Included angle between separate femoral and tibial mechanical axes.",
        calibration,False,[] if calibrated else ["Provisional coordinate-space angle; physical aspect ratio must be verified."])
