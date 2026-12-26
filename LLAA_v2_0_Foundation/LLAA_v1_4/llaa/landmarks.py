"""Landmark and line-placement definitions for bilateral long-leg alignment."""

# Each line is drawn with one click-and-drag gesture. Its endpoint keys remain
# independent so either endpoint can subsequently be moved.
LANDMARKS = {
    side: [
        ("hip", "Femoral head centre", "point"),
        ("femoral_knee", "Femoral knee centre (intercondylar notch)", "point"),
        ("tibial_knee", "Tibial knee centre (interspinous groove)", "point"),
        ("ankle", "Ankle centre (talus / tibial plafond)", "point"),
        ("femur_shaft_axis", "Femoral shaft axis — draw proximal to distal", "line"),
        ("tibia_shaft_axis", "Tibial shaft axis — draw proximal to distal", "line"),
        ("distal_femur_joint_line", "Distal femoral joint line — draw medial to lateral", "line"),
        ("proximal_tibia_joint_line", "Proximal tibial joint line — draw medial to lateral", "line"),
    ]
    for side in ("Right", "Left")
}

LINE_ENDPOINTS = {
    "femur_shaft_axis": ("femur_shaft_prox", "femur_shaft_dist"),
    "tibia_shaft_axis": ("tibia_shaft_prox", "tibia_shaft_dist"),
    "distal_femur_joint_line": ("df_med", "df_lat"),
    "proximal_tibia_joint_line": ("tp_med", "tp_lat"),
}

LINE_LABELS = {
    "femur_shaft_axis": "Femoral anatomical axis",
    "tibia_shaft_axis": "Tibial anatomical axis",
    "distal_femur_joint_line": "Distal femoral joint line",
    "proximal_tibia_joint_line": "Proximal tibial joint line",
}
