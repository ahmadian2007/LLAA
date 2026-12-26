import unittest
from llaa.geometry import calculate_side


class GeometryTests(unittest.TestCase):
    def setUp(self):
        self.points = {
            "hip": (0, 0),
            "femoral_knee": (0, 100),
            "tibial_knee": (0, 102),
            "ankle": (0, 200),
            "femur_shaft_prox": (0, 0),
            "femur_shaft_dist": (0, 100),
            "tibia_shaft_prox": (0, 102),
            "tibia_shaft_dist": (0, 200),
            "df_med": (-20, 100),
            "df_lat": (20, 100),
            "tp_med": (-20, 102),
            "tp_lat": (20, 102),
        }

    def test_straight_limb(self):
        result = calculate_side(self.points, 0.5)
        self.assertAlmostEqual(result["HKA_included_angle_deg"], 180.0)
        self.assertAlmostEqual(result["Mechanical_TFA_deviation_deg"], 0.0)
        self.assertAlmostEqual(result["JLCA_unsigned_deg"], 0.0)
        self.assertEqual(result["missing_landmarks"], [])

    def test_missing_points_are_reported_without_crashing(self):
        result = calculate_side({"hip": (0, 0)})
        self.assertIn("femoral_knee", result["missing_landmarks"])
        self.assertIsNone(result["mLDFA_deg"])
        self.assertIsNone(result["MAD_signed_mm"])

    def test_scale_controls_physical_length(self):
        result = calculate_side(self.points, 0.5)
        self.assertAlmostEqual(result["Femoral_length_mm"], 50.0)
        self.assertAlmostEqual(result["Tibial_length_mm"], 49.0)

    def test_mad_positive_when_axis_is_medial(self):
        p = dict(self.points)
        p["hip"] = (-5, 0)
        p["ankle"] = (-5, 200)
        result = calculate_side(p, 1.0)
        self.assertAlmostEqual(result["MAD_signed_mm"], 5.0)
        self.assertNotIn("MAD_image_signed_px", result)

    def test_mad_negative_when_axis_is_lateral(self):
        p = dict(self.points)
        p["hip"] = (5, 0)
        p["ankle"] = (5, 200)
        result = calculate_side(p, 1.0)
        self.assertAlmostEqual(result["MAD_signed_mm"], -5.0)

    def test_mad_withheld_without_calibration(self):
        result = calculate_side(self.points, None)
        self.assertIsNone(result["MAD_signed_mm"])

    def test_anisotropic_spacing_applied_to_lengths(self):
        p = dict(self.points)
        p["femoral_knee"] = (0, 100)
        result = calculate_side(p, (0.5, 0.8))
        self.assertAlmostEqual(result["Femoral_length_mm"], 50.0)


if __name__ == "__main__":
    unittest.main()
