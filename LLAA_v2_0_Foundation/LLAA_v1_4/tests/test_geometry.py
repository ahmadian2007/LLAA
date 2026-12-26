import unittest
from llaa.geometry import calculate_side, calculate_all


def normal_points(side="Right"):
    # In a standard AP view, medial-to-lateral runs toward image-left for
    # the patient's right limb and image-right for the left limb.
    medial_x, lateral_x = ((20, -20) if side == "Right" else (-20, 20))
    return {
        "hip": (0, 0),
        "femoral_knee": (0, 100),
        "tibial_knee": (0, 102),
        "ankle": (0, 200),
        "femur_shaft_prox": (0, 0),
        "femur_shaft_dist": (0, 100),
        "tibia_shaft_prox": (0, 102),
        "tibia_shaft_dist": (0, 200),
        "df_med": (medial_x, 100),
        "df_lat": (lateral_x, 100),
        "tp_med": (medial_x, 102),
        "tp_lat": (lateral_x, 102),
    }


class GeometryTests(unittest.TestCase):
    def test_neutral_alignment_both_sides(self):
        for side in ("Right", "Left"):
            with self.subTest(side=side):
                result = calculate_side(normal_points(side), 0.5, side=side)
                self.assertAlmostEqual(result["HKA_included_angle_deg"], 180.0)
                self.assertAlmostEqual(result["Mechanical_TFA_deviation_deg"], 0.0)
                self.assertAlmostEqual(result["mLDFA_deg"], 90.0)
                self.assertAlmostEqual(result["mMPTA_deg"], 90.0)
                self.assertAlmostEqual(result["aLDFA_deg"], 90.0)
                self.assertAlmostEqual(result["aMPTA_deg"], 90.0)
                self.assertAlmostEqual(result["JLCA_signed_deg"], 0.0)
                self.assertEqual(result["missing_landmarks"], [])

    def test_article_physiological_reference_geometry_both_sides(self):
        # Approximate the article's physiological pattern:
        # mLDFA 87°, aLDFA 81°, mMPTA 87°, aMPTA 87°,
        # aMFA 6°, aTFA 174°, and a straight mechanical HKA.
        for side in ("Right", "Left"):
            lateral = -1 if side == "Right" else 1
            p = normal_points(side)
            p["hip"] = (lateral * 5.23, 0.14)
            p["femur_shaft_prox"] = (lateral * 15.64, 1.23)
            p["femur_shaft_dist"] = (0, 100)
            p["ankle"] = (-lateral * 5.136, 200)
            p["tibia_shaft_prox"] = (0, 102)
            p["tibia_shaft_dist"] = (-lateral * 5.136, 200)
            result = calculate_side(p, 1, side)
            with self.subTest(side=side):
                self.assertAlmostEqual(result["mLDFA_deg"], 87.0, delta=0.2)
                self.assertAlmostEqual(result["aLDFA_deg"], 81.0, delta=0.2)
                self.assertAlmostEqual(result["mMPTA_deg"], 87.0, delta=0.2)
                self.assertAlmostEqual(result["aMPTA_deg"], 87.0, delta=0.2)
                self.assertAlmostEqual(result["aMFA_deg"], 6.0, delta=0.2)
                self.assertAlmostEqual(result["aTFA_lateral_deg"], 174.0, delta=0.2)
                self.assertAlmostEqual(result["HKA_included_angle_deg"], 180.0, delta=0.2)

    def test_varus_positive_and_valgus_negative_both_sides(self):
        for side in ("Right", "Left"):
            medial = 1 if side == "Right" else -1
            varus = normal_points(side)
            varus["ankle"] = (10 * medial, 200)
            varus["tibia_shaft_dist"] = (10 * medial, 200)
            valgus = normal_points(side)
            valgus["ankle"] = (-10 * medial, 200)
            valgus["tibia_shaft_dist"] = (-10 * medial, 200)
            with self.subTest(side=side, alignment="varus"):
                self.assertGreater(calculate_side(varus, 1, side)["Mechanical_TFA_deviation_deg"], 0)
            with self.subTest(side=side, alignment="valgus"):
                self.assertLess(calculate_side(valgus, 1, side)["Mechanical_TFA_deviation_deg"], 0)

    def test_femoral_varus_increases_mldfa_both_sides(self):
        for side in ("Right", "Left"):
            p = normal_points(side)
            medial = 1 if side == "Right" else -1
            p["hip"] = (10 * medial, 0)
            p["femur_shaft_prox"] = (10 * medial, 0)
            result = calculate_side(p, 1, side)
            self.assertGreater(result["mLDFA_deg"], 90.0)
            self.assertGreater(result["aLDFA_deg"], 90.0)

    def test_tibial_varus_decreases_mmpta_both_sides(self):
        for side in ("Right", "Left"):
            p = normal_points(side)
            medial = 1 if side == "Right" else -1
            p["ankle"] = (10 * medial, 200)
            p["tibia_shaft_dist"] = (10 * medial, 200)
            result = calculate_side(p, 1, side)
            self.assertLess(result["mMPTA_deg"], 90.0)
            self.assertLess(result["aMPTA_deg"], 90.0)

    def test_jlca_positive_for_medial_convergence_both_sides(self):
        for side in ("Right", "Left"):
            p = normal_points(side)
            medial = 1 if side == "Right" else -1
            lateral = -medial
            p["tp_med"] = (20 * medial, 102)
            p["tp_lat"] = (20 * lateral, 110)
            result = calculate_side(p, 1, side)
            self.assertGreater(result["JLCA_signed_deg"], 0)
            self.assertEqual(result["JLCA_direction"], "medial convergence")

    def test_missing_points_are_reported_without_crashing(self):
        result = calculate_side({"hip": (0, 0)})
        self.assertIn("femoral_knee", result["missing_landmarks"])
        self.assertIsNone(result["mLDFA_deg"])
        self.assertIsNone(result["MAD_signed_mm"])

    def test_scale_controls_physical_length(self):
        result = calculate_side(normal_points(), 0.5)
        self.assertAlmostEqual(result["Femoral_length_mm"], 50.0)
        self.assertAlmostEqual(result["Tibial_length_mm"], 49.0)

    def test_mad_positive_medial_and_negative_lateral_both_sides(self):
        for side in ("Right", "Left"):
            medial = 1 if side == "Right" else -1
            p_medial = normal_points(side)
            p_medial["hip"] = (5 * medial, 0)
            p_medial["ankle"] = (5 * medial, 200)
            self.assertAlmostEqual(calculate_side(p_medial, 1, side)["MAD_signed_mm"], 5.0)
            p_lateral = normal_points(side)
            p_lateral["hip"] = (-5 * medial, 0)
            p_lateral["ankle"] = (-5 * medial, 200)
            self.assertAlmostEqual(calculate_side(p_lateral, 1, side)["MAD_signed_mm"], -5.0)


    def test_mad_uses_tibial_joint_line_center_not_interspinous_groove(self):
        for side in ("Right", "Left"):
            medial = 1 if side == "Right" else -1
            p = normal_points(side)
            p["hip"] = (5 * medial, 0)
            p["ankle"] = (5 * medial, 200)
            p["tibial_knee"] = (40 * medial, 102)
            result = calculate_side(p, 1, side)
            self.assertAlmostEqual(result["MAD_signed_mm"], 5.0)

            # Moving the tibial joint-line center 2 mm medially reduces
            # the distance from the mechanical axis to that center to 3 mm.
            p["tp_med"] = (2 * medial, 102)
            p["tp_lat"] = (-2 * medial, 102)
            result = calculate_side(p, 1, side)
            self.assertAlmostEqual(result["MAD_signed_mm"], 3.0)

    def test_mad_withheld_without_calibration(self):
        result = calculate_side(normal_points(), None)
        self.assertIsNone(result["MAD_signed_mm"])

    def test_anisotropic_spacing_applied_to_lengths(self):
        p = normal_points()
        result = calculate_side(p, (0.5, 0.8))
        self.assertAlmostEqual(result["Femoral_length_mm"], 50.0)

    def test_calculate_all_passes_laterality(self):
        result = calculate_all({"Right": normal_points("Right"),
                                "Left": normal_points("Left")})
        self.assertAlmostEqual(result["Right"]["mLDFA_deg"], 90.0)
        self.assertAlmostEqual(result["Left"]["mLDFA_deg"], 90.0)


if __name__ == "__main__":
    unittest.main()
