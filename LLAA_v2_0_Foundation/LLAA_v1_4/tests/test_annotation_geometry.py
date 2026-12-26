import unittest

from llaa.annotation_geometry import place_label


def overlap(a, b):
    return (max(a[0], b[0]) < min(a[2], b[2]) and
            max(a[1], b[1]) < min(a[3], b[3]))


class AnnotationLayoutTests(unittest.TestCase):
    def test_labels_are_placed_without_colliding(self):
        bounds = (0, 0, 1200, 1200)
        anchor = (600, 600)
        occupied = []
        for _ in range(8):
            rect = place_label(anchor, 150, 28, occupied, bounds, preferred_angle=0.4)
            self.assertIsNotNone(rect)
            self.assertTrue(all(not overlap(rect, other) for other in occupied))
            occupied.append(rect)

    def test_label_stays_within_image_bounds_when_space_exists(self):
        bounds = (0, 0, 1000, 1000)
        rect = place_label((500, 500), 180, 32, [], bounds)
        self.assertGreaterEqual(rect[0], bounds[0])
        self.assertGreaterEqual(rect[1], bounds[1])
        self.assertLessEqual(rect[2], bounds[2])
        self.assertLessEqual(rect[3], bounds[3])


if __name__ == "__main__":
    unittest.main()
