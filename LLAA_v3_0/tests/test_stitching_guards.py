from llaa.stitching import _suspicious_duplicate_registration


def test_near_identity_full_overlap_is_rejected_as_duplicate_station():
    assert _suspicious_duplicate_registration(
        overlap_ratio=1.0, new_coverage_ratio=0.001,
        tx=1.0, ty=1.0, rotation_degrees=0.0002, scale=1.00001,
    )


def test_partial_overlap_with_new_coverage_is_not_duplicate():
    assert not _suspicious_duplicate_registration(
        overlap_ratio=0.65, new_coverage_ratio=0.35,
        tx=2.0, ty=1.0, rotation_degrees=0.001, scale=1.0,
    )


def test_large_new_coverage_prevents_duplicate_rejection():
    assert not _suspicious_duplicate_registration(
        overlap_ratio=0.99, new_coverage_ratio=0.08,
        tx=0.5, ty=0.5, rotation_degrees=0.0, scale=1.0,
    )
