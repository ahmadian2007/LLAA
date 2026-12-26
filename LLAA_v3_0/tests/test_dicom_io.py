from llaa.dicom_io import _calibration
from llaa.domain import CalibrationStatus


def test_spacing_without_calibration_evidence_is_unverified():
    result = _calibration(object(), (0.2, 0.2), (0.2, 0.2))
    assert result.status == CalibrationStatus.UNVERIFIED_SPACING


def test_spacing_different_from_imager_spacing_is_flagged_calibrated():
    result = _calibration(object(), (0.18, 0.18), (0.2, 0.2))
    assert result.status == CalibrationStatus.VERIFIED_DICOM
