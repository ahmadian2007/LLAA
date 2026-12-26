from llaa.dicom_io import _calibration
from llaa.domain import CalibrationStatus


def test_spacing_without_calibration_evidence_is_unverified():
    result = _calibration(object(), (0.2, 0.2), (0.2, 0.2))
    assert result.status == CalibrationStatus.UNVERIFIED_SPACING


def test_spacing_different_from_imager_spacing_is_flagged_calibrated():
    result = _calibration(object(), (0.18, 0.18), (0.2, 0.2))
    assert result.status == CalibrationStatus.VERIFIED_DICOM


def test_load_dicom_preserves_spatial_and_calibration_metadata(tmp_path):
    import numpy as np
    import pydicom
    from pydicom.dataset import FileDataset, FileMetaDataset
    from pydicom.uid import ExplicitVRLittleEndian, generate_uid
    from llaa.dicom_io import load_dicom

    path = tmp_path / "test.dcm"
    meta = FileMetaDataset()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    meta.MediaStorageSOPClassUID = generate_uid()
    meta.MediaStorageSOPInstanceUID = generate_uid()
    meta.ImplementationClassUID = generate_uid()
    ds = FileDataset(str(path), {}, file_meta=meta, preamble=b"\0" * 128)
    ds.SOPClassUID = meta.MediaStorageSOPClassUID
    ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
    ds.StudyInstanceUID = generate_uid()
    ds.SeriesInstanceUID = generate_uid()
    ds.FrameOfReferenceUID = generate_uid()
    ds.Modality = "DX"
    ds.Rows = 4
    ds.Columns = 5
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.BitsAllocated = 16
    ds.BitsStored = 16
    ds.HighBit = 15
    ds.PixelRepresentation = 0
    ds.PixelSpacing = [0.2, 0.25]
    ds.ImagerPixelSpacing = [0.2, 0.25]
    ds.ImagePositionPatient = [10.0, 20.0, 30.0]
    ds.ImageOrientationPatient = [1, 0, 0, 0, 1, 0]
    ds.PixelSpacingCalibrationType = "GEOMETRY"
    pixels = np.arange(20, dtype=np.uint16).reshape(4, 5)
    ds.PixelData = pixels.tobytes()
    ds.save_as(path, enforce_file_format=True)

    image = load_dicom(path)
    assert np.array_equal(image.pixels, pixels)
    assert image.geometry.pixel_spacing == (0.2, 0.25)
    assert image.geometry.image_position_patient == (10.0, 20.0, 30.0)
    assert image.geometry.frame_of_reference_uid == ds.FrameOfReferenceUID
    assert image.geometry.calibration.status == CalibrationStatus.VERIFIED_DICOM
