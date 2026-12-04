"""2D X-ray import and calibration (no Slicer needed)."""

from pathlib import Path

import numpy as np
import pytest

from ImplantPlannerLib.report import Level
from ImplantPlannerLib.xray_import import (
    CALIBRATED_KEY,
    calibrate_known_length,
    load_xray,
    measure_mm,
    to_sitk,
)


def make_dicom_xray(path: Path, rows=40, cols=60, modality="IO", pixel_spacing=None, imager_spacing=None,
                    magnification=None, photometric="MONOCHROME2", slope=None, intercept=None, pixels=None):
    from pydicom.dataset import FileDataset, FileMetaDataset
    from pydicom.uid import ExplicitVRLittleEndian, generate_uid

    sop_class = "1.2.840.10008.5.1.4.1.1.1.3"  # Digital Intra-Oral X-Ray Image Storage - For Presentation
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = sop_class
    meta.MediaStorageSOPInstanceUID = generate_uid(prefix="1.2.826.0.1.3680043.8.498.4.")
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds = FileDataset(str(path), {}, file_meta=meta, preamble=b"\0" * 128)
    ds.SOPClassUID = sop_class
    ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
    ds.Modality = modality
    ds.PatientID = "ANON"
    ds.Rows, ds.Columns = rows, cols
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = photometric
    ds.BitsAllocated = 16
    ds.BitsStored = 12
    ds.HighBit = 11
    ds.PixelRepresentation = 0
    if pixel_spacing is not None:
        ds.PixelSpacing = list(pixel_spacing)
    if imager_spacing is not None:
        ds.ImagerPixelSpacing = list(imager_spacing)
    if magnification is not None:
        ds.EstimatedRadiographicMagnificationFactor = magnification
    if slope is not None:
        ds.RescaleSlope = slope
    if intercept is not None:
        ds.RescaleIntercept = intercept
    if pixels is None:
        pixels = (np.arange(rows * cols, dtype=np.uint16).reshape(rows, cols) % 4096)
    ds.PixelData = np.asarray(pixels, dtype=np.uint16).tobytes()
    ds.save_as(str(path), enforce_file_format=True)
    return path


def ramp(rows=40, cols=60):
    return (np.arange(rows * cols, dtype=np.uint16).reshape(rows, cols) % 4096)


# ----------------------------------------------------------------------------- DICOM
def test_dicom_pixel_spacing(tmp_path):
    img = load_xray(make_dicom_xray(tmp_path / "a.dcm", pixel_spacing=[0.05, 0.04]))
    assert img.pixels.dtype == np.float64 and img.shape == (40, 60)
    assert img.pixel_spacing_mm == (0.05, 0.04)
    assert img.calibration_source == "dicom-PixelSpacing"
    assert img.kind == "periapical"
    assert len(img.fingerprint_sha256) == 64
    np.testing.assert_array_equal(img.pixels, ramp().astype(np.float64))
    # 100 columns at 0.04 mm and 0 rows
    assert measure_mm(img, (0, 0), (100, 0)) == pytest.approx(4.0)
    assert measure_mm(img, (0, 0), (0, 10)) == pytest.approx(0.5)


def test_dicom_imager_spacing_with_magnification(tmp_path):
    img = load_xray(make_dicom_xray(tmp_path / "b.dcm", modality="PX", imager_spacing=[0.13, 0.13],
                                    magnification=1.3))
    assert img.pixel_spacing_mm == pytest.approx((0.1, 0.1))
    assert img.calibration_source == "dicom-ImagerPixelSpacing/magnification"
    assert img.kind == "panoramic"
    assert "magnification-estimated" in img.findings.codes(Level.WARNING)
    assert "panoramic-magnification" in img.findings.codes(Level.WARNING)


def test_dicom_imager_spacing_without_magnification_is_uncalibrated(tmp_path):
    img = load_xray(make_dicom_xray(tmp_path / "c.dcm", modality="DX", imager_spacing=[0.1, 0.1]))
    assert img.pixel_spacing_mm is None and img.calibration_source is None
    assert "magnification-unknown" in img.findings.codes(Level.WARNING)
    with pytest.raises(ValueError, match="not calibrated"):
        measure_mm(img, (0, 0), (10, 0))


def test_dicom_no_spacing(tmp_path):
    img = load_xray(make_dicom_xray(tmp_path / "d.dcm", modality="DX"))
    assert img.pixel_spacing_mm is None
    assert img.kind == "unknown"
    assert "uncalibrated" in img.findings.codes(Level.WARNING)


def test_dicom_monochrome1_inverted_and_rescaled(tmp_path):
    px = np.zeros((40, 60), dtype=np.uint16)
    px[:, 30:] = 1000  # right half "dark" in MONOCHROME1 = dense
    img = load_xray(make_dicom_xray(tmp_path / "e.dcm", photometric="MONOCHROME1", pixels=px,
                                    slope=2, intercept=-100))
    # rescaled values are -100 and 1900; inverted within that range
    assert img.pixels[0, 0] == pytest.approx(1900.0)
    assert img.pixels[0, 59] == pytest.approx(-100.0)


def test_panoramic_by_aspect_ratio(tmp_path):
    img = load_xray(make_dicom_xray(tmp_path / "p.dcm", modality="DX", rows=20, cols=1600,
                                    pixels=np.zeros((20, 1600), dtype=np.uint16)))
    assert img.kind == "panoramic"
    narrow = load_xray(make_dicom_xray(tmp_path / "q.dcm", modality="DX", rows=20, cols=1400,
                                       pixels=np.zeros((20, 1400), dtype=np.uint16)))
    assert narrow.kind == "unknown"  # wide but not > 1500 px


def test_compressed_dicom_gives_clear_error_or_loads(tmp_path):
    from pydicom.data import get_testdata_file

    f = get_testdata_file("JPEG2000.dcm")
    if f is None:
        pytest.skip("pydicom test file not available")
    try:
        img = load_xray(f)
    except ValueError as exc:
        assert "compressed" in str(exc) or "frames" in str(exc)
    else:
        assert img.pixels.ndim == 2


def test_not_an_image(tmp_path):
    bad = tmp_path / "x.dcm"
    bad.write_bytes(b"hello")
    with pytest.raises(ValueError):
        load_xray(bad)
    with pytest.raises(ValueError):
        load_xray(tmp_path / "missing.dcm")


# ----------------------------------------------------------------------------- raster
def test_png_8bit(tmp_path):
    from PIL import Image

    arr = (np.arange(50 * 80) % 256).astype(np.uint8).reshape(50, 80)
    Image.fromarray(arr, mode="L").save(tmp_path / "a.png")
    img = load_xray(tmp_path / "a.png")
    np.testing.assert_array_equal(img.pixels, arr.astype(np.float64))
    assert img.pixel_spacing_mm is None and img.calibration_source is None
    assert "uncalibrated" in img.findings.codes(Level.WARNING)


def test_png_16bit_preserved(tmp_path):
    from PIL import Image

    arr = (np.arange(50 * 80, dtype=np.uint32) * 13 % 65536).astype(np.uint16).reshape(50, 80)
    Image.fromarray(arr).save(tmp_path / "b.png")
    img = load_xray(tmp_path / "b.png")
    assert img.pixels.max() > 255
    np.testing.assert_array_equal(img.pixels, arr.astype(np.float64))


def test_rgb_jpeg_converted_to_grey(tmp_path):
    from PIL import Image

    Image.new("RGB", (64, 32), (120, 120, 120)).save(tmp_path / "c.jpg")
    img = load_xray(tmp_path / "c.jpg")
    assert img.shape == (32, 64)
    assert np.all(np.abs(img.pixels - 120) <= 2)


# ----------------------------------------------------------------------------- calibration
@pytest.fixture
def png_xray(tmp_path):
    from PIL import Image

    Image.fromarray(np.zeros((300, 400), dtype=np.uint8), mode="L").save(tmp_path / "pa.png")
    return load_xray(tmp_path / "pa.png")


def test_calibrate_known_length(png_xray):
    cal = calibrate_known_length(png_xray, (10, 10), (110, 10), 10.0)  # 100 px = 10 mm
    assert cal.pixel_spacing_mm == pytest.approx((0.1, 0.1))
    assert cal.calibration_source == "user-known-length"
    assert measure_mm(cal, (10, 10), (110, 10)) == pytest.approx(10.0)
    assert measure_mm(cal, (0, 0), (30, 40)) == pytest.approx(5.0)
    assert "uncalibrated" not in cal.findings.codes()
    assert png_xray.pixel_spacing_mm is None  # original unchanged
    with pytest.raises(ValueError):
        measure_mm(png_xray, (0, 0), (30, 40))


@pytest.mark.parametrize(
    "p2, known, msg",
    [
        ((20, 10), 1.0, "apart"),  # 10 px
        ((110, 10), 0.0, "more than 0"),
        ((110, 10), -3.0, "more than 0"),
        ((110, 10), 150.0, "at most"),
        ((110, 10), 0.5, "plausible"),  # 0.005 mm/px
        ((50, 10), 60.0, "plausible"),  # 1.5 mm/px
    ],
)
def test_calibration_refusals(png_xray, p2, known, msg):
    with pytest.raises(ValueError, match=msg):
        calibrate_known_length(png_xray, (10, 10), p2, known)


def test_calibration_disagreement_with_dicom(tmp_path):
    img = load_xray(make_dicom_xray(tmp_path / "f.dcm", rows=200, cols=200, pixel_spacing=[0.1, 0.1],
                                    pixels=np.zeros((200, 200), dtype=np.uint16)))
    close = calibrate_known_length(img, (0, 0), (100, 0), 10.2)  # 2% off
    assert "calibration-agrees" in close.findings.codes(Level.INFO)
    far = calibrate_known_length(img, (0, 0), (100, 0), 12.0)  # 16.7% off
    assert "calibration-disagrees" in far.findings.codes(Level.WARNING)
    assert far.findings.facts["calibration_disagreement_percent"] == pytest.approx(100 * 2 / 12)


def test_panoramic_calibration_warns(tmp_path):
    img = load_xray(make_dicom_xray(tmp_path / "g.dcm", modality="PX", rows=100, cols=200,
                                    pixels=np.zeros((100, 200), dtype=np.uint16)))
    cal = calibrate_known_length(img, (50, 50), (150, 50), 10.0)
    assert "panoramic-calibration-local" in cal.findings.codes(Level.WARNING)


# ----------------------------------------------------------------------------- SimpleITK, determinism
def test_to_sitk(png_xray):
    raw = to_sitk(png_xray)
    assert raw.GetSize() == (400, 300) and raw.GetSpacing() == (1.0, 1.0)
    assert raw.GetMetaData(CALIBRATED_KEY) == "0"
    cal = to_sitk(calibrate_known_length(png_xray, (0, 0), (200, 0), 25.0))
    assert cal.GetSpacing() == pytest.approx((0.125, 0.125))
    assert cal.GetMetaData(CALIBRATED_KEY) == "1"


def test_anisotropic_sitk_spacing(tmp_path):
    img = load_xray(make_dicom_xray(tmp_path / "h.dcm", pixel_spacing=[0.05, 0.04]))
    assert to_sitk(img).GetSpacing() == pytest.approx((0.04, 0.05))  # (x=col, y=row)


def test_deterministic(tmp_path):
    p = make_dicom_xray(tmp_path / "i.dcm", photometric="MONOCHROME1", pixel_spacing=[0.1, 0.1])
    a, b = load_xray(p), load_xray(p)
    assert a.fingerprint_sha256 == b.fingerprint_sha256
    assert a.pixels.tobytes() == b.pixels.tobytes()
    ca = calibrate_known_length(a, (1, 2), (41, 32), 5.0)
    cb = calibrate_known_length(b, (1, 2), (41, 32), 5.0)
    assert ca.pixel_spacing_mm == cb.pixel_spacing_mm
    assert ca.findings.to_dict() == cb.findings.to_dict()


# ----------------------------------------------------------------------------- public open data
# pydicom's bundled test data: dicomdirtests/77654033/CR1/6154 (and CR2/6247, CR3/6278).
# Real computed-radiography (CR) cervical-spine images from the freely available
# PCIR image sets (www.pcir.org), downsized to 16x16 by the pydicom authors
# (see pydicom/data/test_files/README.txt; pydicom itself is MIT-licensed).
# MONOCHROME1, ImagerPixelSpacing 0.1 mm, no magnification factor, RescaleSlope 0.684.
PUBLIC_CR = ["77654033/CR1/6154", "77654033/CR2/6247", "77654033/CR3/6278"]


def _public_cr(rel):
    try:
        import pydicom.data
    except ImportError:
        pytest.skip("pydicom test data not available")
    p = Path(pydicom.data.__file__).parent / "test_files" / "dicomdirtests" / rel
    if not p.is_file():
        pytest.skip(f"public test file {rel} not shipped with this pydicom")
    return p


@pytest.mark.parametrize("rel", PUBLIC_CR)
def test_public_pydicom_cr(rel):
    import pydicom

    path = _public_cr(rel)
    img = load_xray(path)
    ds = pydicom.dcmread(str(path))
    assert ds.Modality == "CR" and ds.PhotometricInterpretation == "MONOCHROME1"
    assert img.shape == (int(ds.Rows), int(ds.Columns))
    assert img.pixels.dtype == np.float64 and np.all(np.isfinite(img.pixels))
    # Detector spacing without a magnification factor must NOT be used for measuring.
    assert img.pixel_spacing_mm is None
    assert "magnification-unknown" in img.findings.codes(Level.WARNING)
    # Rescale then MONOCHROME1 inversion, checked independently.
    raw = ds.pixel_array.astype(np.float64) * float(ds.RescaleSlope) + float(ds.RescaleIntercept)
    np.testing.assert_allclose(img.pixels, raw.max() + raw.min() - raw)
    # Calibrate across the 16 px image diagonal (~22.6 px) and measure it back.
    cal = calibrate_known_length(img, (0, 0), (16, 16), 2.0)
    assert measure_mm(cal, (0, 0), (16, 16)) == pytest.approx(2.0)
    assert load_xray(path).pixels.tobytes() == img.pixels.tobytes()
