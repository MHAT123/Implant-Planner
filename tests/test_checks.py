import numpy as np
import pytest

from conftest import arch_mesh, make_ct_series, write_stl
from ImplantPlannerLib.dicom_check import check_cbct_folder, compare_with_loaded_volume
from ImplantPlannerLib.report import Level, dumps
from ImplantPlannerLib.segmentation_check import check_segmentation, label_fingerprint
from ImplantPlannerLib.stl_check import check_stl, read_stl
from ImplantPlannerLib.xray_check import check_xray


# ---------- CBCT ----------

def test_good_series_passes_with_exact_geometry(ct_series):
    r = check_cbct_folder(ct_series)
    assert r.ok, r.to_text()
    assert r.facts["voxel_size_mm"] == [0.3, 0.3, 0.3]
    assert r.facts["dimensions"] == [64, 64, 20]
    assert r.facts["extent_mm"] == [19.2, 19.2, 6.0]


def test_files_in_shuffled_order_are_sorted_by_position(tmp_path):
    folder = make_ct_series(tmp_path / "ct", n=10)
    # rename so alphabetical order is reversed
    for p in sorted(folder.iterdir()):
        p.rename(folder / ("z" + str(99 - int(p.stem[1:])) + ".dcm"))
    r = check_cbct_folder(folder)
    assert r.ok
    assert r.facts["voxel_size_mm"][2] == 0.3


def test_missing_slice_is_an_error(tmp_path):
    r = check_cbct_folder(make_ct_series(tmp_path / "ct", skip={7}))
    assert not r.ok
    assert "spacing-uneven" in r.codes(Level.ERROR)
    assert "1 slice(s) appear to be missing" in r.to_text()


def test_mixed_patients_is_an_error(tmp_path):
    ids = ["A"] * 10 + ["B"] * 10
    r = check_cbct_folder(make_ct_series(tmp_path / "ct", patient_ids=ids))
    assert "mixed-patients" in r.codes(Level.ERROR)


def test_sheared_stack_is_an_error(tmp_path):
    r = check_cbct_folder(make_ct_series(tmp_path / "ct", shift_slice=5))
    assert "slices-shifted" in r.codes(Level.ERROR)


def test_header_spacing_mismatch_is_a_warning(tmp_path):
    r = check_cbct_folder(make_ct_series(tmp_path / "ct", header_spacing=0.25))
    assert r.ok
    assert "header-spacing-mismatch" in r.codes(Level.WARNING)


def test_unusual_voxel_size_is_a_warning(tmp_path):
    r = check_cbct_folder(make_ct_series(tmp_path / "ct", spacing=2.0, pixel=2.0))
    assert "voxel-unusual" in r.codes(Level.WARNING)


def test_empty_folder_is_an_error(tmp_path):
    (tmp_path / "empty").mkdir()
    assert "no-dicom" in check_cbct_folder(tmp_path / "empty").codes(Level.ERROR)


def test_fingerprint_is_stable_and_changes_with_content(tmp_path):
    a = check_cbct_folder(make_ct_series(tmp_path / "a"))
    a2 = check_cbct_folder(tmp_path / "a")
    assert a.facts["fingerprint_sha256"] == a2.facts["fingerprint_sha256"]
    b = check_cbct_folder(make_ct_series(tmp_path / "b"))  # new UIDs, so different bytes
    assert a.facts["fingerprint_sha256"] != b.facts["fingerprint_sha256"]


def test_report_json_is_deterministic(ct_series):
    one = dumps(check_cbct_folder(ct_series).to_dict())
    two = dumps(check_cbct_folder(ct_series).to_dict())
    assert one == two


def test_loader_cross_check(ct_series):
    r = check_cbct_folder(ct_series)
    assert compare_with_loaded_volume(r, (0.3, 0.3, 0.3), (64, 64, 20)).ok
    bad = compare_with_loaded_volume(r, (0.3, 0.3, 0.35), (64, 64, 20))
    assert "spacing-differs" in bad.codes(Level.ERROR)


# ---------- STL ----------

@pytest.mark.parametrize("binary", [True, False])
def test_stl_binary_and_ascii_read_identically(tmp_path, binary):
    tris = arch_mesh()
    p = write_stl(tmp_path / "a.stl", tris, binary=binary)
    assert np.allclose(read_stl(p), tris, atol=1e-4)
    r = check_stl(p)
    assert r.ok, r.to_text()
    assert r.facts["bounding_box_mm"][0] == pytest.approx(60.0, abs=1e-3)


def test_stl_in_metres_is_rejected(tmp_path):
    p = write_stl(tmp_path / "m.stl", arch_mesh(scale=0.001))
    assert "units" in check_stl(p).codes(Level.ERROR)


def test_stl_with_nan_is_rejected(tmp_path):
    tris = arch_mesh()
    tris[0, 0, 0] = np.nan
    p = write_stl(tmp_path / "n.stl", tris)
    assert "invalid-coordinates" in check_stl(p).codes(Level.ERROR)


def test_stl_garbage_is_rejected(tmp_path):
    p = tmp_path / "g.stl"
    p.write_bytes(b"\xff\xfe not an stl")
    assert "unreadable" in check_stl(p).codes(Level.ERROR)


# ---------- X-ray ----------

def test_png_is_uncalibrated(tmp_path):
    import struct, zlib
    p = tmp_path / "pano.png"
    ihdr = struct.pack(">IIBBBBB", 2000, 1000, 8, 0, 0, 0, 0)
    chunk = lambda t, d: struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d))
    p.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IEND", b""))
    r = check_xray(p)
    assert r.ok
    assert r.facts["calibrated"] is False
    assert r.facts["dimensions"] == [2000, 1000]


def _dx(tmp_path, **tags):
    from pydicom.dataset import FileDataset, FileMetaDataset
    from pydicom.uid import ExplicitVRLittleEndian, generate_uid
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.1.1"
    meta.MediaStorageSOPInstanceUID = generate_uid()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds = FileDataset("x", {}, file_meta=meta, preamble=b"\0" * 128)
    ds.Modality = "PX"
    ds.Rows, ds.Columns = 10, 20
    for k, v in tags.items():
        setattr(ds, k, v)
    p = tmp_path / "x.dcm"
    ds.save_as(str(p), enforce_file_format=True)
    return p


def test_dicom_xray_with_pixel_spacing_is_calibrated(tmp_path):
    r = check_xray(_dx(tmp_path, PixelSpacing=[0.1, 0.1]))
    assert r.facts["calibrated"] is True


def test_dicom_xray_detector_spacing_with_magnification(tmp_path):
    r = check_xray(_dx(tmp_path, ImagerPixelSpacing=[0.13, 0.13],
                       EstimatedRadiographicMagnificationFactor=1.3))
    assert r.facts["pixel_spacing_mm"] == pytest.approx([0.1, 0.1])
    assert "magnification-estimated" in r.codes(Level.WARNING)


def test_dicom_xray_detector_spacing_only_is_uncalibrated(tmp_path):
    r = check_xray(_dx(tmp_path, ImagerPixelSpacing=[0.13, 0.13]))
    assert r.facts["calibrated"] is False


# ---------- Segmentation ----------

def _labels(canal_pieces=2, teeth=True):
    a = np.zeros((40, 60, 60), dtype=np.uint8)
    a[0:10] = 1
    a[25:40] = 2
    if teeth:
        a[10:15, 10:20, 10:20] = 3
        a[20:25, 10:20, 10:20] = 4
    starts = [5, 35, 50][:canal_pieces]
    for s in starts:
        a[30:34, 30:34, s:s + 8] = 5
    return a


def test_two_canals_ok():
    r = check_segmentation(_labels(2), (0.6, 0.6, 0.6))
    assert r.ok and "canal-two-sides" in r.codes()


def test_one_canal_warns():
    r = check_segmentation(_labels(1), (0.6, 0.6, 0.6))
    assert "canal-one-piece" in r.codes(Level.WARNING)


def test_broken_canal_warns():
    r = check_segmentation(_labels(3), (0.6, 0.6, 0.6))
    assert "canal-broken" in r.codes(Level.WARNING)


def test_tiny_canal_fragments_warn():
    r = check_segmentation(_labels(2), (0.3, 0.3, 0.3))
    assert "canal-fragments" in r.codes(Level.WARNING)


def test_missing_mandible_is_error():
    a = _labels(2)
    a[a == 2] = 0
    assert not check_segmentation(a, (0.3, 0.3, 0.3)).ok


def test_edentulous_is_info_only():
    r = check_segmentation(_labels(2, teeth=False), (0.3, 0.3, 0.3))
    assert r.ok


def test_label_fingerprint_detects_one_voxel_change():
    a = _labels(2)
    b = a.copy()
    b[0, 0, 0] = 0
    assert label_fingerprint(a) == label_fingerprint(a.copy())
    assert label_fingerprint(a) != label_fingerprint(b)
