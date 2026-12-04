"""Intraoral scan to CBCT alignment.

Synthetic tests run everywhere (CI). Tests marked 'public data' use the 3D Slicer
"PreDentalSurgery" sample dental CBCT and its DentalSegmentator labels from
/mnt/project-files/implant-planner/test-data (or $IMPLANT_TEST_DATA); they are
skipped when the file is not present.
"""

import os
from pathlib import Path

import numpy as np
import pytest

from conftest import write_stl
from ImplantPlannerLib import registration as R
from ImplantPlannerLib.models import VolumeGeometry

DATA = Path(os.environ.get("IMPLANT_TEST_DATA", "/mnt/project-files/implant-planner/test-data"))
LABELS = DATA / "pre_labels.nii.gz"

TRUTH = R.rigid_matrix(R.rotation_about(2, 25.0) @ R.rotation_about(0, -10.0), [12.0, -8.0, 5.0])


# ----------------------------------------------------------------------------- synthetic
def synthetic_jaw(seed_heights=(5, 7, 6, 8, 5, 6, 9, 7, 6, 5, 8, 6)):
    """Label volume with 12 box 'teeth' of different heights on a parabolic arch, 0.5 mm voxels."""
    lab = np.zeros((40, 120, 140), dtype=np.uint8)  # (z, y, x)
    lab[:10, 20:110, 10:130] = 2  # mandible block
    xs = np.linspace(20, 120, len(seed_heights))
    for x, h in zip(xs, seed_heights):
        y = int(30 + 0.012 * (x - 70) ** 2 * 2)
        lab[10:10 + int(h * 2), y:y + 8, int(x) - 3:int(x) + 4] = 4
    geom = VolumeGeometry(origin=(-35.0, -30.0, -10.0), spacing=(0.5, 0.5, 0.5))
    return lab, geom


def test_crown_surface_excludes_faces_touching_bone():
    lab, geom = synthetic_jaw()
    pts = R.crown_surface_points(lab, geom, "lower")
    assert len(pts) > 500
    # Tooth bottoms sit on bone at k=10 -> z = -10 + 4.75... the face at k=9.5 must not appear.
    assert pts[:, 2].min() > -10 + 9.5 * 0.5 + 1e-6


def test_synthetic_alignment_recovers_known_transform():
    lab, geom = synthetic_jaw()
    tgt = R.crown_surface_points(lab, geom, "lower")
    src = R.transform_points(np.linalg.inv(TRUTH), tgt[::2])
    res = R.register_points(src, tgt)
    assert res.ok, res.report.to_text()
    err = np.linalg.norm(res.apply(src) - R.transform_points(TRUTH, src), axis=1)
    assert err.max() < 0.05


def test_alignment_is_deterministic():
    lab, geom = synthetic_jaw()
    tgt = R.crown_surface_points(lab, geom, "lower")
    src = R.transform_points(np.linalg.inv(TRUTH), tgt[::2])
    a, b = R.register_points(src, tgt), R.register_points(src.copy(), tgt.copy())
    assert np.array_equal(a.matrix, b.matrix)
    assert a.report.to_dict() == b.report.to_dict()


def test_refuses_unrelated_surface():
    lab, geom = synthetic_jaw()
    tgt = R.crown_surface_points(lab, geom, "lower")
    # A sphere shell of similar size: nothing like teeth.
    u = np.linspace(0, np.pi, 40)
    v = np.linspace(0, 2 * np.pi, 80)
    sph = np.stack([np.outer(np.sin(u), np.cos(v)), np.outer(np.sin(u), np.sin(v)),
                    np.outer(np.cos(u), np.ones_like(v))], -1).reshape(-1, 3) * 25
    res = R.register_points(sph, tgt)
    assert not res.ok
    assert set(res.report.codes()) & {"rms-too-high", "low-overlap", "low-coverage"}


def test_refuses_too_few_points():
    res = R.register_points(np.zeros((10, 3)), np.zeros((10, 3)))
    assert not res.ok and "too-few-points" in res.report.codes()


def test_stl_round_trip_and_saved_aligned_scan(tmp_path):
    lab, geom = synthetic_jaw()
    tgt = R.crown_surface_points(lab, geom, "lower")
    # Build a triangle soup whose vertices are the moved target points (tiny triangles).
    src = R.transform_points(np.linalg.inv(TRUTH), tgt[::2])
    tris = np.stack([src, src + [0.05, 0, 0], src + [0, 0.05, 0]], axis=1)
    stl = write_stl(tmp_path / "scan.stl", tris)
    res = R.register_stl_to_cbct(stl, lab, geom, "lower")
    assert res.ok, res.report.to_text()
    out = tmp_path / "aligned.stl"
    R.save_transformed_stl(stl, out, res.matrix)
    from ImplantPlannerLib.stl_check import read_stl

    moved = read_stl(out)[:, 0, :]
    assert np.abs(moved - R.transform_points(TRUTH, src)).max() < 0.06


def test_stl_in_wrong_units_is_refused_before_alignment(tmp_path):
    lab, geom = synthetic_jaw()
    tgt = R.crown_surface_points(lab, geom, "lower") / 100.0  # metres-ish
    tris = np.stack([tgt, tgt + [1e-4, 0, 0], tgt + [0, 1e-4, 0]], axis=1)
    stl = write_stl(tmp_path / "scan_m.stl", tris)
    res = R.register_stl_to_cbct(stl, lab, geom, "lower")
    assert not res.ok and "units" in res.report.codes()


# ----------------------------------------------------------------------------- public data
@pytest.fixture(scope="module")
def public_case():
    if not LABELS.is_file():
        pytest.skip("public CBCT test data not available")
    pytest.importorskip("SimpleITK")
    pytest.importorskip("skimage.measure")
    return build_public_case()


def build_public_case():
    import SimpleITK as sitk
    from skimage import measure
    from scipy.spatial import cKDTree

    img = sitk.ReadImage(str(LABELS))
    lab = sitk.GetArrayFromImage(img)
    geom = VolumeGeometry.from_sitk(img)
    out = {"lab": lab, "geom": geom}
    for jaw in ("lower", "upper"):
        tgt = R.crown_surface_points(lab, geom, jaw)
        # Simulated intraoral scan: a smooth marching-cubes surface of the tooth (a different
        # surface representation from the voxel faces used as target), crown part only,
        # plus a 'gum' band (bone surface 1.5 mm outward) that does not exist in the target,
        # plus 0.05 mm scanner noise (fixed seed), then moved by a known transform.
        tooth = (lab == R.TEETH_LABEL[jaw]).astype(np.float32)
        sm = sitk.GetArrayFromImage(sitk.SmoothingRecursiveGaussian(sitk.GetImageFromArray(tooth), 0.6))
        v, _, normals, _ = measure.marching_cubes(sm, 0.5)
        pts = geom.ijk_to_lps(v[:, ::-1])
        d, _ = cKDTree(tgt).query(pts)
        crown = pts[d < 0.8]
        bone_label = 2 if jaw == "lower" else 1
        bone = (lab == bone_label)
        # bone voxels within 3 mm of the crown: a strip of fake gingiva
        bidx = np.argwhere(bone[::2, ::2, ::2]) * 2
        bpts = geom.ijk_to_lps(bidx[:, ::-1].astype(float))
        dd, _ = cKDTree(crown).query(bpts)
        gum = bpts[(dd < 3.0) & (dd > 1.0)]
        rng = np.random.default_rng(0)
        scan = np.concatenate([crown, gum]) + rng.normal(0, 0.05, (len(crown) + len(gum), 3))
        out[jaw] = {"target": tgt, "scan_cbct": R.grid_thin(scan, 0.4), "n_gum": len(gum)}
    return out


@pytest.mark.parametrize("jaw", ["lower", "upper"])
@pytest.mark.parametrize("deg", [25.0, 180.0])
def test_public_cbct_alignment(public_case, jaw, deg):
    case = public_case[jaw]
    truth = R.rigid_matrix(R.rotation_about(2, deg) @ R.rotation_about(0, -10.0), [12.0, -8.0, 5.0])
    src = R.transform_points(np.linalg.inv(truth), case["scan_cbct"])
    res = R.register_points(src, case["target"])
    assert res.ok, res.report.to_text()
    err = np.linalg.norm(res.apply(src) - R.transform_points(truth, src), axis=1)
    print(f"{jaw} {deg}: rms {res.rms_mm:.3f} overlap {res.overlap:.2f} coverage {res.coverage:.2f} "
          f"TRE mean {err.mean():.3f} max {err.max():.3f} mm")
    assert err.max() < 0.3  # every scan point within 0.3 mm of where it truly belongs


PARTIAL_CUTS = {
    "right half": lambda x, lo, hi: x < (lo + hi) / 2,
    "left half": lambda x, lo, hi: x >= (lo + hi) / 2,
    "anterior sextant": lambda x, lo, hi: np.abs(x - (lo + hi) / 2) < 0.17 * (hi - lo),
    "right posterior 30%": lambda x, lo, hi: x < lo + 0.3 * (hi - lo),
    "left posterior 20%": lambda x, lo, hi: x > hi - 0.2 * (hi - lo),
}


@pytest.mark.parametrize("jaw", ["lower", "upper"])
@pytest.mark.parametrize("cut", sorted(PARTIAL_CUTS))
def test_public_cbct_partial_scan(public_case, jaw, cut):
    """Half-arch, quadrant, sextant and posterior segments of the scan align to the full CBCT."""
    scan = public_case[jaw]["scan_cbct"]
    x = scan[:, 0]
    part = scan[PARTIAL_CUTS[cut](x, x.min(), x.max())]
    src = R.transform_points(np.linalg.inv(TRUTH), part)
    res = R.register_points(src, public_case[jaw]["target"])
    err = np.linalg.norm(res.apply(src) - R.transform_points(TRUTH, src), axis=1)
    print(f"{jaw} {cut}: {res.report.facts['scan_extent']} rms {res.rms_mm:.3f} "
          f"coverage {res.coverage:.2f} TRE max {err.max():.3f} mm")
    assert res.ok, res.report.to_text()
    assert err.max() < 0.3


@pytest.mark.parametrize("jaw", ["lower", "upper"])
def test_public_cbct_one_tooth_slice_is_never_silently_wrong(public_case, jaw):
    """A sliver (about one tooth) is either aligned correctly or refused."""
    scan = public_case[jaw]["scan_cbct"]
    x = scan[:, 0]
    part = scan[x > x.max() - 0.12 * (x.max() - x.min())]
    src = R.transform_points(np.linalg.inv(TRUTH), part)
    res = R.register_points(src, public_case[jaw]["target"])
    err = np.linalg.norm(res.apply(src) - R.transform_points(TRUTH, src), axis=1)
    print(f"{jaw} sliver: ok={res.ok} {res.report.codes()} TRE max {err.max():.2f}")
    if res.ok:
        assert err.max() < 0.3


@pytest.mark.parametrize("jaw", ["lower", "upper"])
def test_public_cbct_wrong_jaw_half_arch_is_refused(public_case, jaw):
    other = "upper" if jaw == "lower" else "lower"
    scan = public_case[jaw]["scan_cbct"]
    half = scan[scan[:, 0] < np.median(scan[:, 0])]
    res = R.register_points(R.transform_points(np.linalg.inv(TRUTH), half), public_case[other]["target"])
    print(f"half {jaw} scan on {other} jaw:", res.report.codes())
    assert not res.ok


def test_public_cbct_wrong_jaw_is_refused(public_case):
    src = R.transform_points(np.linalg.inv(TRUTH), public_case["upper"]["scan_cbct"])
    res = R.register_points(src, public_case["lower"]["target"])
    print("wrong jaw:", res.report.to_text())
    assert not res.ok


def test_partial_scan_alignment_is_deterministic():
    lab, geom = synthetic_jaw()
    tgt = R.crown_surface_points(lab, geom, "lower")
    part = tgt[tgt[:, 0] < np.median(tgt[:, 0])]
    src = R.transform_points(np.linalg.inv(TRUTH), part[::2])
    a, b = R.register_points(src, tgt), R.register_points(src.copy(), tgt.copy())
    assert np.array_equal(a.matrix, b.matrix)
    assert a.report.to_dict() == b.report.to_dict()


def test_site_scan_support_between_teeth_and_past_the_end():
    # scan points on a ring 8 mm around a vertical implant axis, with a 60 degree hole
    ang = np.radians(np.arange(0, 360, 2.0))
    ring = np.stack([8 * np.cos(ang), 8 * np.sin(ang), np.zeros_like(ang)], 1)
    tris = np.repeat(ring[:, None, :], 3, axis=1)
    inside = R.site_scan_support(tris[(np.degrees(ang) < 150) | (np.degrees(ang) > 210)], (0, 0, 0), (0, 0, 1))
    assert inside["open_arc_deg"] < 70 and abs(inside["nearest_scan_mm"] - 8) < 1e-6
    one_side = R.site_scan_support(tris[np.degrees(ang) < 90], (0, 0, 0), (0, 0, 1))
    assert one_side["open_arc_deg"] > 260
    none = R.site_scan_support(tris + [50, 0, 0], (0, 0, 0), (0, 0, 1))
    assert none["open_arc_deg"] == 360.0 and none["nearest_scan_mm"] > 40
