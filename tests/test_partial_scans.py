"""Partial intraoral scans (half arch, quadrant) through the one-click run to the guide.

Uses the public 3D Slicer PreDentalSurgery CBCT (see test_oneclick.py for where it is found)
and tools/make_demo_case.py, which removes 36 and 46 and makes a stand-in lower scan moved
by a known transform. Here that scan is cut in two at the midline, as two quadrant scans.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_headless import REAL_CBCT, REF_LABELS  # noqa: E402

pytest.importorskip("skimage")
needs_data = pytest.mark.skipif(REAL_CBCT is None, reason="run: python tools/fetch_datasets.py slicer-cbct-dental-surgery")


@pytest.fixture(scope="module")
def split_case(tmp_path_factory):
    import make_demo_case
    from ImplantPlannerLib.guide import write_binary_stl
    from ImplantPlannerLib.registration import transform_points
    from ImplantPlannerLib.stl_check import read_stl

    case = tmp_path_factory.mktemp("partial") / "Patient P"
    make_demo_case.main(REAL_CBCT, REF_LABELS, case)
    truth = json.loads((case / "truth.json").read_text())
    tris = read_stl(case / "lower_scan.stl")
    (case / "lower_scan.stl").unlink()
    to_cbct = np.array(truth["scan_to_cbct"])
    x = transform_points(to_cbct, tris.mean(axis=1))[:, 0]
    mid = (truth["sites"]["36"][0] + truth["sites"]["46"][0]) / 2  # LPS: +x is the patient's left
    parts = {}
    for name, keep in (("lower_left_quadrant.stl", x > mid), ("lower_right_quadrant.stl", x <= mid)):
        t = tris[keep]
        v = t.reshape(-1, 3)
        write_binary_stl(case / name, v, np.arange(len(v)).reshape(-1, 3), header="partial scan")
        parts[name] = case / name
    return case, truth, parts


def _run(case, out, extra=()):
    import run_pipeline

    assert run_pipeline.main([str(case), "--no-stl", "-q", "--no-auto-sites", "-o", str(out), *extra]) == 0
    return json.loads((out / "run_report.json").read_text())


def _sites(truth, *fdis):
    return [f"--site={f}:{','.join(f'{v:.2f}' for v in truth['sites'][str(f)])}" for f in fdis]


@needs_data
def test_two_quadrant_scans_are_aligned_merged_and_guided(split_case, tmp_path):
    case, truth, _ = split_case
    rep = _run(case, tmp_path / "both", _sites(truth, 36, 46))
    al = rep["stages"]["scan_alignment"]["result"]
    rows = {r["scan"]: r for r in al["scans"]}
    assert set(rows) == {"lower_left_quadrant.stl", "lower_right_quadrant.stl"}
    assert all(r["accepted"] and r["jaw"] == "lower" and r["extent"] == "partial" for r in rows.values()), rows
    assert rows["lower_left_quadrant.stl"]["region"] == "lower left (Q3)"
    assert rows["lower_right_quadrant.stl"]["region"] == "lower right (Q4)"
    g = rep["stages"]["surgical_guide"]["result"]["guides"]["lower"]
    assert [s["site_fdi"] for s in g["sleeves"]] == [36, 46] and g["sites_outside_scan"] == []
    assert g["scans"] == ["lower_left_quadrant.stl", "lower_right_quadrant.stl"]
    assert g["ok_to_print"], g["findings"]


@needs_data
def test_one_quadrant_scan_guides_only_the_site_it_covers(split_case, tmp_path):
    case, truth, parts = split_case
    solo = tmp_path / "solo_case"
    solo.mkdir()
    for f in ("cbct.nii.gz", "segmentation_labels.nii.gz"):
        (solo / f).symlink_to(case / f)
    (solo / "lower_left_quadrant.stl").symlink_to(parts["lower_left_quadrant.stl"])
    rep = _run(solo, tmp_path / "solo", _sites(truth, 36, 46))
    al = rep["stages"]["scan_alignment"]["result"]["scans"][0]
    assert al["accepted"] and al["extent"] == "partial"
    res = rep["stages"]["surgical_guide"]["result"]
    g = res["guides"]["lower"]
    assert [s["site_fdi"] for s in g["sleeves"]] == [36]
    assert g["sites_outside_scan"] == [46]
    assert any("site 46 is outside the lower scan" in a for a in res["attention"])

    # the aligned partial scan lands where the known transform says
    from ImplantPlannerLib.registration import transform_points
    from ImplantPlannerLib.stl_check import read_stl

    src = read_stl(parts["lower_left_quadrant.stl"]).reshape(-1, 3)
    aligned = read_stl(tmp_path / "solo" / "registration" / "lower_scan_aligned_LPS.stl").reshape(-1, 3)
    expect = transform_points(np.array(truth["scan_to_cbct"]), src)
    assert np.abs(aligned - expect).max() < 0.25


@needs_data
def test_scan_with_deep_gum_and_vestibule_aligns(tmp_path):
    """A stand-in scan reaching 17 mm below the crown tops all along the arch (gum and
    vestibule over the bone): more non-tooth than tooth surface. Before the tight final
    pass this took about 95 s and landed 0.7 mm off; now it must be within 0.2 mm."""
    import SimpleITK as sitk

    import make_demo_case
    from ImplantPlannerLib.guide import write_binary_stl
    from ImplantPlannerLib.models import VolumeGeometry
    from ImplantPlannerLib.registration import register_stl_to_cbct, transform_points
    from ImplantPlannerLib.stl_check import read_stl

    case = tmp_path / "gum"
    make_demo_case.main(REAL_CBCT, REF_LABELS, case)
    truth = json.loads((case / "truth.json").read_text())
    img = sitk.ReadImage(str(case / "segmentation_labels.nii.gz"))
    lab, geom = sitk.GetArrayFromImage(img), VolumeGeometry.from_sitk(img)
    verts, faces = make_demo_case.scan_surface(lab, geom, depth_vox=34, drop_lowest_pct=0.0)
    to_scan = np.linalg.inv(np.array(truth["scan_to_cbct"]))
    write_binary_stl(case / "gum_scan.stl", transform_points(to_scan, verts), faces, header="deep gum")
    res = register_stl_to_cbct(case / "gum_scan.stl", lab, geom, "lower")
    src = read_stl(case / "gum_scan.stl").reshape(-1, 3)
    err = np.linalg.norm(res.apply(src) - transform_points(np.array(truth["scan_to_cbct"]), src), axis=1)
    print("deep gum:", res.report.codes(), f"rms {res.rms_mm:.3f}", f"TRE max {err.max():.3f}", res.report.facts["search_stages"])
    assert res.ok, res.report.to_text()
    assert err.max() < 0.2
