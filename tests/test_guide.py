"""Surgical guide: synthetic arch (always) and the public Mesh_Labeler scan (when present)."""

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("skimage")
pytest.importorskip("trimesh")

from ImplantPlannerLib import guide as G  # noqa: E402
from ImplantPlannerLib.models import ImplantSpec, PlannedImplant  # noqa: E402

FAST = dict(voxel_mm=0.3, window_count=2)


def synthetic_lower_arch(gap_at=None, res=0.5):
    """Open height-field surface: gum ridge along a U with dome-shaped 'teeth' on it.
    Lower jaw, occlusal +z, in mm. Teeth every 8 mm along the arch; one can be left out."""
    xs = np.arange(-28, 28 + res, res)
    ys = np.arange(-8, 30 + res, res)
    X, Y = np.meshgrid(xs, ys)
    # arch centre line y = 0.03 x^2
    dist = np.abs(Y - 0.03 * X * X) / np.sqrt(1 + (0.06 * X) ** 2)
    Z = np.where(dist < 7, 6.0 * np.cos(np.clip(dist / 7, 0, 1) * np.pi / 2), 0.0)
    centres = [(x, 0.03 * x * x) for x in np.arange(-24, 25, 8.0)]
    for k, (cx, cy) in enumerate(centres):
        if gap_at is not None and k == gap_at:
            continue
        r = np.hypot(X - cx, Y - cy)
        Z = np.maximum(Z, np.where(r < 3.6, 6.0 + 4.0 * np.sqrt(np.clip(1 - (r / 3.6) ** 2, 0, 1)), 0))
    tris = []
    for j in range(len(ys) - 1):
        for i in range(len(xs) - 1):
            p00 = (xs[i], ys[j], Z[j, i]); p10 = (xs[i + 1], ys[j], Z[j, i + 1])
            p01 = (xs[i], ys[j + 1], Z[j + 1, i]); p11 = (xs[i + 1], ys[j + 1], Z[j + 1, i + 1])
            tris.append([p00, p10, p11]); tris.append([p00, p11, p01])
    return np.asarray(tris, dtype=np.float64), centres


def implant_at(fdi, xy, top_z=5.0, dia=4.0, length=10.0):
    spec = ImplantSpec("Neodent GM Helix", "", dia, length, dia - 1.0, dia)
    plat = (float(xy[0]), float(xy[1]), top_z - 1.0)
    apex = (plat[0], plat[1], plat[2] - length)
    return PlannedImplant(fdi, spec, plat, apex, "planned")


@pytest.fixture(scope="module")
def designed(tmp_path_factory):
    tris, centres = synthetic_lower_arch(gap_at=2)
    plan = G.GuidePlan(jaw="lower", implants=[implant_at(34, centres[2])])
    out = tmp_path_factory.mktemp("guide")
    settings = G.GuideSettings.from_table(G.load_sleeve_table(), **FAST)
    res = G.design_guide(tris, plan, settings)
    sha = G.write_binary_stl(out / "g.stl", res.vertices_lps, res.faces)
    return tris, plan, settings, res, out / "g.stl", sha


def test_plan_round_trip(tmp_path):
    p = G.GuidePlan(jaw="upper", implants=[implant_at(16, (1.5, 2.5))],
                    sleeve_overrides={"16": {"sleeve": "narrow", "offset": "H11"}})
    G.save_plan(tmp_path / "plan.json", p)
    q = G.load_plan(tmp_path / "plan.json")
    assert q.jaw == "upper" and q.sleeve_overrides == p.sleeve_overrides
    assert q.implants[0].platform_lps == p.implants[0].platform_lps
    assert q.implants[0].spec == p.implants[0].spec


def test_plan_rejects_wrong_format(tmp_path):
    (tmp_path / "x.json").write_text(json.dumps({"format": "something-else"}))
    with pytest.raises(ValueError):
        G.load_plan(tmp_path / "x.json")


def test_guide_is_closed_single_body(designed):
    _, _, _, res, stl, _ = designed
    chk = G.stl_closed_check(stl)
    assert chk["stl_closed"] and chk["stl_consistent_winding"], chk
    assert res.checks["watertight"] and res.checks["bodies"] == 1
    assert res.checks["volume_mm3"] > 500
    assert not [f for f in res.findings if f.level == "ERROR"], res.findings


def test_sleeve_bore_open_and_offset(designed):
    _, plan, _, res, _, _ = designed
    assert res.checks["bores_open"]
    sc = res.sleeves[0]
    assert sc.sleeve == "regular" and sc.offset in ("H9", "H11")
    top = np.asarray(sc.top_lps)
    plat = np.asarray(plan.implants[0].platform_lps)
    assert np.linalg.norm(top - plat) == pytest.approx(sc.offset_mm, abs=1e-9)
    # no guide vertex inside the drill path
    v = res.vertices_lps
    r = np.hypot(v[:, 0] - top[0], v[:, 1] - top[1])
    assert r.min() >= sc.outer_mm / 2 + 0.05 - 0.3  # bore radius minus one voxel


def test_clearance_to_teeth(designed):
    _, _, s, res, _, _ = designed
    assert res.checks["min_clearance_to_scan_mm"] >= s.intaglio_offset_mm - s.voxel_mm


def test_windows_are_holes(designed):
    _, _, s, res, _, _ = designed
    assert len(res.windows_lps) >= 1
    v = res.vertices_lps
    for w in res.windows_lps:
        assert np.hypot(v[:, 0] - w[0], v[:, 1] - w[1]).min() >= s.window_diameter_mm / 2 - 0.01


def test_unverified_regular_sleeve_is_flagged(designed):
    _, _, _, res, _, _ = designed
    assert any(f.code == "sleeve-unverified" for f in res.findings)


def test_deterministic(designed):
    tris, plan, settings, _, stl, sha = designed
    res2 = G.design_guide(tris, plan, settings)
    sha2 = G.write_binary_stl(stl.with_name("g2.stl"), res2.vertices_lps, res2.faces)
    assert sha == sha2


def test_wide_sleeve_for_5mm_implant():
    table = G.load_sleeve_table()
    assert G.default_sleeve_for(5.0, table) == "wide"
    assert G.default_sleeve_for(4.3, table) == "regular"


def test_sleeve_hitting_tooth_is_an_error():
    tris, centres = synthetic_lower_arch(gap_at=None)
    # implant planned right under an existing crown: the sleeve cannot clear it
    plan = G.GuidePlan(jaw="lower", implants=[implant_at(34, centres[2], top_z=1.0)])
    res = G.design_guide(tris, plan, G.GuideSettings.from_table(G.load_sleeve_table(), **FAST))
    assert any(f.code == "sleeve-collision" and f.level == "ERROR" for f in res.findings)


def test_wrong_jaw_is_warned():
    tris, centres = synthetic_lower_arch(gap_at=2)
    plan = G.GuidePlan(jaw="lower", implants=[])
    flipped = tris.copy()
    flipped[..., 2] *= -1
    flipped = flipped[:, ::-1]  # keep winding outward after the mirror
    res = G.design_guide(flipped, plan, G.GuideSettings.from_table(G.load_sleeve_table(), **FAST))
    assert any(f.code == "insertion-direction" for f in res.findings)


PUBLIC = os.environ.get("IMPLANT_GUIDE_CASE")  # folder from scripts/make_guide_test_case.py


@pytest.mark.skipif(not PUBLIC, reason="set IMPLANT_GUIDE_CASE to run on the public scan")
def test_public_scan(tmp_path):
    case = Path(PUBLIC)
    rep = G.run(case / "scan_missing_16_24.stl", case / "plan.json", tmp_path)
    assert rep["ok_to_print"], rep["findings"]
    assert rep["checks"]["stl_closed"] and rep["checks"]["bodies"] == 1
    assert {s["site_fdi"] for s in rep["sleeves"]} == {16, 24}
