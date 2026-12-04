"""Placement engine tests on a synthetic phantom (no Slicer, runs in CI)."""
import json

import numpy as np
import pytest

from ImplantPlannerLib import placement as P
from ImplantPlannerLib.implant_library import load_library, safety_envelope_radius
from ImplantPlannerLib.models import ToothSite, VolumeGeometry

SP = 0.5


def phantom(ridge_width=12.0, canal_depth=16.0, tooth_gap=10.0):
    """Lower jaw block: crest at z=30 mm, canal running along x, two teeth either side of the site."""
    nz, ny, nx = 80, 80, 120  # 40 x 40 x 60 mm
    lab = np.zeros((nz, ny, nx), np.uint8)
    z, y, x = np.indices(lab.shape) * SP
    lab[(z <= 30) & (np.abs(y - 20) <= ridge_width / 2)] = P.LABEL_MANDIBLE
    lab[((z - (30 - canal_depth)) ** 2 + (y - 20) ** 2) <= 1.5 ** 2] = P.LABEL_CANAL
    for cx in (30 - tooth_gap / 2 - 3.5, 30 + tooth_gap / 2 + 3.5):  # 7 mm-wide teeth
        lab[(np.abs(x - cx) <= 3.5) & (np.abs(y - 20) <= 3.5) & (z >= 20) & (z <= 38)] = P.LABEL_LOWER_TEETH
    geom = VolumeGeometry((0.0, 0.0, 0.0), (SP, SP, SP))
    site = ToothSite(fdi=36, jaw="lower", crest_lps=(30.0, 20.0, 30.0), axis_lps=(0.0, 0.0, -1.0),
                     buccal_lps=(0.0, -1.0, 0.0), gap_mesiodistal_mm=tooth_gap, limit_structure="mandibular canal")
    return lab, geom, site


def _surface_min_distance(plan, mask, geom):
    """Brute-force check: sample the implant surface and measure true distance to mask voxels."""
    pts_mask = geom.ijk_to_lps(np.argwhere(mask)[:, ::-1])
    p, a = np.asarray(plan.platform_lps), np.asarray(plan.apex_lps)
    ax = (a - p) / np.linalg.norm(a - p)
    u = np.cross(ax, [1.0, 0, 0]); u = u / np.linalg.norm(u) if np.linalg.norm(u) > 1e-6 else np.array([0, 1.0, 0])
    v = np.cross(ax, u)
    surf = []
    for zz in np.arange(0, plan.spec.length_mm + 1e-9, 0.5):
        r = float(safety_envelope_radius(plan.spec, zz))
        for t in np.linspace(0, 2 * np.pi, 24, endpoint=False):
            surf.append(p + zz * ax + r * (np.cos(t) * u + np.sin(t) * v))
    surf = np.array(surf)
    d = np.min(np.linalg.norm(surf[:, None, :] - pts_mask[None, ::4, :], axis=2))
    return d


def test_plans_wide_bone_and_respects_margins():
    lab, geom, site = phantom()
    plan = P.plan_site(site, lab, geom)
    m = P.load_margins()
    assert plan.status == "planned", plan.findings
    assert plan.spec.system == "Neodent GM Helix"
    assert plan.clearances_mm["mandibular canal"] >= m["mandibular_canal_mm"]
    assert plan.clearances_mm["adjacent roots"] >= m["adjacent_root_mm"]
    # independent brute-force check of the canal margin (voxel-centre distance, 0.5 mm grid tolerance)
    assert _surface_min_distance(plan, lab == P.LABEL_CANAL, geom) >= m["mandibular_canal_mm"] - SP
    assert _surface_min_distance(plan, lab == P.LABEL_LOWER_TEETH, geom) >= m["adjacent_root_mm"] - SP


def test_shorter_implant_when_canal_is_high():
    lab, geom, site = phantom(canal_depth=12.0)
    plan = P.plan_site(site, lab, geom)
    assert plan.status == "planned"
    assert plan.spec.length_mm <= 8.0 + 1e-9  # 12 mm to canal centre - 1.5 radius - 2 margin


def test_narrow_ridge_gives_narrow_implant_or_refusal():
    lab, geom, site = phantom(ridge_width=5.0)
    plan = P.plan_site(site, lab, geom)
    if plan.status == "planned":
        assert plan.spec.diameter_mm <= 3.5 + 1e-9
    lab, geom, site = phantom(ridge_width=3.0)
    plan = P.plan_site(site, lab, geom)
    assert plan.status == "not-possible"
    assert "bone wall" in plan.reason


def test_gap_limits_diameter():
    lab, geom, site = phantom(tooth_gap=6.5)
    plan = P.plan_site(site, lab, geom)
    assert plan.spec.diameter_mm <= 6.5 - 2 * 1.5 + 1e-9


def test_deterministic_and_saved_plan():
    lab, geom, site = phantom()
    a = P.implant_to_dict(P.plan_site(site, lab, geom))
    b = P.implant_to_dict(P.plan_site(site, lab, geom))
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


def test_between_implants_margin(tmp_path):
    lab, geom, _ = phantom(tooth_gap=24.0)
    sites = [ToothSite(fdi=f, jaw="lower", crest_lps=(x, 20.0, 30.0), axis_lps=(0, 0, -1.0), buccal_lps=(0, -1.0, 0),
                       gap_mesiodistal_mm=0.0) for f, x in ((35, 26.0), (36, 33.0))]
    plans = P.plan_all(sites, lab, geom)
    ok = [p for p in plans if p.status == "planned"]
    assert len(ok) == 2
    assert ok[1].clearances_mm["nearest implant"] >= 3.0
    P.save_plan(tmp_path / "plan.json", plans, "lower")
    data = json.loads((tmp_path / "plan.json").read_text())
    assert data["format"] == "implant-planner/guide-plan" and len(data["implants"]) == 2
    rep = P.safety_report(plans)
    assert "Site 35" in rep and "FAIL" not in rep


def test_prosthetic_axis_is_followed():
    lab, geom, site = phantom()
    crown = (30.0 + 8.0 * np.sin(np.radians(10)), 20.0, 30.0 + 8.0 * np.cos(np.radians(10)))
    plan = P.plan_site(site, lab, geom, crown_centre_lps=crown)
    ax = np.subtract(plan.apex_lps, plan.platform_lps)
    ax /= np.linalg.norm(ax)
    want = np.subtract(site.crest_lps, crown); want /= np.linalg.norm(want)
    assert np.degrees(np.arccos(np.clip(ax @ want, -1, 1))) <= 15.0 + 1e-6
    assert any(f.code == "PROSTHETIC_AXIS" for f in plan.findings)
