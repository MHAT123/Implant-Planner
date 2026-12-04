import hashlib
from collections import Counter

import numpy as np
import pytest

from ImplantPlannerLib.implant_library import (
    implant_mesh,
    library_sources,
    load_library,
    mesh_volume,
    place_mesh,
    safety_envelope_radius,
    write_stl,
)


@pytest.fixture(scope="module")
def lib():
    return load_library()


def test_library_loads_sorted_and_sane(lib):
    assert len(lib) >= 30
    keys = [(s.diameter_mm, s.length_mm) for s in lib]
    assert keys == sorted(keys)
    assert len(set(keys)) == len(keys)
    for s in lib:
        assert s.system == "Neodent GM Helix"
        assert s.diameter_mm > 0 and s.length_mm > 0 and s.apex_diameter_mm > 0 and s.platform_diameter_mm > 0
        assert s.apex_diameter_mm <= s.platform_diameter_mm
        assert s.apex_diameter_mm <= s.diameter_mm
    refs = [s.reference for s in lib if s.reference]
    assert len(refs) == len(set(refs))


def test_sources_present(lib):
    src = library_sources()
    assert len(src) >= 1
    for s in src:
        assert s["url"].startswith("https://") and s["title"] and s["accessed"]


def _edge_counts(faces):
    e = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    return Counter(map(tuple, np.sort(e, axis=1).tolist())), Counter(map(tuple, e.tolist()))


@pytest.mark.parametrize("threads", [False, True])
def test_mesh_watertight_and_oriented(lib, threads):
    for spec in (lib[0], lib[len(lib) // 2], lib[-1]):
        v, f = implant_mesh(spec, segments=32, threads=threads)
        assert v.dtype == np.float64 and v.shape[1] == 3 and f.shape[1] == 3
        undirected, directed = _edge_counts(f)
        assert all(c == 2 for c in undirected.values())
        # consistent orientation: each directed edge used exactly once
        assert all(c == 1 for c in directed.values())
        # no degenerate faces
        a = np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1)
        assert a.min() > 0
        assert np.isclose(v[:, 2].min(), 0.0) and np.isclose(v[:, 2].max(), spec.length_mm)


def test_volume_positive_close_to_frustum(lib):
    for spec in lib:
        v, f = implant_mesh(spec, segments=64, threads=False)
        vol = mesh_volume(v, f)
        # numerical integral of pi r(z)^2 over the envelope
        z = np.linspace(0, spec.length_mm, 20001)
        r = safety_envelope_radius(spec, z)
        ref = float(np.trapezoid(np.pi * r * r, z)) if hasattr(np, "trapezoid") else float(np.trapz(np.pi * r * r, z))
        assert vol > 0
        assert abs(vol - ref) / ref < 0.03
        # bounded by the cylinder and above the apex-diameter cylinder (minus dome)
        cyl = np.pi * (spec.diameter_mm / 2) ** 2 * spec.length_mm
        assert vol < cyl
        assert vol > 0.5 * np.pi * (spec.apex_diameter_mm / 2) ** 2 * spec.length_mm
        vt = mesh_volume(*implant_mesh(spec, segments=64, threads=True))
        assert 0 < vt <= vol + 1e-9


def test_envelope_radius(lib):
    s = lib[0]
    assert safety_envelope_radius(s, 0.0) == pytest.approx(s.diameter_mm / 2)
    assert safety_envelope_radius(s, -1.0) == 0.0
    assert safety_envelope_radius(s, s.length_mm + 0.1) == 0.0
    z = np.linspace(0, s.length_mm, 200)
    r = safety_envelope_radius(s, z)
    assert np.all(np.diff(r) <= 1e-12)  # monotonically non-increasing toward apex
    assert r.max() <= s.diameter_mm / 2 + 1e-12


def test_place_mesh(lib):
    spec = lib[5]
    v, f = implant_mesh(spec, segments=24)
    platform = np.array([10.0, -20.0, 30.0])
    direction = np.array([0.2, 0.3, -1.0])
    direction /= np.linalg.norm(direction)
    apex = platform + spec.length_mm * direction
    w = place_mesh(v, platform, apex)
    top_c, apex_c = len(v) - 2, len(v) - 1
    np.testing.assert_allclose(w[top_c], platform, atol=1e-9)
    np.testing.assert_allclose(w[apex_c], apex, atol=1e-9)
    # rigid: distances preserved, orientation preserved (volume sign)
    np.testing.assert_allclose(np.linalg.norm(w - w[top_c], axis=1), np.linalg.norm(v - v[top_c], axis=1), atol=1e-9)
    assert mesh_volume(w, f) == pytest.approx(mesh_volume(v, f), rel=1e-9)
    # axis parallel to x also works
    w2 = place_mesh(v, (0, 0, 0), (spec.length_mm, 0, 0))
    np.testing.assert_allclose(w2[apex_c], [spec.length_mm, 0, 0], atol=1e-9)


def test_stl_deterministic(lib, tmp_path):
    spec = lib[3]
    digests = []
    for i in range(2):
        v, f = implant_mesh(spec)
        w = place_mesh(v, (1, 2, 3), (1, 2, 3 + spec.length_mm))
        p = write_stl(tmp_path / f"a{i}.stl", w, f, name=spec.reference or "implant")
        data = p.read_bytes()
        assert len(data) == 84 + 50 * len(f)
        digests.append(hashlib.sha256(data).hexdigest())
    assert digests[0] == digests[1]


def test_stl_readable_by_stl_check(lib, tmp_path):
    from ImplantPlannerLib.stl_check import read_stl

    spec = lib[0]
    v, f = implant_mesh(spec, segments=16)
    p = write_stl(tmp_path / "x.stl", v, f)
    out = read_stl(p)
    tris = out[0] if isinstance(out, tuple) else out
    assert np.asarray(tris).reshape(-1, 3, 3).shape[0] == len(f)
