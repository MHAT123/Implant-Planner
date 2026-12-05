"""Browser planner: the .ipcase case file and the defaults the browser uses for scans without a plan.

The browser side is tested with Playwright (web/tests/e2e.js) and Node (web/tests/readers.test.mjs);
see web/README.md."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
pytest.importorskip("skimage")


def _decode16(raw: bytes, shape):
    n = int(np.prod(shape))
    b = np.frombuffer(raw, np.uint8)
    d = (b[:n].astype(np.uint16) | (b[n:2 * n].astype(np.uint16) << 8)).reshape(shape)
    return (np.cumsum(d.astype(np.int64), axis=-1) & 0xFFFF).astype(np.uint16).view(np.int16)


def test_code16_and_package_roundtrip(tmp_path):
    from ImplantPlannerLib.webcase import code16, read_package, write_package

    rng = np.random.default_rng(0)
    v = rng.integers(-32768, 32767, size=(3, 5, 7), dtype=np.int16)
    assert np.array_equal(_decode16(code16(v), v.shape), v)
    blobs = {"a": b"hello" * 100, "b": code16(v)}
    p = tmp_path / "x.ipcase"
    write_package(p, {"format": "implant-planner/web-case", "version": 1}, blobs)
    h, back = read_package(p)
    assert back == blobs and h["blobs"]["a"]["raw_length"] == 500
    # deterministic: same input, same bytes
    write_package(tmp_path / "y.ipcase", {"format": "implant-planner/web-case", "version": 1}, blobs)
    assert p.read_bytes() == (tmp_path / "y.ipcase").read_bytes()


def test_browser_defaults_are_current():
    import build_web_data

    shipped = json.loads((ROOT / "web" / "data" / "defaults.json").read_text())
    assert shipped == json.loads(json.dumps(build_web_data.defaults())), "run: python tools/build_web_data.py"


def test_export_from_a_planner_run(tmp_path):
    """Plan a synthetic lower jaw with tooth 36 missing, export it for the browser, and check
    that the shipped distance maps give the planner's own clearances."""
    import SimpleITK as sitk

    import export_web_case
    from dentition_phantom import make
    from ImplantPlannerLib.headless import HeadlessInputs, run
    from ImplantPlannerLib.webcase import read_package

    labels, geom, _ = make("lower", missing=(36,))
    top = labels[-8:, 30:120, 30:140]
    top[top == 0] = 1  # a piece of maxilla, so the segmentation check passes
    grey = np.choose(labels, [-800, 900, 900, 1600, 1600, 200]).astype(np.int16)
    case = tmp_path / "Phantom"
    case.mkdir()
    for name, arr in (("cbct.nrrd", grey), ("cbct_labels.nrrd", labels)):
        img = sitk.GetImageFromArray(arr)
        img.SetSpacing(geom.spacing)
        img.SetOrigin(geom.origin)
        sitk.WriteImage(img, str(case / name))
    out = tmp_path / "Phantom plan"
    res = run(HeadlessInputs(cbct=str(case / "cbct.nrrd"), labels=str(case / "cbct_labels.nrrd"), output_folder=str(out),
                             export_stl=False, design_guide=False), log=lambda t: None)
    assert not res.stopped, res.stopped
    plan = json.loads((out / "plan" / "plan_lower.json").read_text())
    planned = [im for im in plan["implants"] if im["status"] != "not-possible"]
    assert planned, "the phantom should get an implant at 36"
    verify = tmp_path / "verify.json"
    written = export_web_case.export(out, cbct=str(case / "cbct.nrrd"), verify=str(verify), log=lambda t: None)
    assert [p.name for p in written] == ["lower.ipcase"]
    h, blobs = read_package(written[0])
    assert h["format"] == "implant-planner/web-case" and h["jaw"] == "lower" and h["name"] == "Phantom (lower)"
    assert set(h["fields"]["sites"]) == {str(im["site_fdi"]) for im in planned}
    # every full-detail block decodes to the scanner's own voxels
    V = h["vol"]
    i0, j0, k0 = V["crop_ijk"]
    for b in V["bricks"]:
        dx, dy, dz = b["dims"]
        n = dx * dy * dz
        got = _decode16(blobs["vol_hi"][b["byte"]: b["byte"] + 2 * n], (dz, dy, dx))
        ox, oy, oz = b["offset"]
        assert np.array_equal(got, grey[k0 + oz: k0 + oz + dz, j0 + oy: j0 + oy + dy, i0 + ox: i0 + ox + dx])
    # the shipped maps give the planner's clearances, rounded down by at most 0.001 mm
    ver = json.loads(verify.read_text())
    for site, poses in ver["poses"].items():
        for q in poses:
            for k, v in q["engine"].items():
                assert q["engine_on_shipped_maps"][k] <= v + 1e-9
                assert v - q["engine_on_shipped_maps"][k] < 2e-3
    # the plan's own pose reproduces the plan's clearances
    for im in planned:
        q0 = ver["poses"][str(im["site_fdi"])][0]
        for k, v in im["clearances_mm"].items():
            if k != "nearest implant":
                assert abs(q0["engine"][k] - v) < 6e-4
