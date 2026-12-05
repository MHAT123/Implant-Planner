"""One-click run: case-folder discovery, segmentation cache, progress, plain-language
errors, the site-detection hook, and the full chain (alignment -> sites -> plan -> guide
-> REPORT.html) on the real CBCT when it is available."""
import json
import os
import sys
import textwrap
import types
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from phantom import write_phantom  # noqa: E402

pytest.importorskip("skimage")


@pytest.fixture(scope="module")
def phantom(tmp_path_factory):
    return write_phantom(tmp_path_factory.mktemp("phantom"))


# ------------------------------------------------------------------ discovery

def test_discover_case_folder(ct_series, tmp_path):
    from conftest import arch_mesh, write_stl
    from ImplantPlannerLib.casefiles import default_output_for, discover

    case = ct_series.parent
    write_stl(case / "Patient UPPER jaw.stl", arch_mesh())
    write_stl(case / "unterkiefer.stl", arch_mesh())
    (case / "opg.png").write_bytes(b"\x89PNG\r\n\x1a\n")
    (case / "scan.ply").write_text("ply")
    found = discover(case)
    assert Path(found.cbct) == ct_series
    assert [Path(s).name for s in found.scans] == ["Patient UPPER jaw.stl", "unterkiefer.stl"]
    assert Path(found.xray).name == "opg.png"
    assert any("scan.ply" in n for n in found.notes)
    assert default_output_for(case).name == f"{case.name} plan"
    # an earlier output folder inside the case is ignored
    (case / "old plan").mkdir()
    (case / "old plan" / "run_report.json").write_text("{}")
    (case / "old plan" / "x.stl").write_bytes(b"")
    assert len(discover(case).scans) == 2


def test_discover_volume_and_labels(phantom, tmp_path):
    import shutil

    from ImplantPlannerLib.casefiles import discover

    shutil.copy(phantom["cbct"], tmp_path / "scan.nrrd")
    shutil.copy(phantom["labels"], tmp_path / "scan_labels.nrrd")
    found = discover(tmp_path)
    assert Path(found.cbct).name == "scan.nrrd" and Path(found.labels).name == "scan_labels.nrrd"


@pytest.mark.parametrize("name,jaw", [
    ("upper.stl", "upper"), ("Maxilla_scan.stl", "upper"), ("OK.stl", "upper"), ("lower jaw.stl", "lower"),
    ("mandibular.stl", "lower"), ("UK.stl", "lower"), ("scan.stl", ""), ("upper_lower.stl", ""),
])
def test_guess_jaw(name, jaw):
    from ImplantPlannerLib.casefiles import guess_jaw

    assert guess_jaw(Path("/x") / name) == jaw


# ------------------------------------------------------------------ cache with a stand-in AI

FAKE_NNUNET = textwrap.dedent('''
    import os, shutil, sys
    from pathlib import Path

    def predict_entry_point_modelfolder():
        a = sys.argv
        out = Path(a[a.index("-o") + 1]); out.mkdir(parents=True, exist_ok=True)
        with open(os.environ["FAKE_NNUNET_CALLS"], "a") as f:
            f.write("call\\n")
        shutil.copyfile(os.environ["FAKE_NNUNET_LABELS"], out / "case.nii.gz")
''')


@pytest.fixture
def fake_ai(tmp_path, phantom, monkeypatch):
    """A stand-in for nnU-Net that returns the phantom labels and counts its calls."""
    import SimpleITK as sitk

    pkg = tmp_path / "fakeai" / "nnunetv2" / "inference"
    pkg.mkdir(parents=True)
    (pkg.parent / "__init__.py").write_text("")
    (pkg / "__init__.py").write_text("")
    (pkg / "predict_from_raw_data.py").write_text(FAKE_NNUNET)
    labels = tmp_path / "labels.nii.gz"
    sitk.WriteImage(sitk.ReadImage(str(phantom["labels"])), str(labels))
    model = tmp_path / "model" / "Dataset111_453CT" / "nnUNetTrainer__nnUNetPlans__3d_fullres"
    (model / "fold_0").mkdir(parents=True)
    (model / "fold_0" / "checkpoint_final.pth").write_bytes(b"weights v1")
    (model / "plans.json").write_text("{}")
    calls = tmp_path / "calls.txt"
    monkeypatch.syspath_prepend(str(tmp_path / "fakeai"))
    monkeypatch.setenv("PYTHONPATH", str(tmp_path / "fakeai") + os.pathsep + os.environ.get("PYTHONPATH", ""))
    monkeypatch.setenv("FAKE_NNUNET_CALLS", str(calls))
    monkeypatch.setenv("FAKE_NNUNET_LABELS", str(labels))
    import importlib

    importlib.invalidate_caches()
    return {"model": model.parents[1], "calls": calls, "checkpoint": model / "fold_0" / "checkpoint_final.pth"}


def _ncalls(p):
    return len(p.read_text().splitlines()) if p.exists() else 0


def test_segmentation_cache_reuses_and_matches(fake_ai, phantom, tmp_path):
    import evaluate
    import run_pipeline

    cache = tmp_path / "cache"
    base = ["--cbct", str(phantom["cbct"]), "--nnunet-model", str(fake_ai["model"]), "--device", "cpu",
            "--cache-dir", str(cache), "--no-stl", "-q"]
    assert run_pipeline.main(base + ["-o", str(tmp_path / "a")]) == 0
    assert _ncalls(fake_ai["calls"]) == 1
    assert run_pipeline.main(base + ["-o", str(tmp_path / "b")]) == 0
    assert _ncalls(fake_ai["calls"]) == 1, "second run must reuse the cached segmentation"
    ha, hb = evaluate.tree_hashes(tmp_path / "a"), evaluate.tree_hashes(tmp_path / "b")
    assert ha == hb, "a cached re-run must give byte-identical outputs"

    # a different model is a cache miss
    fake_ai["checkpoint"].write_bytes(b"weights v2")
    assert run_pipeline.main(base + ["-o", str(tmp_path / "c")]) == 0
    assert _ncalls(fake_ai["calls"]) == 2
    # a damaged cache entry is ignored and recomputed
    for p in (cache / "segmentation").glob("*.nrrd"):
        p.write_bytes(b"broken")
    assert run_pipeline.main(base + ["-o", str(tmp_path / "d")]) == 0
    assert _ncalls(fake_ai["calls"]) == 3
    # --no-cache always recomputes
    assert run_pipeline.main(base + ["--no-cache", "-o", str(tmp_path / "e")]) == 0
    assert _ncalls(fake_ai["calls"]) == 4


def test_ai_missing_is_explained(phantom, tmp_path, monkeypatch):
    from ImplantPlannerLib import headless

    monkeypatch.setattr(headless, "_nnunet_command", lambda: None)
    res = headless.run(headless.HeadlessInputs(cbct=str(phantom["cbct"]), output_folder=str(tmp_path / "o"),
                                               nnunet_model=str(tmp_path)), log=lambda _t: None)
    assert not res.ok
    text = (tmp_path / "o" / "summary.txt").read_text()
    assert "not installed" in text and "installer" in text


# ------------------------------------------------------------------ progress, errors

def test_progress_events_and_plain_errors(phantom, tmp_path):
    from ImplantPlannerLib.headless import STEPS, HeadlessInputs, run

    events = []
    res = run(HeadlessInputs(cbct=str(phantom["cbct"]), labels=str(phantom["labels"]), output_folder=str(tmp_path / "o"),
                             sites=["36:not-a-point"]), log=lambda _t: None, progress=events.append)
    steps = [e["step"] for e in events if e["state"] != "running"]
    assert steps == [k for k, _, _ in STEPS if k != "guide"] or steps == [k for k, _, _ in STEPS]
    fr = [e["fraction"] for e in events]
    assert fr == sorted(fr) and fr[-1] == 1.0
    st = res.stages["implant_sites"]
    assert st["status"] == "failed" and "FDI:x,y,z" in st["detail"] and "Traceback" not in st["detail"]
    assert "Traceback" in (tmp_path / "o" / "run_debug.log").read_text()
    html = (tmp_path / "o" / "REPORT.html").read_text()
    assert "Implant sites" in html and "Failed" in html


def test_cancel_stops_cleanly(phantom, tmp_path):
    from ImplantPlannerLib.headless import HeadlessInputs, run

    res = run(HeadlessInputs(cbct=str(phantom["cbct"]), labels=str(phantom["labels"]), output_folder=str(tmp_path / "o")),
              log=lambda _t: None, cancel=lambda: True)
    assert not res.ok and "Stopped by the user" in res.stopped
    assert json.loads((tmp_path / "o" / "run_report.json").read_text())["stopped"]


def test_unwritable_output_is_explained(phantom, tmp_path):
    from ImplantPlannerLib.headless import HeadlessInputs, run

    blocker = tmp_path / "file"
    blocker.write_text("x")
    res = run(HeadlessInputs(cbct=str(phantom["cbct"]), labels=str(phantom["labels"]),
                             output_folder=str(blocker / "out")), log=lambda _t: None)
    assert not res.ok and "output folder" in res.stopped


def test_friendly_messages():
    from ImplantPlannerLib.friendly import explain

    assert "memory" in explain(MemoryError())
    assert "not found" in explain(FileNotFoundError(2, "x", "/a/b.stl"))
    assert "permission" in explain(PermissionError(13, "x", "/a")).lower()
    assert "run_debug.log" in explain(RuntimeError("boom"))


# ------------------------------------------------------------------ site detection hook

def test_site_detector_hook_and_manual_override(phantom, tmp_path, monkeypatch):
    """A detector module is used when present; a manual site replaces the same FDI."""
    import ImplantPlannerLib
    from ImplantPlannerLib import placement as P
    from ImplantPlannerLib.headless import HeadlessInputs, run

    calls = []

    def detect_sites(labels, geometry, image=None):
        calls.append(image is not None)
        return [P.site_from_point(labels, geometry, "lower", 31, (0.0, 1.0, -4.0))]

    mod = types.ModuleType("ImplantPlannerLib.site_detection")
    mod.detect_sites = detect_sites
    monkeypatch.setitem(sys.modules, "ImplantPlannerLib.site_detection", mod)
    monkeypatch.setattr(ImplantPlannerLib, "site_detection", mod, raising=False)

    res = run(HeadlessInputs(cbct=str(phantom["cbct"]), labels=str(phantom["labels"]), output_folder=str(tmp_path / "a"),
                             export_stl=False), log=lambda _t: None)
    st = res.stages["implant_sites"]["result"]
    assert calls == [True] and st["detector"] == "installed"
    assert [(s["fdi"], s["source"]) for s in st["sites"]] == [(31, "detected")]

    res = run(HeadlessInputs(cbct=str(phantom["cbct"]), labels=str(phantom["labels"]), output_folder=str(tmp_path / "b"),
                             export_stl=False, sites=["31:5,1,-4"]), log=lambda _t: None)
    assert [(s["fdi"], s["source"]) for s in res.stages["implant_sites"]["result"]["sites"]] == [(31, "manual")]

    res = run(HeadlessInputs(cbct=str(phantom["cbct"]), labels=str(phantom["labels"]), output_folder=str(tmp_path / "c"),
                             export_stl=False, auto_sites=False), log=lambda _t: None)
    assert "skipped" in res.stages["implant_sites"]["result"]


def test_no_detector_no_sites_says_what_to_do(phantom, tmp_path, monkeypatch):
    from ImplantPlannerLib import headless_stages as HS
    from ImplantPlannerLib.headless import HeadlessInputs, run

    monkeypatch.setattr(HS, "load_site_detector", lambda: None)
    res = run(HeadlessInputs(cbct=str(phantom["cbct"]), labels=str(phantom["labels"]), output_folder=str(tmp_path / "o"),
                             export_stl=False), log=lambda _t: None)
    assert "--site" in res.stages["implant_sites"]["result"]["skipped"]
    assert res.stages["surgical_guide"]["result"] == {"skipped": "no implant to guide"}


# ------------------------------------------------------------------ the whole chain on a real CBCT

REAL = [Path(os.environ.get("IMPLANT_TEST_DATA", "/nonexistent")) / "pre_cbct.nii.gz",
        ROOT / "data" / "slicer-cbct-dental-surgery" / "downloads" / "PreDentalSurgery.gipl.gz"]
REAL_CBCT = next((p for p in REAL if p.exists()), None)
REF_LABELS = Path(__file__).parent / "data" / "PreDentalSurgery_labels.nii.gz"


@pytest.mark.skipif(REAL_CBCT is None, reason="run: python tools/fetch_datasets.py slicer-cbct-dental-surgery")
def test_one_click_real_case_scan_to_guide(tmp_path):
    """Drop one case folder (real CBCT, segmentation with 36 and 46 removed, a stand-in
    lower scan moved by a known transform, file name without a jaw word) and get the
    aligned scan, two planned implants and a printable guide; twice, byte-identical."""
    import evaluate
    import make_demo_case

    case = tmp_path / "Patient 1"
    make_demo_case.main(REAL_CBCT, REF_LABELS, case)
    (case / "lower_scan.stl").rename(case / "scan.stl")  # jaw must be found by fitting
    truth = json.loads((case / "truth.json").read_text())
    (case / "truth.json").unlink()
    sites = [f"--site={fdi}:{','.join(f'{v:.2f}' for v in pt)}" for fdi, pt in sorted(truth["sites"].items())]

    res = evaluate.determinism([str(case), "--no-stl", "--no-auto-sites"] + sites, str(tmp_path / "det"))
    assert res["identical"], res["differ"]
    assert res["exit_codes"] == [0, 0]
    out = tmp_path / "det" / "run1"
    rep = json.loads((out / "run_report.json").read_text())
    al = rep["stages"]["scan_alignment"]["result"]
    assert al["scans"][0]["jaw"] == "lower" and al["scans"][0]["accepted"] and al["scans"][0]["jaw_from"] == "best fit"
    imps = rep["stages"]["implant_planning"]["result"]["implants"]
    assert [i["site_fdi"] for i in imps] == [36, 46] and all(i["status"] == "planned" for i in imps)
    g = rep["stages"]["surgical_guide"]["result"]["guides"]["lower"]
    assert g["ok_to_print"] and [s["site_fdi"] for s in g["sleeves"]] == [36, 46]
    assert (out / "guide" / "lower" / "surgical_guide.stl").exists()
    # the aligned scan lands where the known transform says
    from ImplantPlannerLib.registration import transform_points
    from ImplantPlannerLib.stl_check import read_stl

    moved = read_stl(case / "scan.stl").reshape(-1, 3)
    aligned = read_stl(out / "registration" / "lower_scan_aligned_LPS.stl").reshape(-1, 3)
    expect = transform_points(np.array(truth["scan_to_cbct"]), moved)
    assert np.abs(aligned - expect).max() < 0.25
    assert "Ready for your review" in (out / "REPORT.html").read_text()


@pytest.mark.skipif(REAL_CBCT is None, reason="run: python tools/fetch_datasets.py slicer-cbct-dental-surgery")
def test_fully_automatic_sites_and_dentist_choice(tmp_path):
    """No sites given: the detector finds the two simulated extractions and both are
    planned and guided. --only-sites 46 plans exactly the dentist's choice."""
    import run_pipeline
    import make_demo_case

    case = tmp_path / "Patient 3"
    make_demo_case.main(REAL_CBCT, REF_LABELS, case)
    (case / "truth.json").unlink()
    assert run_pipeline.main([str(case), "--no-stl", "-q", "-o", str(tmp_path / "auto")]) == 0
    rep = json.loads((tmp_path / "auto" / "run_report.json").read_text())
    st = rep["stages"]["implant_sites"]["result"]
    assert [(s["fdi"], s["source"]) for s in st["sites"]] == [(36, "detected"), (46, "detected")]
    assert {c["fdi"] for c in st["candidates"] if c["proposed"]} == {36, 46}
    assert (tmp_path / "auto" / "sites" / "dentition.json").exists()
    imps = rep["stages"]["implant_planning"]["result"]["implants"]
    assert [i["site_fdi"] for i in imps] == [36, 46] and all(i["status"] == "planned" for i in imps)
    assert rep["stages"]["surgical_guide"]["result"]["guides"]["lower"]["ok_to_print"]

    assert run_pipeline.main([str(case), "--no-stl", "--no-guide", "-q", "--only-sites", "46", "-o", str(tmp_path / "one")]) == 0
    rep = json.loads((tmp_path / "one" / "run_report.json").read_text())
    assert [i["site_fdi"] for i in rep["stages"]["implant_planning"]["result"]["implants"]] == [46]


@pytest.mark.skipif(REAL_CBCT is None, reason="run: python tools/fetch_datasets.py slicer-cbct-dental-surgery")
def test_cbct_only_case_says_no_guide_or_makes_a_lower_precision_one(tmp_path):
    """CBCT only (no intraoral scan): the report's top line says there is no guide. With
    --cbct-guide a guide is made on the CBCT tooth surface, marked LOWER PRECISION in the
    file name, guide_report.txt and REPORT.html, and the run is byte-identical twice."""
    import evaluate
    import run_pipeline
    import make_demo_case
    from ImplantPlannerLib import cbct_guide as CG

    case = tmp_path / "Patient CBCT only"
    make_demo_case.main(REAL_CBCT, REF_LABELS, case)
    for name in ("lower_scan.stl", "truth.json"):
        (case / name).unlink()

    assert run_pipeline.main([str(case), "--no-stl", "-q", "-o", str(tmp_path / "plain")]) == 0
    head = _headline(tmp_path / "plain")
    assert "NO LOWER GUIDE" in head and "CBCT-only guide" in head, head
    assert not (tmp_path / "plain" / "guide" / "lower").exists()

    res = evaluate.determinism([str(case), "--no-stl", "--cbct-guide"], str(tmp_path / "det"))
    assert res["identical"], res["differ"]
    assert res["exit_codes"] == [0, 0]
    out = tmp_path / "det" / "run1"
    rep = json.loads((out / "run_report.json").read_text())
    g = rep["stages"]["surgical_guide"]["result"]["guides"]["lower"]
    assert g["cbct_only"] and g["ok_to_print"] and [s["site_fdi"] for s in g["sleeves"]] == [36, 46]
    assert g["stl"] == f"guide/lower/{CG.STL_NAME}" and "LOWER-PRECISION" in CG.STL_NAME
    assert (out / g["stl"]).exists() and not (out / "guide" / "lower" / "surgical_guide.stl").exists()
    greport = (out / "guide" / "lower" / "guide_report.txt").read_text()
    assert greport.startswith(CG.BANNER) and "OK TO PRINT (CBCT-only, lower precision" in greport
    gj = json.loads((out / "guide" / "lower" / "guide_report.json").read_text())
    assert "LOWER PRECISION" in gj["source"] and gj["precision_note"] == CG.BANNER
    head = _headline(out)
    assert "CBCT-only (LOWER PRECISION)" in head and "Ready for your review" not in head, head
    assert "LOWER PRECISION" in (out / "REPORT.html").read_text()


def _headline(out):
    from ImplantPlannerLib.headless import report_verdict

    return report_verdict(json.loads((out / "run_report.json").read_text()))["headline"]
