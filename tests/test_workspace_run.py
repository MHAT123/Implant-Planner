"""The clinical workspace wired to the real planner: case folder -> Run -> review ->
adjust -> guide export, driven through the real widgets (PySide6, offscreen) with the
real providers (ui/providers.py). Skipped without PySide6."""
import importlib.util
import json
import os
import shutil
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

pytestmark = pytest.mark.skipif(importlib.util.find_spec("PySide6") is None, reason="PySide6 not installed")


@pytest.fixture(scope="module")
def qtmod():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    try:
        from PySide6 import QtCore, QtGui, QtWidgets
    except ImportError as e:  # missing system GL libraries
        pytest.skip(str(e))
    qt = types.ModuleType("qt")
    for mod in (QtCore, QtGui, QtWidgets):
        for name in dir(mod):
            if name.startswith("Q"):
                setattr(qt, name, getattr(mod, name))
    sys.modules["qt"] = qt
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    return qt, app


@pytest.fixture
def no_dialogs(qtmod, monkeypatch):
    qt, _ = qtmod
    shown = []
    monkeypatch.setattr(qt.QMessageBox, "information", staticmethod(lambda *a, **k: shown.append(("info", a[2]))))
    monkeypatch.setattr(qt.QMessageBox, "warning", staticmethod(lambda *a, **k: shown.append(("warn", a[2]))))
    monkeypatch.setattr(qt.QMessageBox, "exec", lambda self: shown.append(("box", self.text())))
    return shown


def _workspace(qtmod, tmp_path):
    from ImplantPlannerLib.ui.hooks import Hooks
    from ImplantPlannerLib.ui.providers import WorkspaceBackend, install
    from ImplantPlannerLib.ui.shell import DentalWorkspace

    hooks = Hooks()
    backend = install(hooks, WorkspaceBackend(cache_dir=str(tmp_path / "cache"), auto_download=False,
                                              model_finder=lambda: ""))
    ws = DentalWorkspace(hooks=hooks)
    ws.resize(480, 1000)
    ws.show()
    return ws, backend


def test_run_without_sites_explains_and_shows_progress(qtmod, no_dialogs, tmp_path, monkeypatch):
    from phantom import write_phantom
    from ImplantPlannerLib import headless_stages as HS

    monkeypatch.setattr(HS, "load_site_detector", lambda: None)  # the case where no site can be found

    qt, app = qtmod
    case = tmp_path / "Phantom case"
    p = write_phantom(case)
    p["labels"].rename(case / "phantom_labels.nrrd") if p["labels"].name != "phantom_labels.nrrd" else None
    ws, backend = _workspace(qtmod, tmp_path)
    ws.choose_case_folder(str(case))
    assert ws.case.inputs["cbct"].endswith("phantom_cbct.nrrd") and ws.case.inputs["labels"].endswith("phantom_labels.nrrd")
    ws.run_automatic()
    app.processEvents()
    panel = ws.panels["import"]
    assert panel.progress.value() == 100
    assert ws.step == "import"  # nothing to review: no sites
    box = [t for kind, t in no_dialogs if kind == "box"]
    assert box and "no implants planned" in box[0]
    assert (Path(ws.case.inputs["output"]) / "REPORT.html").exists()
    assert panel.run_btn.text() == "Run automatic plan"


def test_bad_site_text_is_refused_plainly(qtmod, no_dialogs, tmp_path):
    ws, _ = _workspace(qtmod, tmp_path)
    ws.new_case()
    ws.set_sites("36:1,2,3 nonsense 99:1,1,1")
    assert ws.case.inputs["sites"] == ["36:1,2,3"]
    msgs = " ".join(t for _, t in no_dialogs)
    assert "FDI:x,y,z" in msgs and "99" in msgs


REAL = [Path(os.environ.get("IMPLANT_TEST_DATA", "/nonexistent")) / "pre_cbct.nii.gz",
        ROOT / "data" / "slicer-cbct-dental-surgery" / "downloads" / "PreDentalSurgery.gipl.gz"]
REAL_CBCT = next((p for p in REAL if p.exists()), None)


@pytest.mark.skipif(REAL_CBCT is None, reason="needs the PreDentalSurgery CBCT (tools/fetch_datasets.py)")
def test_workspace_scan_to_guide_on_real_cbct(qtmod, no_dialogs, tmp_path, monkeypatch):
    import make_demo_case
    from ImplantPlannerLib.ui.hooks import Adjustment

    qt, app = qtmod
    case = tmp_path / "Patient 2"
    make_demo_case.main(REAL_CBCT, ROOT / "tests" / "data" / "PreDentalSurgery_labels.nii.gz", case)
    ws, backend = _workspace(qtmod, tmp_path)
    ws.choose_case_folder(str(case))
    assert ws.case.inputs["lower"].endswith("lower_scan.stl")
    # no sites typed: the detector proposes them
    events = []
    ws.hooks.on("plan-changed", lambda plan: events.append(len(plan)))
    ws.run_automatic()
    app.processEvents()
    assert ws.step == "review", no_dialogs
    assert [i.site_fdi for i in ws.plan] == [36, 46]
    assert ws.case.sites == (36, 46) and ws.case.status in ("safe", "caution")
    assert "Ready for your review" in ws.last_verdict["headline"]
    table = ws.panels["review"].table
    assert table.rowCount() == 2

    # the dentist confirms only 46 in the site picker; the plan is made again (cached segmentation)
    from ImplantPlannerLib.ui import site_picker

    real_exec = qt.QDialog.exec

    def confirm_46(dialog):
        picker = dialog.findChild(site_picker.SitePicker)
        picker.selection.set(36, False)
        picker.confirm()
        return 1

    monkeypatch.setattr(qt.QDialog, "exec", confirm_46)
    assert ws.choose_sites() == [46]
    monkeypatch.setattr(qt.QDialog, "exec", real_exec)
    assert [i.site_fdi for i in ws.plan] == [46]
    ws.case.inputs["selected_sites"] = None
    ws.run_automatic()
    assert [i.site_fdi for i in ws.plan] == [36, 46]

    # adjust 46 by 0.5 mm buccal: re-measured with the placement rules
    ws.select_site(46)
    ws.go("adjust")
    before = ws._implant(46)
    ws.adjust(Adjustment(buccal_mm=0.5))
    after = ws._implant(46)
    assert after.platform_lps != before.platform_lps and after.clearances_mm != before.clearances_mm
    assert any(f.code == "MANUAL" for f in after.findings)
    ws.undo()
    assert ws._implant(46).platform_lps == before.platform_lps

    # export the guide for the plan as shown
    out = tmp_path / "export"
    monkeypatch.setattr(qt.QFileDialog, "getExistingDirectory", staticmethod(lambda *a, **k: str(out)))
    ws.go("guide")
    ws.export_guide()
    assert (out / "lower" / "surgical_guide.stl").exists() and (out / "plan_lower.json").exists()
    assert (out / "REPORT.html").exists() or (out / "REPORT.pdf").exists()
    assert any(kind == "info" and "OK to print" in t for kind, t in no_dialogs), no_dialogs


@pytest.mark.skipif(REAL_CBCT is None, reason="needs the PreDentalSurgery CBCT (tools/fetch_datasets.py)")
def test_workspace_cbct_only_guide_switch(qtmod, no_dialogs, tmp_path, monkeypatch):
    """CBCT-only case in the workspace: the verdict says there is no guide; ticking
    'CBCT-only guide' exports a guide marked LOWER PRECISION."""
    import make_demo_case
    from ImplantPlannerLib import cbct_guide as CG
    from ImplantPlannerLib.ui.shell import ImportPanel

    qt, app = qtmod
    case = tmp_path / "Patient 4"
    make_demo_case.main(REAL_CBCT, ROOT / "tests" / "data" / "PreDentalSurgery_labels.nii.gz", case)
    for name in ("lower_scan.stl", "truth.json"):
        (case / name).unlink()
    ws, backend = _workspace(qtmod, tmp_path)
    ws.choose_case_folder(str(case))
    ws.run_automatic()
    app.processEvents()
    assert [i.site_fdi for i in ws.plan] == [36, 46]
    assert "NO LOWER GUIDE" in ws.last_verdict["headline"]

    out = tmp_path / "export"
    monkeypatch.setattr(qt.QFileDialog, "getExistingDirectory", staticmethod(lambda *a, **k: str(out)))
    ws.go("guide")
    ws.export_guide()
    assert not (out / "lower").exists()
    assert any("CBCT-only guide" in t for _, t in no_dialogs), no_dialogs

    panel = ws.panels["import"]
    assert isinstance(panel, ImportPanel)
    panel.cbct_guide.setChecked(True)
    assert ws.case.inputs["cbct_guide"] is True
    no_dialogs.clear()
    ws.export_guide()
    assert (out / "lower" / CG.STL_NAME).exists()
    assert (out / "lower" / "guide_report.txt").read_text().startswith(CG.BANNER)
    assert any(kind == "info" and "LOWER PRECISION" in t and "OK to print" in t for kind, t in no_dialogs), no_dialogs
