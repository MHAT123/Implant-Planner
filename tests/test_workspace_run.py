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
    ws = DentalWorkspace(hooks=hooks)  # the case library: tmp folder (conftest)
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

    # keep a real manual change that keeps every margin, then export the case as shown
    for move in (Adjustment(mesial_mm=0.2), Adjustment(mesial_mm=-0.2), Adjustment(buccal_mm=-0.2), Adjustment(depth_mm=-0.2)):
        ws.adjust(move)
        if ws._implant(46).status == "planned":
            break
        ws.undo()
    adjusted = ws._implant(46)
    assert adjusted.status == "planned" and adjusted.platform_lps != before.platform_lps
    out = tmp_path / "export"
    monkeypatch.setattr(qt.QFileDialog, "getExistingDirectory", staticmethod(lambda *a, **k: str(out)))
    ws.go("guide")
    result = ws.export_guide()
    folder = Path(result["folder"])
    assert folder.parent == out and folder.name.startswith(ws.case.case_id), result
    assert (folder / "guide" / "lower" / "surgical_guide.stl").exists()
    assert (folder / "plan" / "plan_lower.json").exists() and (folder / "plan" / "implant_46.stl").exists()
    assert (folder / "REPORT.html").exists() and (folder / "models").is_dir() and (folder / "scans").is_dir()
    assert Path(result["zip"]).exists() and (folder / "MANIFEST.txt").exists()
    saved = json.loads((folder / "plan" / "plan_lower.json").read_text())
    i46 = next(i for i in saved["implants"] if i["site_fdi"] == 46)
    assert tuple(i46["platform_lps"]) == adjusted.platform_lps  # the export carries the manual change
    assert any(kind == "box" and "OK to print" in t for kind, t in no_dialogs), no_dialogs
    zip_bytes = Path(result["zip"]).read_bytes()

    # Close Slicer (new workspace, new backend), reopen the case from the library: the plan is
    # loaded again from the cached segmentation and the manual change at 46 is back, re-measured.
    case_id = ws.case.case_id
    ws.close()
    ws2, backend2 = _workspace(qtmod, tmp_path)
    assert ws2.step == "cases"
    row = next(c for c in ws2.cases if c.case_id == case_id)
    assert row.sites == (36, 46) and "46" in row.adjusted and row.stage == "guide"
    ws2.open_case(row)
    assert ws2.step == "guide", no_dialogs
    back = ws2._implant(46)
    assert back.platform_lps == adjusted.platform_lps and back.apex_lps == adjusted.apex_lps
    assert back.spec == adjusted.spec and back.clearances_mm == adjusted.clearances_mm
    assert any(f.code == "MANUAL" for f in back.findings)
    assert ws2._implant(36) == next(p for p in backend2.plan(ws2.case) if p.site_fdi == 36)
    # same plan, same export: byte-identical .zip
    result2 = ws2.export_guide()
    assert Path(result2["zip"]).read_bytes() == zip_bytes
    # Reset to automatic drops the saved change
    ws2.select_site(46)
    ws2.reset_site()
    assert ws2.library.load(case_id).adjusted == {}


def test_drop_starts_a_case_that_survives_a_restart(qtmod, no_dialogs, tmp_path, monkeypatch):
    """Drag a scanner folder onto the case list: a saved case; rename, reopen, add a scan, delete."""
    from conftest import arch_mesh, make_ct_series, write_stl

    qt, app = qtmod
    drop = tmp_path / "From the CD"
    make_ct_series(drop / "DICOM", n=12)
    write_stl(drop / "lower.stl", arch_mesh())
    ws, _ = _workspace(qtmod, tmp_path)
    assert ws.step == "cases" and ws.panels["cases"].empty_hint.isVisibleTo(ws)

    mime = qt.QMimeData()
    mime.setUrls([qt.QUrl.fromLocalFile(str(drop))])
    ev = qt.QDropEvent(qt.QPointF(10, 10), qt.Qt.CopyAction, mime, qt.Qt.LeftButton, qt.Qt.NoModifier)
    ws.dropEvent(ev)
    assert ws.step == "import" and ws.case.case_id == "IP-0001"
    assert ws.case.inputs["lower"].endswith("lower.stl") and ws.case.patient == "From the CD"
    assert "12 DICOM slices" in ws.panels["import"].status_line.text()

    # dropping a second scan on the open case adds it to that case
    extra = write_stl(tmp_path / "upper_jaw.stl", arch_mesh(1.1))
    mime2 = qt.QMimeData()
    mime2.setUrls([qt.QUrl.fromLocalFile(str(extra))])
    ws.dropEvent(qt.QDropEvent(qt.QPointF(5, 5), qt.Qt.CopyAction, mime2, qt.Qt.LeftButton, qt.Qt.NoModifier))
    assert ws.case.inputs["upper"].endswith("upper_jaw.stl")
    assert ws.panels["import"].removers["upper"].isVisibleTo(ws)
    ws.remove_input("upper")
    assert "upper" not in ws.case.inputs

    monkeypatch.setattr(qt.QInputDialog, "getText", staticmethod(lambda *a, **k: ("J.D.", True)))
    ws.rename_case(ws.case)
    assert ws.case_title.text() == "IP-0001  ·  J.D."
    ws.go("cases")

    ws2, _ = _workspace(qtmod, tmp_path)  # Slicer restarted
    panel = ws2.panels["cases"]
    assert panel.table.rowCount() == 1 and not panel.open_btn.isEnabled()
    panel.search.setText("j.d")
    assert panel.table.rowCount() == 1
    panel.search.setText("nobody")
    assert panel.table.rowCount() == 0
    panel.search.setText("")
    panel.table.selectRow(0)
    assert panel.open_btn.isEnabled()
    ws2.open_case(panel.selected())
    assert ws2.step == "import" and ws2.case.inputs["lower"].endswith("lower.stl")

    monkeypatch.setattr(qt.QMessageBox, "question", staticmethod(lambda *a, **k: qt.QMessageBox.No))
    ws2.delete_case(ws2.case)
    assert len(ws2.cases) == 1
    monkeypatch.setattr(qt.QMessageBox, "question", staticmethod(lambda *a, **k: qt.QMessageBox.Yes))
    ws2.delete_case(ws2.cases[0])
    assert ws2.cases == [] and ws2.case is None and ws2.step == "cases"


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
    result = ws.export_guide()
    folder = Path(result["folder"])
    assert not (folder / "guide" / "lower").exists()
    assert any("CBCT-only guide" in t for _, t in no_dialogs), no_dialogs

    panel = ws.panels["import"]
    assert isinstance(panel, ImportPanel)
    panel.cbct_guide.setChecked(True)
    assert ws.case.inputs["cbct_guide"] is True
    no_dialogs.clear()
    ws.export_guide()
    assert (folder / "guide" / "lower" / CG.STL_NAME).exists()
    assert (folder / "guide" / "lower" / "guide_report.txt").read_text().startswith(CG.BANNER)
    assert any(kind == "box" and "LOWER PRECISION" in t and "OK to print" in t for kind, t in no_dialogs), no_dialogs
    assert ws.library.load(ws.case.case_id).inputs["cbct_guide"] is True  # the switch is saved with the case
