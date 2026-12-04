"""Automatic missing-tooth site detection.

Synthetic arches (tests/dentition_phantom.py) with known teeth always run. Four more
run on the public 3D Slicer "PreDentalSurgery" CBCT labels when the test data folder
is present (IMPLANT_TEST_DATA, default /mnt/project-files/implant-planner/test-data):
that scan is fully dentate, so teeth are removed as a healed extraction would look and
the detector must find exactly those sites, with every other tooth keeping its number.
"""
import os
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dentition_phantom as DP  # noqa: E402
from ImplantPlannerLib import site_detection as SD  # noqa: E402


def _all(jaw):
    return sorted(DP.tooth_centres(jaw))


def _detect(jaw, missing=(), both=False):
    labels, geom, truth = DP.make(jaw, missing)
    return SD.detect_dentition(labels, geom, jaws=(jaw,)), labels, geom, truth


@pytest.mark.parametrize("jaw", ["lower", "upper"])
def test_full_arch_numbered_and_no_sites(jaw):
    d, *_ = _detect(jaw)
    assert d.present_fdis() == _all(jaw)
    assert d.candidates == []
    assert d.sites() == []
    widths = {t.fdi: t.width_mm for t in d.teeth}
    for fdi, w in widths.items():
        assert abs(w - DP.WIDTH[jaw][fdi % 10]) <= 1.5, (fdi, w)


def test_single_molar_gap():
    d, labels, geom, truth = _detect("lower", (36,))
    assert d.present_fdis() == [f for f in _all("lower") if f != 36]
    (c,) = d.candidates
    assert c.fdi == 36 and c.selected and c.kind == "bounded"
    s = c.site
    assert s.neighbours == {"mesial": 35, "distal": 37}
    assert 9.0 <= s.gap_mesiodistal_mm <= 11.5
    # crest at the ridge top (z = -8 in the phantom), over the true tooth centre
    assert abs(s.crest_lps[2] - truth["crest_z"]) <= 0.75
    xy = DP.point_at_s(truth["centres_s"][36])
    assert np.hypot(s.crest_lps[0] - xy[0], s.crest_lps[1] - xy[1]) <= 1.5
    assert s.axis_lps[2] < -0.95  # apical = down for the mandible
    assert s.limit_structure == "mandibular canal"
    assert 11.5 <= s.bone_height_mm <= 13.0  # canal top is 14 - 1.2 = 12.8 mm below the crest
    assert d.sites() == [s]


def test_three_tooth_span_gets_two_implants_and_a_pontic():
    d, *_ = _detect("lower", (34, 35, 36))
    sel = {c.fdi: c for c in d.candidates}
    assert sorted(sel) == [34, 35, 36]
    assert sel[34].selected and sel[36].selected
    assert not sel[35].selected and "pontic" in sel[35].reason
    assert [s.fdi for s in d.sites()] == [34, 36]


def test_free_end_second_molar_needs_an_opponent():
    d, *_ = _detect("lower", (36, 37))
    sel = {c.fdi: c for c in d.candidates}
    assert sel[36].selected and sel[36].kind == "free-end"
    assert sel[36].site.neighbours == {"mesial": 35, "distal": None}
    assert not sel[37].selected and "opposing tooth 27" in sel[37].reason


def test_narrow_lower_incisor_gap_is_not_proposed():
    d, *_ = _detect("lower", (41,))
    (c,) = d.candidates
    assert c.fdi == 41 and not c.selected and "too narrow" in c.reason
    assert d.sites() == []


@pytest.mark.parametrize("missing", [(14,), (11, 21), (16,)])
def test_upper_gaps(missing):
    d, *_ = _detect("upper", missing)
    assert d.present_fdis() == [f for f in _all("upper") if f not in missing]
    assert sorted(c.fdi for c in d.candidates) == sorted(missing)
    for c in d.candidates:
        assert c.site.axis_lps[2] > 0.95  # apical = up for the maxilla


def test_deterministic_json():
    labels, geom, _ = DP.make("lower", (36, 45))
    a = SD.detect_dentition(labels, geom, jaws=("lower",)).to_json()
    b = SD.detect_dentition(labels.copy(), geom, jaws=("lower",)).to_json()
    assert a == b


def test_selection_model():
    d, *_ = _detect("lower", (34, 35, 36))
    sel = SD.SiteSelection(d)
    assert sel.selected_fdis() == [34, 36]
    assert sel.toggle(35) is True
    assert sel.selected_fdis() == [34, 35, 36]
    assert any("added by the clinician" in w for w in sel.warnings())
    sel.set(36, False)
    assert sel.changes == [(35, True, sel._cands[35].reason), (36, False, sel._cands[36].reason)]
    assert "35 added" in sel.summary() and "36 removed" in sel.summary()
    with pytest.raises(ValueError):
        sel.toggle(33)  # a present tooth, not a site
    sites = sel.confirm()
    assert [s.fdi for s in sites] == [34, 35]
    with pytest.raises(RuntimeError):
        sel.toggle(34)
    with pytest.raises(ValueError):
        d.sites([33])


def test_chart_states_and_instance_map():
    d, labels, geom, _ = _detect("lower", (36,))
    st = d.chart_states()
    assert st[36] == "site" and st[35] == "present" and st[38] == "missing"
    assert d.chart_states(selected_fdis=[])[36] == "missing"
    inst = d.instance_map(labels, geom)
    assert set(np.unique(inst)) - {0} == set(d.present_fdis())
    assert np.array_equal(inst > 0, labels == 4)


def test_edentulous_and_missing_jaw():
    labels, geom, _ = DP.make("lower", tuple(DP.tooth_centres("lower")))
    d = SD.detect_dentition(labels, geom)
    assert d.jaws["lower"].teeth == [] and d.sites() == []
    assert [f.code for f in d.jaws["lower"].findings] == ["EDENTULOUS"]
    assert [f.code for f in d.jaws["upper"].findings] == ["NO_JAW"]


def test_placement_accepts_detected_sites():
    from ImplantPlannerLib import placement as P

    labels, geom, _ = DP.make("lower", (36,))
    sites = SD.detect_sites(labels, geom)
    (plan,) = P.plan_all(sites, labels, geom)
    assert plan.site_fdi == 36
    assert plan.status in ("planned", "needs-review")
    assert plan.clearances_mm["mandibular canal"] >= 2.0


# ----------------------------------------------------------------- public CBCT labels

DATA = Path(os.environ.get("IMPLANT_TEST_DATA", "/mnt/project-files/implant-planner/test-data"))
needs_data = pytest.mark.skipif(not (DATA / "pre_labels.nii.gz").exists(), reason="public test labels not available")


@pytest.fixture(scope="module")
def public():
    import SimpleITK as sitk

    from ImplantPlannerLib.models import VolumeGeometry

    img = sitk.ReadImage(str(DATA / "pre_labels.nii.gz"))
    labels = sitk.GetArrayFromImage(img).astype(np.uint8)
    geom = VolumeGeometry.from_sitk(img)
    return labels, geom, SD.detect_dentition(labels, geom)


@needs_data
def test_public_scan_fully_dentate(public):
    _, _, d = public
    upper = [t.fdi for t in d.teeth if t.fdi < 30]
    lower = [t.fdi for t in d.teeth if t.fdi > 30]
    assert lower == [31, 32, 33, 34, 35, 36, 37, 41, 42, 43, 44, 45, 46, 47]
    assert len(upper) == 14 and 11 in upper and 21 in upper
    assert d.sites() == []


@needs_data
@pytest.mark.parametrize("extract", [(36,), (46,), (45,), (34, 35, 36), (36, 37), (21,), (33,)])
def test_public_scan_simulated_extractions(public, extract):
    labels, geom, d0 = public
    lab2 = SD.simulate_extraction(labels, geom, d0, extract)
    d = SD.detect_dentition(lab2, geom)
    assert set(d.present_fdis()) == set(d0.present_fdis()) - set(extract)
    found = {c.fdi for c in d.candidates if c.site is not None}
    assert set(extract) <= found
    widths = {t.fdi: t.width_mm for t in d0.teeth}
    for c in d.candidates:
        if len(extract) == 1 and c.fdi in extract:
            assert abs(c.site.gap_mesiodistal_mm - widths[c.fdi]) <= 1.5


@needs_data
def test_public_scan_detected_molar_sites_are_plannable(public):
    from ImplantPlannerLib import placement as P

    labels, geom, d0 = public
    lab2 = SD.simulate_extraction(labels, geom, d0, (36, 46))
    sites = SD.detect_sites(lab2, geom)
    assert [s.fdi for s in sites] == [36, 46]
    assert all(s.limit_structure == "mandibular canal" for s in sites)
    plans = P.plan_all(sites, lab2, geom)
    assert [p.status for p in plans] == ["planned", "planned"]
    assert all(p.clearances_mm["mandibular canal"] >= 2.0 for p in plans)


def test_site_picker_renders_and_toggles_offscreen():
    import types

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    try:
        from PySide6 import QtCore, QtGui, QtWidgets
    except ImportError as e:  # PySide6 or system GL libraries missing
        pytest.skip(str(e))
    qt = types.ModuleType("qt")
    for mod in (QtCore, QtGui, QtWidgets):
        for name in dir(mod):
            if name.startswith("Q"):
                setattr(qt, name, getattr(mod, name))
    sys.modules.setdefault("qt", qt)
    from ImplantPlannerLib.ui.site_picker import SitePicker

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    d, *_ = _detect("lower", (34, 35, 36))
    got = []
    sel = SD.SiteSelection(d)
    w = SitePicker(sel, on_confirm=got.append)
    w.resize(480, 640)
    w.show()
    app.processEvents()
    assert w.table.rowCount() == 3
    w._row_clicked(1, 0)  # 35 on
    assert sel.selected_fdis() == [34, 35, 36]
    assert w.warn.text()
    w.confirm()
    assert [s.fdi for s in got[0]] == [34, 35, 36]
    assert not w.confirm_btn.isEnabled()
    assert not w.grab().isNull()
