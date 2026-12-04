"""Clinical workspace: clearance colours, hooks, and (if PySide6 is installed) a render smoke test."""

import importlib.util
import os
import sys
import types

import pytest

from ImplantPlannerLib.ui import theme as T
from ImplantPlannerLib.ui.hooks import Hooks, NotProvided


def test_margins_match_approved_file():
    m = T.load_margins()
    assert m["mandibular_canal_mm"] == 2.0
    assert m["adjacent_root_mm"] == 1.5
    assert m["between_implants_mm"] == 3.0


@pytest.mark.parametrize("value,minimum,expected", [
    (1.9, 2.0, "violation"),
    (1.96, 2.0, "caution"),   # shown as 2.0 mm, so it must not be red
    (2.0, 2.0, "caution"),
    (2.94, 2.0, "caution"),
    (3.0, 2.0, "safe"),
    (1.4, 1.5, "violation"),
    (2.5, 1.5, "safe"),
    (2.9, 3.0, "violation"),
    (None, 2.0, "unmeasured"),
])
def test_classify(value, minimum, expected):
    assert T.classify(value, minimum) == expected


def test_clearances_fixed_order_and_worst():
    cl = T.clearances_for({"adjacent root": 1.2, "mandibular canal": 5.9})
    assert [c.key for c in cl] == list(T.CLEARANCES)
    assert T.worst(c.status for c in cl if c.value_mm is not None) == "violation"
    assert cl[0].text == "5.9 mm" and cl[2].text == "n/a"


def test_every_status_has_shape_word_and_colour():
    for s in ("safe", "caution", "violation", "unmeasured"):
        assert T.STATUS_SHAPE[s] and T.STATUS_WORD[s] and T.STATUS_COLOUR[s].startswith("#")
    assert len(set(T.STATUS_SHAPE.values())) == 4


def test_stylesheet_is_scoped():
    for line in T.stylesheet().splitlines():
        line = line.strip()
        if line.endswith("{") or "{{" in line or ("{" in line and not line.startswith(("background", "color", "font", "border", "padding"))):
            if line and not line.startswith("}"):
                assert line.startswith("#DentalWorkspace"), line


def test_hooks_are_strict_and_ordered():
    h = Hooks()
    h.provide("plan", lambda case: ["a"])
    with pytest.raises(ValueError):
        h.provide("plan", lambda case: [])
    with pytest.raises(ValueError):
        h.provide("not-a-hook", lambda: None)
    with pytest.raises(NotProvided):
        h.call("guide_export", None, [], "")
    seen = []
    h.on("site-selected", lambda fdi: seen.append(("first", fdi)))
    h.on("site-selected", lambda fdi: seen.append(("second", fdi)))
    h.emit("site-selected", 36)
    assert seen == [("first", 36), ("second", 36)]
    assert h.call("plan", None) == ["a"]


@pytest.mark.skipif(importlib.util.find_spec("PySide6") is None, reason="PySide6 not installed")
def test_workspace_renders_offscreen(tmp_path):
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
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))
    import render_ui_screenshots as r

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    ws = r.DentalWorkspace(cases=r.CASES, hooks=r.demo_hooks())
    ws.resize(480, 1000)
    ws.show()
    ws.open_case(r.CASES[0])
    for step in ("import", "review", "adjust", "guide", "cases"):
        ws.go(step)
        app.processEvents()
        assert not ws.grab().isNull()
    # violation at site 25 blocks guide export
    ws.go("guide")
    assert not ws.panels["guide"].export_btn.isEnabled()
