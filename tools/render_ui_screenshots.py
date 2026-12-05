"""Render the clinical workspace offscreen with PySide6, outside Slicer.

    pip install PySide6
    python tools/render_ui_screenshots.py --views <folder with panoramic.png, cross_section.png, axial.png> --out docs/ui

The workspace panel is the real widget code from ImplantPlannerLib/ui, run
through a small shim that maps Slicer's ``qt`` module onto PySide6. The view
area on the right mimics the Slicer layout from ui/slicer_layout.py; its images
are passed in (rendered from a real CBCT), they are not drawn by Slicer here.
The plan shown is demo data registered through the same hooks a planning
module would use.
"""

from __future__ import annotations

import argparse
import os
import sys
import types
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6 import QtCore, QtGui, QtWidgets  # noqa: E402

qt = types.ModuleType("qt")
for mod in (QtCore, QtGui, QtWidgets):
    for name in dir(mod):
        if name.startswith("Q"):
            setattr(qt, name, getattr(mod, name))
sys.modules["qt"] = qt

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ImplantPlanner"))

from ImplantPlannerLib.models import Finding, ImplantSpec, PlannedImplant  # noqa: E402
from ImplantPlannerLib.ui import theme as T  # noqa: E402
from ImplantPlannerLib.ui.hooks import Hooks  # noqa: E402
from ImplantPlannerLib.ui.shell import CaseSummary, DentalWorkspace  # noqa: E402


def demo_hooks():
    h = Hooks()
    gm = lambda d, l: ImplantSpec("Neodent GM Helix", "", d, l, d - 1.3, 3.0)
    plan = [
        PlannedImplant(36, gm(4.3, 10), (112.0, 68.9, 41.7), (115.0, 66.6, 32.4), "planned",
                       {"mandibular canal": 5.9, "adjacent root": 2.1},
                       [Finding("INFO", "OK", "Ridge width 8.4 mm at crest + 2 mm, height 15.8 mm to the canal."),
                        Finding("INFO", "OK", "Axis within 6° of the prosthetic axis of the planned crown.")],
                       "Widest diameter that keeps 1.5 mm buccal and lingual bone; longest length that keeps "
                       "2 mm above the canal."),
        PlannedImplant(46, gm(4.3, 8), (0, 0, 0), (0, 0, 0), "needs-review",
                       {"mandibular canal": 2.6, "adjacent root": 1.9},
                       [Finding("WARNING", "CLOSE", "Canal 2.6 mm below the apex. Within 1 mm of the 2.0 mm minimum."),
                        Finding("INFO", "OK", "8 mm chosen over 10 mm: 10 mm would leave 0.6 mm to the canal.")],
                       "Shortened to 8 mm to respect the canal; check the cross-section."),
        PlannedImplant(25, gm(3.5, 11.5), (0, 0, 0), (0, 0, 0), "needs-review",
                       {"adjacent root": 1.2, "adjacent implant": 7.4},
                       [Finding("ERROR", "ROOT", "1.2 mm to the root of 24, minimum 1.5 mm. Tilt 3° distally or move 0.5 mm distal."),
                        Finding("WARNING", "SINUS", "Sinus floor 1.4 mm above the apex.")],
                       "Narrow ridge (5.9 mm); Ø3.5 is the widest that keeps 1 mm buccal bone."),
    ]
    h.provide("plan", lambda case: plan)
    h.provide("implant_library", lambda: [gm(d, l) for d in (3.5, 3.75, 4.0, 4.3, 5.0)
                                          for l in (8, 10, 11.5, 13, 16)])
    h.provide("import_checks", lambda case: [
        ("cbct", "safe", "360 × 360 × 330, 0.5 mm voxels, 330 slices evenly spaced, one patient."),
        ("upper", "safe", "Upper_arch.stl, 212,480 triangles, millimetres."),
        ("lower", "caution", "Lower_arch.stl looks like centimetres (arch 6.1 wide). Scaled ×10, check fit."),
        ("xray", "unmeasured", "OPG.png has no pixel size. Shown for reference, never measured."),
    ])
    return h


CASES = [
    CaseSummary("IP-0142", "M.K., 58 F", "2026-11-27", "CBCT 0.5 mm  ·  360 × 360 × 330",
                missing_teeth=(25, 36, 46), sites=(25, 36, 46), status="violation", stage="review"),
    CaseSummary("IP-0141", "D.O., 44 M", "2026-11-20", "CBCT 0.3 mm", sites=(11,), status="safe", stage="guide"),
    CaseSummary("IP-0139", "S.B., 67 F", "2026-11-12", "CBCT 0.4 mm", sites=(34, 35, 44, 45),
                status="caution", stage="adjust"),
    CaseSummary("IP-0138", "A.R., 51 M", "2026-11-03", "CBCT 0.3 mm", stage="import"),
]


class View(QtWidgets.QFrame):
    """A view the way ui/slicer_layout.py styles Slicer's: thin label bar, black canvas."""

    def __init__(self, title, image, corner=("", "", "", ""), note=""):
        super().__init__()
        self.setStyleSheet(f"background: #000; border: 1px solid {T.LINE};")
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        bar = QtWidgets.QLabel(f"  {title}")
        bar.setFixedHeight(24)
        bar.setStyleSheet(f"background: {T.BG}; color: {T.TEXT_2}; border: none; border-bottom: 1px solid {T.LINE};"
                          f"font-family: Inter; font-size: 11px; letter-spacing: 0.6px;")
        lay.addWidget(bar)
        self.pix = QtGui.QPixmap(str(image)) if image else QtGui.QPixmap()
        self.corner = corner
        self.note = note
        self.canvas = QtWidgets.QWidget()
        self.canvas.paintEvent = self._paint
        self.canvas.setStyleSheet("border: none;")
        lay.addWidget(self.canvas, 1)

    def _paint(self, _e):
        p = QtGui.QPainter(self.canvas)
        p.setRenderHint(QtGui.QPainter.SmoothPixmapTransform)
        p.fillRect(self.canvas.rect(), QtGui.QColor("#000"))
        r = self.canvas.rect()
        if not self.pix.isNull():
            s = self.pix.scaled(r.size(), QtCore.Qt.KeepAspectRatio, QtCore.Qt.SmoothTransformation)
            p.drawPixmap((r.width() - s.width()) // 2, (r.height() - s.height()) // 2, s)
        f = QtGui.QFont("Inter")
        f.setPixelSize(11)
        p.setFont(f)
        p.setPen(QtGui.QColor(T.TEXT_2))
        top, right, bottom, left = self.corner
        p.drawText(r.adjusted(0, 6, 0, 0), int(QtCore.Qt.AlignHCenter | QtCore.Qt.AlignTop), top)
        p.drawText(r.adjusted(0, 0, -8, 0), int(QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter), right)
        p.drawText(r.adjusted(0, 0, 0, -6), int(QtCore.Qt.AlignHCenter | QtCore.Qt.AlignBottom), bottom)
        p.drawText(r.adjusted(8, 0, 0, 0), int(QtCore.Qt.AlignLeft | QtCore.Qt.AlignVCenter), left)
        if self.note:
            p.setPen(QtGui.QColor(T.TEXT_3))
            p.drawText(r.adjusted(10, 0, 0, -8), int(QtCore.Qt.AlignLeft | QtCore.Qt.AlignBottom), self.note)
        p.end()


def window(views: Path, panel: QtWidgets.QWidget):
    w = QtWidgets.QWidget()
    w.setStyleSheet(f"background: {T.BG};")
    lay = QtWidgets.QHBoxLayout(w)
    lay.setContentsMargins(0, 0, 0, 0)
    lay.setSpacing(0)
    panel.setFixedWidth(480)
    lay.addWidget(panel)
    sep = QtWidgets.QFrame()
    sep.setFixedWidth(1)
    sep.setStyleSheet(f"background: {T.LINE};")
    lay.addWidget(sep)
    grid = QtWidgets.QGridLayout()
    grid.setContentsMargins(6, 6, 6, 6)
    grid.setSpacing(6)
    grid.addWidget(View("PANORAMIC  ·  10 mm slab", views / "panoramic.png", ("", "L", "", "R")), 0, 0, 1, 2)
    grid.addWidget(View("CROSS-SECTION  ·  SITE 36", views / "cross_section.png", ("S", "L", "I", "B"),
                        "Canal 5.9 mm"), 1, 0)
    grid.addWidget(View("AXIAL  ·  MID-ROOT", views / "axial.png", ("A", "L", "P", "R")), 1, 1)
    grid.setRowStretch(0, 5)
    grid.setRowStretch(1, 6)
    lay.addLayout(grid, 1)
    w.resize(1680, 1000)
    return w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--views", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)
    app.setFont(QtGui.QFont("Inter", 10))
    hooks = demo_hooks()
    # The demo cases are saved in a throw-away case library, so the case list is the real
    # library view; the folder shown is the default location on Windows.
    import tempfile

    from ImplantPlannerLib.caselib import CaseLibrary

    lib = CaseLibrary(Path(tempfile.mkdtemp()) / "cases")
    for c in reversed(CASES):
        lib.save(c)
    ws = DentalWorkspace(hooks=hooks, library=lib)
    ws.panels["cases"].where.setText(r"Saved on this computer only, in C:\Users\Dr\.implant-planner\cases. "
                                     "Nothing is uploaded.")
    win = window(args.views, ws)
    win.show()

    def shot(name):
        app.processEvents()
        img = win.grab()
        img.setDevicePixelRatio(1)
        img.save(str(args.out / f"{name}.png"))
        print("wrote", args.out / f"{name}.png")

    shot("1-cases")
    ws.open_case(CASES[0])
    ws.go("import")
    ws.panels["import"].show_stages({"check": "safe", "segment": "safe", "register": "caution", "plan": "safe"})
    shot("2-import")
    ws.go("review")
    ws.select_site(36)
    shot("3-review")
    ws.select_site(25)
    shot("3b-review-problem")
    ws.selected_fdi = 36
    ws.go("adjust")
    shot("4-adjust")
    ws.go("guide")
    shot("5-guide")


if __name__ == "__main__":
    main()
