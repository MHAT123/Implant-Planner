"""Render the clinical workspace offscreen with PySide6, outside Slicer.

    pip install PySide6
    python tools/render_ui_screenshots.py --demo <demo site folder> --shot3d <3d.png> --out docs/ui

The workspace panel is the real widget code from ImplantPlannerLib/ui, run
through a small shim that maps Slicer's ``qt`` module onto PySide6. The view
area on the right mimics the Slicer layout from ui/slicer_layout.py; its images
are passed in (rendered from a real CBCT), they are not drawn by Slicer here.
The plan shown is the placement engine's real output for the public sample
CBCT (the browser demo's data.json), registered through the same hooks the
planning modules use.
"""

from __future__ import annotations

import argparse
import json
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


def plan_hooks(data):
    """Register the real plan from the demo's data.json (placement engine output)."""
    h = Hooks()
    plan = []
    for im in data["plan"]["implants"]:
        sp = im["spec"]
        plan.append(PlannedImplant(
            im["site_fdi"],
            ImplantSpec(sp["system"], sp.get("reference", ""), sp["diameter_mm"], sp["length_mm"],
                        sp["apex_diameter_mm"], sp["platform_diameter_mm"]),
            tuple(im["platform_lps"]), tuple(im["apex_lps"]), im["status"],
            dict(im["clearances_mm"]),
            [Finding(f["level"], f["code"], f["message"]) for f in im["findings"]],
            im["reason"]))
    plan.sort(key=lambda i: i.site_fdi)
    h.provide("plan", lambda case: plan)
    h.provide("implant_library", lambda: [ImplantSpec("Neodent GM Helix", "", d, l, d - 1.3, d)
                                          for d in (3.5, 3.75, 4.0, 4.3, 5.0) for l in (8, 10, 11.5, 13, 16)])
    h.provide("adjust", lambda case, fdi, move: next(i for i in plan if i.site_fdi == fdi))
    h.provide("import_checks", lambda case: [
        ("cbct", "safe", "360 \u00d7 360 \u00d7 330, 0.5 mm voxels, evenly spaced, one patient."),
        ("upper", "unmeasured", "Not added. The guide is then designed on the CBCT tooth surface."),
        ("lower", "unmeasured", "Not added."),
        ("xray", "unmeasured", "Not added."),
    ])
    return h


CASES = [
    CaseSummary("IP-0142", "Sample CBCT", "2026-11-27", "CBCT 0.5 mm  \u00b7  360 \u00d7 360 \u00d7 330",
                missing_teeth=(36, 46), sites=(36, 46), status="caution", stage="review"),
    CaseSummary("IP-0141", "D.O., 44 M", "2026-11-20", "CBCT 0.3 mm", sites=(11,), status="safe", stage="guide"),
    CaseSummary("IP-0139", "S.B., 67 F", "2026-11-12", "CBCT 0.4 mm", sites=(34, 35, 44, 45),
                status="violation", stage="review"),
    CaseSummary("IP-0138", "A.R., 51 M", "2026-11-03", "CBCT 0.3 mm", stage="import"),
]


class View(QtWidgets.QFrame):
    """A view the way ui/slicer_layout.py styles Slicer's: thin label bar, black canvas."""

    def __init__(self, title, corner=("", "", "", "")):
        super().__init__()
        self.setStyleSheet(f"View {{ background: #000; border: 1px solid {T.LINE}; border-radius: 4px; }}")
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(1, 1, 1, 1)
        lay.setSpacing(0)
        self.bar = QtWidgets.QLabel(title)
        self.bar.setFixedHeight(28)
        self.bar.setStyleSheet(f"background: {T.SURFACE}; color: {T.TEXT_2}; border: none; border-bottom: 1px solid "
                               f"{T.LINE}; padding-left: 10px; font-family: Inter; font-size: 12px; font-weight: 600;")
        lay.addWidget(self.bar)
        self.image = QtGui.QImage()
        self.overlay = None  # fn(painter, transform)
        self.corner = corner
        self.canvas = QtWidgets.QWidget()
        self.canvas.paintEvent = self._paint
        lay.addWidget(self.canvas, 1)

    def set(self, title, image, overlay=None):
        self.bar.setText(title)
        self.image = image
        self.overlay = overlay
        self.canvas.update()

    def _paint(self, _e):
        p = QtGui.QPainter(self.canvas)
        p.setRenderHint(QtGui.QPainter.SmoothPixmapTransform)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        r = self.canvas.rect()
        p.fillRect(r, QtGui.QColor("#000"))
        if not self.image.isNull():
            s = min(r.width() / self.image.width(), r.height() / self.image.height())
            ox, oy = (r.width() - self.image.width() * s) / 2, (r.height() - self.image.height() * s) / 2
            p.drawImage(QtCore.QRectF(ox, oy, self.image.width() * s, self.image.height() * s), self.image)
            if self.overlay:
                self.overlay(p, lambda x, y: QtCore.QPointF(ox + x * s, oy + y * s), s)
        f = QtGui.QFont("Inter")
        f.setPixelSize(11)
        f.setBold(True)
        p.setFont(f)
        p.setPen(QtGui.QColor(T.TEXT_2))
        top, right, bottom, left = self.corner
        p.drawText(r.adjusted(0, 6, 0, 0), int(QtCore.Qt.AlignHCenter | QtCore.Qt.AlignTop), top)
        p.drawText(r.adjusted(0, 0, -8, 0), int(QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter), right)
        p.drawText(r.adjusted(0, 0, 0, -6), int(QtCore.Qt.AlignHCenter | QtCore.Qt.AlignBottom), bottom)
        p.drawText(r.adjusted(8, 0, 0, 0), int(QtCore.Qt.AlignLeft | QtCore.Qt.AlignVCenter), left)
        p.end()


def polys(p, tf, items, fill, stroke):
    for pts in items:
        poly = QtGui.QPolygonF([tf(x, y) for x, y in pts])
        p.setPen(QtGui.QPen(QtGui.QColor(stroke), 1.4))
        c = QtGui.QColor(fill[0])
        c.setAlphaF(fill[1])
        p.setBrush(c)
        p.drawPolygon(poly)


def scale_bar(p, tf, s, px_mm, h):
    L = 10 / px_mm
    a, b = tf(8, h - 10), tf(8 + L, h - 10)
    p.setPen(QtGui.QPen(QtGui.QColor(T.TEXT_2), 2))
    p.drawLine(a, b)
    p.drawText(QtCore.QPointF(a.x(), a.y() - 6), "10 mm")


class Views(QtWidgets.QWidget):
    """Stand-in for the Slicer dental layout, driven by the same site-selected event."""

    def __init__(self, demo: Path, shot3d: Path):
        super().__init__()
        self.d = json.loads((demo / "data.json").read_text())
        self.pano = QtGui.QImage(str(demo / "pano.jpg"))
        self.xs = QtGui.QImage(str(demo / "xs.jpg"))
        self.ax = QtGui.QImage(str(demo / "axial.jpg"))
        g = QtWidgets.QGridLayout(self)
        g.setContentsMargins(6, 6, 6, 6)
        g.setSpacing(6)
        self.v_pano = View("Panoramic", ("", "L", "", "R"))
        self.v_xs = View("Cross-section", ("S", "B", "", "Li"))
        self.v_ax = View("Axial", ("A", "L", "", "R"))
        self.v_3d = View("3D", ("", "", "", ""))
        g.addWidget(self.v_pano, 0, 0, 1, 3)
        g.addWidget(self.v_xs, 1, 0)
        g.addWidget(self.v_ax, 1, 1)
        g.addWidget(self.v_3d, 1, 2)
        g.setRowStretch(0, 4)
        g.setRowStretch(1, 6)
        img3d = QtGui.QImage(str(shot3d))
        if not img3d.isNull():
            w, h = img3d.width(), img3d.height()
            img3d = img3d.copy(int(w * 0.12), int(h * 0.22), int(w * 0.76), int(h * 0.58))
        self.v_3d.set("3D  \u00b7  bone, teeth, canal, implants", img3d)

    def tile(self, img, meta, i):
        x, y = (i % meta["cols"]) * meta["w"], (i // meta["cols"]) * meta["h"]
        return img.copy(x, y, meta["w"], meta["h"])

    def focus(self, fdi):
        d, P, X, A = self.d, self.d["pano"], self.d["xs"], self.d["ax"]
        i = int(round(d["implant_arc"][str(fdi)] / X["step_mm"]))
        j = int(d["implant_ax"][str(fdi)])

        def pano_ov(p, tf, s):
            polys(p, tf, P["canal"], ("#F2C14E", 0.18), "#F2C14E")
            polys(p, tf, P["implants"], ("#C9D1D9", 0.55), "#E4E7EA")
            x = i * X["step_mm"] / P["px"]
            pen = QtGui.QPen(QtGui.QColor(T.ACCENT), 1.5)
            pen.setStyle(QtCore.Qt.DashLine)
            p.setPen(pen)
            p.drawLine(tf(x, 0), tf(x, P["h"]))
        self.v_pano.set("Panoramic  \u00b7  12 mm slab", self.pano, pano_ov)

        def xs_ov(p, tf, s):
            sl = X["slices"][i]
            polys(p, tf, sl["canal"], ("#F2C14E", 0.18), "#F2C14E")
            polys(p, tf, sl["implants"], ("#C9D1D9", 0.55), "#E4E7EA")
            scale_bar(p, tf, s, X["px"], X["h"])
        self.v_xs.set(f"Cross-section  \u00b7  site {fdi}", self.tile(self.xs, X, i), xs_ov)

        def ax_ov(p, tf, s):
            sl = A["slices"][j]
            polys(p, tf, sl["canal"], ("#F2C14E", 0.18), "#F2C14E")
            polys(p, tf, sl["implants"], ("#C9D1D9", 0.55), "#E4E7EA")
            scale_bar(p, tf, s, A["px"], A["h"])
        self.v_ax.set(f"Axial  \u00b7  level of site {fdi}", self.tile(self.ax, A, j), ax_ov)


def window(views: QtWidgets.QWidget, panel: QtWidgets.QWidget):
    w = QtWidgets.QWidget()
    w.setStyleSheet(f"background: {T.BG};")
    lay = QtWidgets.QHBoxLayout(w)
    lay.setContentsMargins(0, 0, 0, 0)
    lay.setSpacing(0)
    panel.setFixedWidth(460)
    lay.addWidget(panel)
    sep = QtWidgets.QFrame()
    sep.setFixedWidth(1)
    sep.setStyleSheet(f"background: {T.LINE};")
    lay.addWidget(sep)
    lay.addWidget(views, 1)
    w.resize(1680, 1000)
    return w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", type=Path, required=True, help="demo site folder: data.json, pano.jpg, xs.jpg, axial.jpg")
    ap.add_argument("--shot3d", type=Path, default=Path("/nonexistent.png"), help="3D view screenshot (optional)")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)
    app.setFont(QtGui.QFont("Inter", 10))
    views = Views(args.demo, args.shot3d)
    hooks = plan_hooks(views.d)
    hooks.on("site-selected", views.focus)
    ws = DentalWorkspace(cases=CASES, hooks=hooks, on_exit=lambda: None)
    win = window(views, ws)
    win.show()

    def shot(name):
        for _ in range(3):
            app.processEvents()
            win.layout().activate()
        img = win.grab()
        img.save(str(args.out / f"{name}.png"))
        print("wrote", args.out / f"{name}.png")

    views.focus(36)
    shot("1-cases")
    ws.open_case(CASES[0])
    ws.go("import")
    ws.panels["import"].show_stages({"check": "safe", "segment": "safe", "register": "unmeasured", "plan": "safe"})
    shot("2-import")
    ws.go("review")
    ws.select_site(36)
    shot("3-plan")
    ws.select_site(46)
    shot("3b-plan-site-46")
    ws.go("adjust")
    shot("4-adjust")
    ws.go("guide")
    shot("5-guide")


if __name__ == "__main__":
    main()
