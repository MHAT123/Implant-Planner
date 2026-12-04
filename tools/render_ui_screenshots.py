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
        ("cbct", "safe", "360 \u00d7 360 \u00d7 330, 0.5 mm voxels, evenly spaced, one patient"),
        ("lower:LR_quadrant.stl", "safe", "Q4, 47 to 41, aligned 0.08 mm"),
        ("lower:LL_quadrant.stl", "caution", "Q3, 31 to 35, aligned 0.31 mm, check fit"),
        ("xray", "unmeasured", "Not added"),
    ])
    return h


CASES = [
    CaseSummary("IP-0142", "Sample CBCT", "2026-11-27", "CBCT 0.5 mm  \u00b7  360 \u00d7 360 \u00d7 330",
                inputs={"lower": ["LR_quadrant.stl", "LL_quadrant.stl"]},
                missing_teeth=(36, 46), sites=(36, 46), status="caution", stage="review"),
    CaseSummary("IP-0141", "D.O., 44 M", "2026-11-20", "CBCT 0.3 mm", sites=(11,), status="safe", stage="guide"),
    CaseSummary("IP-0139", "S.B., 67 F", "2026-11-12", "CBCT 0.4 mm", sites=(34, 35, 44, 45),
                status="violation", stage="review"),
    CaseSummary("IP-0138", "A.R., 51 M", "2026-11-03", "CBCT 0.3 mm", stage="import"),
]


class View(QtWidgets.QFrame):
    """A view the way ui/slicer_layout.py styles Slicer's: black canvas, annotations in the corners."""

    def __init__(self, title, corner=("", "", "", "")):
        super().__init__()
        self.setStyleSheet(f"View {{ background: #000; border: 1px solid {T.LINE}; }}")
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(1, 1, 1, 1)
        self.title, self.sub = title, ""
        self.image = QtGui.QImage()
        self.overlay = None
        self.corner = corner
        self.canvas = QtWidgets.QWidget()
        self.canvas.paintEvent = self._paint
        lay.addWidget(self.canvas, 1)

    def set(self, title, image, overlay=None, sub=""):
        self.title, self.sub = title, sub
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
        f.setLetterSpacing(QtGui.QFont.AbsoluteSpacing, 0.8)
        p.setFont(f)
        p.setPen(QtGui.QColor(T.TEXT))
        p.drawText(r.adjusted(10, 8, 0, 0), int(QtCore.Qt.AlignLeft | QtCore.Qt.AlignTop), self.title.upper())
        f.setBold(False)
        p.setFont(f)
        p.setPen(QtGui.QColor(T.TEXT_2))
        p.drawText(r.adjusted(0, 8, -10, 0), int(QtCore.Qt.AlignRight | QtCore.Qt.AlignTop), self.sub)
        top, right, bottom, left = self.corner
        p.drawText(r.adjusted(0, 0, -10, 0), int(QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter), right)
        p.drawText(r.adjusted(10, 0, 0, 0), int(QtCore.Qt.AlignLeft | QtCore.Qt.AlignVCenter), left)
        p.drawText(r.adjusted(0, 8, 0, 0), int(QtCore.Qt.AlignHCenter | QtCore.Qt.AlignTop), top)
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
    p.setPen(QtGui.QPen(QtGui.QColor(T.TEXT_2), 1))
    p.drawLine(a, b)
    for x in (a.x(), b.x()):
        p.drawLine(QtCore.QPointF(x, a.y() - 3), QtCore.QPointF(x, a.y() + 3))
    p.drawText(QtCore.QPointF(a.x(), a.y() - 6), "10 mm")


class Views(QtWidgets.QWidget):
    """Stand-in for the Slicer dental layout, driven by the same site-selected event.

    Images come from --views: pano.png, xs_<fdi>.png, axial_<fdi>.png (0.1 mm/px, overlays
    drawn in), their .json geometry, and 3d.png. The plan comes from --plan (data.json).
    """

    def __init__(self, views: Path, plan: Path):
        super().__init__()
        self.dir = views
        self.d = json.loads(plan.read_text())
        self.pano_meta = json.loads((views / "pano.json").read_text())
        self.pano = QtGui.QImage(str(views / "pano.png"))
        g = QtWidgets.QGridLayout(self)
        g.setContentsMargins(6, 6, 6, 6)
        g.setSpacing(6)
        self.v_pano = View("Panoramic", ("", "L", "", "R"))
        self.v_xs = View("Cross-section", ("", "B", "", "Li"))
        self.v_ax = View("Axial", ("A", "L", "", "R"))
        self.v_3d = View("3D", ("", "", "", ""))
        g.addWidget(self.v_pano, 0, 0, 1, 3)
        g.addWidget(self.v_xs, 1, 0)
        g.addWidget(self.v_ax, 1, 1)
        g.addWidget(self.v_3d, 1, 2)
        g.setColumnStretch(0, 4)
        g.setColumnStretch(1, 5)
        g.setColumnStretch(2, 5)
        g.setRowStretch(0, 4)
        g.setRowStretch(1, 6)
        self.v_3d.set("3D", QtGui.QImage(str(views / "3d.png")), sub="bone translucent")

    def focus(self, fdi):
        P = self.pano_meta
        imp = P["implants"].get(str(fdi))

        def pano_ov(p, tf, s):
            if imp:
                pen = QtGui.QPen(QtGui.QColor(T.ACCENT), 1.2)
                pen.setStyle(QtCore.Qt.DashLine)
                p.setPen(pen)
                x = imp["x_px"]
                p.drawLine(tf(x, 0), tf(x, imp["platform_row_px"] - 55))
                p.drawLine(tf(x, imp["apex_row_px"] + 25), tf(x, P["height_px"]))
            # site tags, as clinical mode labels each implant in the views (click to select)
            f = QtGui.QFont("Inter")
            f.setPixelSize(12)
            f.setBold(True)
            p.setFont(f)
            for key, m in P["implants"].items():
                c = tf(m["x_px"], m["platform_row_px"] - 40)
                box = QtCore.QRectF(c.x() - 16, c.y() - 11, 32, 22)
                sel = key == str(fdi)
                p.setPen(QtCore.Qt.NoPen)
                p.setBrush(QtGui.QColor(T.ACCENT if sel else "#E4E7EA"))
                p.drawRoundedRect(box, 2, 2)
                p.setPen(QtGui.QColor(T.BG))
                p.drawText(box, int(QtCore.Qt.AlignCenter), key)
            scale_bar(p, tf, s, P["mm_per_px_x"], P["height_px"])
        self.v_pano.set("Panoramic", self.pano, pano_ov, "12 mm slab")

        xs = QtGui.QImage(str(self.dir / f"xs_{fdi}.png"))
        self.v_xs.set(f"Cross-section  {fdi}", xs,
                      lambda p, tf, s: scale_bar(p, tf, s, 0.1, xs.height()),
                      f"{imp['arc_mm']:.0f} mm along arch" if imp else "")
        ax = QtGui.QImage(str(self.dir / f"axial_{fdi}.png"))
        self.v_ax.set(f"Axial  {fdi}", ax, lambda p, tf, s: scale_bar(p, tf, s, 0.1, ax.height()),
                      "4 mm below platform")


def window(views: QtWidgets.QWidget, ws):
    """The Slicer window in clinical mode: top bar across, panel left, views right."""
    w = QtWidgets.QWidget()
    w.setStyleSheet(f"background: {T.BG};")
    col = QtWidgets.QVBoxLayout(w)
    col.setContentsMargins(0, 0, 0, 0)
    col.setSpacing(0)
    col.addWidget(ws.detach_topbar())
    row = QtWidgets.QHBoxLayout()
    row.setContentsMargins(0, 0, 0, 0)
    row.setSpacing(0)
    ws.setFixedWidth(380)
    row.addWidget(ws)
    sep = QtWidgets.QFrame()
    sep.setFixedWidth(1)
    sep.setStyleSheet(f"background: {T.LINE};")
    row.addWidget(sep)
    row.addWidget(views, 1)
    col.addLayout(row, 1)
    w.resize(1680, 1000)
    return w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", type=Path, required=True, help="data.json with the planner's plan")
    ap.add_argument("--views", type=Path, required=True, help="folder with the rendered view images")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)
    app.setFont(QtGui.QFont("Inter", 10))
    views = Views(args.views, args.plan)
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
    ws.panels["import"].show_stages({"check": "safe", "segment": "safe", "register": "caution", "plan": "safe"})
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
