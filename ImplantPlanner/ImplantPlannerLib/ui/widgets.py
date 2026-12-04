"""Small custom-painted widgets: status marks, clearance gauges and the FDI tooth chart.

Written against the plain Qt API through Slicer's ``qt`` module, using only
calls that behave the same in PythonQt (Slicer) and PySide, so the same code
renders in Slicer and in the offscreen screenshot script.
"""

from __future__ import annotations

import qt

from . import theme as T

UPPER = [18, 17, 16, 15, 14, 13, 12, 11, 21, 22, 23, 24, 25, 26, 27, 28]
LOWER = [48, 47, 46, 45, 44, 43, 42, 41, 31, 32, 33, 34, 35, 36, 37, 38]
MOLARS = {16, 17, 18, 26, 27, 28, 36, 37, 38, 46, 47, 48}
PREMOLARS = {14, 15, 24, 25, 34, 35, 44, 45}


def _prop(obj, name):
    """Qt properties are attributes in PythonQt (Slicer) and methods in PySide."""
    v = getattr(obj, name)
    return v() if callable(v) else v


def _size(widget):
    return _prop(widget, "width"), _prop(widget, "height")


def colour(hex_value: str, alpha: int = 255):
    c = qt.QColor(hex_value)
    c.setAlpha(alpha)
    return c


def paint_mark(p, cx: float, cy: float, r: float, status: str):
    """Circle = clear, triangle = close, square = too close, ring = not measured."""
    c = colour(T.STATUS_COLOUR[status])
    p.save()
    p.setPen(qt.Qt.NoPen)
    p.setBrush(c)
    shape = T.STATUS_SHAPE[status]
    if shape == "circle":
        p.drawEllipse(qt.QPointF(cx, cy), r, r)
    elif shape == "triangle":
        poly = qt.QPolygonF()
        poly.append(qt.QPointF(cx, cy - r * 1.1))
        poly.append(qt.QPointF(cx + r * 1.1, cy + r * 0.85))
        poly.append(qt.QPointF(cx - r * 1.1, cy + r * 0.85))
        p.drawPolygon(poly)
    elif shape == "square":
        p.drawRect(qt.QRectF(cx - r * 0.9, cy - r * 0.9, r * 1.8, r * 1.8))
    else:
        pen = qt.QPen(c)
        pen.setWidthF(1.5)
        p.setPen(pen)
        p.setBrush(qt.Qt.NoBrush)
        p.drawEllipse(qt.QPointF(cx, cy), r - 0.75, r - 0.75)
    p.restore()


class StatusMark(qt.QWidget):
    """Shape + optional word. Never colour alone."""

    def __init__(self, status="unmeasured", text=None, parent=None):
        super().__init__(parent)
        self._status = status
        self._text = text
        self.setMinimumHeight(18)
        self._sync()

    def setStatus(self, status, text=None):
        self._status = status
        self._text = text
        self._sync()
        self.update()

    def _sync(self):
        fm = qt.QFontMetrics(_prop(self, "font"))
        w = 14 + (fm.horizontalAdvance(self._label()) + 6 if self._label() else 0)
        self.setFixedWidth(w)
        self.setToolTip(T.STATUS_WORD[self._status])

    def _label(self):
        return self._text if self._text is not None else ""

    def paintEvent(self, _event):
        p = qt.QPainter(self)
        p.setRenderHint(qt.QPainter.Antialiasing)
        w, h = _size(self)
        paint_mark(p, 6, h / 2, 4.5, self._status)
        if self._label():
            p.setPen(colour(T.TEXT))
            p.drawText(qt.QRectF(16, 0, w, h),
                       int(qt.Qt.AlignVCenter | qt.Qt.AlignLeft), self._label())
        p.end()




class ClearanceGauge(qt.QWidget):
    """One clearance as a labelled bar: minimum marked, value as a tick, colour + shape for status.

    Scale is 0 .. max(minimum * 2.5, value + 1) mm so the minimum always sits
    at the same visual place for one clearance type.
    """

    def __init__(self, clearance: T.Clearance, parent=None):
        super().__init__(parent)
        self.clearance = clearance
        self.setMinimumHeight(30)
        self.setToolTip(clearance.detail)

    def setClearance(self, clearance):
        self.clearance = clearance
        self.setToolTip(clearance.detail)
        self.update()

    def paintEvent(self, _event):
        c = self.clearance
        w, h = _size(self)
        p = qt.QPainter(self)
        p.setRenderHint(qt.QPainter.Antialiasing)
        label_w, value_w = 64, 92
        # label
        p.setPen(colour(T.TEXT_2))
        p.drawText(qt.QRectF(0, 0, label_w, h), int(qt.Qt.AlignVCenter | qt.Qt.AlignLeft), c.label)
        # bar
        x0, x1 = label_w, w - value_w - 8
        cy = h / 2
        p.setPen(qt.Qt.NoPen)
        p.setBrush(colour(T.SURFACE_3))
        p.drawRoundedRect(qt.QRectF(x0, cy - 2, x1 - x0, 4), 2, 2)
        top = c.minimum_mm * 2.5
        if c.value_mm is not None:
            top = max(top, c.value_mm + 1.0)
        sx = lambda mm: x0 + (x1 - x0) * min(mm, top) / top
        # unsafe zone 0..minimum, faint
        p.setBrush(colour(T.VIOLATION, 60))
        p.drawRoundedRect(qt.QRectF(x0, cy - 2, sx(c.minimum_mm) - x0, 4), 2, 2)
        # minimum marker
        p.setPen(colour(T.TEXT_3))
        p.drawLine(qt.QPointF(sx(c.minimum_mm), cy - 7), qt.QPointF(sx(c.minimum_mm), cy + 7))
        if c.value_mm is not None:
            p.setPen(qt.Qt.NoPen)
            p.setBrush(colour(T.STATUS_COLOUR[c.status]))
            p.drawRoundedRect(qt.QRectF(x0, cy - 2, sx(c.value_mm) - x0, 4), 2, 2)
            paint_mark(p, sx(c.value_mm), cy, 5, c.status)
        # value
        p.setPen(colour(T.TEXT if c.value_mm is not None else T.TEXT_3))
        f = qt.QFont(_prop(self, "font"))
        f.setFamily("Cascadia Mono")
        p.setFont(f)
        p.drawText(qt.QRectF(w - value_w, 0, value_w, h), int(qt.Qt.AlignVCenter | qt.Qt.AlignRight),
                   f"{c.text}  ≥{c.minimum_mm:.1f}")
        p.end()


class ToothChart(qt.QWidget):
    """FDI odontogram, drawn as the clinician faces the patient:
    patient's right (quadrants 1 and 4) on the screen's left.

    states: fdi -> "present" | "missing" | "site" (planned implant site)
    site_status: fdi -> clearance status of the planned implant
    """

    def __init__(self, parent=None, on_select=None):
        super().__init__(parent)
        self.states = {n: "present" for n in UPPER + LOWER}
        self.site_status = {}
        self.selected = None
        self.on_select = on_select
        self.setMinimumHeight(132)
        self.setMouseTracking(True)
        self._hover = None

    def setData(self, states: dict, site_status: dict):
        self.states.update(states)
        self.site_status = dict(site_status)
        self.update()

    def select(self, fdi):
        self.selected = fdi
        self.update()

    # geometry --------------------------------------------------------------
    def _cells(self):
        w, h = _size(self)
        side, gap, mid = 14, 2.0, 10.0
        usable = w - 2 * side - mid
        cw = (usable - 15 * gap) / 16.0
        row_h = 38.0
        top = 20.0
        rects = {}
        for row, teeth in enumerate((UPPER, LOWER)):
            y = top + row * (row_h + 22)
            for i, n in enumerate(teeth):
                x = side + i * (cw + gap) + (mid if i >= 8 else 0)
                rects[n] = qt.QRectF(x, y, cw, row_h)
        return rects

    def _at(self, pos):
        for n, r in self._cells().items():
            if r.contains(qt.QPointF(pos.x(), pos.y())):
                return n
        return None

    def mousePressEvent(self, e):
        n = self._at(e.pos())
        if n is not None and self.states.get(n) == "site":
            self.select(n)
            if self.on_select:
                self.on_select(n)

    def mouseMoveEvent(self, e):
        n = self._at(e.pos())
        if n != self._hover:
            self._hover = n
            self.update()

    def paintEvent(self, _event):
        w, h = _size(self)
        p = qt.QPainter(self)
        p.setRenderHint(qt.QPainter.Antialiasing)
        cells = self._cells()
        cap = qt.QFont(_prop(self, "font"))
        cap.setPixelSize(T.SIZE_CAPTION)
        p.setFont(cap)
        # midline + occlusal line
        r11, r41 = cells[11], cells[41]
        mx = r11.right() + 5
        pen = qt.QPen(colour(T.LINE_STRONG))
        p.setPen(pen)
        p.drawLine(qt.QPointF(mx, r11.top() - 2), qt.QPointF(mx, r41.bottom() + 2))
        oy = (r11.bottom() + r41.top()) / 2
        p.drawLine(qt.QPointF(cells[18].left(), oy), qt.QPointF(cells[28].right(), oy))
        # orientation: patient's right on the left, as when facing the patient
        p.setPen(colour(T.TEXT_3))
        p.drawText(qt.QRectF(0, oy - 8, 12, 16), int(qt.Qt.AlignLeft | qt.Qt.AlignVCenter), "R")
        p.drawText(qt.QRectF(w - 12, oy - 8, 12, 16), int(qt.Qt.AlignRight | qt.Qt.AlignVCenter), "L")

        for n, r in cells.items():
            state = self.states.get(n, "present")
            upper = n < 30
            # crown shape: molars widest, incisors narrowest, drawn inside the cell
            inset = 0.0 if n in MOLARS else (0.08 if n in PREMOLARS else 0.16)
            body = r.adjusted(r.width() * inset, 4, -r.width() * inset, -4)
            if state == "present":
                p.setPen(qt.QPen(colour(T.LINE_STRONG), 1.2))
                p.setBrush(colour(T.SURFACE_2))
                p.drawRoundedRect(body, 5, 5)
            elif state == "missing":
                pen = qt.QPen(colour(T.TEXT_3), 1.0)
                pen.setStyle(qt.Qt.DashLine)
                p.setPen(pen)
                p.setBrush(qt.Qt.NoBrush)
                p.drawRoundedRect(body, 5, 5)
            else:  # implant site
                status = self.site_status.get(n, "unmeasured")
                p.setPen(qt.QPen(colour(T.STATUS_COLOUR[status]), 1.6))
                p.setBrush(colour(T.STATUS_COLOUR[status], 38))
                p.drawRoundedRect(body, 5, 5)
                # implant glyph: tapered body pointing apically
                cx = body.center().x()
                # in the chart, apical is up for the maxilla and down for the mandible
                top_y, apex_y = (body.bottom() - 7, body.top() + 7) if upper else (body.top() + 7, body.bottom() - 7)
                poly = qt.QPolygonF()
                pw, aw = min(8.0, body.width() * 0.45), min(5.0, body.width() * 0.28)
                poly.append(qt.QPointF(cx - pw / 2, top_y))
                poly.append(qt.QPointF(cx + pw / 2, top_y))
                poly.append(qt.QPointF(cx + aw / 2, apex_y))
                poly.append(qt.QPointF(cx - aw / 2, apex_y))
                p.setPen(qt.Qt.NoPen)
                p.setBrush(colour(T.ANATOMY["implant"]))
                p.drawPolygon(poly)
            if n == self.selected:
                p.setPen(qt.QPen(colour(T.ACCENT), 2.0))
                p.setBrush(qt.Qt.NoBrush)
                p.drawRoundedRect(r.adjusted(-2, 1, 2, -1), 6, 6)
            elif n == self._hover and state == "site":
                p.setPen(qt.QPen(colour(T.TEXT_3), 1.0))
                p.setBrush(qt.Qt.NoBrush)
                p.drawRoundedRect(r.adjusted(-2, 1, 2, -1), 6, 6)
            # number
            p.setPen(colour(T.TEXT if state == "site" else T.TEXT_3))
            num_rect = qt.QRectF(r.left() - 4, r.top() - 17, r.width() + 8, 14) if upper \
                else qt.QRectF(r.left() - 4, r.bottom() + 3, r.width() + 8, 14)
            p.drawText(num_rect, int(qt.Qt.AlignCenter), str(n))
        p.end()


def legend_row(parent=None):
    """Tooth-chart and clearance legend: shapes and words, not colour alone."""
    w = qt.QWidget(parent)
    lay = qt.QHBoxLayout(w)
    lay.setContentsMargins(0, 0, 0, 0)
    lay.setSpacing(14)
    for status in ("safe", "caution", "violation"):
        lay.addWidget(StatusMark(status, T.STATUS_WORD[status]))
    lay.addStretch(1)
    return w
