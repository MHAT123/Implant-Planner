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
    """One clearance as a row: name, a bar with the minimum marked, value with
    shape and word, and the minimum. Colour is never the only signal.

    Bar scale is 0 .. max(minimum * 3, value + 0.5) mm.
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
        f = qt.QFont(_prop(self, "font"))
        p.setFont(f)
        name_w, value_w, min_w = 128, 118, 52
        cy = h / 2
        measured = c.value_mm is not None
        p.setPen(colour(T.TEXT if measured else T.TEXT_3))
        p.drawText(qt.QRectF(0, 0, name_w, h), int(qt.Qt.AlignVCenter | qt.Qt.AlignLeft), c.label)
        x0, x1 = name_w, w - value_w - min_w - 8
        if x1 - x0 > 30:
            p.setPen(qt.Qt.NoPen)
            p.setBrush(colour(T.SURFACE_3))
            p.drawRoundedRect(qt.QRectF(x0, cy - 1.5, x1 - x0, 3), 1.5, 1.5)
            top = c.minimum_mm * 3.0
            if measured:
                top = max(top, c.value_mm + 0.5)
            sx = lambda mm: x0 + (x1 - x0) * max(0.0, min(mm, top)) / top
            if measured:
                p.setBrush(colour(T.STATUS_COLOUR[c.status], 200))
                p.drawRoundedRect(qt.QRectF(x0, cy - 1.5, sx(c.value_mm) - x0, 3), 1.5, 1.5)
            p.setPen(qt.QPen(colour(T.TEXT_2), 1.2))
            p.drawLine(qt.QPointF(sx(c.minimum_mm), cy - 6), qt.QPointF(sx(c.minimum_mm), cy + 6))
        # value: shape + number + word
        vx = w - value_w - min_w
        if measured:
            paint_mark(p, vx + 10, cy, 4.5, c.status)
            p.setPen(colour(T.TEXT))
            p.drawText(qt.QRectF(vx + 20, 0, value_w - 20, h), int(qt.Qt.AlignVCenter | qt.Qt.AlignLeft),
                       f"{c.text} · {T.STATUS_WORD[c.status]}")
        else:
            p.setPen(colour(T.TEXT_3))
            p.drawText(qt.QRectF(vx + 20, 0, value_w - 20, h), int(qt.Qt.AlignVCenter | qt.Qt.AlignLeft), "n/a")
        p.setPen(colour(T.TEXT_3))
        f2 = qt.QFont(f)
        f2.setPixelSize(T.SIZE_CAPTION + 1)
        p.setFont(f2)
        p.drawText(qt.QRectF(w - min_w, 0, min_w, h), int(qt.Qt.AlignVCenter | qt.Qt.AlignRight),
                   f"min {c.minimum_mm:.1f}")
        p.end()


# Mean mesiodistal crown widths (mm), so the chart has the proportions of a real arch.
CROWN_MM = {1: 8.5, 2: 6.5, 3: 7.5, 4: 7.0, 5: 6.5, 6: 10.0, 7: 9.0, 8: 8.5}
CROWN_MM_LOWER = {1: 5.0, 2: 5.5, 3: 7.0, 4: 7.0, 5: 7.0, 6: 11.0, 7: 10.5, 8: 10.0}
ROOTS = {1: 1, 2: 1, 3: 1, 4: 2, 5: 1, 6: 3, 7: 3, 8: 3}


class ToothChart(qt.QWidget):
    """FDI odontogram, drawn as you face the patient: quadrants 1 and 4 on the
    screen's left. Crowns are sized by mean mesiodistal width, roots point
    apically (up for the maxilla, down for the mandible).

    states: fdi -> "present" | "missing" | "site"; site_status: fdi -> status.
    """

    def __init__(self, parent=None, on_select=None):
        super().__init__(parent)
        self.states = {n: "present" for n in UPPER + LOWER}
        self.site_status = {}
        self.selected = None
        self.on_select = on_select
        self.setMinimumHeight(168)
        self.setMouseTracking(True)
        self._hover = None

    def setData(self, states: dict, site_status: dict):
        self.states = {n: "present" for n in UPPER + LOWER}
        self.states.update(states)
        self.site_status = dict(site_status)
        self.update()

    def select(self, fdi):
        self.selected = fdi
        self.update()

    def _cells(self):
        w, h = _size(self)
        side, gap, mid = 16.0, 2.0, 8.0
        rects = {}
        crown_h, root_h, num_h = 22.0, 30.0, 16.0
        occ = h / 2.0
        for teeth, widths, upper in ((UPPER, CROWN_MM, True), (LOWER, CROWN_MM_LOWER, False)):
            total = sum(widths[n % 10] for n in teeth)
            scale = (w - 2 * side - mid - gap * 15) / total
            x = side
            for i, n in enumerate(teeth):
                cw = widths[n % 10] * scale
                if i == 8:
                    x += mid
                y = occ - 19 - crown_h - root_h if upper else occ + 19
                rects[n] = qt.QRectF(x, y, cw, crown_h + root_h)
                x += cw + gap
        return rects, crown_h, root_h

    def _at(self, pos):
        for n, r in self._cells()[0].items():
            if r.adjusted(0, -16, 0, 16).contains(qt.QPointF(pos.x(), pos.y())):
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
            self.setCursor(qt.QCursor(qt.Qt.PointingHandCursor if n and self.states.get(n) == "site"
                                      else qt.Qt.ArrowCursor))
            self.update()

    def paintEvent(self, _event):
        w, h = _size(self)
        p = qt.QPainter(self)
        p.setRenderHint(qt.QPainter.Antialiasing)
        cells, crown_h, root_h = self._cells()
        cap = qt.QFont(_prop(self, "font"))
        cap.setPixelSize(T.SIZE_CAPTION)
        p.setFont(cap)
        occ = h / 2.0
        mx = (cells[11].right() + cells[21].left()) / 2
        p.setPen(qt.QPen(colour(T.LINE), 1.0))
        p.drawLine(qt.QPointF(mx, 14), qt.QPointF(mx, h - 14))
        p.setPen(colour(T.TEXT_3))
        p.drawText(qt.QRectF(0, occ - 8, 12, 16), int(qt.Qt.AlignLeft | qt.Qt.AlignVCenter), "R")
        p.drawText(qt.QRectF(w - 12, occ - 8, 12, 16), int(qt.Qt.AlignRight | qt.Qt.AlignVCenter), "L")

        for n, r in cells.items():
            state = self.states.get(n, "present")
            upper = n < 30
            crown = qt.QRectF(r.left(), r.bottom() - crown_h, r.width(), crown_h) if upper \
                else qt.QRectF(r.left(), r.top(), r.width(), crown_h)
            root_top = r.top() if upper else crown.bottom()
            root_bot = crown.top() if upper else r.bottom()
            selected = n == self.selected
            if state == "site":
                status = self.site_status.get(n, "unmeasured")
                sc = T.STATUS_COLOUR[status]
                if selected:
                    p.setPen(qt.Qt.NoPen)
                    p.setBrush(colour(T.ACCENT, 34))
                    p.drawRoundedRect(r.adjusted(-1.5, -2, 1.5, 2), 4, 4)
                # implant fixture with threads, apex toward the bone
                cx = r.center().x()
                fw = min(r.width() * 0.5, 9.0)
                plat_y = crown.top() + 4 if upper else crown.bottom() - 4
                apex_y = r.top() + 6 if upper else r.bottom() - 6
                body = qt.QPolygonF()
                body.append(qt.QPointF(cx - fw / 2, plat_y))
                body.append(qt.QPointF(cx + fw / 2, plat_y))
                body.append(qt.QPointF(cx + fw * 0.32, apex_y))
                body.append(qt.QPointF(cx - fw * 0.32, apex_y))
                p.setPen(qt.Qt.NoPen)
                p.setBrush(colour(T.ANATOMY["implant"]))
                p.drawPolygon(body)
                p.setPen(qt.QPen(colour(T.SURFACE, 200), 1.0))
                steps = 6
                for k in range(1, steps):
                    t = k / steps
                    y = plat_y + (apex_y - plat_y) * t
                    half = fw / 2 - (fw / 2 - fw * 0.32) * t
                    p.drawLine(qt.QPointF(cx - half, y), qt.QPointF(cx + half, y - (2 if upper else -2) * 0.5))
                # crown outline in the status colour: the site's verdict at a glance
                p.setPen(qt.QPen(colour(sc), 1.6))
                p.setBrush(colour(sc, 30))
                p.drawRoundedRect(crown.adjusted(0.5, 0.5 if not upper else 4, -0.5, -4 if not upper else -0.5), 4, 4)
                # status shape under or over the number
            elif state == "missing":
                pen = qt.QPen(colour(T.TEXT_3), 1.0)
                pen.setStyle(qt.Qt.DashLine)
                p.setPen(pen)
                p.setBrush(qt.Qt.NoBrush)
                p.drawRoundedRect(crown.adjusted(0.5, 0.5, -0.5, -0.5), 4, 4)
            else:
                # roots: thin tapered strokes; crown: filled, quiet
                roots = ROOTS[n % 10] if upper or n % 10 not in (6, 7, 8) else 2
                p.setPen(qt.Qt.NoPen)
                p.setBrush(colour(T.SURFACE_3))
                rw = r.width() / (roots + 1)
                for k in range(roots):
                    x = r.left() + rw * (k + 1)
                    poly = qt.QPolygonF()
                    poly.append(qt.QPointF(x - rw * 0.32, root_bot if upper else root_top))
                    poly.append(qt.QPointF(x + rw * 0.32, root_bot if upper else root_top))
                    poly.append(qt.QPointF(x + 0.8, root_top + 3 if upper else root_bot - 3))
                    poly.append(qt.QPointF(x - 0.8, root_top + 3 if upper else root_bot - 3))
                    p.drawPolygon(poly)
                p.setPen(qt.QPen(colour(T.LINE_STRONG), 1.0))
                p.setBrush(colour(T.SURFACE_2))
                p.drawRoundedRect(crown.adjusted(0.5, 0.5, -0.5, -0.5), 4, 4)
            if n == self._hover and state == "site" and not selected:
                p.setPen(qt.QPen(colour(T.TEXT_3), 1.0))
                p.setBrush(qt.Qt.NoBrush)
                p.drawRoundedRect(r.adjusted(-1.5, -2, 1.5, 2), 4, 4)
            # FDI number, on the occlusal side
            num = qt.QRectF(r.left() - 6, crown.bottom() + 1, r.width() + 12, 14) if upper \
                else qt.QRectF(r.left() - 6, crown.top() - 15, r.width() + 12, 14)
            if state == "site":
                f = qt.QFont(cap)
                f.setBold(True)
                p.setFont(f)
                p.setPen(colour(T.ACCENT if selected else T.TEXT))
            else:
                p.setPen(colour(T.TEXT_3))
            p.drawText(num, int(qt.Qt.AlignCenter), str(n))
            p.setFont(cap)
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


class FdiChart(qt.QWidget):
    """The dental cross (Zsigmondy layout) with FDI numbers, as written in a chart:

        18 17 16 15 14 13 12 11 | 21 22 23 24 25 26 27 28
        ------------------------+------------------------
        48 47 46 45 44 43 42 41 | 31 32 33 34 35 36 37 38

    Present teeth are plain, missing teeth dimmed, implant sites set solid.
    A site that is not clear is filled amber or red and carries its shape, so
    the chart reads without colour too. Click a site to select it.
    """

    def __init__(self, parent=None, on_select=None):
        super().__init__(parent)
        self.states = {}
        self.site_status = {}
        self.selected = None
        self.on_select = on_select
        self.setMinimumHeight(64)
        self.setMaximumHeight(64)
        self.setMouseTracking(True)

    def setData(self, states, site_status):
        self.states = dict(states)
        self.site_status = dict(site_status)
        self.update()

    def select(self, fdi):
        self.selected = fdi
        self.update()

    def _cells(self):
        w, h = _size(self)
        mid = 10.0
        cw = (w - mid) / 16.0
        ch = 26.0
        out = {}
        for row, teeth in enumerate((UPPER, LOWER)):
            y = 4 + row * (ch + 4)
            for i, n in enumerate(teeth):
                x = i * cw + (mid if i >= 8 else 0)
                out[n] = qt.QRectF(x + 1, y, cw - 2, ch)
        return out, cw, ch, mid

    def mousePressEvent(self, e):
        cells = self._cells()[0]
        for n, r in cells.items():
            if r.contains(qt.QPointF(e.pos().x(), e.pos().y())) and self.states.get(n) == "site":
                self.select(n)
                if self.on_select:
                    self.on_select(n)
                return

    def paintEvent(self, _e):
        w, h = _size(self)
        p = qt.QPainter(self)
        p.setRenderHint(qt.QPainter.Antialiasing)
        cells, cw, ch, mid = self._cells()
        f = qt.QFont(_prop(self, "font"))
        f.setPixelSize(12)
        p.setFont(f)
        # the cross
        p.setPen(qt.QPen(colour(T.LINE_STRONG), 1.0))
        cx = 8 * cw + mid / 2
        p.drawLine(qt.QPointF(cx, 2), qt.QPointF(cx, h - 2))
        p.drawLine(qt.QPointF(0, 4 + ch + 2), qt.QPointF(w, 4 + ch + 2))
        for n, r in cells.items():
            state = self.states.get(n, "present")
            if state == "site":
                st = self.site_status.get(n, "unmeasured")
                fill = T.TEXT if st in ("safe", "unmeasured") else T.STATUS_COLOUR[st]
                p.setPen(qt.Qt.NoPen)
                p.setBrush(colour(fill))
                p.drawRect(r.adjusted(1, 2, -1, -2))
                if n == self.selected:
                    p.setPen(qt.QPen(colour(T.ACCENT), 2.0))
                    p.setBrush(qt.Qt.NoBrush)
                    p.drawRect(r.adjusted(-0.5, 0, 0.5, 0))
                bold = qt.QFont(f)
                bold.setBold(True)
                p.setFont(bold)
                p.setPen(colour(T.BG))
                text = str(n)
                p.drawText(r, int(qt.Qt.AlignCenter), text)
                p.setFont(f)
            else:
                p.setPen(colour(T.TEXT_2 if state == "present" else T.LINE_STRONG))
                p.drawText(r, int(qt.Qt.AlignCenter), str(n))
                if state == "missing":
                    p.setPen(qt.QPen(colour(T.TEXT_3), 1.0))
                    y = r.center().y()
                    p.drawLine(qt.QPointF(r.left() + 4, y), qt.QPointF(r.right() - 4, y))
        p.end()
