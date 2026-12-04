"""The clinical workspace: one panel that walks a case from import to guide export.

    Cases  ->  Import  ->  Plan (review and adjust, side by side)  ->  Guide

Everything clinical comes from the planning modules through ``hooks.HOOKS``.
When a module is not installed yet the step says so plainly; it never shows
invented numbers.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import qt

from . import theme as T
from .hooks import HOOKS, STEPS, Adjustment, NotProvided
from .slicer_layout import CLINICAL_MODE, jump_to, show_site_tags
from .widgets import ClearanceGauge, FdiChart, StatusMark, ToothChart, legend_row, LOWER, UPPER


@dataclass
class CaseSummary:
    """What the case list and header need to know about a case."""

    case_id: str                     # anonymised reference, e.g. "IP-0142"
    patient: str = ""                # initials or reference; never shown in full by default
    scan_date: str = ""              # ISO date of the CBCT
    scan: str = ""                   # "CBCT 0.5 mm, 360 x 360 x 330"
    inputs: dict = field(default_factory=dict)   # "cbct"/"xray" -> path; "upper"/"lower" -> [paths], partial scans allowed
    missing_teeth: tuple = ()        # FDI numbers
    sites: tuple = ()                # FDI numbers with a planned implant
    status: str = "unmeasured"       # worst clearance status of the plan
    stage: str = "import"            # step the case was left on
    modified: str = ""


# ----------------------------------------------------------------- helpers --

def label(text, role="label", parent=None):
    w = qt.QLabel(text, parent)
    w.setProperty("role", role)
    return w


def button(text, role=None, parent=None):
    b = qt.QPushButton(text, parent)
    if role:
        b.setProperty("role", role)
    b.setCursor(qt.QCursor(qt.Qt.PointingHandCursor))
    return b


def rule():
    f = qt.QFrame()
    f.setProperty("role", "rule")
    return f


def vbox(widget=None, margins=(0, 0, 0, 0), spacing=8):
    lay = qt.QVBoxLayout(widget) if widget is not None else qt.QVBoxLayout()
    lay.setContentsMargins(*margins)
    lay.setSpacing(spacing)
    return lay


def hbox(widget=None, margins=(0, 0, 0, 0), spacing=8):
    lay = qt.QHBoxLayout(widget) if widget is not None else qt.QHBoxLayout()
    lay.setContentsMargins(*margins)
    lay.setSpacing(spacing)
    return lay


def restyle(w):
    w.style().unpolish(w)
    w.style().polish(w)


def implant_name(spec) -> str:
    return f"Ø{spec.diameter_mm:g} × {spec.length_mm:g} mm"


def plan_status(implant, margins) -> str:
    return T.worst(c.status for c in T.clearances_for(implant.clearances_mm, margins)
                   if c.value_mm is not None) if implant.clearances_mm else "unmeasured"


def unavailable(text, detail):
    box = qt.QWidget()
    lay = vbox(box, (0, 24, 0, 24), 6)
    lay.addWidget(label(text, "title"))
    d = label(detail, "label")
    d.setWordWrap(True)
    lay.addWidget(d)
    lay.addStretch(1)
    return box


# ----------------------------------------------------------------- panels --

class CasesPanel(qt.QWidget):
    def __init__(self, shell):
        super().__init__()
        self.shell = shell
        lay = vbox(self, (16, 16, 16, 16), 12)
        top = hbox(spacing=8)
        self.search = qt.QLineEdit()
        self.search.setPlaceholderText("Find by case reference or initials")
        self.search.textChanged.connect(self.refresh)
        top.addWidget(self.search, 1)
        new = button("New case", "primary")
        new.clicked.connect(lambda: shell.new_case())
        top.addWidget(new)
        lay.addLayout(top)

        self.table = qt.QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["CASE", "CBCT", "SITES", "PLAN"])
        self.table.verticalHeader().setVisible(False)
        self.table.setShowGrid(False)
        self.table.setSelectionBehavior(qt.QAbstractItemView.SelectRows)
        self.table.setSelectionMode(qt.QAbstractItemView.SingleSelection)
        self.table.setEditTriggers(qt.QAbstractItemView.NoEditTriggers)
        self.table.verticalHeader().setDefaultSectionSize(44)
        hh = self.table.horizontalHeader()
        hh.setStretchLastSection(True)
        hh.setDefaultAlignment(qt.Qt.AlignLeft | qt.Qt.AlignVCenter)
        self.table.setColumnWidth(0, 96)
        self.table.setColumnWidth(1, 92)
        self.table.setColumnWidth(2, 80)
        self.table.cellClicked.connect(lambda r, c: shell.open_case(self._rows[r]))
        lay.addWidget(self.table, 1)
        self._rows = []
        self.refresh()

    def refresh(self, *_):
        q = self.search.text.strip().lower() if not callable(self.search.text) else self.search.text().strip().lower()
        self._rows = [c for c in self.shell.cases if q in c.case_id.lower() or q in c.patient.lower()]
        self.table.setRowCount(len(self._rows))
        for r, c in enumerate(self._rows):
            cell = qt.QWidget()
            l = vbox(cell, (8, 4, 0, 4), 0)
            l.addWidget(label(c.case_id, "title"))
            l.addWidget(label(c.patient, "hint"))
            self.table.setCellWidget(r, 0, cell)
            self.table.setCellWidget(r, 1, self._wrap(label(c.scan_date or "-", "body")))
            sites = " ".join(str(s) for s in c.sites[:2]) if len(c.sites) > 3 else (" ".join(str(s) for s in c.sites) or "-")
            if len(c.sites) > 3:
                sites += f" +{len(c.sites) - 2}"
            self.table.setCellWidget(r, 2, self._wrap(label(sites, "body")))
            word = {"import": "Not planned", "review": "To review", "adjust": "In progress",
                    "guide": "Guide ready"}.get(c.stage, c.stage)
            if c.status == "violation":
                word = "\u25a0 " + word
            elif c.status == "caution":
                word = "\u25b2 " + word
            w = label(word, "num")
            w.setProperty("flag", c.status if c.status in ("caution", "violation") else "safe")
            self.table.setCellWidget(r, 3, self._wrap(w))
            self.table.setRowHeight(r, 52)

    @staticmethod
    def _wrap(w):
        cell = qt.QWidget()
        l = hbox(cell, (8, 0, 0, 0))
        l.addWidget(w)
        l.addStretch(1)
        return cell


class ImportPanel(qt.QWidget):
    ROWS = (
        ("cbct", "CBCT", "DICOM folder", True),
        ("upper", "Upper scans", "STL, full arch or partial", False),
        ("lower", "Lower scans", "STL, full arch or partial", False),
        ("xray", "X-ray", "periapical or OPG", False),
    )
    STAGES = (("check", "Input checks"), ("segment", "Segmentation"),
              ("register", "Scan alignment"), ("plan", "Sites and implants"))

    def __init__(self, shell):
        super().__init__()
        self.shell = shell
        lay = vbox(self, (16, 8, 16, 16), 0)
        self.rows = {}
        for key, title, kind, required in self.ROWS:
            row = qt.QFrame()
            row.setProperty("role", "sec")
            rl = hbox(row, (0, 12, 0, 12), 10)
            text = vbox(spacing=3)
            head = hbox(spacing=8)
            head.addWidget(label(title, "title"))
            head.addWidget(label(kind, "hint"))
            head.addStretch(1)
            text.addLayout(head)
            detail = vbox(spacing=2)
            text.addLayout(detail)
            rl.addLayout(text, 1)
            choose = button("Add", "quiet")
            choose.clicked.connect(lambda _=False, k=key: shell.choose_input(k))
            rl.addWidget(choose, 0, qt.Qt.AlignTop)
            lay.addWidget(row)
            self.rows[key] = (detail, None, choose)

        lay.addSpacing(20)
        grid = qt.QGridLayout()
        grid.setHorizontalSpacing(12)
        grid.setVerticalSpacing(6)
        grid.setColumnStretch(0, 1)
        self.stage_marks = {}
        for r, (key, text) in enumerate(self.STAGES):
            grid.addWidget(label(text, "label"), r, 0)
            v = label("\u2013", "hint")
            v.setAlignment(qt.Qt.AlignRight | qt.Qt.AlignVCenter)
            grid.addWidget(v, r, 1)
            self.stage_marks[key] = v
        lay.addLayout(grid)
        lay.addStretch(1)
        run = button("Run automatic plan", "primary")
        run.setToolTip("Same input, same plan: every step is deterministic and logged with file fingerprints")
        run.clicked.connect(lambda: shell.run_automatic())
        lay.addWidget(run)
        run.setVisible(False)  # the top bar carries Run

    def show_case(self, case: CaseSummary, findings: dict):
        """findings: key -> (status, text) from the import checks."""
        import os

        for key, (detail, _mark, choose) in self.rows.items():
            paths = case.inputs.get(key) or []
            paths = [paths] if isinstance(paths, str) else list(paths)
            lines, worst = [], "unmeasured"
            if key in findings:
                status, text = findings[key]
                lines.append((status, text))
            for path in paths:  # one line per partial scan, with its own check result
                name = os.path.basename(path.rstrip("/\\")) or path
                status, text = findings.get(f"{key}:{name}", ("unmeasured", ""))
                lines.append((status, f"{name}    {text}".rstrip()))
            if not lines:
                lines = [("unmeasured", "Not added")]
            clear_layout(detail)
            for status, t in lines:
                flagged_line = status in ("caution", "violation")
                w = label(SHAPE_CHAR.get(status, "") + t, "num" if flagged_line else "label")
                w.setProperty("flag", status)
                w.setWordWrap(True)
                detail.addWidget(w)
            if key in ("upper", "lower"):
                choose.setText("Add scan")
            else:
                choose.setText("Change" if (paths or findings.get(key, ("unmeasured",))[0] != "unmeasured") else "Add")

    def show_stages(self, done: dict):
        words = {"safe": "Done", "caution": "Check", "violation": "Failed", "unmeasured": "Skipped"}
        for key, v in self.stage_marks.items():
            st = done.get(key)
            v.setText(words.get(st, "\u2013") if st else "\u2013")


def short_reason(imp) -> str:
    """The engine's reason starts with the implant name, which the title already shows."""
    r = (imp.reason or "").strip()
    if ": " in r and r.startswith(imp.spec.system):
        r = r.split(": ", 1)[1]
    return r[:1].upper() + r[1:] if r else ""


def site_findings(imp):
    """Findings worth reading: drop the ones that only repeat a clearance row."""
    keys = tuple(T.CLEARANCES) + tuple(T.ALIASES)
    return [f for f in imp.findings if not f.message.lower().startswith(tuple(k + ":" for k in keys))]


def bone_value(measured: dict):
    m = T.normalise(measured)
    vals = [m[k] for k in ("bone wall", "bone below apex") if k in m]
    return min(vals) if vals else None


def implant_gaps(plan):
    """Surface-to-surface distance between every pair of implant axes (mm),
    the same measure the placement engine uses. Empty when positions are unknown."""
    import numpy as np

    out = []
    for a in range(len(plan)):
        for b in range(a + 1, len(plan)):
            p, q = plan[a], plan[b]
            pts = [np.asarray(v, dtype=np.float64) for v in (p.platform_lps, p.apex_lps, q.platform_lps, q.apex_lps)]
            if any(not np.any(v) for v in pts):
                continue
            out.append(_segment_distance(*pts) - p.spec.diameter_mm / 2 - q.spec.diameter_mm / 2)
    return out


def _segment_distance(p0, p1, q0, q1):
    import numpy as np

    best = float("inf")
    for t in np.linspace(0.0, 1.0, 41):
        a = p0 + t * (p1 - p0)
        d = q1 - q0
        u = float(np.clip(np.dot(a - q0, d) / max(np.dot(d, d), 1e-12), 0.0, 1.0))
        best = min(best, float(np.linalg.norm(a - (q0 + u * d))))
    return best


def section(title=None, margins=(16, 12, 16, 14), spacing=8):
    f = qt.QFrame()
    f.setProperty("role", "sec")
    lay = vbox(f, margins, spacing)
    if title:
        lay.addWidget(label(title, "caption"))
    return f, lay


def clear_layout(lay):
    while lay.count():
        item = lay.takeAt(0)
        w = item.widget()
        if w is not None:
            w.hide()
            w.deleteLater()
        elif item.layout() is not None:
            clear_layout(item.layout())


SHAPE_CHAR = {"caution": "▲ ", "violation": "■ ", "safe": "", "unmeasured": ""}


def flagged(c) -> str:
    """Numbers are plain when clear; only exceptions carry a shape (and colour)."""
    if c is None or c.value_mm is None:
        return "–"
    return f"{SHAPE_CHAR[c.status]}{c.value_mm:.1f}"


def num(text, status="safe"):
    w = label(text, "num")
    w.setProperty("flag", status)
    return w


class ReviewPanel(qt.QWidget):
    """Plan: chart, site table, the selected site's measurements, inline adjust."""

    COLS = ("SITE", "IMPLANT", "CANAL", "ROOT", "BONE")

    def __init__(self, shell):
        super().__init__()
        self.shell = shell
        outer = vbox(self, (0, 0, 0, 0), 0)
        scroll = qt.QScrollArea()
        self.scroll = scroll
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(qt.Qt.ScrollBarAlwaysOff)
        body = qt.QWidget()
        lay = vbox(body, (16, 14, 16, 16), 0)
        scroll.setWidget(body)
        outer.addWidget(scroll, 1)

        self.chart = FdiChart(on_select=shell.select_site)
        lay.addWidget(self.chart)
        lay.addSpacing(16)

        self.site_list = vbox(spacing=0)
        lay.addLayout(self.site_list)
        self._rows = {}
        lay.addSpacing(22)

        # selected site
        head = hbox(spacing=12)
        self.site_no = label("", "site")
        head.addWidget(self.site_no, 0, qt.Qt.AlignTop)
        id_box = vbox(spacing=0)
        self.site_implant = label("", "title")
        self.site_ref = label("", "hint")
        id_box.addWidget(self.site_implant)
        id_box.addWidget(self.site_ref)
        head.addLayout(id_box, 1)
        self.adjust_btn = button("Adjust", None)
        self.adjust_btn.setCheckable(True)
        self.adjust_btn.toggled.connect(self._toggle_adjust)
        head.addWidget(self.adjust_btn, 0, qt.Qt.AlignTop)
        lay.addLayout(head)
        lay.addSpacing(10)

        self.grid = qt.QGridLayout()
        self.grid.setHorizontalSpacing(12)
        self.grid.setVerticalSpacing(7)
        self.grid.setColumnStretch(0, 1)
        lay.addLayout(self.grid)
        lay.addSpacing(10)
        self.findings = vbox(spacing=4)
        lay.addLayout(self.findings)

        factory = shell.hooks.panel_for("adjust")
        self.adjust = factory(shell) if factory else AdjustPanel(shell)
        self.adjust.setVisible(False)
        lay.addWidget(self.adjust)
        lay.addStretch(1)

        bar = qt.QFrame()
        bar.setProperty("role", "actions")
        bl = hbox(bar, (16, 10, 16, 10), 4)
        self.prev_btn = button("←", "quiet")
        self.prev_btn.setToolTip("Previous site  [")
        self.prev_btn.clicked.connect(lambda: shell.step_site(-1))
        self.next_btn = button("→", "quiet")
        self.next_btn.setToolTip("Next site  ]")
        self.next_btn.clicked.connect(lambda: shell.step_site(+1))
        bl.addWidget(self.prev_btn)
        bl.addWidget(self.next_btn)
        self.verdict = label("", "label")
        bl.addWidget(self.verdict, 1)
        self.accept_btn = button("Accept plan", "primary")
        self.accept_btn.clicked.connect(lambda: shell.accept_plan())
        bl.addWidget(self.accept_btn)
        outer.addWidget(bar)
        bar.setVisible(False)  # the top bar carries Accept; [ and ] step through sites
        self._fdis = []

    def _toggle_adjust(self, on):
        self.adjust.setVisible(on)
        self.adjust_btn.setText("Done" if on else "Adjust")
        if on:
            self.shell._refresh_adjust()
            qt.QTimer.singleShot(0, lambda: self.scroll.ensureWidgetVisible(self.adjust, 0, 24))

    def show_plan(self, case, plan, margins):
        states = {n: "missing" for n in case.missing_teeth}
        site_status = {}
        for imp in plan:
            states[imp.site_fdi] = "site"
            site_status[imp.site_fdi] = plan_status(imp, margins)
        self.chart.setData(states, site_status)

        self._fdis = [imp.site_fdi for imp in plan]
        clear_layout(self.site_list)
        self._rows = {}
        for imp in plan:
            row = SiteRow(imp, margins, self.shell.select_site)
            self.site_list.addWidget(row)
            self._rows[imp.site_fdi] = row

        statuses = [plan_status(i, margins) for i in plan]
        worst = T.worst(statuses) if plan else "unmeasured"
        flagged_n = sum(s in ("caution", "violation") for s in statuses)
        self.verdict.setText({"violation": "Blocked: a site is too close",
                              "caution": f"{flagged_n} of {len(plan)} to check",
                              "safe": "All clear",
                              "unmeasured": ""}[worst])
        self.accept_btn.setEnabled(worst != "violation")
        many = len(plan) > 1
        self.prev_btn.setVisible(many)
        self.next_btn.setVisible(many)
        self._margins = margins
        self._plan = plan

    def show_site(self, imp, margins):
        self.chart.select(imp.site_fdi)
        for fdi, row in self._rows.items():
            row.setSelected(fdi == imp.site_fdi)
        self.site_no.setText(str(imp.site_fdi))
        self.site_implant.setText(f"{imp.spec.system} {imp.spec.diameter_mm:.1f} × {imp.spec.length_mm:g} mm")
        self.site_implant.setToolTip(short_reason(imp))
        ref = f"Ref {imp.spec.reference}" if imp.spec.reference else "Reference not verified"
        self.site_ref.setText(f"{ref}    {imp.status.replace('-', ' ').capitalize()}")
        clear_layout(self.grid)
        for col, text in enumerate(("", "mm", "min")):
            h = label(text, "colhead")
            if col:
                h.setAlignment(qt.Qt.AlignRight | qt.Qt.AlignVCenter)
            self.grid.addWidget(h, 0, col)
        rows = [c for c in T.clearances_for(imp.clearances_mm, margins) if c.value_mm is not None]
        gaps = implant_gaps(self._plan) if len(self._plan) > 1 else []
        if gaps and not any(c.key == "nearest implant" for c in rows):
            m = margins["between_implants_mm"]
            rows.append(T.Clearance("nearest implant", "Nearest implant", min(gaps), m, T.classify(min(gaps), m)))
        for r, c in enumerate(rows, start=1):
            name = label(c.label, "label")
            self.grid.addWidget(name, r, 0)
            v = num(flagged(c), c.status)
            v.setAlignment(qt.Qt.AlignRight | qt.Qt.AlignVCenter)
            v.setToolTip(c.detail)
            self.grid.addWidget(v, r, 1)
            m = label(f"{c.minimum_mm:.1f}", "hint")
            m.setAlignment(qt.Qt.AlignRight | qt.Qt.AlignVCenter)
            self.grid.addWidget(m, r, 2)
        clear_layout(self.findings)
        for f in site_findings(imp):
            t = label(f.message, "label")
            t.setWordWrap(True)
            if f.level == "ERROR":
                t.setStyleSheet(f"color: {T.VIOLATION};")
            self.findings.addWidget(t)


class AdjustPanel(qt.QWidget):
    """Inline adjustment for the selected site. Moves are in the implant's own
    dental frame; the clearance rows above update after every move."""

    MOVES = (
        ("mesial_mm", "Mesial / distal", "mm", ("D", "M")),
        ("buccal_mm", "Buccal / lingual", "mm", ("L", "B")),
        ("depth_mm", "Depth", "mm", ("↑", "↓")),
        ("tilt_md_deg", "Tilt mesial / distal", "°", ("D", "M")),
        ("tilt_bl_deg", "Tilt buccal / lingual", "°", ("L", "B")),
    )

    def __init__(self, shell):
        super().__init__()
        self.shell = shell
        lay = vbox(self, (0, 10, 0, 0), 8)
        lay.addWidget(rule())
        pick = hbox(spacing=8)
        pick.addWidget(label("Diameter", "label"))
        self.diameter = qt.QComboBox()
        pick.addWidget(self.diameter, 1)
        pick.addWidget(label("Length", "label"))
        self.length = qt.QComboBox()
        pick.addWidget(self.length, 1)
        lay.addLayout(pick)
        self.diameter.activated.connect(lambda i: self._swap())
        self.length.activated.connect(lambda i: self._swap())

        grid = qt.QGridLayout()
        grid.setHorizontalSpacing(4)
        grid.setVerticalSpacing(4)
        self.values = {}
        for r, (key, title, unit, (neg, pos)) in enumerate(self.MOVES):
            grid.addWidget(label(title, "label"), r, 0)
            minus = button(neg, "nudge")
            minus.setToolTip(f"{title}: {neg}")
            minus.clicked.connect(lambda _=False, k=key: self.nudge(k, -1))
            plus = button(pos, "nudge")
            plus.setToolTip(f"{title}: {pos}")
            plus.clicked.connect(lambda _=False, k=key: self.nudge(k, +1))
            v = label(f"0.0 {unit}", "value")
            v.setAlignment(qt.Qt.AlignCenter)
            v.setMinimumWidth(64)
            grid.addWidget(minus, r, 1)
            grid.addWidget(v, r, 2)
            grid.addWidget(plus, r, 3)
            self.values[key] = (v, unit)
        grid.setColumnStretch(0, 1)
        lay.addLayout(grid)
        foot = hbox(spacing=8)
        foot.addWidget(label("Step", "hint"))
        self.step = qt.QComboBox()
        self.step.addItems(["0.1", "0.5", "1.0"])
        self.step.setCurrentIndex(1)
        self.step.setToolTip("mm for moves, degrees for tilts")
        foot.addWidget(self.step)
        foot.addStretch(1)
        undo = button("Undo", "quiet")
        undo.clicked.connect(lambda: shell.undo())
        reset = button("Reset to automatic", "quiet")
        reset.clicked.connect(lambda: shell.reset_site())
        foot.addWidget(undo)
        foot.addWidget(reset)
        lay.addLayout(foot)
        self.offsets = {k: 0.0 for k, *_ in self.MOVES}
        self._library = []

    def nudge(self, key, sign):
        txt = self.step.currentText
        step = float(txt() if callable(txt) else txt)
        self.offsets[key] = round(self.offsets[key] + sign * step, 1)
        v, unit = self.values[key]
        v.setText(f"{self.offsets[key]:+.1f} {unit}")
        self.shell.adjust(Adjustment(**{key: sign * step}))

    def _swap(self):
        d = self._diams[self.diameter.currentIndex] if not callable(self.diameter.currentIndex) \
            else self._diams[self.diameter.currentIndex()]
        l = self._lens[self.length.currentIndex] if not callable(self.length.currentIndex) \
            else self._lens[self.length.currentIndex()]
        for s in self._library:
            if s.diameter_mm == d and s.length_mm == l:
                self.shell.adjust(Adjustment(spec_reference=s.reference or f"{d:g}x{l:g}"))
                return

    def show_site(self, imp, library, margins):
        self._library = list(library)
        self._diams = sorted({s.diameter_mm for s in library}) or [imp.spec.diameter_mm]
        self._lens = sorted({s.length_mm for s in library}) or [imp.spec.length_mm]
        for combo, values, current in ((self.diameter, self._diams, imp.spec.diameter_mm),
                                       (self.length, self._lens, imp.spec.length_mm)):
            combo.blockSignals(True)
            combo.clear()
            combo.addItems([f"{v:g} mm" for v in values])
            if current in values:
                combo.setCurrentIndex(values.index(current))
            combo.blockSignals(False)
        enabled = self.shell.hooks.has("adjust")
        for w in self.findChildren(qt.QPushButton):
            w.setEnabled(enabled)
        self.setToolTip("" if enabled else "The placement module has not registered adjustment yet")


class GuidePanel(qt.QWidget):
    def __init__(self, shell):
        super().__init__()
        self.shell = shell
        outer = vbox(self, (0, 0, 0, 0), 0)
        sec, sl = section("PLAN", (16, 14, 16, 14), 6)
        self.summary_mark = StatusMark("unmeasured", "")
        self.summary_mark.setVisible(False)
        self.summary = label("", "body")
        self.summary.setWordWrap(True)
        r = hbox(spacing=8)
        r.addWidget(self.summary_mark, 0, qt.Qt.AlignTop)
        r.addWidget(self.summary, 1)
        sl.addLayout(r)
        outer.addWidget(sec)

        sec, sl = section("GUIDE", (16, 14, 16, 14), 8)
        form = qt.QFormLayout()
        form.setHorizontalSpacing(16)
        form.setVerticalSpacing(8)
        self.sleeve = qt.QComboBox()
        self.sleeve.addItems(["Neodent GM guided sleeve", "Generic 5.0 mm sleeve"])
        form.addRow(label("Sleeve", "label"), self.sleeve)
        self.support = qt.QComboBox()
        self.support.addItems(["Tooth-supported", "Mucosa-supported", "Bone-supported"])
        form.addRow(label("Support", "label"), self.support)
        self.offset = qt.QDoubleSpinBox()
        self.offset.setRange(0.05, 0.5)
        self.offset.setSingleStep(0.05)
        self.offset.setValue(0.15)
        self.offset.setSuffix(" mm")
        form.addRow(label("Fit offset", "label"), self.offset)
        self.thickness = qt.QDoubleSpinBox()
        self.thickness.setRange(1.5, 5.0)
        self.thickness.setSingleStep(0.5)
        self.thickness.setValue(2.5)
        self.thickness.setSuffix(" mm")
        form.addRow(label("Shell thickness", "label"), self.thickness)
        sl.addLayout(form)
        outer.addWidget(sec)

        sec, sl = section("EXPORT", (16, 14, 16, 14), 8)
        self.outputs = {}
        for key, text in (("guide", "Guide STL, ready to print"), ("report", "Surgical report, PDF"),
                          ("plan", "Plan file with fingerprints, JSON")):
            cb = qt.QCheckBox(text)
            cb.setChecked(True)
            sl.addWidget(cb)
            self.outputs[key] = cb
        outer.addWidget(sec)
        outer.addStretch(1)

        bar = qt.QFrame()
        bar.setProperty("role", "actions")
        bl = vbox(bar, (16, 12, 16, 12), 10)
        disclaimer = label("Not a medical device. The plan is a proposal until you have checked it.", "hint")
        disclaimer.setWordWrap(True)
        bl.addWidget(disclaimer)
        self.signoff = qt.QCheckBox("I have checked every site on the cross-sections")
        self.signoff.toggled.connect(lambda on: self._sync())
        bl.addWidget(self.signoff)
        self.blocked = label("", "notice")
        self.blocked.setWordWrap(True)
        self.blocked.setVisible(False)
        bl.addWidget(self.blocked)
        self.export_btn = button("Export guide", "primary")
        self.export_btn.setEnabled(False)
        self.export_btn.clicked.connect(lambda: shell.export_guide())
        bl.addWidget(self.export_btn)
        self.export_btn.setVisible(False)  # the top bar carries Export
        outer.addWidget(bar)
        self._worst = "unmeasured"

    def _sync(self):
        ok = self._worst != "violation" and bool(self.shell.plan)
        self.signoff.setEnabled(ok)
        self.export_btn.setEnabled(ok and self.signoff.isChecked())
        if getattr(self.shell, "topbar", None) is not None:
            self.shell.topbar.refresh()

    def show_plan(self, plan, margins):
        statuses = [plan_status(i, margins) for i in plan]
        self._worst = T.worst(statuses) if statuses else "unmeasured"
        lines = [f"{i.site_fdi}     {i.spec.system} {i.spec.diameter_mm:.1f} \u00d7 {i.spec.length_mm:g} mm"
                 + (f"     Ref {i.spec.reference}" if i.spec.reference else "") for i in plan]
        self.summary.setText("\n".join(lines) or "No implants planned")
        blocked = self._worst == "violation"
        self.blocked.setVisible(blocked)
        self.blocked.setText("Export is blocked: a site is closer than an approved minimum. "
                             "Go back to Plan and adjust it.")
        self._sync()


# ------------------------------------------------------------------ shell --

# The stepper shows four steps. "adjust" stays a valid step id (hooks, go("adjust"))
# but lives inline in Plan, one click from the numbers it changes.
VISIBLE_STEPS = ("cases", "import", "review", "guide")
VISIBLE_TITLES = {"cases": "Cases", "import": "Import", "review": "Plan", "guide": "Guide"}


class TopBar(qt.QFrame):
    """Case, steps and the one next action, in a single bar across the top of
    the window (clinical mode puts it there; it can also sit in the panel)."""

    def __init__(self, ws):
        super().__init__()
        self.ws = ws
        self.setObjectName("DentalTopBar")
        self.setStyleSheet(T.stylesheet("#DentalTopBar"))
        inner = qt.QFrame()
        inner.setProperty("role", "topbar")
        outer = hbox(self, (0, 0, 0, 0), 0)
        outer.addWidget(inner)
        lay = hbox(inner, (20, 0, 14, 0), 0)
        case_box = vbox(spacing=1)
        self.case_title = label("No case open", "case")
        self.case_meta = label("", "hint")
        case_box.addStretch(1)
        case_box.addWidget(self.case_title)
        case_box.addWidget(self.case_meta)
        case_box.addStretch(1)
        lay.addLayout(case_box)
        lay.addSpacing(40)
        self.step_buttons = {}
        for step in VISIBLE_STEPS:
            b = button(VISIBLE_TITLES[step], "step")
            b.clicked.connect(lambda _=False, s=step: ws.go(s))
            lay.addWidget(b)
            lay.addSpacing(22)
            self.step_buttons[step] = b
        lay.addStretch(1)
        self.verdict = label("", "label")
        lay.addWidget(self.verdict)
        lay.addSpacing(16)
        self.primary = button("", "primary")
        self.primary.setMinimumWidth(150)
        self.primary.clicked.connect(self._primary)
        lay.addWidget(self.primary)
        if ws.on_exit:
            lay.addSpacing(8)
            leave = button("Exit", "quiet")
            leave.setToolTip("Leave clinical mode and restore the standard Slicer window")
            leave.clicked.connect(lambda: ws.on_exit())
            lay.addWidget(leave)
        self.setFixedHeight(56)

    def _primary(self):
        step = self.ws.step
        if step == "cases":
            self.ws.new_case()
        elif step == "import":
            self.ws.run_automatic()
        elif step == "review":
            self.ws.accept_plan()
        elif step == "guide":
            self.ws.export_guide()

    def refresh(self):
        ws = self.ws
        order = list(VISIBLE_STEPS)
        for s, b in self.step_buttons.items():
            state = "current" if s == ws.step else ("done" if order.index(s) < order.index(ws.step) else "todo")
            b.setProperty("state", state)
            b.setEnabled(s == "cases" or ws.case is not None)
            restyle(b)
        text = {"cases": "New case", "import": "Run automatic plan", "review": "Accept plan",
                "guide": "Export guide"}[ws.step]
        self.primary.setText(text)
        enabled = True
        if ws.step == "review":
            enabled = ws.panels["review"].accept_btn.isEnabled() if isinstance(ws.panels["review"], ReviewPanel) else True
        if ws.step == "guide":
            g = ws.panels["guide"]
            enabled = g.export_btn.isEnabled() if isinstance(g, GuidePanel) else True
        self.primary.setEnabled(enabled)
        verdict = ""
        if ws.step in ("review", "guide") and ws.plan:
            statuses = [plan_status(i, ws.margins) for i in ws.plan]
            n_bad = statuses.count("violation")
            n_close = statuses.count("caution")
            if n_bad:
                verdict = f"■ {n_bad} site{'s' if n_bad > 1 else ''} below a minimum"
            elif n_close:
                verdict = f"▲ {n_close} of {len(statuses)} sites close to a minimum"
            else:
                verdict = f"All {len(statuses)} sites clear"
            if ws.step == "guide" and not enabled and not n_bad:
                verdict = "Tick the check to export"
        self.verdict.setText(verdict)
        flag = "violation" if verdict.startswith("■") else ("caution" if verdict.startswith("▲") else "safe")
        self.verdict.setProperty("role", "num" if flag != "safe" else "label")
        self.verdict.setProperty("flag", flag)
        restyle(self.verdict)


class SiteRow(qt.QFrame):
    """One planned site: number, implant, and only what needs attention."""

    def __init__(self, imp, margins, on_click):
        super().__init__()
        self.setProperty("role", "siterow")
        self.setCursor(qt.QCursor(qt.Qt.PointingHandCursor))
        self.fdi = imp.site_fdi
        self.on_click = on_click
        lay = hbox(self, (14, 10, 12, 10), 14)
        n = label(str(imp.site_fdi), "site")
        n.setMinimumWidth(44)
        lay.addWidget(n, 0, qt.Qt.AlignVCenter)
        text = vbox(spacing=2)
        text.addWidget(label(f"{imp.spec.diameter_mm:.1f} × {imp.spec.length_mm:g} mm   {imp.spec.system}", "body"))
        flags = [c for c in T.clearances_for(imp.clearances_mm, margins)
                 if c.value_mm is not None and c.status in ("caution", "violation")]
        if flags:
            worst = T.worst(c.status for c in flags)
            line = num("   ".join(f"{SHAPE_CHAR[c.status]}{c.short} {c.value_mm:.1f}" for c in flags), worst)
        else:
            line = label("Every clearance clear", "hint")
        text.addWidget(line)
        lay.addLayout(text, 1)

    def setSelected(self, on):
        self.setProperty("selected", "true" if on else "false")
        restyle(self)

    def mousePressEvent(self, _e):
        self.on_click(self.fdi)


class DentalWorkspace(qt.QFrame):
    """The whole workspace panel. Put it in the Slicer module panel."""

    def __init__(self, parent=None, cases=None, hooks=HOOKS, on_exit=None):
        super().__init__(parent)
        self.on_exit = on_exit
        self.setObjectName("DentalWorkspace")
        self.setStyleSheet(T.stylesheet())
        self.hooks = hooks
        self.margins = T.load_margins()
        self.cases = list(cases or [])
        self.case: Optional[CaseSummary] = None
        self.plan = []
        self.history = []
        self.selected_fdi = None
        self.step = "cases"

        root = vbox(self, (0, 0, 0, 0), 0)
        self._root = root
        self.stack = qt.QStackedWidget()
        self.panels = {}
        builtin = {"cases": CasesPanel, "import": ImportPanel, "review": ReviewPanel, "guide": GuidePanel}
        for step in VISIBLE_STEPS:
            factory = hooks.panel_for(step)
            panel = factory(self) if factory else builtin[step](self)
            self.panels[step] = panel
            self.stack.addWidget(panel)
        review = self.panels["review"]
        self.panels["adjust"] = review.adjust if isinstance(review, ReviewPanel) else None
        root.addWidget(self.stack, 1)
        self.topbar = TopBar(self)
        self.case_title, self.case_meta = self.topbar.case_title, self.topbar.case_meta
        self.case_mark = StatusMark("unmeasured", "")
        self.case_mark.setVisible(False)
        root.insertWidget(0, self.topbar)
        for key, delta in (("]", +1), ("[", -1)):
            sc = qt.QShortcut(qt.QKeySequence(key), self)
            sc.activated.connect(lambda d=delta: self.step_site(d))
        self.go("cases")

    # navigation -------------------------------------------------------------
    def go(self, step):
        open_adjust = step == "adjust"
        if open_adjust:
            step = "review"
        if step != "cases" and self.case is None:
            step = "cases"
        self.step = step
        self.stack.setCurrentWidget(self.panels[step])
        self._refresh_step()
        review = self.panels["review"]
        if open_adjust and isinstance(review, ReviewPanel) and self.plan:
            review.adjust_btn.setChecked(True)
        self.topbar.refresh()
        self.hooks.emit("step-changed", "adjust" if open_adjust else step)

    def _refresh_step(self):
        p = self.panels[self.step]
        if self.step == "import" and isinstance(p, ImportPanel) and self.case:
            findings = {}
            if self.hooks.has("import_checks"):
                for key, status, text in self.hooks.call("import_checks", self.case):
                    findings[key] = (status, text)
            p.show_case(self.case, findings)
        if self.step in ("review", "guide"):
            if not self.plan and self.hooks.has("plan"):
                self.plan = list(self.hooks.call("plan", self.case))
            self._refresh_header()
            if not self.plan:
                return
        if self.step == "review" and isinstance(p, ReviewPanel):
            p.show_plan(self.case, self.plan, self.margins)
            if CLINICAL_MODE.active:
                show_site_tags(self.plan, self.select_site)
            self.select_site(self.selected_fdi if self.selected_fdi in [i.site_fdi for i in self.plan]
                             else self.plan[0].site_fdi)
        if self.step == "guide" and isinstance(p, GuidePanel):
            p.show_plan(self.plan, self.margins)

    def detach_topbar(self):
        """Take the top bar out of the panel, to place it across the window."""
        self._root.removeWidget(self.topbar)
        self.topbar.setParent(None)
        return self.topbar

    def attach_topbar(self):
        self._root.insertWidget(0, self.topbar)

    def _refresh_adjust(self):
        a = self.panels.get("adjust")
        if isinstance(a, AdjustPanel) and self.plan and self.selected_fdi is not None:
            library = self.hooks.call("implant_library") if self.hooks.has("implant_library") else []
            a.show_site(self._implant(self.selected_fdi), library, self.margins)

    def _refresh_header(self):
        if not self.case:
            return
        if self.plan:
            statuses = [plan_status(i, self.margins) for i in self.plan]
            worst = T.worst(statuses)
            n = len(self.plan)
            counts = {s: statuses.count(s) for s in ("violation", "caution")}
            if counts["violation"]:
                text = f"{counts['violation']} too close"
            elif counts["caution"]:
                text = f"{counts['caution']} of {n} close"
            else:
                text = f"{n} clear"
            self.case_mark.setStatus(worst, text)
            self.case_mark.setVisible(False)
        else:
            self.case_mark.setVisible(False)

    # case -------------------------------------------------------------------
    def open_case(self, case: CaseSummary):
        self.case = case
        self.plan = []
        self.history = []
        self.selected_fdi = None
        self.case_title.setText(case.case_id)
        meta = [case.patient] + [x.strip().replace("CBCT ", "") for x in case.scan.split("\u00b7")] + [case.scan_date]
        self.case_meta.setText("    ".join(x for x in meta if x))
        self.case_mark.setVisible(False)
        self.hooks.emit("case-opened", case)
        self.go(case.stage if case.stage in STEPS else "import")

    def new_case(self):
        n = len(self.cases) + 1
        case = CaseSummary(case_id=f"IP-{n:04d}")
        self.cases.append(case)
        self.open_case(case)

    def choose_input(self, key):
        if self.case is None:
            return
        if key in ("upper", "lower"):
            # partial (quadrant or sextant) scans: add as many as there are; each is aligned on its own
            files = qt.QFileDialog.getOpenFileNames(self, f"Add {key} intraoral scans", "", "STL (*.stl)")
            files = files[0] if isinstance(files, tuple) else files
            if files:
                current = self.case.inputs.get(key) or []
                current = [current] if isinstance(current, str) else list(current)
                self.case.inputs[key] = current + [f for f in files if f not in current]
                self._refresh_step()
            return
        if key == "cbct":
            path = qt.QFileDialog.getExistingDirectory(self, "Choose the CBCT DICOM folder")
        else:
            filt = "STL (*.stl)" if key in ("upper", "lower") else "X-ray (*.dcm *.png *.jpg *.jpeg *.tif *.tiff)"
            path = qt.QFileDialog.getOpenFileName(self, "Choose file", "", filt)
            path = path[0] if isinstance(path, (tuple, list)) else path
        if path:
            self.case.inputs[key] = path
            self._refresh_step()

    def run_automatic(self):
        """Stage 1 owns the run; it registers itself as the 'import_checks' and 'plan' providers."""
        try:
            self.plan = list(self.hooks.call("plan", self.case))
        except NotProvided:
            qt.QMessageBox.information(self, "Planning", "The planning module is not installed yet.")
            return
        self.hooks.emit("plan-changed", self.plan)
        self.go("review")

    # sites ------------------------------------------------------------------
    def _implant(self, fdi):
        for imp in self.plan:
            if imp.site_fdi == fdi:
                return imp
        return self.plan[0]

    def select_site(self, fdi):
        if not self.plan:
            return
        self.selected_fdi = fdi
        imp = self._implant(fdi)
        p = self.panels["review"]
        if isinstance(p, ReviewPanel):
            p.show_site(imp, self.margins)
            if p.adjust.isVisible():
                self._refresh_adjust()
        if self.hooks.has("focus_site"):
            self.hooks.call("focus_site", self.case, fdi)
        elif CLINICAL_MODE.active:
            # no viewer module: centre Slicer's own views on the middle of the implant
            mid = [(a + b) / 2.0 for a, b in zip(imp.platform_lps, imp.apex_lps)]
            jump_to(mid)
        self.hooks.emit("site-selected", fdi)

    def step_site(self, delta):
        if self.step != "review" or not self.plan:
            return
        fdis = [i.site_fdi for i in self.plan]
        i = fdis.index(self.selected_fdi) if self.selected_fdi in fdis else 0
        self.select_site(fdis[(i + delta) % len(fdis)])

    def adjust(self, move: Adjustment):
        if not self.hooks.has("adjust") or self.selected_fdi is None:
            return
        before = self._implant(self.selected_fdi)
        after = self.hooks.call("adjust", self.case, self.selected_fdi, move)
        self.history.append(before)
        self._replace(after)

    def _replace(self, imp):
        self.plan = [imp if i.site_fdi == imp.site_fdi else i for i in self.plan]
        self.hooks.emit("plan-changed", self.plan)
        self._refresh_step()
        self._refresh_adjust()

    def undo(self):
        if self.history:
            self._replace(self.history.pop())

    def reset_site(self):
        if self.hooks.has("plan"):
            auto = {i.site_fdi: i for i in self.hooks.call("plan", self.case)}
            if self.selected_fdi in auto:
                self.history.append(self._implant(self.selected_fdi))
                self._replace(auto[self.selected_fdi])

    def accept_plan(self):
        self.go("guide")

    def export_guide(self):
        if not self.hooks.has("guide_export"):
            qt.QMessageBox.information(self, "Guide", "The surgical guide module is not installed yet.")
            return
        out = qt.QFileDialog.getExistingDirectory(self, "Export to folder")
        if out:
            files = self.hooks.call("guide_export", self.case, self.plan, out)
            self.hooks.emit("guide-exported", files)
