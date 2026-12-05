"""The clinical workspace: one panel that walks a case from import to guide export.

    Cases  ->  Import  ->  Plan review  ->  Adjust  ->  Guide

Everything clinical comes from the planning modules through ``hooks.HOOKS``.
When a module is not installed yet the step says so plainly; it never shows
invented numbers.
"""

from __future__ import annotations

import os
from typing import Optional

import qt

from ..caselib import CaseLibrary, CaseSummary, all_scans, load_settings, save_setting
from . import theme as T
from .hooks import HOOKS, STEP_TITLES, STEPS, Adjustment, NotProvided
from .widgets import ClearanceGauge, StatusMark, ToothChart, legend_row, LOWER, UPPER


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
    """The case library: drop zone for a new case, the saved cases, and what to do with one."""

    def __init__(self, shell):
        super().__init__()
        self.shell = shell
        lay = vbox(self, (16, 16, 16, 16), 10)

        self.drop = qt.QFrame()
        self.drop.setProperty("role", "drop")
        dl = vbox(self.drop, (16, 14, 16, 14), 6)
        dl.addWidget(label("New case", "title"))
        text = label("Drop the CBCT folder or the scanner's .zip here, with any STL scans (full arch or partial) "
                     "and an X-ray. Everything is found automatically and copied into the case.", "label")
        text.setWordWrap(True)
        dl.addWidget(text)
        row = hbox(spacing=8)
        folder = button("Choose folder", "primary")
        folder.setToolTip("A folder with the CBCT (DICOM, any sub-folder), scans (STL) and X-ray")
        folder.clicked.connect(lambda: shell.new_case_from_dialog(folders=True))
        files = button("Choose files", None)
        files.setToolTip("A .zip from the scanner, STL scans, an X-ray, or a NIfTI/NRRD volume")
        files.clicked.connect(lambda: shell.new_case_from_dialog(folders=False))
        empty = button("Empty case", "quiet")
        empty.setToolTip("Start a case and add the files on the Import step")
        empty.clicked.connect(lambda: shell.new_case())
        row.addWidget(folder)
        row.addWidget(files)
        row.addStretch(1)
        row.addWidget(empty)
        dl.addLayout(row)
        lay.addWidget(self.drop)

        self.search = qt.QLineEdit()
        self.search.setPlaceholderText("Find by case reference, initials or patient ID")
        self.search.textChanged.connect(self.refresh)
        lay.addWidget(self.search)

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
        self.table.setColumnWidth(0, 150)
        self.table.setColumnWidth(1, 96)
        self.table.setColumnWidth(2, 84)
        self.table.cellDoubleClicked.connect(lambda r, c: shell.open_case(self._rows[r]))
        self.table.itemSelectionChanged.connect(self._selection_changed)
        lay.addWidget(self.table, 1)

        self.empty_hint = label("No saved cases yet. Drop a CBCT folder above to start the first one.", "hint")
        lay.addWidget(self.empty_hint)
        actions = hbox(spacing=8)
        self.open_btn = button("Open", None)
        self.open_btn.setToolTip("Open the case where you left it (double-click does the same)")
        self.open_btn.clicked.connect(lambda: self.selected() and shell.open_case(self.selected()))
        self.rename_btn = button("Rename", "quiet")
        self.rename_btn.setToolTip("Change the patient initials or reference shown for this case")
        self.rename_btn.clicked.connect(lambda: self.selected() and shell.rename_case(self.selected()))
        self.files_btn = button("Show files", "quiet")
        self.files_btn.setToolTip("Open the case folder: inputs, plan, report and guide files")
        self.files_btn.clicked.connect(lambda: self.selected() and shell.show_files(self.selected()))
        self.delete_btn = button("Delete", "quiet")
        self.delete_btn.setToolTip("Delete the case and its files from this computer")
        self.delete_btn.clicked.connect(lambda: self.selected() and shell.delete_case(self.selected()))
        for b in (self.open_btn, self.rename_btn, self.files_btn):
            actions.addWidget(b)
        actions.addStretch(1)
        actions.addWidget(self.delete_btn)
        lay.addLayout(actions)

        where = hbox(spacing=8)
        self.where = label("", "hint")
        self.where.setWordWrap(True)
        where.addWidget(self.where, 1)
        change = button("Change folder", "quiet")
        change.setToolTip("Keep the case library somewhere else, for example a practice drive that is backed up")
        change.clicked.connect(lambda: shell.change_library())
        where.addWidget(change)
        self.where_row = qt.QWidget()
        self.where_row.setLayout(where)
        lay.addWidget(self.where_row)
        self._rows = []
        self.refresh()

    def selected(self):
        r = self.table.currentRow()
        r = r() if callable(r) else r
        return self._rows[r] if 0 <= r < len(self._rows) and self.table.selectionModel().hasSelection() else None

    def _selection_changed(self):
        on = self.selected() is not None
        for b in (self.open_btn, self.rename_btn, self.files_btn, self.delete_btn):
            b.setEnabled(on)

    def refresh(self, *_):
        lib = self.shell.library
        self.where_row.setVisible(lib is not None)
        if lib is not None:
            self.where.setText(f"Saved on this computer only, in {lib.root}. Nothing is uploaded.")
        q = self.search.text.strip().lower() if not callable(self.search.text) else self.search.text().strip().lower()
        self._rows = [c for c in self.shell.cases if q in c.case_id.lower() or q in c.patient.lower()]
        self.table.setRowCount(len(self._rows))
        for r, c in enumerate(self._rows):
            cell = qt.QWidget()
            l = vbox(cell, (8, 4, 0, 4), 0)
            l.addWidget(label(c.case_id, "title"))
            l.addWidget(label(c.patient or "no name", "hint"))
            self.table.setCellWidget(r, 0, cell)
            self.table.setCellWidget(r, 1, self._wrap(label(c.scan_date or "-", "body")))
            sites = " ".join(str(s) for s in c.sites) if c.sites else "-"
            self.table.setCellWidget(r, 2, self._wrap(label(sites, "body")))
            word = {"import": "Not planned", "review": "To review", "adjust": "In progress",
                    "guide": "Guide ready"}.get(c.stage, c.stage)
            if c.adjusted and c.stage != "import":
                word += ", adjusted"
            self.table.setCellWidget(r, 3, self._wrap(StatusMark(c.status, word)))
            self.table.setRowHeight(r, 52)
        self.empty_hint.setVisible(not self.shell.cases)
        self.table.clearSelection()
        self._selection_changed()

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
        ("upper", "Upper scan", "Intraoral STL", False),
        ("lower", "Lower scan", "Intraoral STL", False),
        ("xray", "X-ray", "Periapical or OPG", False),
    )

    def __init__(self, shell):
        super().__init__()
        self.shell = shell
        lay = vbox(self, (16, 16, 16, 16), 8)
        top = hbox(spacing=8)
        top.addWidget(label("INPUTS", "caption"), 1)
        folder = button("Add folder", "quiet")
        folder.setToolTip("A folder with the CBCT (DICOM, any sub-folder), scans (STL) and X-ray: everything is "
                          "found automatically. You can also drop folders and files onto this panel.")
        folder.clicked.connect(lambda: shell.choose_case_folder())
        top.addWidget(folder)
        files = button("Add files", "quiet")
        files.setToolTip("STL scans (full or partial), an X-ray, a .zip from the scanner or a volume file")
        files.clicked.connect(lambda: shell.add_files())
        top.addWidget(files)
        lay.addLayout(top)
        lay.addWidget(label("Drop files here to add them to this case.", "hint"))
        self.rows = {}
        self.removers = {}
        for key, title, kind, required in self.ROWS:
            row = qt.QFrame()
            row.setProperty("role", "row")
            rl = hbox(row, (12, 10, 12, 10), 10)
            text = vbox(spacing=2)
            head = hbox(spacing=6)
            head.addWidget(label(title, "title"))
            head.addWidget(label(kind if required else kind + ", optional", "hint"))
            head.addStretch(1)
            text.addLayout(head)
            detail = label("Not added", "label")
            detail.setWordWrap(True)
            detail.setMinimumHeight(34)
            text.addWidget(detail)
            rl.addLayout(text, 1)
            mark = StatusMark("unmeasured", "")
            rl.addWidget(mark)
            remove = None
            if not required:
                remove = button("Remove", "quiet")
                remove.setToolTip(f"Take the {title.lower()} out of this case")
                remove.clicked.connect(lambda _=False, k=key: shell.remove_input(k))
                remove.setVisible(False)
                rl.addWidget(remove)
            choose = button("Choose", "quiet")
            choose.clicked.connect(lambda _=False, k=key: shell.choose_input(k))
            rl.addWidget(choose)
            lay.addWidget(row)
            self.rows[key] = (detail, mark)
            self.removers[key] = remove

        # Manual implant sites: used until automatic site detection is installed, and to
        # add or replace a site. "FDI:x,y,z" in DICOM (LPS) mm, separated by spaces.
        srow = qt.QFrame()
        srow.setProperty("role", "row")
        sl_ = hbox(srow, (12, 8, 12, 8), 8)
        sl_.addWidget(label("Sites", "title"))
        self.sites_edit = qt.QLineEdit()
        self.sites_edit.setPlaceholderText("automatic; or add/replace one, e.g. 36:113,72.5,43.5")
        self.sites_edit.setToolTip("Implant sites as FDI:x,y,z in DICOM patient mm. Leave empty to find missing "
                                   "teeth automatically (when site detection is installed). A site given here "
                                   "replaces a detected site with the same number.")
        self.sites_edit.editingFinished.connect(lambda: shell.set_sites(self.sites_edit.text if not callable(self.sites_edit.text) else self.sites_edit.text()))
        sl_.addWidget(self.sites_edit, 1)
        pick = button("Choose sites", "quiet")
        pick.setToolTip("After a run: confirm or change the automatically detected sites on the tooth chart; "
                        "the plan is then made again for your choice (seconds, the segmentation is reused).")
        pick.clicked.connect(lambda: shell.choose_sites())
        sl_.addWidget(pick)
        here = button("Add at crosshair", "quiet")
        here.setToolTip("Hold Shift and move the mouse over the gap in a slice view, then click here and type the tooth number.")
        here.clicked.connect(lambda: shell.add_site_at_crosshair())
        sl_.addWidget(here)
        lay.addWidget(srow)
        self.cbct_guide = qt.QCheckBox("CBCT-only guide when a jaw has no scan (lower precision)")
        self.cbct_guide.setToolTip("Without an intraoral scan the guide is built on the CBCT tooth surface. "
                                   "Its fit depends on the voxel size and metal artefacts, and the gum is assumed. "
                                   "The guide, its file name and the report are marked LOWER PRECISION.")
        self.cbct_guide.toggled.connect(lambda on: shell.set_cbct_guide(on))
        lay.addWidget(self.cbct_guide)

        lay.addSpacing(8)
        lay.addWidget(label("AUTOMATIC STEPS", "caption"))
        steps = qt.QWidget()
        sl = vbox(steps, (0, 0, 0, 0), 6)
        self.stage_marks = {}
        for key, text in (("check", "Check every input"), ("segment", "Segment jaws, teeth and canals"),
                          ("register", "Align scans to the CBCT"), ("plan", "Find sites and plan implants"),
                          ("guide", "Design the guide and write the report")):
            r = hbox(spacing=8)
            m = StatusMark("unmeasured", "")
            r.addWidget(m)
            r.addWidget(label(text, "label"), 1)
            self.stage_marks[key] = m
            sl.addLayout(r)
        lay.addWidget(steps)
        self.progress = qt.QProgressBar()
        self.progress.setTextVisible(False)
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        lay.addWidget(self.progress)
        self.status_line = label("", "label")
        self.status_line.setWordWrap(True)
        lay.addWidget(self.status_line)
        lay.addStretch(1)
        self.run_btn = button("Run automatic plan", "primary")
        self.run_btn.setToolTip("Checks, segmentation, scan alignment, sites, implants, guide and report in one go")
        self.run_btn.clicked.connect(lambda: shell.run_automatic())
        lay.addWidget(self.run_btn)
        lay.addWidget(label("Same input, same plan: every step is deterministic and logged with file fingerprints. "
                            "A scan segmented before is reused, so a re-run takes seconds.", "hint"))

    def show_case(self, case: CaseSummary, findings: dict):
        """findings: key -> (status, text) from the import checks."""
        self.sites_edit.setText(" ".join(case.inputs.get("sites", [])))
        scans = all_scans(case.inputs)
        self.cbct_guide.blockSignals(True)
        self.cbct_guide.setChecked(bool(case.inputs.get("cbct_guide", False)))
        self.cbct_guide.blockSignals(False)
        for key, (detail, mark) in self.rows.items():
            path = case.inputs.get(key, "")
            status, text = findings.get(key, ("unmeasured", "Not added" if not path else os.path.basename(path)))
            if key in ("upper", "lower"):
                more = [os.path.basename(p) for jaw, p in scans if jaw == key and p != path]
                if more:
                    text += "  +  " + ", ".join(more)
                    if not path:
                        text = ", ".join(more)
                        status = "unmeasured"
            detail.setText(text)
            mark.setStatus(status, "")
            remover = self.removers.get(key)
            if remover is not None:
                remover.setVisible(bool(path) or (key in ("upper", "lower") and any(j == key for j, _ in scans)))
        unknown = [os.path.basename(p) for jaw, p in scans if not jaw]
        if unknown:
            self.status_line.setText("Scan " + ", ".join(unknown) + ": the jaw is found automatically when aligning.")

    def show_stages(self, done: dict):
        n = 0
        for key, m in self.stage_marks.items():
            st = done.get(key, "unmeasured")
            m.setStatus(st, "")
            n += st != "unmeasured"
        self.progress.setValue(int(100 * n / max(len(self.stage_marks), 1)))

    def set_running(self, running: bool):
        self.run_btn.setText("Stop" if running else "Run automatic plan")
        if running:
            self.progress.setValue(0)
            for m in self.stage_marks.values():
                m.setStatus("unmeasured", "")

    def show_progress(self, ev: dict):
        """One progress event from the run (see headless.Progress)."""
        from .providers import PANEL_STATUS, PANEL_STEP

        key = PANEL_STEP.get(ev.get("step"), ev.get("step"))
        mark = self.stage_marks.get(key)
        state = ev.get("state")
        if mark is not None and state in PANEL_STATUS:
            # a row covers several steps: never turn a warning back to clear
            order = ["violation", "caution", "safe", "unmeasured"]
            new = PANEL_STATUS[state]
            cur = getattr(mark, "_ip_status", "unmeasured")
            if cur != "unmeasured" and order.index(cur) < order.index(new):
                new = cur
            mark._ip_status = new
            mark.setStatus(new, "")
        self.progress.setValue(int(100 * float(ev.get("fraction", 0.0))))
        text = ev.get("title", "")
        if state == "running":
            self.status_line.setText(f"{text}...")
        elif ev.get("message") and state in ("warning", "failed"):
            self.status_line.setText(f"{text}: {ev['message']}")


class ReviewPanel(qt.QWidget):
    def __init__(self, shell):
        super().__init__()
        self.shell = shell
        lay = vbox(self, (16, 14, 16, 16), 10)
        self.chart = ToothChart(on_select=shell.select_site)
        lay.addWidget(self.chart)
        lay.addWidget(legend_row())
        lay.addWidget(rule())

        self.table = qt.QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(["SITE", "\u00d8 \u00d7 L, MM", "CANAL", "ROOT", "NEIGHBOUR"])
        self.table.verticalHeader().setVisible(False)
        self.table.setShowGrid(False)
        self.table.setSelectionBehavior(qt.QAbstractItemView.SelectRows)
        self.table.setSelectionMode(qt.QAbstractItemView.SingleSelection)
        self.table.setEditTriggers(qt.QAbstractItemView.NoEditTriggers)
        self.table.horizontalHeader().setDefaultAlignment(qt.Qt.AlignLeft | qt.Qt.AlignVCenter)
        self.table.horizontalHeader().setStretchLastSection(True)
        for i, w in enumerate((46, 96, 90, 90)):
            self.table.setColumnWidth(i, w)
        self.table.cellClicked.connect(lambda r, c: shell.select_site(self._fdis[r]))
        self.table.setMaximumHeight(44 + 40 * 4)
        lay.addWidget(self.table)

        self.detail_title = label("", "title")
        lay.addWidget(self.detail_title)
        self.reason = label("", "label")
        self.reason.setWordWrap(True)
        lay.addWidget(self.reason)
        self.findings = vbox(spacing=4)
        lay.addLayout(self.findings)
        lay.addStretch(1)
        actions = hbox(spacing=8)
        self.adjust_btn = button("Adjust site", None)
        self.adjust_btn.clicked.connect(lambda: shell.go("adjust"))
        actions.addWidget(self.adjust_btn)
        actions.addStretch(1)
        accept = button("Accept plan", "primary")
        accept.clicked.connect(lambda: shell.accept_plan())
        actions.addWidget(accept)
        lay.addLayout(actions)
        self._fdis = []

    def show_plan(self, case, plan, margins):
        states = {n: "present" for n in UPPER + LOWER}
        for n in case.missing_teeth:
            states[n] = "missing"
        site_status = {}
        for imp in plan:
            states[imp.site_fdi] = "site"
            site_status[imp.site_fdi] = plan_status(imp, margins)
        self.chart.setData(states, site_status)

        self._fdis = [imp.site_fdi for imp in plan]
        self.table.setRowCount(len(plan))
        for r, imp in enumerate(plan):
            self.table.setCellWidget(r, 0, CasesPanel._wrap(label(str(imp.site_fdi), "title")))
            self.table.setCellWidget(r, 1, CasesPanel._wrap(label(f"{imp.spec.diameter_mm:g} \u00d7 {imp.spec.length_mm:g}", "body")))
            cl = {c.key: c for c in T.clearances_for(imp.clearances_mm, margins)}
            for col, key in ((2, "mandibular canal"), (3, "adjacent root"), (4, "adjacent implant")):
                c = cl[key]
                if c.value_mm is None:
                    w = label("n/a", "hint")
                    w.setToolTip(f"{c.label}: not applicable at this site")
                else:
                    w = StatusMark(c.status, c.text)
                    w.setToolTip(c.detail)
                self.table.setCellWidget(r, col, CasesPanel._wrap(w))
            self.table.setRowHeight(r, 40)

    def show_site(self, imp, margins):
        self.chart.select(imp.site_fdi)
        if imp.site_fdi in self._fdis:
            self.table.selectRow(self._fdis.index(imp.site_fdi))
        self.detail_title.setText(f"Site {imp.site_fdi}  ·  {imp.spec.system} {implant_name(imp.spec)}")
        self.reason.setText(imp.reason or "")
        while self.findings.count():
            item = self.findings.takeAt(0)
            if item.widget():
                item.widget().hide()
                item.widget().deleteLater()
        level_status = {"ERROR": "violation", "WARNING": "caution", "INFO": "safe"}
        for f in imp.findings:
            row = qt.QWidget()
            rl = hbox(row, spacing=8)
            rl.addWidget(StatusMark(level_status.get(f.level, "unmeasured"), ""), 0, qt.Qt.AlignTop)
            t = label(f.message, "label")
            t.setWordWrap(True)
            rl.addWidget(t, 1)
            self.findings.addWidget(row)
        self.adjust_btn.setText(f"Adjust {imp.site_fdi}")


class AdjustPanel(qt.QWidget):
    MOVES = (
        ("mesial_mm", "Mesial / distal", "mm", ("D", "M")),
        ("buccal_mm", "Buccal / lingual", "mm", ("L", "B")),
        ("depth_mm", "Depth", "mm", ("Up", "Dn")),
        ("tilt_md_deg", "Tilt M-D", "°", ("D", "M")),
        ("tilt_bl_deg", "Tilt B-L", "°", ("L", "B")),
    )

    def __init__(self, shell):
        super().__init__()
        self.shell = shell
        lay = vbox(self, (16, 16, 16, 16), 10)
        self.title = label("", "display")
        lay.addWidget(self.title)
        self.sub = label("", "label")
        lay.addWidget(self.sub)

        pick = hbox(spacing=8)
        self.diameter = qt.QComboBox()
        self.length = qt.QComboBox()
        pick.addWidget(label("Ø", "label"))
        pick.addWidget(self.diameter, 1)
        pick.addWidget(label("Length", "label"))
        pick.addWidget(self.length, 1)
        lay.addLayout(pick)
        lay.addWidget(rule())

        head = hbox(spacing=8)
        head.addWidget(label("POSITION", "caption"))
        head.addStretch(1)
        head.addWidget(label("Step", "hint"))
        self.step = qt.QComboBox()
        self.step.addItems(["0.1", "0.5", "1.0"])
        self.step.setCurrentIndex(1)
        head.addWidget(self.step)
        lay.addLayout(head)

        self.values = {}
        grid = qt.QGridLayout()
        grid.setHorizontalSpacing(6)
        grid.setVerticalSpacing(6)
        for r, (key, title, unit, (neg, pos)) in enumerate(self.MOVES):
            grid.addWidget(label(title, "label"), r, 0)
            minus = button(neg, "nudge")
            minus.setToolTip(f"{title}: move {neg}")
            minus.clicked.connect(lambda _=False, k=key: self.nudge(k, -1))
            plus = button(pos, "nudge")
            plus.setToolTip(f"{title}: move {pos}")
            plus.clicked.connect(lambda _=False, k=key: self.nudge(k, +1))
            v = label(f"0.0 {unit}", "value")
            v.setAlignment(qt.Qt.AlignRight | qt.Qt.AlignVCenter)
            v.setMinimumWidth(64)
            grid.addWidget(minus, r, 1)
            grid.addWidget(v, r, 2)
            grid.addWidget(plus, r, 3)
            self.values[key] = (v, unit)
        grid.setColumnStretch(0, 1)
        lay.addLayout(grid)
        lay.addWidget(rule())
        lay.addWidget(label("CLEARANCES, LIVE", "caption"))
        self.gauges = vbox(spacing=2)
        lay.addLayout(self.gauges)
        lay.addStretch(1)
        actions = hbox(spacing=8)
        undo = button("Undo", "quiet")
        undo.clicked.connect(lambda: shell.undo())
        reset = button("Reset to automatic", "quiet")
        reset.clicked.connect(lambda: shell.reset_site())
        actions.addWidget(undo)
        actions.addWidget(reset)
        actions.addStretch(1)
        done = button("Done", "primary")
        done.clicked.connect(lambda: shell.go("review"))
        actions.addWidget(done)
        lay.addLayout(actions)
        self.offsets = {k: 0.0 for k, *_ in self.MOVES}

    def nudge(self, key, sign):
        step = float(self.step.currentText if not callable(self.step.currentText) else self.step.currentText())
        self.offsets[key] = round(self.offsets[key] + sign * step, 1)
        v, unit = self.values[key]
        v.setText(f"{self.offsets[key]:+.1f} {unit}")
        self.shell.adjust(Adjustment(**{key: sign * step}))

    def show_site(self, imp, library, margins):
        self.title.setText(f"Site {imp.site_fdi}")
        self.sub.setText(f"{imp.spec.system}  ·  {implant_name(imp.spec)}  ·  {imp.status.replace('-', ' ')}")
        for combo, values, current in (
            (self.diameter, sorted({s.diameter_mm for s in library}), imp.spec.diameter_mm),
            (self.length, sorted({s.length_mm for s in library}), imp.spec.length_mm),
        ):
            combo.blockSignals(True)
            combo.clear()
            items = [f"{v:g} mm" for v in values] or ["-"]
            combo.addItems(items)
            if current in values:
                combo.setCurrentIndex(values.index(current))
            combo.blockSignals(False)
        while self.gauges.count():
            item = self.gauges.takeAt(0)
            if item.widget():
                item.widget().hide()
                item.widget().deleteLater()
        for c in T.clearances_for(imp.clearances_mm, margins):
            self.gauges.addWidget(ClearanceGauge(c))


class GuidePanel(qt.QWidget):
    def __init__(self, shell):
        super().__init__()
        self.shell = shell
        lay = vbox(self, (16, 16, 16, 16), 10)
        lay.addWidget(label("GUIDE", "caption"))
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
        lay.addLayout(form)
        lay.addWidget(rule())
        lay.addWidget(label("EXPORT", "caption"))
        lay.addWidget(label("Always included: the plan (JSON) and each implant as STL, with your changes.", "hint"))
        self.outputs = {}
        for key, text in (("guide", "Surgical guide STL, ready to print"), ("report", "One-page report, PDF and HTML"),
                          ("models", "Jaw, teeth and canal models and the aligned scans, STL"),
                          ("zip", "Also make a .zip to send to the lab")):
            cb = qt.QCheckBox(text)
            cb.setChecked(True)
            lay.addWidget(cb)
            self.outputs[key] = cb
        lay.addWidget(rule())
        self.signoff = qt.QCheckBox("I have checked every site on the cross-sections")
        self.signoff.toggled.connect(lambda on: self.export_btn.setEnabled(on))
        lay.addWidget(self.signoff)
        lay.addStretch(1)
        self.summary = label("", "hint")
        self.summary.setWordWrap(True)
        lay.addWidget(self.summary)
        self.export_btn = button("Export", "primary")
        self.export_btn.setToolTip("Write the plan, report, implant and guide files to a folder you choose")
        self.export_btn.setEnabled(False)
        self.export_btn.clicked.connect(lambda: shell.export_guide())
        lay.addWidget(self.export_btn)

    def show_plan(self, plan, margins):
        statuses = [plan_status(i, margins) for i in plan]
        worst = T.worst(statuses) if statuses else "unmeasured"
        sites = ", ".join(str(i.site_fdi) for i in plan) or "none"
        self.summary.setText(f"Sites {sites}. Worst clearance: {T.STATUS_WORD[worst].lower()}."
                             + (" Export is blocked until every site is clear of the minimums."
                                if worst == "violation" else ""))
        if worst == "violation":
            self.export_btn.setEnabled(False)
            self.signoff.setEnabled(False)


# ------------------------------------------------------------------ shell --

class DentalWorkspace(qt.QFrame):
    """The whole workspace panel. Put it in the Slicer module panel."""

    def __init__(self, parent=None, cases=None, hooks=HOOKS, on_exit=None, library=None):
        """cases: a fixed in-memory list (demo screenshots); otherwise the saved case library
        is used (library=None: the default folder; or pass a CaseLibrary)."""
        super().__init__(parent)
        self.library = None if cases is not None else (library or CaseLibrary())
        self.on_exit = on_exit
        self.setObjectName("DentalWorkspace")
        self.setStyleSheet(T.stylesheet())
        self.setAcceptDrops(True)  # drop a case folder anywhere on the workspace
        self.last_verdict = {}
        self.hooks = hooks
        self.margins = T.load_margins()
        self.cases = list(cases) if cases is not None else self.library.list_cases()
        self.case: Optional[CaseSummary] = None
        self.plan = []
        self.history = []
        self.selected_fdi = None
        self.step = "cases"

        root = vbox(self, (0, 0, 0, 0), 0)
        root.addWidget(self._header())
        root.addWidget(self._stepper())
        self.stack = qt.QStackedWidget()
        self.panels = {}
        builtin = {"cases": CasesPanel, "import": ImportPanel, "review": ReviewPanel,
                   "adjust": AdjustPanel, "guide": GuidePanel}
        for step in STEPS:
            factory = hooks.panel_for(step)
            panel = factory(self) if factory else builtin[step](self)
            self.panels[step] = panel
            self.stack.addWidget(panel)
        root.addWidget(self.stack, 1)
        root.addWidget(self._footer())
        self.go("cases")

    # chrome ---------------------------------------------------------------
    def _header(self):
        f = qt.QFrame()
        f.setProperty("role", "header")
        lay = hbox(f, (16, 12, 16, 12), 12)
        left = vbox(spacing=2)
        self.case_title = label("No case open", "title")
        self.case_meta = label("Open a case or start a new one", "hint")
        left.addWidget(self.case_title)
        left.addWidget(self.case_meta)
        lay.addLayout(left, 1)
        self.case_mark = StatusMark("unmeasured", "")
        self.case_mark.setVisible(False)
        lay.addWidget(self.case_mark)
        if self.on_exit:
            leave = button("Exit", "quiet")
            leave.setToolTip("Leave clinical mode and restore the standard Slicer window")
            leave.clicked.connect(lambda: self.on_exit())
            lay.addWidget(leave)
        return f

    def _stepper(self):
        f = qt.QFrame()
        f.setProperty("role", "header")
        lay = hbox(f, (12, 0, 12, 0), 14)
        self.step_buttons = {}
        for i, step in enumerate(STEPS):
            b = button(f"{i + 1}  {STEP_TITLES[step]}", "step")
            b.clicked.connect(lambda _=False, s=step: self.go(s))
            lay.addWidget(b)
            self.step_buttons[step] = b
        lay.addStretch(1)
        return f

    def _footer(self):
        f = qt.QFrame()
        f.setProperty("role", "footer")
        lay = hbox(f, (16, 8, 16, 8), 8)
        lay.addWidget(label("Not a medical device", "hint"), 1)
        lay.addWidget(label(f"Minimum  canal {self.margins['mandibular_canal_mm']:.1f}  ·  root "
                            f"{self.margins['adjacent_root_mm']:.1f}  ·  implant "
                            f"{self.margins['between_implants_mm']:.1f} mm", "hint"))
        return f

    # navigation -------------------------------------------------------------
    def go(self, step):
        if step != "cases" and self.case is None:
            step = "cases"
        if step in ("adjust",) and self.selected_fdi is None and self.plan:
            self.selected_fdi = self.plan[0].site_fdi
        self.step = step
        if step == "cases":
            self.reload_cases()
        elif self.case is not None and (step == "import" or self.plan) and self.case.stage != step:
            self.case.stage = step
            self.save_case()
        self.stack.setCurrentWidget(self.panels[step])
        order = list(STEPS)
        for s, b in self.step_buttons.items():
            state = "current" if s == step else ("done" if order.index(s) < order.index(step) else "todo")
            b.setProperty("state", state)
            b.setEnabled(s == "cases" or self.case is not None)
            restyle(b)
        self._refresh_step()
        self.hooks.emit("step-changed", step)

    def _refresh_step(self):
        p = self.panels[self.step]
        if self.step == "import" and isinstance(p, ImportPanel) and self.case:
            findings = {}
            if self.hooks.has("import_checks"):
                for key, status, text in self.hooks.call("import_checks", self.case):
                    findings[key] = (status, text)
            p.show_case(self.case, findings)
        if self.step in ("review", "adjust", "guide"):
            if not self.plan:
                self.plan = self._plan_as_left()
            if not self.plan:
                return
        if self.step == "review" and isinstance(p, ReviewPanel):
            p.show_plan(self.case, self.plan, self.margins)
            self.select_site(self.selected_fdi or self.plan[0].site_fdi)
        if self.step == "adjust" and isinstance(p, AdjustPanel):
            library = self.hooks.call("implant_library") if self.hooks.has("implant_library") else []
            p.show_site(self._implant(self.selected_fdi), library, self.margins)
        if self.step == "guide" and isinstance(p, GuidePanel):
            p.show_plan(self.plan, self.margins)

    # case -------------------------------------------------------------------
    def reload_cases(self):
        if self.library is not None:
            self.cases = self.library.list_cases()
        p = self.panels.get("cases") if hasattr(self, "panels") else None
        if isinstance(p, CasesPanel):
            p.refresh()

    def save_case(self):
        """Write the open case to the library: inputs, sites, stage and the manual changes."""
        if self.library is None or self.case is None:
            return
        if self.plan and self._has_result():
            from ..placement import implant_to_dict

            auto = {i.site_fdi: implant_to_dict(i) for i in self.hooks.call("plan", self.case)}
            self.case.adjusted = {str(i.site_fdi): implant_to_dict(i) for i in self.plan
                                  if implant_to_dict(i) != auto.get(i.site_fdi)}
            live = [i for i in self.plan if i.status != "not-possible"]
            self.case.sites = tuple(i.site_fdi for i in live)
            statuses = [plan_status(i, self.margins) for i in live if i.clearances_mm]
            self.case.status = T.worst(statuses) if statuses else "unmeasured"
        try:
            self.library.save(self.case)
        except OSError as exc:
            from ..friendly import explain

            qt.QMessageBox.warning(self, "Save", explain(exc, "saving the case"))

    def _has_result(self):
        return self.hooks.has("has_result") and bool(self.hooks.call("has_result", self.case))

    def _plan_as_left(self):
        """The plan with the dentist's manual changes (or the automatic one)."""
        if self.hooks.has("current_plan"):
            return list(self.hooks.call("current_plan", self.case))
        if self.hooks.has("plan"):
            return list(self.hooks.call("plan", self.case))
        return []

    def _show_case_header(self):
        case = self.case
        self.case_title.setText(f"{case.case_id}  ·  {case.patient}" if case.patient else case.case_id)
        self.case_meta.setText("  ·  ".join(x for x in (case.scan, case.scan_date) if x))
        self.case_mark.setStatus(case.status, T.STATUS_WORD[case.status] if case.sites else "")
        self.case_mark.setVisible(bool(case.sites))

    def open_case(self, case: CaseSummary, notes=None):
        """Open a case where it was left. A saved plan is loaded again (the segmentation is
        reused, so this takes seconds) and the dentist's manual changes are put back."""
        if self.library is not None and case.folder:
            try:
                case = self.library.load(case.case_id)  # always the saved state
            except (OSError, ValueError) as exc:
                from ..friendly import explain

                qt.QMessageBox.warning(self, "Open case", explain(exc, "opening the case"))
                return
        self.case = case
        self.plan = []
        self.history = []
        self.selected_fdi = None
        self._show_case_header()
        self.hooks.emit("case-opened", case)
        stage = case.stage if case.stage in STEPS else "import"
        saved_run = os.path.exists(os.path.join(case.inputs.get("output", ""), "run_report.json")) \
            if case.inputs.get("output") else False
        if (stage in ("review", "adjust", "guide") and saved_run and self.hooks.has("run_case")
                and not self._has_result()):
            self.go("import")
            p = self.panels["import"]
            if isinstance(p, ImportPanel):
                p.status_line.setText("Opening the saved plan (the segmentation is reused)...")
            self.run_automatic(then=stage)
            return
        self.go(stage)
        if notes:
            p = self.panels["import"]
            if isinstance(p, ImportPanel) and self.step == "import":
                p.status_line.setText(" ".join(notes))

    def new_case(self, paths=None):
        """A new case; with paths, the dropped/chosen files are copied into it."""
        if self.library is not None:
            case = self.library.create()
            notes = self._import(case, paths) if paths else []
            self.reload_cases()
            self.open_case(case, notes)
            return case
        n = len(self.cases) + 1
        case = CaseSummary(case_id=f"IP-{n:04d}")
        self.cases.append(case)
        self.open_case(case)
        if paths:
            self.choose_case_folder(paths[0])
        return case

    def _import(self, case, paths, role=""):
        qt.QApplication.setOverrideCursor(qt.Qt.BusyCursor)
        try:
            return self.library.import_paths(case, list(paths), role)
        except OSError as exc:
            from ..friendly import explain

            return [explain(exc, "copying the files into the case")]
        finally:
            qt.QApplication.restoreOverrideCursor()

    def new_case_from_dialog(self, folders=True):
        paths = self._ask_paths(folders)
        if paths:
            self.new_case(paths)

    def _ask_paths(self, folders, title=None):
        if folders:
            path = qt.QFileDialog.getExistingDirectory(self, title or "Choose the case folder (CBCT, scans, X-ray)")
            return [path] if path else []
        got = qt.QFileDialog.getOpenFileNames(
            self, title or "Choose files", "",
            "Case files (*.zip *.stl *.dcm *.png *.jpg *.jpeg *.tif *.tiff *.nii *.nii.gz *.nrrd *.gipl *.gipl.gz *.mha);;"
            "All files (*)")
        return list(got[0] if isinstance(got, (tuple, list)) and got and isinstance(got[0], (list, tuple)) else got or [])

    def add_files(self):
        paths = self._ask_paths(False, "Add files to the case")
        if paths:
            self.import_into_case(paths)

    def import_into_case(self, paths, role=""):
        """Add files to the open case (or start a new case when none is open)."""
        if self.case is None or self.library is None:
            if self.library is not None:
                self.new_case(paths)
            elif paths:
                self.choose_case_folder(paths[0] if os.path.isdir(paths[0]) else os.path.dirname(paths[0]))
            return
        cbct_before = self.case.inputs.get("cbct")
        notes = self._import(self.case, paths, role)
        if self.case.inputs.get("cbct") != cbct_before:
            self.plan, self.history, self.selected_fdi = [], [], None
        self._show_case_header()
        self.go("import")
        p = self.panels["import"]
        if isinstance(p, ImportPanel):
            p.status_line.setText(" ".join(notes))

    def remove_input(self, key):
        if self.case is None:
            return
        if self.library is not None:
            if key in ("upper", "lower"):
                from ..casefiles import guess_jaw

                for s in [x for x in self.case.inputs.get("scans", []) if guess_jaw(x) == key]:
                    self.case.inputs["scans"].remove(s)
                    if os.path.isfile(s):
                        os.remove(s)
            self.library.remove_input(self.case, key)
        else:
            self.case.inputs.pop(key, None)
        self._refresh_step()

    def rename_case(self, case):
        got = qt.QInputDialog.getText(self, "Patient", "Initials or practice reference for " + case.case_id + ":",
                                      qt.QLineEdit.Normal, case.patient)
        text, ok = got if isinstance(got, tuple) else (got, True)
        if not ok:
            return
        if self.library is not None:
            fresh = self.library.load(case.case_id)
            self.library.rename(fresh, text)
            if self.case is not None and self.case.case_id == case.case_id:
                self.case.patient = fresh.patient
                self._show_case_header()
        else:
            case.patient = text.strip()
        self.reload_cases()

    def show_files(self, case):
        folder = case.folder or os.path.dirname(case.inputs.get("output", "") or "")
        if folder:
            qt.QDesktopServices.openUrl(qt.QUrl.fromLocalFile(folder))

    def delete_case(self, case):
        if self.library is None:
            return
        name = f"{case.case_id}" + (f" ({case.patient})" if case.patient else "")
        answer = qt.QMessageBox.question(
            self, "Delete case",
            f"Delete case {name} and all its files from this computer?\n\nThe CBCT, scans, plan and guide in "
            "the case folder are removed. This cannot be undone. Exported copies are not touched.",
            qt.QMessageBox.Yes | qt.QMessageBox.No, qt.QMessageBox.No)
        if answer != qt.QMessageBox.Yes:
            return
        try:
            self.library.delete(case)
        except (OSError, ValueError) as exc:
            from ..friendly import explain

            qt.QMessageBox.warning(self, "Delete case", explain(exc, "deleting the case"))
        if self.case is not None and self.case.case_id == case.case_id:
            self.case, self.plan = None, []
            self.case_title.setText("No case open")
            self.case_meta.setText("Open a case or start a new one")
            self.case_mark.setVisible(False)
        self.reload_cases()
        self.go("cases")

    def change_library(self):
        if self.library is None:
            return
        path = qt.QFileDialog.getExistingDirectory(self, "Folder for the case library", str(self.library.root))
        if not path:
            return
        save_setting("cases_folder", path)
        self.library = CaseLibrary(path)
        self.reload_cases()
        qt.QMessageBox.information(self, "Case library", f"Cases are now saved in {path}. Cases in the old folder "
                                   "stay there; move their folders here to see them in the list.")

    def choose_input(self, key):
        if self.case is None:
            return
        if key == "cbct":
            path = qt.QFileDialog.getExistingDirectory(self, "Choose the CBCT DICOM folder")
        else:
            filt = "STL (*.stl)" if key in ("upper", "lower") else "X-ray (*.dcm *.png *.jpg *.jpeg *.tif *.tiff)"
            path = qt.QFileDialog.getOpenFileName(self, "Choose file", "", filt)
            path = path[0] if isinstance(path, (tuple, list)) else path
        if path:
            if self.library is not None:
                self.import_into_case([path], key)
            else:
                self.case.inputs[key] = path
                self._refresh_step()

    def choose_case_folder(self, path=None):
        """One folder in: CBCT, scans and X-ray are found inside it (casefiles.discover)."""
        if self.case is None:
            self.new_case()
        if not path:
            path = qt.QFileDialog.getExistingDirectory(self, "Choose the case folder (CBCT, scans, X-ray)")
        if not path:
            return
        if self.library is not None:
            self.import_into_case([path])
            return
        from ..casefiles import discover, guess_jaw

        found = discover(path)
        for key in ("cbct", "upper", "lower", "xray", "scans", "labels", "sites", "selected_sites", "output"):
            self.case.inputs.pop(key, None)
        self.case.inputs["folder"] = path
        if found.cbct:
            self.case.inputs["cbct"] = found.cbct
        if found.labels:
            self.case.inputs["labels"] = found.labels
        if found.xray:
            self.case.inputs["xray"] = found.xray
        others = []
        for s in found.scans:
            jaw = guess_jaw(s)
            if jaw and jaw not in self.case.inputs:
                self.case.inputs[jaw] = s
            else:
                others.append(s)
        if others:
            self.case.inputs["scans"] = others
        if found.cbct and not self.case.patient:
            self.case.patient = os.path.basename(os.path.normpath(path))
            self.case_title.setText(f"{self.case.case_id}  ·  {self.case.patient}")
        notes = list(found.notes)
        if others:
            notes.append("Scan " + ", ".join(os.path.basename(s) for s in others)
                         + ": the jaw is found automatically when aligning.")
        self.go("import")
        p = self.panels["import"]
        if isinstance(p, ImportPanel):
            p.status_line.setText(" ".join(notes))

    def set_cbct_guide(self, on: bool):
        """Allow a CBCT-only (lower precision) guide for a jaw that has no intraoral scan."""
        if self.case is None:
            return
        self.case.inputs["cbct_guide"] = bool(on)
        self.save_case()

    def set_sites(self, text):
        if self.case is None:
            return
        from ..headless_stages import parse_site

        items = [t for t in str(text).replace(";", " ").split() if t]
        good, bad = [], []
        for t in items:
            try:
                parse_site(t)
                good.append(t)
            except ValueError as exc:
                bad.append(str(exc))
        self.case.inputs["sites"] = good
        self.save_case()
        if bad:
            qt.QMessageBox.warning(self, "Sites", "\n".join(bad))

    def choose_sites(self, run=True):
        """Confirm or change the detected sites (site_detection.SitePicker), then plan again."""
        if self.case is None:
            return None
        dent = self.hooks.call("dentition", self.case) if self.hooks.has("dentition") else None
        if dent is None:
            qt.QMessageBox.information(self, "Sites", "Run the automatic plan once first: the sites are found "
                                       "from the segmentation. Until then you can type sites in the box.")
            return None
        from ..site_detection import SiteSelection
        from .site_picker import SitePicker

        sel = SiteSelection(dent)
        chosen = self.case.inputs.get("selected_sites")
        if chosen is not None:
            for c in sel.candidates():
                sel.set(c.fdi, c.fdi in chosen)
        dialog = qt.QDialog(self)
        dialog.setWindowTitle("Implant sites")
        dialog.setObjectName("DentalWorkspace")
        dialog.setStyleSheet(T.stylesheet())
        lay = vbox(dialog, (0, 0, 0, 0), 0)
        result = {}

        def confirmed(sites):
            result["fdis"] = [s.fdi for s in sites]
            dialog.accept()

        picker = SitePicker(sel, on_confirm=confirmed)
        lay.addWidget(picker)
        dialog.resize(460, 720)
        self._site_dialog = dialog
        dialog.exec() if hasattr(dialog, "exec") else dialog.exec_()
        if "fdis" not in result:
            return None
        self.case.inputs["selected_sites"] = result["fdis"]
        self.save_case()
        if run:
            self.run_automatic()
        return result["fdis"]

    def add_site_at_crosshair(self):
        if self.case is None:
            return
        try:
            from .scene import crosshair_lps

            lps = crosshair_lps()
        except Exception:
            qt.QMessageBox.information(self, "Sites", "The crosshair is only available inside 3D Slicer, after the "
                                       "CBCT is shown (run once, or load it).")
            return
        got = qt.QInputDialog.getInt(self, "Implant site", "Tooth number (FDI) at the crosshair:", 36, 11, 48)
        fdi, ok = got if isinstance(got, tuple) else (got, True)  # PySide returns (value, ok); PythonQt the value
        if not ok:
            return
        sites = [t for t in self.case.inputs.get("sites", []) if not t.startswith(f"{fdi}:")]
        sites.append(f"{fdi}:{lps[0]:.1f},{lps[1]:.1f},{lps[2]:.1f}")
        self.set_sites(" ".join(sorted(sites)))
        self._refresh_step()

    def _drop_hover(self, on):
        p = self.panels.get("cases")
        if isinstance(p, CasesPanel):
            p.drop.setProperty("hover", "true" if on else "false")
            restyle(p.drop)

    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
            self._drop_hover(True)

    def dragLeaveEvent(self, event):
        self._drop_hover(False)

    def dropEvent(self, event):
        """Drop anything: on the case list it starts a new case, on a case it adds to it."""
        self._drop_hover(False)
        paths = [u.toLocalFile() for u in event.mimeData().urls() if u.isLocalFile()]
        if paths:
            event.acceptProposedAction()
            self.import_dropped(paths)

    def import_dropped(self, paths):
        if self.library is None:
            p = paths[0]
            self.choose_case_folder(p if os.path.isdir(p) else os.path.dirname(p))
        elif self.case is None or self.step == "cases":
            self.new_case(paths)
        else:
            self.import_into_case(paths)

    def run_automatic(self, then=None):
        """The whole case in one go through the 'run_case' provider, with live progress.

        then: the step to show afterwards (reopening a case goes back where it was left)."""
        if self.case is None:
            return
        if getattr(self, "_running", False):
            self._stop_requested = True
            return
        if not self.hooks.has("run_case"):
            try:
                self.plan = list(self.hooks.call("plan", self.case))
            except NotProvided:
                qt.QMessageBox.information(self, "Planning", "The planning module is not installed yet.")
                return
            self.hooks.emit("plan-changed", self.plan)
            self.go("review")
            return
        if not (self.case.inputs.get("cbct") or self.case.inputs.get("folder")):
            qt.QMessageBox.information(self, "Import", "Choose the CBCT first, or a case folder that holds it.")
            return
        panel = self.panels["import"]
        has_panel = isinstance(panel, ImportPanel)
        self._running, self._stop_requested = True, False
        if has_panel:
            panel.set_running(True)

        def progress(ev):
            if has_panel:
                panel.show_progress(ev)
            qt.QApplication.processEvents()

        def cancel():
            qt.QApplication.processEvents()
            return self._stop_requested

        def log(text):
            if has_panel and text and not text.startswith("  "):
                panel.status_line.setText(str(text))
            qt.QApplication.processEvents()

        qt.QApplication.setOverrideCursor(qt.Qt.BusyCursor)
        try:
            verdict = self.hooks.call("run_case", self.case, progress=progress, cancel=cancel, log=log)
        except Exception as exc:
            from ..friendly import explain

            qt.QApplication.restoreOverrideCursor()
            qt.QMessageBox.warning(self, "Automatic plan", explain(exc))
            return
        finally:
            self._running = False
            if has_panel:
                panel.set_running(False)
        qt.QApplication.restoreOverrideCursor()
        self.last_verdict = verdict
        if has_panel:
            kept = verdict.get("kept_adjustments") or []
            panel.status_line.setText(verdict.get("headline", "") + (
                " Your manual changes were kept at site " + ", ".join(map(str, kept)) + "." if kept else ""))
        self.plan = self._plan_as_left()
        self.history = []
        self.selected_fdi = None
        self.save_case()
        self.case_mark.setStatus(self.case.status, T.STATUS_WORD.get(self.case.status, "") if self.case.sites else "")
        self.case_mark.setVisible(bool(self.case.sites))
        self.case_meta.setText("  ·  ".join(x for x in (self.case.scan, self.case.scan_date) if x))
        self.hooks.emit("plan-changed", self.plan)
        if verdict.get("state") == "stopped" or not self.plan:
            box = qt.QMessageBox(self)
            box.setWindowTitle("Automatic plan")
            box.setText(verdict.get("headline", "Finished."))
            open_btn = box.addButton("Open report", qt.QMessageBox.ActionRole) if verdict.get("report") else None
            box.addButton(qt.QMessageBox.Ok)
            box.exec() if hasattr(box, "exec") else box.exec_()
            if open_btn is not None and box.clickedButton() == open_btn:
                qt.QDesktopServices.openUrl(qt.QUrl.fromLocalFile(verdict["report"]))
            return
        self.go(then if then in ("review", "adjust", "guide") else "review")

    # sites ------------------------------------------------------------------
    def _implant(self, fdi):
        for imp in self.plan:
            if imp.site_fdi == fdi:
                return imp
        return self.plan[0]

    def select_site(self, fdi):
        self.selected_fdi = fdi
        imp = self._implant(fdi)
        p = self.panels["review"]
        if isinstance(p, ReviewPanel):
            p.show_site(imp, self.margins)
        if self.hooks.has("focus_site"):
            self.hooks.call("focus_site", self.case, fdi)
        self.hooks.emit("site-selected", fdi)

    def adjust(self, move: Adjustment):
        if not self.hooks.has("adjust") or self.selected_fdi is None:
            return
        before = self._implant(self.selected_fdi)
        try:
            after = self.hooks.call("adjust", self.case, self.selected_fdi, move)
        except Exception as exc:
            from ..friendly import explain

            qt.QMessageBox.warning(self, "Adjust", explain(exc))
            return
        self.history.append(before)
        self.plan = [after if i.site_fdi == after.site_fdi else i for i in self.plan]
        self.hooks.emit("plan-changed", self.plan)
        self.save_case()
        self._refresh_step()

    def undo(self):
        if self.history:
            prev = self.history.pop()
            self.plan = [prev if i.site_fdi == prev.site_fdi else i for i in self.plan]
            self.hooks.emit("plan-changed", self.plan)
            self.save_case()
            self._refresh_step()

    def reset_site(self):
        if self.hooks.has("plan"):
            auto = {i.site_fdi: i for i in self.hooks.call("plan", self.case)}
            if self.selected_fdi in auto:
                self.history.append(self._implant(self.selected_fdi))
                self.plan = [auto[i.site_fdi] if i.site_fdi == self.selected_fdi else i for i in self.plan]
                self.hooks.emit("plan-changed", self.plan)
                self.save_case()
                self._refresh_step()

    def accept_plan(self):
        self.go("guide")

    def export_guide(self):
        """Export the case as shown (manual changes included) to a folder the dentist picks."""
        if not self.hooks.has("export_case"):
            return self._export_guide_only()
        p = self.panels["guide"]
        opts = {k: cb.isChecked() for k, cb in p.outputs.items()} if isinstance(p, GuidePanel) else {}
        start = load_settings().get("last_export_folder") or os.path.join(os.path.expanduser("~"), "Desktop")
        out = qt.QFileDialog.getExistingDirectory(self, "Export to folder", start if os.path.isdir(start) else "")
        if not out:
            return
        qt.QApplication.setOverrideCursor(qt.Qt.BusyCursor)
        try:
            result = self.hooks.call("export_case", self.case, self.plan, out, guide=opts.get("guide", True),
                                     report=opts.get("report", True), models=opts.get("models", True),
                                     make_zip=opts.get("zip", True))
        except Exception as exc:
            from ..friendly import explain

            qt.QApplication.restoreOverrideCursor()
            qt.QMessageBox.warning(self, "Export", explain(exc))
            return
        qt.QApplication.restoreOverrideCursor()
        try:
            save_setting("last_export_folder", out)
        except OSError:
            pass
        self.last_export = result
        self.hooks.emit("guide-exported", result.get("files", []))
        if self.case is not None and self.case.stage != "guide":
            self.case.stage = "guide"
        self.save_case()
        box = qt.QMessageBox(self)
        box.setWindowTitle("Export")
        box.setIcon(qt.QMessageBox.Information if result.get("ok") else qt.QMessageBox.Warning)
        where = result["folder"] + (f"\nand {os.path.basename(result['zip'])} beside it" if result.get("zip") else "")
        box.setText(((result.get("message") or "") + f"\n\nSaved to {where}.").strip())
        open_btn = box.addButton("Open folder", qt.QMessageBox.ActionRole)
        box.addButton(qt.QMessageBox.Ok)
        box.exec() if hasattr(box, "exec") else box.exec_()
        if box.clickedButton() == open_btn:
            qt.QDesktopServices.openUrl(qt.QUrl.fromLocalFile(result["folder"]))
        return result

    def _export_guide_only(self):
        if not self.hooks.has("guide_export"):
            qt.QMessageBox.information(self, "Guide", "The surgical guide module is not installed yet.")
            return
        start = self.case.inputs.get("output", "") if self.case else ""
        out = qt.QFileDialog.getExistingDirectory(self, "Export to folder", start)
        if not out:
            return
        qt.QApplication.setOverrideCursor(qt.Qt.BusyCursor)
        try:
            result = self.hooks.call("guide_export", self.case, self.plan, out)
        except Exception as exc:
            from ..friendly import explain

            qt.QApplication.restoreOverrideCursor()
            qt.QMessageBox.warning(self, "Guide", explain(exc))
            return
        qt.QApplication.restoreOverrideCursor()
        files = result.get("files", []) if isinstance(result, dict) else list(result)
        self.hooks.emit("guide-exported", files)
        if isinstance(result, dict):
            show = qt.QMessageBox.information if result.get("ok") else qt.QMessageBox.warning
            show(self, "Guide", f"{result.get('message', '')}\n\nSaved {len(files)} files to {out}.")
