"""Confirm or deselect the automatically detected implant sites.

One panel: the FDI tooth chart (tap a proposed site to switch it on or off), a list
of every candidate with the reason it was or was not proposed, its space and bone,
and a Confirm button that hands the chosen ToothSites to the planner.

Usage (the workspace decides where the panel goes)::

    from ImplantPlannerLib.site_detection import detect_dentition, SiteSelection
    from ImplantPlannerLib.ui.site_picker import SitePicker

    sel = SiteSelection(detect_dentition(labels, geometry, image))
    picker = SitePicker(sel, on_confirm=lambda sites: planner.plan(sites))

No planning logic here; the selection model (site_detection.SiteSelection) holds the
state, so it is tested without Qt.
"""

from __future__ import annotations

import qt

from .shell import button, hbox, label, rule, vbox
from .widgets import ToothChart, legend_row


class SiteChart(ToothChart):
    """Tooth chart where tapping a candidate site toggles it."""

    def __init__(self, selection, on_toggle=None, parent=None):
        super().__init__(parent)
        self.selection = selection
        self.on_toggle = on_toggle
        self.refresh()

    def refresh(self):
        states = self.selection.dentition.chart_states(self.selection.selected_fdis())
        self.setData(states, {f: "unmeasured" for f in self.selection.selected_fdis()})

    def mousePressEvent(self, e):
        n = self._at(e.pos())
        if n is not None and self.selection.is_candidate(n) and not self.selection.confirmed:
            self.selection.toggle(n)
            self.select(n)
            self.refresh()
            if self.on_toggle:
                self.on_toggle(n)


class SitePicker(qt.QWidget):
    COLUMNS = ["", "SITE", "SPACE", "BONE H", "WIDTH 2/4/6", "WHY"]

    def __init__(self, selection, on_confirm=None, parent=None):
        super().__init__(parent)
        self.selection = selection
        self.on_confirm = on_confirm
        lay = vbox(self, (16, 14, 16, 16), 10)
        lay.addWidget(label("Implant sites found", "title"))
        intro = label("Tap a tooth or tick a row to add or remove a site. Nothing is planned until you confirm.",
                      "hint")
        intro.setWordWrap(True)
        lay.addWidget(intro)
        self.chart = SiteChart(selection, on_toggle=lambda _f: self.refresh())
        lay.addWidget(self.chart)
        lay.addWidget(legend_row())
        lay.addWidget(rule())

        self.table = qt.QTableWidget(0, len(self.COLUMNS))
        self.table.setHorizontalHeaderLabels(self.COLUMNS)
        self.table.verticalHeader().setVisible(False)
        self.table.setShowGrid(False)
        self.table.setEditTriggers(qt.QAbstractItemView.NoEditTriggers)
        self.table.setSelectionMode(qt.QAbstractItemView.NoSelection)
        self.table.horizontalHeader().setStretchLastSection(True)
        for i, w in enumerate((28, 44, 64, 70, 104)):
            self.table.setColumnWidth(i, w)
        self.table.cellClicked.connect(self._row_clicked)
        lay.addWidget(self.table, 1)

        self.warn = label("", "hint")
        self.warn.setWordWrap(True)
        lay.addWidget(self.warn)
        actions = hbox(spacing=8)
        self.summary = label("", "label")
        actions.addWidget(self.summary, 1)
        self.confirm_btn = button("Confirm sites", "primary")
        self.confirm_btn.clicked.connect(self.confirm)
        actions.addWidget(self.confirm_btn)
        lay.addLayout(actions)
        self.refresh()

    # ------------------------------------------------------------------
    def _fdis(self):
        return [c.fdi for c in self.selection.candidates()]

    def _row_clicked(self, row, _col):
        fdis = self._fdis()
        if 0 <= row < len(fdis) and not self.selection.confirmed:
            self.selection.toggle(fdis[row])
            self.refresh()

    def refresh(self):
        cands = self.selection.candidates()
        self.table.setRowCount(len(cands))
        for r, c in enumerate(cands):
            s = c.site
            on = self.selection.is_selected(c.fdi)
            w = s.bone_width_mm
            cells = [
                "☑" if on else "☐",
                str(c.fdi),
                f"{s.gap_mesiodistal_mm:.1f} mm",
                f"{s.bone_height_mm:.1f} mm",
                " / ".join(f"{w.get(k, 0.0):.1f}" for k in ("crest-2mm", "crest-4mm", "crest-6mm")),
                c.reason if c.selected == on else f"changed by you (auto: {c.reason})",
            ]
            for col, text in enumerate(cells):
                item = qt.QTableWidgetItem(text)
                if col == 5:
                    item.setToolTip("; ".join(f.message for f in s.findings) or text)
                self.table.setItem(r, col, item)
        self.chart.refresh()
        self.summary.setText(self.selection.summary())
        self.warn.setText("\n".join(self.selection.warnings()))
        self.warn.setVisible(bool(self.selection.warnings()))
        self.confirm_btn.setEnabled(not self.selection.confirmed)

    def confirm(self):
        sites = self.selection.confirm()
        self.refresh()
        if self.on_confirm:
            self.on_confirm(sites)
        return sites
