"""Adds the clinical workspace to the Implant Planner module panel.

Called once from ImplantPlannerWidget.setup(). The existing stage 1 controls
stay as they are; a single button switches to the workspace (and clinical
mode), and the workspace's Exit button switches back.
"""

from __future__ import annotations

import qt
import slicer

from .shell import DentalWorkspace
from .slicer_layout import CLINICAL_MODE


def add_workspace_toggle(module_widget):
    layout = module_widget.layout
    classic = [layout.itemAt(i).widget() for i in range(layout.count()) if layout.itemAt(i).widget()]

    bar_holder = {"toolbar": None}

    def leave():
        tb = bar_holder["toolbar"]
        if tb is not None:
            slicer.util.mainWindow().removeToolBar(tb)
            workspace.attach_topbar()
            bar_holder["toolbar"] = None
        CLINICAL_MODE.leave()
        workspace.hide()
        for w in classic:
            w.show()
        open_btn.show()

    workspace = DentalWorkspace(on_exit=leave)
    workspace.hide()
    layout.insertWidget(0, workspace, 1)

    open_btn = qt.QPushButton("Open clinical workspace")
    open_btn.toolTip = "Case list, automatic plan review, adjustment and guide export in a dental layout"

    def enter():
        for w in classic:
            w.hide()
        open_btn.hide()
        workspace.show()
        CLINICAL_MODE.enter()
        # case, steps and the next action go in one bar across the top of the window
        tb = qt.QToolBar("Clinical workspace")
        tb.setObjectName("DentalTopToolBar")
        tb.setMovable(False)
        tb.setFloatable(False)
        tb.setStyleSheet("QToolBar { border: none; padding: 0; spacing: 0; }")
        tb.addWidget(workspace.detach_topbar())
        mw = slicer.util.mainWindow()
        mw.addToolBarBreak(qt.Qt.TopToolBarArea)
        mw.addToolBar(qt.Qt.TopToolBarArea, tb)
        tb.show()
        bar_holder["toolbar"] = tb

    open_btn.clicked.connect(enter)
    layout.insertWidget(0, open_btn)
    module_widget.dentalWorkspace = workspace
    return workspace
