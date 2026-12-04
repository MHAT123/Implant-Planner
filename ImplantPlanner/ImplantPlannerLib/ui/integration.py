"""Adds the clinical workspace to the Implant Planner module panel.

Called once from ImplantPlannerWidget.setup(). The existing stage 1 controls
stay as they are; a single button switches to the workspace (and clinical
mode), and the workspace's Exit button switches back.
"""

from __future__ import annotations

import qt

from .shell import DentalWorkspace
from .slicer_layout import CLINICAL_MODE


def add_workspace_toggle(module_widget):
    layout = module_widget.layout
    classic = [layout.itemAt(i).widget() for i in range(layout.count()) if layout.itemAt(i).widget()]

    def leave():
        CLINICAL_MODE.leave()
        workspace.hide()
        for w in classic:
            w.show()
        open_btn.show()

    # Connect the workspace to the real planner (same pipeline as tools/run_pipeline.py).
    from .providers import install

    module_widget.planner = install()
    workspace = DentalWorkspace(on_exit=leave)
    workspace.hide()
    layout.insertWidget(0, workspace, 1)

    open_btn = qt.QPushButton("Open clinical workspace (one-click plan)")
    open_btn.toolTip = "Case list, automatic plan review, adjustment and guide export in a dental layout"

    def enter():
        for w in classic:
            w.hide()
        open_btn.hide()
        workspace.show()
        CLINICAL_MODE.enter()

    open_btn.clicked.connect(enter)
    layout.insertWidget(0, open_btn)
    module_widget.dentalWorkspace = workspace
    return workspace
