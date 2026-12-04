"""ImplantPlanner: one-button CBCT import, automatic segmentation and STL export.

Stage 1 of the personal implant planner. Load a CBCT folder (plus optional
intraoral scans and an X-ray), press Run, and the module:

1. checks every input independently and refuses unsafe input,
2. loads it into Slicer and cross-checks the loaded geometry,
3. segments jaws, teeth and the mandibular canal with DentalSegmentator,
4. checks the segmentation (both canals present, nothing missing),
5. exports STL models and a run report with fingerprints of every input and output.
"""

import qt
import slicer
from slicer.ScriptedLoadableModule import (
    ScriptedLoadableModule,
    ScriptedLoadableModuleLogic,
    ScriptedLoadableModuleWidget,
)

from ImplantPlannerLib.pipeline import Inputs, Pipeline, RunState


class ImplantPlanner(ScriptedLoadableModule):
    def __init__(self, parent):
        super().__init__(parent)
        parent.title = "Implant Planner"
        parent.categories = ["Dental"]
        parent.dependencies = []
        parent.contributors = ["Mohammad"]
        parent.helpText = (
            "Load a CBCT, optional intraoral scans and an X-ray, then press Run. "
            "The app checks the input, segments the anatomy automatically and exports STL models. "
            "Always review the result before clinical use."
        )
        parent.acknowledgementText = (
            "Segmentation by DentalSegmentator (Dot et al.), code Apache 2.0, model weights CC BY 4.0. "
            "Built on 3D Slicer and nnU-Net."
        )


class ImplantPlannerWidget(ScriptedLoadableModuleWidget):
    def setup(self):
        super().setup()
        import ctk

        form = qt.QFormLayout()
        box = ctk.ctkCollapsibleButton()
        box.text = "Inputs"
        box.setLayout(form)
        self.layout.addWidget(box)

        self.cbctEdit = ctk.ctkPathLineEdit()
        self.cbctEdit.filters = ctk.ctkPathLineEdit.Dirs
        self.cbctEdit.settingKey = "ImplantPlanner/cbct"
        form.addRow("CBCT folder (DICOM):", self.cbctEdit)

        self.upperEdit = self._fileEdit("STL files (*.stl)", "ImplantPlanner/upper")
        form.addRow("Upper scan (STL, optional):", self.upperEdit)
        self.lowerEdit = self._fileEdit("STL files (*.stl)", "ImplantPlanner/lower")
        form.addRow("Lower scan (STL, optional):", self.lowerEdit)
        self.xrayEdit = self._fileEdit(
            "X-ray (*.dcm *.png *.jpg *.jpeg *.tif *.tiff);;All files (*)", "ImplantPlanner/xray"
        )
        form.addRow("X-ray (optional):", self.xrayEdit)

        self.outEdit = ctk.ctkPathLineEdit()
        self.outEdit.filters = ctk.ctkPathLineEdit.Dirs
        self.outEdit.settingKey = "ImplantPlanner/output"
        form.addRow("Output folder:", self.outEdit)

        self.deviceCombo = qt.QComboBox()
        self.deviceCombo.addItems(["auto", "cuda", "mps", "cpu"])
        form.addRow("AI device:", self.deviceCombo)

        self.runButton = qt.QPushButton("Run")
        self.runButton.toolTip = "Check, load, segment and export"
        self.runButton.connect("clicked(bool)", self.onRun)
        self.layout.addWidget(self.runButton)

        self.stopButton = qt.QPushButton("Stop")
        self.stopButton.enabled = False
        self.stopButton.connect("clicked(bool)", self.onStop)
        self.layout.addWidget(self.stopButton)

        self.logBox = qt.QPlainTextEdit()
        self.logBox.readOnly = True
        self.layout.addWidget(self.logBox)
        self.layout.addStretch(1)

        self.pipeline = Pipeline(log=self.log, done=self.onDone)

        # Clinical workspace (ImplantPlannerLib/ui): one button switches to it.
        from ImplantPlannerLib.ui.integration import add_workspace_toggle

        add_workspace_toggle(self)

    def _fileEdit(self, nameFilter, key):
        import ctk

        edit = ctk.ctkPathLineEdit()
        edit.filters = ctk.ctkPathLineEdit.Files
        edit.nameFilters = [nameFilter]
        edit.settingKey = key
        return edit

    def log(self, text):
        self.logBox.appendPlainText(str(text))
        slicer.app.processEvents()

    def onRun(self):
        if not self.cbctEdit.currentPath or not self.outEdit.currentPath:
            slicer.util.errorDisplay("Choose a CBCT folder and an output folder first.")
            return
        self.logBox.clear()
        self._setRunning(True)
        inputs = Inputs(
            cbct_folder=self.cbctEdit.currentPath,
            output_folder=self.outEdit.currentPath,
            upper_stl=self.upperEdit.currentPath,
            lower_stl=self.lowerEdit.currentPath,
            xray=self.xrayEdit.currentPath,
            device=self.deviceCombo.currentText,
        )
        for edit in (self.cbctEdit, self.upperEdit, self.lowerEdit, self.xrayEdit, self.outEdit):
            edit.addCurrentPathToHistory()

        with slicer.util.tryWithErrorDisplay("The run failed.", waitCursor=True):
            state = self.pipeline.check_inputs(inputs)
            if not state.ok:
                self.log("\nStopped: fix the errors above and run again. Nothing was loaded.")
                self._setRunning(False)
                return
            self.pipeline.load(state)
            if not state.ok:
                self.log("\nStopped: the loaded scan does not match the DICOM check.")
                self._setRunning(False)
                return
            self.pipeline.segment(state)  # continues in the background, ends in onDone

    def onStop(self):
        self.pipeline.stop()
        self.log("Stopped by user.")
        self._setRunning(False)

    def onDone(self, state: RunState):
        self._setRunning(False)
        if state.ok:
            self.log("\nDone. All checks passed. Review the segmentation, especially both canals.")
        else:
            self.log("\nFinished with problems. Read the report above before using any output.")

    def _setRunning(self, running):
        self.runButton.enabled = not running
        self.stopButton.enabled = running


class ImplantPlannerLogic(ScriptedLoadableModuleLogic):
    """Kept for Slicer's module conventions; the work is done by ImplantPlannerLib.pipeline."""
