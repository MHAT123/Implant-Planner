"""Stage 1 pipeline inside 3D Slicer: check, load, segment, check again, export.

Only this file and ImplantPlanner.py import Slicer. Everything that decides
whether input is safe to use lives in the *_check modules, which are tested
outside Slicer.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from .dicom_check import check_cbct_folder, compare_with_loaded_volume
from .report import CheckReport, dumps
from .segmentation_check import LABELS, check_segmentation
from .stl_check import check_stl
from .xray_check import check_xray

APP_VERSION = "0.1.0"
# Same post-processing as DentalSegmentator's own panel: drop islands under 60 mm^3,
# except on the mandibular canal (which is thin and must never be trimmed).
MIN_ISLAND_MM3 = 60.0
# Fixed surface settings so the same segmentation always gives the same STL.
SURFACE_SMOOTHING = "0.5"
SURFACE_DECIMATION = "0.0"

SEGMENT_COLORS = ["#E3DD90", "#D4A1E6", "#DC9565", "#EBDFB4", "#D8654F"]


@dataclass
class Inputs:
    cbct_folder: str
    output_folder: str
    upper_stl: str = ""
    lower_stl: str = ""
    xray: str = ""
    device: str = "auto"


@dataclass
class RunState:
    inputs: Inputs
    reports: list[CheckReport] = field(default_factory=list)
    volume_node: object = None
    segmentation_node: object = None
    started: str = ""
    outputs: dict[str, str] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return all(r.ok for r in self.reports)


class Pipeline:
    """Runs stage 1. Calls log(text) for progress and done(state) at the end."""

    def __init__(self, log: Callable[[str], None], done: Callable[[RunState], None]):
        self.log = log
        self.done = done
        self._seg_logic = None
        self.state: RunState | None = None

    # ----- step 1: independent input checks -----------------------------------------
    def check_inputs(self, inputs: Inputs) -> RunState:
        state = RunState(inputs=inputs, started=_dt.datetime.now().isoformat(timespec="seconds"))
        self.log("Checking the CBCT...")
        state.reports.append(check_cbct_folder(inputs.cbct_folder))
        for label, path in (("Upper intraoral scan", inputs.upper_stl), ("Lower intraoral scan", inputs.lower_stl)):
            if path:
                self.log(f"Checking the {label.lower()}...")
                state.reports.append(check_stl(path, label=label))
        if inputs.xray:
            self.log("Checking the X-ray...")
            state.reports.append(check_xray(inputs.xray))
        for r in state.reports:
            self.log(r.to_text())
        return state

    # ----- step 2: load into Slicer and cross-check --------------------------------
    def load(self, state: RunState) -> None:
        import slicer
        from DICOMLib import DICOMUtils

        cbct = state.reports[0]
        uid = cbct.facts["series_instance_uid"]
        self.log("Loading the CBCT...")
        with DICOMUtils.TemporaryDICOMDatabase() as db:
            DICOMUtils.importDicom(state.inputs.cbct_folder, db)
            node_ids = DICOMUtils.loadSeriesByUID([uid])
        volumes = [slicer.mrmlScene.GetNodeByID(i) for i in node_ids]
        volumes = [v for v in volumes if v is not None and v.IsA("vtkMRMLScalarVolumeNode")]
        if len(volumes) != 1:
            bad = CheckReport(subject="CBCT loading")
            bad.error("load-failed", f"Expected one CBCT volume, Slicer loaded {len(volumes)}.")
            state.reports.append(bad)
            return
        volume = volumes[0]
        volume.SetName("CBCT")
        state.volume_node = volume
        dims = volume.GetImageData().GetDimensions()
        state.reports.append(compare_with_loaded_volume(cbct, volume.GetSpacing(), dims))
        self.log(state.reports[-1].to_text())

        for label, path in (("Upper scan", state.inputs.upper_stl), ("Lower scan", state.inputs.lower_stl)):
            if path:
                model = slicer.util.loadModel(path)
                model.SetName(label)
        if state.inputs.xray:
            xr = slicer.util.loadVolume(state.inputs.xray, {"singleFile": True, "show": False})
            xr.SetName("X-ray")
        slicer.util.setSliceViewerLayers(background=volume, fit=True)

    # ----- step 3: automatic segmentation (DentalSegmentator) ----------------------
    def segment(self, state: RunState) -> None:
        try:
            from DentalSegmentatorLib.PythonDependencyChecker import PythonDependencyChecker
            from DentalSegmentatorLib.SegmentationWidget import SegmentationWidget
            from SlicerNNUNetLib import InstallLogic, Parameter, SegmentationLogic
        except ImportError:
            self._fail(
                state,
                "segmentation-missing",
                "The DentalSegmentator extension is not installed. Install it from the Slicer "
                "Extensions Manager and restart Slicer.",
            )
            return

        install = InstallLogic()
        install.progressInfo.connect(self.log)
        if not install.setupPythonRequirements():
            self._fail(state, "nnunet-install", "Could not install the AI runtime (nnU-Net).")
            return
        checker = PythonDependencyChecker()
        if not checker.downloadWeightsIfNeeded(self.log):
            self._fail(state, "weights", "The AI model weights could not be downloaded.")
            return
        state.reports[0].facts["model_weights"] = str(checker.getLastDownloadedWeights())

        param = Parameter(folds="0", modelPath=SegmentationWidget.nnUnetFolder())
        if state.inputs.device != "auto":
            param.device = state.inputs.device
        if not param.isSelectedDeviceAvailable():
            self.log(f"{param.device.upper()} not available; using the CPU (this can take up to an hour).")
            param.device = "cpu"
        # Fixed inference settings: no test-time augmentation, fixed step size, single fold.
        param.disableTta = True
        param.stepSize = 0.5
        state.reports[0].facts["inference"] = json.loads(param.asJSon())

        self._seg_logic = SegmentationLogic()
        self._seg_logic.progressInfo.connect(self.log)
        self._seg_logic.errorOccurred.connect(lambda msg: self._fail(state, "inference", str(msg)))
        self._seg_logic.inferenceFinished.connect(lambda: self._after_segmentation(state))
        self._seg_logic.setParameter(param)
        self.log(f"Running automatic segmentation on {param.device.upper()}...")
        self._seg_logic.startSegmentation(state.volume_node)

    def stop(self) -> None:
        if self._seg_logic is not None:
            self._seg_logic.stopSegmentation()

    def _after_segmentation(self, state: RunState) -> None:
        import slicer

        try:
            seg = self._seg_logic.loadSegmentation()
        except RuntimeError as exc:
            self._fail(state, "inference", f"Could not load the segmentation: {exc}")
            return
        seg.SetName("CBCT segmentation")
        seg.SetReferenceImageGeometryParameterFromVolumeNode(state.volume_node)
        state.segmentation_node = seg
        self._name_segments(seg)
        self._remove_small_islands(seg, state.volume_node)

        # Check the result on a labelmap aligned to the CBCT.
        labels = self._labelmap_array(seg, state.volume_node)
        spacing = tuple(state.volume_node.GetSpacing())
        report = check_segmentation(labels, spacing)
        state.reports.append(report)
        self.log(report.to_text())
        seg.CreateClosedSurfaceRepresentation()
        slicer.util.resetThreeDViews()
        self.export(state)

    # ----- step 4: export ---------------------------------------------------------
    def export(self, state: RunState) -> None:
        import slicer

        out = Path(state.inputs.output_folder)
        out.mkdir(parents=True, exist_ok=True)
        seg = state.segmentation_node
        if seg is not None:
            segmentation = seg.GetSegmentation()
            segmentation.SetConversionParameter("Smoothing factor", SURFACE_SMOOTHING)
            segmentation.SetConversionParameter("Decimation factor", SURFACE_DECIMATION)
            seg.RemoveClosedSurfaceRepresentation()
            seg.CreateClosedSurfaceRepresentation()
            stl_dir = out / "models"
            stl_dir.mkdir(exist_ok=True)
            # lps=True writes the STL in the DICOM (LPS) patient coordinate system,
            # so it lines up with the CBCT in other software.
            slicer.vtkSlicerSegmentationsModuleLogic.ExportSegmentsClosedSurfaceRepresentationToFiles(
                str(stl_dir), seg, None, "STL", True, 1.0, False
            )
            for p in sorted(stl_dir.glob("*.stl")):
                state.outputs[f"models/{p.name}"] = hashlib.sha256(p.read_bytes()).hexdigest()
            self.log(f"Exported {len(state.outputs)} STL models to {stl_dir}.")

        report = {
            "app": "ImplantPlanner",
            "app_version": APP_VERSION,
            "slicer_version": slicer.app.applicationVersion,
            "started": state.started,
            "inputs": {k: v for k, v in vars(state.inputs).items()},
            "checks": [r.to_dict() for r in state.reports],
            "all_checks_passed": state.ok,
            "outputs_sha256": state.outputs,
        }
        # Drop the long file list from the saved report; the fingerprint covers it.
        for c in report["checks"]:
            c["facts"].pop("sorted_files", None)
        (out / "run_report.json").write_text(dumps(report), encoding="utf-8")
        (out / "run_report.txt").write_text(
            "\n\n".join(r.to_text() for r in state.reports) + "\n", encoding="utf-8"
        )
        self.log(f"Report saved to {out / 'run_report.txt'}.")
        self.done(state)

    # ----- helpers ----------------------------------------------------------------
    def _fail(self, state: RunState, code: str, message: str) -> None:
        r = CheckReport(subject="Run")
        r.error(code, message)
        state.reports.append(r)
        self.log(r.to_text())
        self.export(state)  # saves the report (no models) and finishes the run

    @staticmethod
    def _name_segments(seg) -> None:
        import qt

        segmentation = seg.GetSegmentation()
        display = seg.GetDisplayNode()
        for i, (value, name) in enumerate(sorted(LABELS.items())):
            segment = segmentation.GetSegment(f"Segment_{value}")
            if segment is None:
                continue
            segment.SetName(name)
            c = qt.QColor(SEGMENT_COLORS[i])
            segment.SetColor(c.redF(), c.greenF(), c.blueF())
            if display is not None:
                display.SetSegmentOpacity3D(f"Segment_{value}", 0.45 if value <= 2 else 1.0)

    @staticmethod
    def _remove_small_islands(seg, volume) -> None:
        import numpy as np
        import SegmentEditorEffects
        import slicer

        widget = slicer.qMRMLSegmentEditorWidget()
        widget.setMRMLScene(slicer.mrmlScene)
        editor_node = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLSegmentEditorNode")
        widget.setMRMLSegmentEditorNode(editor_node)
        widget.setSegmentationNode(seg)
        widget.setSourceVolumeNode(volume)
        voxel_mm3 = float(np.prod(volume.GetSpacing()))
        min_voxels = int(np.ceil(MIN_ISLAND_MM3 / voxel_mm3))
        for value in (1, 2, 3, 4):  # never the canal (5)
            sid = f"Segment_{value}"
            if seg.GetSegmentation().GetSegment(sid) is None:
                continue
            widget.setCurrentSegmentID(sid)
            effect = widget.effectByName("Islands")
            effect.setParameter("Operation", SegmentEditorEffects.REMOVE_SMALL_ISLANDS)
            effect.setParameter("MinimumSize", min_voxels)
            effect.self().onApply()
        slicer.mrmlScene.RemoveNode(editor_node)
        widget.deleteLater()

    @staticmethod
    def _labelmap_array(seg, volume):
        """Segments as one label array (values 1-5) on the CBCT grid, z-y-x order."""
        import numpy as np
        import slicer

        labels = np.zeros(slicer.util.arrayFromVolume(volume).shape, dtype=np.uint8)
        for value in sorted(LABELS):
            sid = f"Segment_{value}"
            if seg.GetSegmentation().GetSegment(sid) is None:
                continue
            mask = slicer.util.arrayFromSegmentBinaryLabelmap(seg, sid, volume)
            labels[mask > 0] = value
        return labels
