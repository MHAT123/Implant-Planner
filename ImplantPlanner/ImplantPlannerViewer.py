"""ImplantPlannerViewer: arch, panoramic, cross-section and measurement viewer.

Stage 2 of the personal implant planner. Pick the CBCT (and optionally the
DentalSegmentator segmentation), press "Detect arch", then:

* MPR: the standard Four-Up view with the segmentation outlines.
* Panoramic: a curved reformat along the arch in its own volume (true mm
  vertically and along the arch at the curve), with the mandibular canal
  projected on top in yellow.
* Cross-section: the Green view is re-oriented perpendicular to the arch on the
  real CBCT (no resampled copy), so the segmentation overlay and markups
  measurements there are native and in true mm.
* Measurements: Distance (markups line), Angle (markups angle) and nearest
  distance from the last placed point to the mandibular canal.

All numeric work is in ImplantPlannerLib (pure numpy, deterministic); this file
only glues it to Slicer. Positions inside the Lib are LPS mm; Slicer is RAS
(x and y negated).
"""

from __future__ import annotations

import numpy as np
import qt
import slicer
import vtk
from slicer.ScriptedLoadableModule import (
    ScriptedLoadableModule,
    ScriptedLoadableModuleLogic,
    ScriptedLoadableModuleTest,
    ScriptedLoadableModuleWidget,
)

from ImplantPlannerLib import reformat
from ImplantPlannerLib.arch import CANAL, ArchDetectionError, detect_arch
from ImplantPlannerLib.models import ArchCurve, VolumeGeometry

# Segment name keyword -> label value (see segmentation_check.LABELS). Checked in
# this order, so "mandibular canal" is a canal and not mandible.
SEGMENT_KEYWORDS = (
    ("canal", 5),
    ("upper teeth", 3),
    ("lower teeth", 4),
    ("maxilla", 1),
    ("mandible", 2),
)

# The panoramic volume lives in its own coordinate frame, far from the patient
# so it never overlaps the CBCT: RAS = (-col * px, PANO_Y, -row * px).
PANO_Y = 5000.0
PANO_NODE = "Panoramic"
PANO_CANAL_NODE = "Panoramic canal"
PANO_MARKER_NODE = "Panoramic position"
ARCH_NODE = "Dental arch"
CANAL_LINE_NODE = "Nearest canal"

LAYOUT_ID = 50710
LAYOUT_XML = """
<layout type="horizontal" split="true">
 <item>
  <layout type="vertical" split="true">
   <item>
    <view class="vtkMRMLSliceNode" singletontag="Red">
     <property name="orientation" action="default">Axial</property>
     <property name="viewlabel" action="default">R</property>
     <property name="viewcolor" action="default">#F34A33</property>
    </view>
   </item>
   <item>
    <view class="vtkMRMLViewNode" singletontag="1">
     <property name="viewlabel" action="default">1</property>
    </view>
   </item>
  </layout>
 </item>
 <item>
  <layout type="vertical" split="true">
   <item>
    <view class="vtkMRMLSliceNode" singletontag="Yellow">
     <property name="orientation" action="default">Coronal</property>
     <property name="viewlabel" action="default">Pano</property>
     <property name="viewcolor" action="default">#EDD54C</property>
    </view>
   </item>
   <item>
    <view class="vtkMRMLSliceNode" singletontag="Green">
     <property name="orientation" action="default">Coronal</property>
     <property name="viewlabel" action="default">X</property>
     <property name="viewcolor" action="default">#6EB04B</property>
    </view>
   </item>
  </layout>
 </item>
</layout>
"""

_FLIP = np.array([-1.0, -1.0, 1.0])


def lps_to_ras(p) -> np.ndarray:
    return np.asarray(p, dtype=np.float64) * _FLIP


def ras_to_lps(p) -> np.ndarray:
    return np.asarray(p, dtype=np.float64) * _FLIP


def label_for_segment_name(name: str) -> int | None:
    low = (name or "").lower()
    for key, value in SEGMENT_KEYWORDS:
        if key in low:
            return value
    return None


class ImplantPlannerViewer(ScriptedLoadableModule):
    def __init__(self, parent):
        super().__init__(parent)
        parent.title = "Implant Planner Viewer"
        parent.categories = ["Dental"]
        parent.dependencies = []
        parent.contributors = ["Mohammad"]
        parent.helpText = (
            "Detect the dental arch, then view a panoramic reformat and cross-sections "
            "perpendicular to the arch, and measure distances, angles and the distance "
            "to the mandibular canal. Always verify measurements before clinical use."
        )
        parent.acknowledgementText = "Built on 3D Slicer. Segmentation by DentalSegmentator (Dot et al.)."


# --------------------------------------------------------------------------- logic


class ImplantPlannerViewerLogic(ScriptedLoadableModuleLogic):
    """Glue between Slicer nodes and ImplantPlannerLib. Array methods are testable without a scene."""

    def __init__(self):
        super().__init__()
        self.volume = None  # np.ndarray [k, j, i]
        self.geometry = None  # VolumeGeometry
        self.labels = None  # np.ndarray [k, j, i] or None
        self.curve = None  # ArchCurve
        self.pano = None  # reformat.ReformatImage

    # ---------------- pure numpy -----------------

    @staticmethod
    def detect(labels, geometry: VolumeGeometry, jaw: str, volume) -> tuple[ArchCurve, dict]:
        return detect_arch(labels, geometry, jaw, volume)

    @staticmethod
    def compute_panoramic(volume, geometry, curve, slab_mm=10.0, mode="mean", pixel_mm=0.25,
                          above_mm=20.0, below_mm=25.0) -> reformat.ReformatImage:
        return reformat.panoramic(volume, geometry, curve, above_mm=above_mm, below_mm=below_mm,
                                  pixel_mm=pixel_mm, slab_mm=slab_mm, mode=mode)

    @staticmethod
    def compute_canal_projection(labels, geometry, curve, pano, slab_mm=10.0) -> np.ndarray:
        return reformat.canal_projection(labels, geometry, curve, pano, slab_mm=slab_mm, label_value=CANAL)

    @staticmethod
    def arch_frame(curve: ArchCurve, arc_mm: float):
        """(point, tangent, buccal, up) in LPS at an arc length, matching reformat.cross_section."""
        t, _, up = reformat.arch_frames(curve)
        n = len(curve.points)
        s = float(np.clip(arc_mm / curve.step_mm, 0, n - 1))
        i0 = int(min(np.floor(s), n - 2))
        w = s - i0
        p = (1 - w) * curve.points[i0] + w * curve.points[i0 + 1]
        tt = (1 - w) * t[i0] + w * t[i0 + 1]
        tt = tt / np.linalg.norm(tt)
        u = up[0] / np.linalg.norm(up[0])
        b = np.cross(tt, u)
        b /= np.linalg.norm(b)
        u = np.cross(b, tt)  # exact orthonormal frame
        return p, tt, b, u

    @classmethod
    def cross_section_slice_to_ras(cls, curve: ArchCurve, arc_mm: float) -> np.ndarray:
        """4x4 SliceToRAS: screen x = lingual->buccal, screen y = superior, normal = -tangent."""
        p, t, b, u = cls.arch_frame(curve, arc_mm)
        m = np.eye(4)
        m[:3, 0] = lps_to_ras(b)
        m[:3, 1] = lps_to_ras(u)
        m[:3, 2] = lps_to_ras(-t)
        m[:3, 3] = lps_to_ras(p)
        return m

    @staticmethod
    def pano_ijk_to_ras(pixel_mm: float) -> np.ndarray:
        """IJKToRAS for the panoramic volume: i = column (patient R->L), j = row (S->I)."""
        m = np.zeros((4, 4))
        m[0, 0] = -pixel_mm  # columns go to -R: screen left->right in a coronal view
        m[2, 1] = -pixel_mm  # rows go down (inferior)
        m[1, 2] = -1.0  # single slice; keeps the matrix right-handed
        m[:3, 3] = (0.0, PANO_Y, 0.0)
        m[3, 3] = 1.0
        return m

    @staticmethod
    def pano_ras_to_pixel(ras, pixel_mm: float) -> tuple[float, float]:
        """(row, col) of a RAS point lying in the panoramic volume plane."""
        return -float(ras[2]) / pixel_mm, -float(ras[0]) / pixel_mm

    def ras_to_patient_lps(self, ras) -> np.ndarray:
        """RAS of a point placed anywhere -> patient LPS. Points in the panoramic plane are mapped back."""
        ras = np.asarray(ras, dtype=np.float64)
        if self.pano is not None and abs(ras[1] - PANO_Y) < 1.0:
            row, col = self.pano_ras_to_pixel(ras, self.pano.pixel_mm)
            return self.pano.pixel_to_lps(row, col)
        return ras_to_lps(ras)

    @staticmethod
    def nearest_label_distance(labels, geometry: VolumeGeometry, lps, label_value=CANAL, chunk=200000):
        """(distance mm, nearest voxel centre LPS) from a point to the nearest voxel with label_value."""
        kji = np.argwhere(labels == label_value)
        if len(kji) == 0:
            return None, None
        p = np.asarray(lps, dtype=np.float64)
        best_d, best_q = np.inf, None
        for s in range(0, len(kji), chunk):  # fixed order, first minimum wins
            q = geometry.ijk_to_lps(kji[s:s + chunk, ::-1].astype(np.float64))
            d = np.linalg.norm(q - p, axis=1)
            i = int(np.argmin(d))
            if d[i] < best_d:
                best_d, best_q = float(d[i]), q[i]
        return best_d, best_q

    # ---------------- Slicer nodes -----------------

    def load_volume(self, volumeNode):
        self.volume = np.array(slicer.util.arrayFromVolume(volumeNode))
        self.geometry = VolumeGeometry.from_slicer_volume(volumeNode)
        return self.volume, self.geometry

    @staticmethod
    def labels_from_segmentation(segmentationNode, referenceVolumeNode):
        """Label map [k, j, i] aligned with the reference volume, values from SEGMENT_KEYWORDS."""
        if segmentationNode is None:
            return None
        segmentation = segmentationNode.GetSegmentation()
        shape = slicer.util.arrayFromVolume(referenceVolumeNode).shape
        out = np.zeros(shape, dtype=np.uint8)
        found = False
        segLogic = slicer.modules.segmentations.logic()
        for idx in range(segmentation.GetNumberOfSegments()):
            segId = segmentation.GetNthSegmentID(idx)
            value = label_for_segment_name(segmentation.GetSegment(segId).GetName())
            if value is None:
                continue
            tmp = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLLabelMapVolumeNode", "__ipv_tmp")
            try:
                ids = vtk.vtkStringArray()
                ids.InsertNextValue(segId)
                segLogic.ExportSegmentsToLabelmapNode(
                    segmentationNode, ids, tmp, referenceVolumeNode,
                    slicer.vtkSegmentation.EXTENT_REFERENCE_GEOMETRY)
                arr = slicer.util.arrayFromVolume(tmp)
                if arr.shape == shape:
                    out[arr > 0] = value
                    found = True
            finally:
                slicer.mrmlScene.RemoveNode(tmp)
        return out if found else None

    @staticmethod
    def _get_or_add(className, name):
        node = slicer.mrmlScene.GetFirstNodeByName(name)
        if node is None or not node.IsA(className):
            node = slicer.mrmlScene.AddNewNodeByClass(className, name)
        return node

    def show_arch(self, curve: ArchCurve, every_mm=4.0):
        node = self._get_or_add("vtkMRMLMarkupsCurveNode", ARCH_NODE)
        step = max(1, int(round(every_mm / curve.step_mm)))
        idx = list(range(0, len(curve.points), step))
        if idx[-1] != len(curve.points) - 1:
            idx.append(len(curve.points) - 1)
        slicer.util.updateMarkupsControlPointsFromArray(node, lps_to_ras(curve.points[idx]))
        node.SetLocked(True)
        if node.GetDisplayNode():
            node.GetDisplayNode().SetSelectedColor(0.2, 0.8, 1.0)
            node.GetDisplayNode().SetPointLabelsVisibility(False)
        return node

    def _put_array(self, className, name, array, ijkToRAS):
        node = self._get_or_add(className, name)
        node.SetIJKToRASMatrix(slicer.util.vtkMatrixFromArray(ijkToRAS))
        slicer.util.updateVolumeFromArray(node, array)
        if node.GetDisplayNode() is None:
            node.CreateDefaultDisplayNodes()
        return node

    @staticmethod
    def _canal_color_node():
        name = "ImplantPlannerCanalColors"
        node = slicer.mrmlScene.GetFirstNodeByName(name)
        if node is None:
            node = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLColorTableNode", name)
            node.SetTypeToUser()
            node.SetNumberOfColors(2)
            node.SetColor(0, "background", 0.0, 0.0, 0.0, 0.0)
            node.SetColor(1, "canal", 1.0, 1.0, 0.0, 1.0)
            node.SetHideFromEditors(True)
        return node

    def make_panoramic_nodes(self, pano: reformat.ReformatImage, canal_mask=None):
        """Push the panoramic image (and canal projection) into volume nodes. Returns (pano, canal) nodes."""
        m = self.pano_ijk_to_ras(pano.pixel_mm)
        img = np.ascontiguousarray(pano.image[None, :, :].astype(np.float32))
        panoNode = self._put_array("vtkMRMLScalarVolumeNode", PANO_NODE, img, m)
        panoNode.GetDisplayNode().SetAutoWindowLevel(True)
        canalNode = None
        if canal_mask is not None:
            lab = np.ascontiguousarray(canal_mask[None, :, :].astype(np.uint8))
            canalNode = self._put_array("vtkMRMLLabelMapVolumeNode", PANO_CANAL_NODE, lab, m)
            canalNode.GetDisplayNode().SetAndObserveColorNodeID(self._canal_color_node().GetID())
        else:
            old = slicer.mrmlScene.GetFirstNodeByName(PANO_CANAL_NODE)
            if old is not None:
                slicer.mrmlScene.RemoveNode(old)
        return panoNode, canalNode

    def update_pano_marker(self, arc_mm: float):
        if self.pano is None:
            return None
        px = self.pano.pixel_mm
        bottom = -(self.pano.image.shape[0] - 1) * px
        pts = np.array([[-arc_mm, PANO_Y, 0.0], [-arc_mm, PANO_Y, bottom]])
        node = self._get_or_add("vtkMRMLMarkupsLineNode", PANO_MARKER_NODE)
        slicer.util.updateMarkupsControlPointsFromArray(node, pts)
        node.SetLocked(True)
        d = node.GetDisplayNode()
        if d is not None:
            d.SetViewNodeIDs(["vtkMRMLSliceNodeYellow"])
            d.SetSelectedColor(0.2, 1.0, 0.2)
            d.SetPropertiesLabelVisibility(False)
            d.SetPointLabelsVisibility(False)
        return node

    @staticmethod
    def apply_custom_layout():
        lm = slicer.app.layoutManager()
        layoutNode = lm.layoutLogic().GetLayoutNode()
        if layoutNode.IsLayoutDescription(LAYOUT_ID):
            layoutNode.SetLayoutDescription(LAYOUT_ID, LAYOUT_XML)
        else:
            layoutNode.AddLayoutDescription(LAYOUT_ID, LAYOUT_XML)
        lm.setLayout(LAYOUT_ID)

    @staticmethod
    def show_mpr(volumeNode, segmentationNode=None):
        slicer.app.layoutManager().setLayout(slicer.vtkMRMLLayoutNode.SlicerLayoutFourUpView)
        slicer.util.setSliceViewerLayers(background=volumeNode, foreground=None, label=None, fit=True)
        for name in ("Red", "Yellow", "Green"):
            sn = slicer.app.layoutManager().sliceWidget(name).mrmlSliceNode()
            sn.SetOrientation({"Red": "Axial", "Yellow": "Sagittal", "Green": "Coronal"}[name])
        slicer.util.resetSliceViews()
        ImplantPlannerViewerLogic.show_segmentation_outline(segmentationNode)

    @staticmethod
    def show_segmentation_outline(segmentationNode):
        if segmentationNode is None:
            return
        if segmentationNode.GetDisplayNode() is None:
            segmentationNode.CreateDefaultDisplayNodes()
        d = segmentationNode.GetDisplayNode()
        d.SetVisibility(True)
        d.SetVisibility2D(True)
        d.SetVisibility2DOutline(True)
        d.SetVisibility2DFill(False)

    def show_panoramic_view(self, volumeNode, panoNode, canalNode):
        """Custom layout: Red axial CBCT, Yellow panoramic (+canal), Green cross-section, 3D."""
        self.apply_custom_layout()
        lm = slicer.app.layoutManager()
        for name in ("Red", "Green"):
            comp = lm.sliceWidget(name).sliceLogic().GetSliceCompositeNode()
            comp.SetBackgroundVolumeID(volumeNode.GetID() if volumeNode else None)
            comp.SetForegroundVolumeID(None)
            comp.SetLabelVolumeID(None)
        lm.sliceWidget("Red").mrmlSliceNode().SetOrientation("Axial")
        yellow = lm.sliceWidget("Yellow")
        comp = yellow.sliceLogic().GetSliceCompositeNode()
        comp.SetBackgroundVolumeID(panoNode.GetID())
        comp.SetForegroundVolumeID(None)
        comp.SetLabelVolumeID(canalNode.GetID() if canalNode else None)
        comp.SetLabelOpacity(0.8)
        sn = yellow.mrmlSliceNode()
        sn.SetOrientation("Coronal")
        yellow.sliceLogic().FitSliceToAll()
        yellow.sliceLogic().SetSliceOffset(PANO_Y)

    def set_cross_section(self, arc_mm: float, width_mm=40.0, thickness_mm=0.0, jump_axial=True):
        """Re-orient the Green slice on the real CBCT perpendicular to the arch."""
        if self.curve is None:
            return
        lm = slicer.app.layoutManager()
        green = lm.sliceWidget("Green")
        if green is None:
            return
        sn = green.mrmlSliceNode()
        m = self.cross_section_slice_to_ras(self.curve, arc_mm)
        sn.GetSliceToRAS().DeepCopy(slicer.util.vtkMatrixFromArray(m))
        dims = sn.GetDimensions()
        aspect = (dims[1] / dims[0]) if dims[0] > 0 else 1.0
        sn.SetFieldOfView(width_mm, width_mm * aspect, max(thickness_mm, 0.5))
        if hasattr(sn, "SetSlabReconstructionEnabled"):
            sn.SetSlabReconstructionEnabled(thickness_mm > 0)
            if thickness_mm > 0:
                sn.SetSlabReconstructionThickness(thickness_mm)
                sn.SetSlabReconstructionType(getattr(vtk, "VTK_IMAGE_SLAB_MEAN", 2))
        sn.UpdateMatrices()
        if jump_axial:
            ras = m[:3, 3]
            red = lm.sliceWidget("Red")
            if red is not None:
                red.mrmlSliceNode().JumpSliceByOffsetting(float(ras[0]), float(ras[1]), float(ras[2]))
        self.update_pano_marker(arc_mm)

    @staticmethod
    def start_placing(className, name):
        node = slicer.mrmlScene.AddNewNodeByClass(className, slicer.mrmlScene.GenerateUniqueName(name))
        node.CreateDefaultDisplayNodes()
        selectionNode = slicer.app.applicationLogic().GetSelectionNode()
        selectionNode.SetReferenceActivePlaceNodeClassName(className)
        selectionNode.SetActivePlaceNodeID(node.GetID())
        interactionNode = slicer.app.applicationLogic().GetInteractionNode()
        interactionNode.SetPlaceModePersistence(0)
        interactionNode.SetCurrentInteractionMode(interactionNode.Place)
        return node

    @staticmethod
    def last_point_ras(markupsNode):
        n = markupsNode.GetNumberOfControlPoints() if markupsNode else 0
        if n == 0:
            return None
        p = [0.0, 0.0, 0.0]
        markupsNode.GetNthControlPointPositionWorld(n - 1, p)
        return np.array(p)

    def nearest_canal(self, markupsNode):
        """(distance mm, point LPS, canal LPS) for the last control point of a markups node."""
        if self.labels is None or self.geometry is None:
            raise ValueError("No segmentation with a mandibular canal loaded.")
        ras = self.last_point_ras(markupsNode)
        if ras is None:
            raise ValueError("The markups node has no points.")
        lps = self.ras_to_patient_lps(ras)
        d, q = self.nearest_label_distance(self.labels, self.geometry, lps, CANAL)
        if d is None:
            raise ValueError("The segmentation has no mandibular canal voxels.")
        line = self._get_or_add("vtkMRMLMarkupsLineNode", CANAL_LINE_NODE)
        slicer.util.updateMarkupsControlPointsFromArray(line, np.vstack([lps_to_ras(lps), lps_to_ras(q)]))
        line.SetLocked(True)
        if line.GetDisplayNode():
            line.GetDisplayNode().SetSelectedColor(1.0, 0.3, 0.3)
        return d, lps, q


# --------------------------------------------------------------------------- widget


class ImplantPlannerViewerWidget(ScriptedLoadableModuleWidget):
    def setup(self):
        super().setup()
        import ctk

        self.logic = ImplantPlannerViewerLogic()
        self._lastMarkup = None

        # Inputs
        box = ctk.ctkCollapsibleButton()
        box.text = "Inputs"
        form = qt.QFormLayout(box)
        self.layout.addWidget(box)

        self.volumeSelector = slicer.qMRMLNodeComboBox()
        self.volumeSelector.nodeTypes = ["vtkMRMLScalarVolumeNode"]
        self.volumeSelector.showChildNodeTypes = False  # no label maps
        self.volumeSelector.selectNodeUponCreation = True
        self.volumeSelector.addEnabled = False
        self.volumeSelector.removeEnabled = False
        self.volumeSelector.noneEnabled = False
        self.volumeSelector.setMRMLScene(slicer.mrmlScene)
        form.addRow("CBCT volume:", self.volumeSelector)

        self.segSelector = slicer.qMRMLNodeComboBox()
        self.segSelector.nodeTypes = ["vtkMRMLSegmentationNode"]
        self.segSelector.addEnabled = False
        self.segSelector.removeEnabled = False
        self.segSelector.noneEnabled = True
        self.segSelector.setMRMLScene(slicer.mrmlScene)
        form.addRow("Segmentation (optional):", self.segSelector)

        self.jawCombo = qt.QComboBox()
        self.jawCombo.addItems(["lower", "upper"])
        form.addRow("Jaw:", self.jawCombo)

        self.detectButton = qt.QPushButton("Detect arch")
        self.detectButton.connect("clicked(bool)", self.onDetect)
        form.addRow(self.detectButton)

        self.mprButton = qt.QPushButton("Show MPR (Four-Up)")
        self.mprButton.connect("clicked(bool)", self.onMPR)
        form.addRow(self.mprButton)

        # Panoramic
        box = ctk.ctkCollapsibleButton()
        box.text = "Panoramic"
        form = qt.QFormLayout(box)
        self.layout.addWidget(box)

        self.slabSpin = qt.QDoubleSpinBox()
        self.slabSpin.setRange(0.0, 40.0)
        self.slabSpin.setSingleStep(1.0)
        self.slabSpin.value = 10.0
        self.slabSpin.suffix = " mm"
        form.addRow("Slab thickness:", self.slabSpin)

        self.modeCombo = qt.QComboBox()
        self.modeCombo.addItems(["mean", "mip"])
        form.addRow("Slab mode:", self.modeCombo)

        self.pixelSpin = qt.QDoubleSpinBox()
        self.pixelSpin.setRange(0.1, 1.0)
        self.pixelSpin.setSingleStep(0.05)
        self.pixelSpin.value = 0.25
        self.pixelSpin.suffix = " mm"
        form.addRow("Pixel size:", self.pixelSpin)

        self.panoButton = qt.QPushButton("Compute panoramic")
        self.panoButton.connect("clicked(bool)", self.onPanoramic)
        form.addRow(self.panoButton)

        # Cross-section
        box = ctk.ctkCollapsibleButton()
        box.text = "Cross-section"
        form = qt.QFormLayout(box)
        self.layout.addWidget(box)

        self.arcSlider = ctk.ctkSliderWidget()
        self.arcSlider.decimals = 1
        self.arcSlider.singleStep = 0.5
        self.arcSlider.pageStep = 5.0
        self.arcSlider.minimum = 0.0
        self.arcSlider.maximum = 100.0
        self.arcSlider.value = 0.0
        self.arcSlider.suffix = " mm"
        self.arcSlider.enabled = False
        self.arcSlider.connect("valueChanged(double)", self.onCrossSection)
        form.addRow("Position along arch:", self.arcSlider)

        self.widthSpin = qt.QDoubleSpinBox()
        self.widthSpin.setRange(10.0, 120.0)
        self.widthSpin.value = 40.0
        self.widthSpin.suffix = " mm"
        self.widthSpin.connect("valueChanged(double)", self.onCrossSection)
        form.addRow("Field width:", self.widthSpin)

        self.thickSpin = qt.QDoubleSpinBox()
        self.thickSpin.setRange(0.0, 10.0)
        self.thickSpin.setSingleStep(0.5)
        self.thickSpin.value = 0.0
        self.thickSpin.suffix = " mm"
        self.thickSpin.connect("valueChanged(double)", self.onCrossSection)
        form.addRow("Slab thickness:", self.thickSpin)

        # Measurements
        box = ctk.ctkCollapsibleButton()
        box.text = "Measure"
        lay = qt.QVBoxLayout(box)
        self.layout.addWidget(box)
        row = qt.QHBoxLayout()
        self.distButton = qt.QPushButton("Distance")
        self.distButton.toolTip = "Place a line: two clicks. Length is shown in mm."
        self.distButton.connect("clicked(bool)", self.onDistance)
        row.addWidget(self.distButton)
        self.angleButton = qt.QPushButton("Angle")
        self.angleButton.toolTip = "Place an angle: three clicks."
        self.angleButton.connect("clicked(bool)", self.onAngle)
        row.addWidget(self.angleButton)
        self.canalButton = qt.QPushButton("Nearest canal distance")
        self.canalButton.toolTip = "Distance from the last placed point to the nearest mandibular canal voxel."
        self.canalButton.connect("clicked(bool)", self.onNearestCanal)
        row.addWidget(self.canalButton)
        lay.addLayout(row)

        self.pointSelector = slicer.qMRMLNodeComboBox()
        self.pointSelector.nodeTypes = ["vtkMRMLMarkupsFiducialNode", "vtkMRMLMarkupsLineNode",
                                        "vtkMRMLMarkupsAngleNode"]
        self.pointSelector.noneEnabled = True
        self.pointSelector.addEnabled = False
        self.pointSelector.removeEnabled = False
        self.pointSelector.setMRMLScene(slicer.mrmlScene)
        self.pointSelector.toolTip = "Markups whose last point is used for the canal distance."
        form2 = qt.QFormLayout()
        form2.addRow("Point from:", self.pointSelector)
        lay.addLayout(form2)

        self.statusLabel = qt.QLabel("Choose a CBCT and press Detect arch.")
        self.statusLabel.wordWrap = True
        self.statusLabel.setTextInteractionFlags(qt.Qt.TextSelectableByMouse)
        self.layout.addWidget(self.statusLabel)
        self.layout.addStretch(1)

    # ---------------- helpers -----------------

    def status(self, text):
        self.statusLabel.text = text
        slicer.app.processEvents()

    def _prepare(self):
        volumeNode = self.volumeSelector.currentNode()
        if volumeNode is None:
            slicer.util.errorDisplay("Choose a CBCT volume first.")
            return None
        segNode = self.segSelector.currentNode()
        self.logic.load_volume(volumeNode)
        self.logic.labels = ImplantPlannerViewerLogic.labels_from_segmentation(segNode, volumeNode)
        return volumeNode

    # ---------------- slots -----------------

    def onDetect(self):
        with slicer.util.tryWithErrorDisplay("Arch detection failed.", waitCursor=True):
            volumeNode = self._prepare()
            if volumeNode is None:
                return
            self.status("Detecting arch...")
            try:
                curve, facts = self.logic.detect(self.logic.labels, self.logic.geometry,
                                                 self.jawCombo.currentText, self.logic.volume)
            except ArchDetectionError as e:
                self.status(f"Arch not found: {e}")
                return
            self.logic.curve = curve
            self.logic.pano = None
            self.logic.show_arch(curve)
            wasBlocked = self.arcSlider.blockSignals(True)
            self.arcSlider.maximum = float(np.floor(curve.length_mm * 2) / 2)
            self.arcSlider.value = round(curve.length_mm) / 2.0  # arch middle, multiple of 0.5 mm
            self.arcSlider.blockSignals(wasBlocked)
            self.arcSlider.enabled = True
            lines = [f"{k}: {v}" for k, v in facts.items()]
            lines.append("canal labels: " + ("yes" if self.logic.labels is not None
                                              and np.any(self.logic.labels == CANAL) else "no"))
            self.status("Arch detected.\n" + "\n".join(lines))

    def onMPR(self):
        volumeNode = self.volumeSelector.currentNode()
        if volumeNode is None:
            slicer.util.errorDisplay("Choose a CBCT volume first.")
            return
        ImplantPlannerViewerLogic.show_mpr(volumeNode, self.segSelector.currentNode())

    def onPanoramic(self):
        if self.logic.curve is None:
            slicer.util.errorDisplay("Detect the arch first.")
            return
        with slicer.util.tryWithErrorDisplay("Panoramic failed.", waitCursor=True):
            self.status("Computing panoramic...")
            slab = float(self.slabSpin.value)
            pano = self.logic.compute_panoramic(self.logic.volume, self.logic.geometry, self.logic.curve,
                                                slab_mm=slab, mode=self.modeCombo.currentText,
                                                pixel_mm=float(self.pixelSpin.value))
            self.logic.pano = pano
            canal = None
            if self.logic.labels is not None and np.any(self.logic.labels == CANAL):
                canal = self.logic.compute_canal_projection(self.logic.labels, self.logic.geometry,
                                                            self.logic.curve, pano, slab_mm=max(slab, 1.0))
            panoNode, canalNode = self.logic.make_panoramic_nodes(pano, canal)
            self.logic.show_panoramic_view(self.volumeSelector.currentNode(), panoNode, canalNode)
            ImplantPlannerViewerLogic.show_segmentation_outline(self.segSelector.currentNode())
            self.onCrossSection()
            self.status(f"Panoramic {pano.image.shape[1]} x {pano.image.shape[0]} px at {pano.pixel_mm} mm/px"
                        + (", canal shown in yellow." if canalNode else ", no canal in segmentation."))

    def onCrossSection(self, _value=None):
        if self.logic.curve is None:
            return
        lm = slicer.app.layoutManager()
        if lm.layout != LAYOUT_ID:
            volumeNode = self.volumeSelector.currentNode()
            panoNode = slicer.mrmlScene.GetFirstNodeByName(PANO_NODE)
            if panoNode is not None and self.logic.pano is not None:
                canalNode = slicer.mrmlScene.GetFirstNodeByName(PANO_CANAL_NODE)
                self.logic.show_panoramic_view(volumeNode, panoNode, canalNode)
            else:
                self.logic.apply_custom_layout()
                if volumeNode is not None:
                    for name in ("Red", "Green"):
                        comp = lm.sliceWidget(name).sliceLogic().GetSliceCompositeNode()
                        comp.SetBackgroundVolumeID(volumeNode.GetID())
        self.logic.set_cross_section(float(self.arcSlider.value), float(self.widthSpin.value),
                                     float(self.thickSpin.value))

    def onDistance(self):
        self._lastMarkup = self.logic.start_placing("vtkMRMLMarkupsLineNode", "Distance")
        self.pointSelector.setCurrentNode(self._lastMarkup)

    def onAngle(self):
        self._lastMarkup = self.logic.start_placing("vtkMRMLMarkupsAngleNode", "Angle")
        self.pointSelector.setCurrentNode(self._lastMarkup)

    def onNearestCanal(self):
        node = self.pointSelector.currentNode() or self._lastMarkup
        if node is None:
            slicer.util.errorDisplay("Place a point, line or angle first.")
            return
        with slicer.util.tryWithErrorDisplay("Canal distance failed.", waitCursor=True):
            if self.logic.geometry is None or self.logic.labels is None:
                if self._prepare() is None:
                    return
            d, lps, q = self.logic.nearest_canal(node)
            self.status(f"Nearest mandibular canal: {d:.1f} mm from the last point of '{node.GetName()}' "
                        f"(point LPS {np.round(lps, 1).tolist()}, canal LPS {np.round(q, 1).tolist()}).")


# --------------------------------------------------------------------------- test


class ImplantPlannerViewerTest(ScriptedLoadableModuleTest):
    def setUp(self):
        slicer.mrmlScene.Clear()

    def runTest(self):
        self.setUp()
        self.test_synthetic_arch()

    @staticmethod
    def _synthetic():
        """U-shaped bright arch (opening posterior) in a 60 x 60 x 20 mm volume, plus a canal tube."""
        shape = (40, 120, 120)  # k, j, i
        vol = np.zeros(shape, dtype=np.int16)
        labels = np.zeros(shape, dtype=np.uint8)
        ijkToRAS = np.diag([0.5, 0.5, 0.5, 1.0])
        return vol, labels, ijkToRAS

    def test_synthetic_arch(self):
        self.delayDisplay("Building synthetic CBCT")
        vol, labels, ijkToRAS = self._synthetic()
        node = slicer.util.addVolumeFromArray(vol, ijkToRAS=ijkToRAS, name="SyntheticCBCT")
        geometry = VolumeGeometry.from_slicer_volume(node)
        k, j, i = np.indices(vol.shape)
        lps = geometry.ijk_to_lps(np.stack([i, j, k], axis=-1).reshape(-1, 3).astype(np.float64)).reshape(
            vol.shape + (3,))
        c = lps.reshape(-1, 3).mean(axis=0)
        dx, dy, dz = lps[..., 0] - c[0], lps[..., 1] - c[1], lps[..., 2] - c[2]
        r = np.hypot(dx, dy)
        anterior = dy <= 0  # LPS: anterior = -y
        arch = anterior & (r >= 18.0) & (r <= 24.0) & (np.abs(dz) <= 5.0)
        vol[arch] = 1000
        labels[arch] = 4  # lower teeth
        canal = anterior & (np.abs(r - 21.0) <= 1.0) & (np.abs(dz + 3.0) <= 1.0)
        labels[canal] = CANAL
        slicer.util.updateVolumeFromArray(node, vol)

        logic = ImplantPlannerViewerLogic()
        logic.load_volume(node)
        self.assertEqual(logic.volume.shape, vol.shape)
        logic.labels = labels

        self.delayDisplay("Detect arch")
        curve, facts = logic.detect(labels, logic.geometry, "lower", logic.volume)
        logic.curve = curve
        # Half circle of radius ~21 mm -> ~66 mm
        self.assertGreater(curve.length_mm, 40.0)
        self.assertLess(curve.length_mm, 90.0)
        self.assertLess(curve.points[0, 0], curve.points[-1, 0])  # patient right (-x LPS) first
        logic.show_arch(curve)

        self.delayDisplay("Panoramic")
        pano = logic.compute_panoramic(logic.volume, logic.geometry, curve, slab_mm=10.0, mode="mean")
        logic.pano = pano
        self.assertEqual(pano.image.ndim, 2)
        self.assertGreater(float(pano.image.max()), 100.0)
        mask = logic.compute_canal_projection(labels, logic.geometry, curve, pano, slab_mm=10.0)
        self.assertTrue(mask.any())
        panoNode, canalNode = logic.make_panoramic_nodes(pano, mask)
        self.assertIsNotNone(canalNode)
        self.assertEqual(slicer.util.arrayFromVolume(panoNode).shape, (1,) + pano.image.shape)
        logic.show_panoramic_view(node, panoNode, canalNode)

        # Pano plane round trip: a point at (row, col) maps back to the reformat's LPS.
        row, col = 40, pano.image.shape[1] // 2
        ras = np.array([-col * pano.pixel_mm, PANO_Y, -row * pano.pixel_mm])
        np.testing.assert_allclose(logic.ras_to_patient_lps(ras), pano.lps[row, col], atol=1e-6)

        self.delayDisplay("Cross-section")
        arc = curve.length_mm / 2
        logic.set_cross_section(arc, 40.0, 0.0)
        m = slicer.util.arrayFromVTKMatrix(
            slicer.app.layoutManager().sliceWidget("Green").mrmlSliceNode().GetSliceToRAS())
        expected = logic.cross_section_slice_to_ras(curve, arc)
        np.testing.assert_allclose(m, expected, atol=1e-6)
        self.assertAlmostEqual(float(np.linalg.det(m[:3, :3])), 1.0, places=6)
        # Compare with the numpy cross-section: its centre column at row "0 mm" is the arch point.
        xs = reformat.cross_section(logic.volume, logic.geometry, curve, arc, width_mm=30.0)
        p, _, _, _ = logic.arch_frame(curve, arc)
        centre = xs.lps[int(round(20.0 / xs.pixel_mm)), xs.lps.shape[1] // 2]
        np.testing.assert_allclose(centre, p, atol=1e-6)

        self.delayDisplay("Nearest canal")
        d, q = logic.nearest_label_distance(labels, logic.geometry, p, CANAL)
        self.assertIsNotNone(d)
        self.assertLess(d, 6.0)
        fid = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLMarkupsFiducialNode", "P")
        slicer.util.updateMarkupsControlPointsFromArray(fid, lps_to_ras(p)[None, :])
        d2, _, _ = logic.nearest_canal(fid)
        self.assertAlmostEqual(d, d2, places=6)
        self.delayDisplay("Test passed")
