"""Show a 2D X-ray in Slicer next to the CBCT. Slicer only; not tested in CI.

Layout: the CBCT's Red, Yellow and Green slice views stacked on the left, and an
extra slice view named "XRay" on the right showing only the X-ray.
"""

from __future__ import annotations

import numpy as np

XRAY_VIEW = "XRay"
XRAY_LAYOUT_ID = 5601  # any number not used by Slicer's built-in layouts

_LAYOUT_XML = """
<layout type="horizontal" split="true">
 <item>
  <layout type="vertical">
   <item><view class="vtkMRMLSliceNode" singletontag="Red">
    <property name="orientation" action="default">Axial</property>
    <property name="viewlabel" action="default">R</property>
    <property name="viewcolor" action="default">#F34A33</property>
   </view></item>
   <item><view class="vtkMRMLSliceNode" singletontag="Yellow">
    <property name="orientation" action="default">Sagittal</property>
    <property name="viewlabel" action="default">Y</property>
    <property name="viewcolor" action="default">#EDD54C</property>
   </view></item>
   <item><view class="vtkMRMLSliceNode" singletontag="Green">
    <property name="orientation" action="default">Coronal</property>
    <property name="viewlabel" action="default">G</property>
    <property name="viewcolor" action="default">#6EB04B</property>
   </view></item>
  </layout>
 </item>
 <item><view class="vtkMRMLSliceNode" singletontag="XRay">
  <property name="orientation" action="default">Axial</property>
  <property name="viewlabel" action="default">X</property>
  <property name="viewcolor" action="default">#A0A0A0</property>
 </view></item>
</layout>
"""


def show_xray_beside_cbct(xray_image, cbct_volume_node=None):
    """Create a 1-slice volume from an xray_import.XRayImage and show it in its own view.

    Returns the new vtkMRMLScalarVolumeNode.
    """
    import slicer

    # 1. Volume node from the array: Slicer wants [k, j, i] = [slice, row, col].
    arr = np.asarray(xray_image.pixels, dtype=np.float64)[np.newaxis, :, :]
    name = "X-ray (%s)" % xray_image.kind
    node = slicer.util.addVolumeFromArray(arr, name=name)
    if xray_image.pixel_spacing_mm is not None:
        row_mm, col_mm = xray_image.pixel_spacing_mm
        node.SetSpacing(float(col_mm), float(row_mm), 1.0)
    else:
        node.SetSpacing(1.0, 1.0, 1.0)  # pixels, not mm: measurements are disabled
    node.SetAttribute("ImplantPlanner.XRayCalibrated", "1" if xray_image.calibrated else "0")
    node.SetAttribute("ImplantPlanner.XRaySource", xray_image.calibration_source or "")
    # Columns run to screen-right and rows run down in Slicer's axial view when the
    # IJK axes map to -R and -A (i.e. LPS). Without this the image appears mirrored.
    node.SetIJKToRASDirections(-1, 0, 0, 0, -1, 0, 0, 0, 1)
    node.SetOrigin(0.0, 0.0, 0.0)
    display = node.GetDisplayNode()
    if display is None:
        node.CreateDefaultDisplayNodes()
        display = node.GetDisplayNode()
    display.SetAutoWindowLevel(True)

    # 2. Register and switch to the custom layout (safe to call more than once).
    layout_manager = slicer.app.layoutManager()
    layout_node = layout_manager.layoutLogic().GetLayoutNode()
    if not layout_node.IsLayoutDescription(XRAY_LAYOUT_ID):
        layout_node.AddLayoutDescription(XRAY_LAYOUT_ID, _LAYOUT_XML)
    layout_manager.setLayout(XRAY_LAYOUT_ID)
    slicer.app.processEvents()

    # 3. Red/Yellow/Green keep the CBCT; the XRay view shows only the X-ray.
    for view in ("Red", "Yellow", "Green"):
        widget = layout_manager.sliceWidget(view)
        if widget is None:
            continue
        composite = widget.sliceLogic().GetSliceCompositeNode()
        if cbct_volume_node is not None:
            composite.SetBackgroundVolumeID(cbct_volume_node.GetID())
        elif composite.GetBackgroundVolumeID() == node.GetID():
            composite.SetBackgroundVolumeID(None)
    xray_widget = layout_manager.sliceWidget(XRAY_VIEW)
    if xray_widget is not None:
        logic = xray_widget.sliceLogic()
        composite = logic.GetSliceCompositeNode()
        composite.SetBackgroundVolumeID(node.GetID())
        composite.SetForegroundVolumeID(None)
        composite.SetLabelVolumeID(None)
        logic.FitSliceToAll()
        logic.SnapSliceOffsetToIJK()
    return node
