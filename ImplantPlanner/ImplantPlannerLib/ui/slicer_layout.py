"""Clinical mode for 3D Slicer: hide the generic chrome and show a dental view layout.

Only this file touches Slicer's main window. ``enter()`` remembers what it
changed and ``leave()`` puts it back, so Slicer is never left half-styled.

Layout (id 2401):

    +--------------------------------------------+
    |  Panoramic (curved slab)                    |
    +----------------------+---------------------+
    |  Cross-section       |  Axial  |    3D     |
    +----------------------+---------------------+

The panoramic and cross-section views are ordinary slice views named
"Panoramic" and "CrossSection"; the viewer module drives what they show
(through the ``viewer_layout`` / ``focus_site`` hooks). Until it does they
behave as standard Slicer slice views.
"""

from __future__ import annotations

from . import theme as T

LAYOUT_ID = 2401

LAYOUT_XML = """
<layout type="vertical" split="true">
  <item splitSize="450">
    <view class="vtkMRMLSliceNode" singletontag="Panoramic">
      <property name="orientation" action="default">Coronal</property>
      <property name="viewlabel" action="default">PAN</property>
      <property name="viewcolor" action="default">{line}</property>
    </view>
  </item>
  <item splitSize="550">
    <layout type="horizontal" split="true">
      <item splitSize="500">
        <view class="vtkMRMLSliceNode" singletontag="CrossSection">
          <property name="orientation" action="default">Sagittal</property>
          <property name="viewlabel" action="default">X</property>
          <property name="viewcolor" action="default">{line}</property>
        </view>
      </item>
      <item splitSize="300">
        <view class="vtkMRMLSliceNode" singletontag="Red">
          <property name="orientation" action="default">Axial</property>
          <property name="viewlabel" action="default">AX</property>
          <property name="viewcolor" action="default">{line}</property>
        </view>
      </item>
      <item splitSize="300">
        <view class="vtkMRMLViewNode" singletontag="1">
          <property name="viewlabel" action="default">3D</property>
        </view>
      </item>
    </layout>
  </item>
</layout>
""".format(line=T.LINE_STRONG)


def _rgb(hex_value):
    h = hex_value.lstrip("#")
    return tuple(int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4))


class ClinicalMode:
    def __init__(self):
        self._saved = None

    @property
    def active(self):
        return self._saved is not None

    def enter(self):
        import slicer

        if self.active:
            return
        mw = slicer.util.mainWindow()
        lm = slicer.app.layoutManager()
        self._saved = {
            "layout": lm.layout,
            "toolbars": {tb.objectName: tb.visible for tb in slicer.util.findChildren(mw, className="QToolBar")},
            "menubar": mw.menuBar().visible,
            "statusbar": mw.statusBar().visible,
        }
        # Generic chrome off: toolbars, menu, status bar, Python console, data probe,
        # module help and the Slicer logo. Everything stays reachable with leave().
        slicer.util.setToolbarsVisible(False)
        slicer.util.setMenuBarsVisible(False)
        slicer.util.setStatusBarVisible(False)
        slicer.util.setPythonConsoleVisible(False)
        slicer.util.setDataProbeVisible(False)
        slicer.util.setApplicationLogoVisible(False)
        slicer.util.setModuleHelpSectionVisible(False)
        slicer.util.setModulePanelTitleVisible(False)

        lnode = lm.layoutLogic().GetLayoutNode()
        if not lnode.IsLayoutDescription(LAYOUT_ID):
            lnode.AddLayoutDescription(LAYOUT_ID, LAYOUT_XML)
        lm.setLayout(LAYOUT_ID)
        self._style_views(lm)
        link_views()

    def _style_views(self, lm):
        import slicer

        # Flat backgrounds, no gradient; small grey orientation markers; no 3D box or axis labels.
        for i in range(lm.threeDViewCount):
            view = lm.threeDWidget(i).mrmlViewNode()
            view.SetBackgroundColor(*_rgb(T.BG))
            view.SetBackgroundColor2(*_rgb(T.BG))
            view.SetBoxVisible(False)
            view.SetAxisLabelsVisible(False)
            view.SetOrientationMarkerType(slicer.vtkMRMLAbstractViewNode.OrientationMarkerTypeAxes)
            view.SetOrientationMarkerSize(slicer.vtkMRMLAbstractViewNode.OrientationMarkerSizeSmall)
        for name in lm.sliceViewNames():
            node = lm.sliceWidget(name).mrmlSliceNode()
            node.SetOrientationMarkerType(slicer.vtkMRMLAbstractViewNode.OrientationMarkerTypeAxes)
            node.SetOrientationMarkerSize(slicer.vtkMRMLAbstractViewNode.OrientationMarkerSizeSmall)
            node.SetRulerType(slicer.vtkMRMLAbstractViewNode.RulerTypeThin)
            node.SetRulerColor(slicer.vtkMRMLAbstractViewNode.RulerColorWhite)

    def leave(self):
        import slicer

        if not self.active:
            return
        s, self._saved = self._saved, None
        mw = slicer.util.mainWindow()
        for tb in slicer.util.findChildren(mw, className="QToolBar"):
            if tb.objectName in s["toolbars"]:
                tb.visible = s["toolbars"][tb.objectName]
        slicer.util.setMenuBarsVisible(s["menubar"])
        slicer.util.setStatusBarVisible(s["statusbar"])
        slicer.util.setDataProbeVisible(True)
        slicer.util.setApplicationLogoVisible(True)
        slicer.util.setModuleHelpSectionVisible(True)
        slicer.util.setModulePanelTitleVisible(True)
        slicer.app.layoutManager().setLayout(s["layout"])


CLINICAL_MODE = ClinicalMode()


# ----------------------------------------------------------------- navigation --

def link_views():
    """One cursor for every view: slice views are linked, the crosshair is shown,
    and Shift + mouse move (or a click in Slicer's jump mode) moves every slice
    to that point. Scroll still pages through slices in the view under the mouse."""
    import slicer

    crosshair = slicer.mrmlScene.GetFirstNodeByClass("vtkMRMLCrosshairNode")
    if crosshair is not None:
        crosshair.SetCrosshairMode(slicer.vtkMRMLCrosshairNode.ShowSmallBasic)
        crosshair.SetCrosshairBehavior(slicer.vtkMRMLCrosshairNode.CenteredJumpSlice)
        crosshair.SetCrosshairColor(*_rgb(T.ACCENT))
    for node in slicer.util.getNodesByClass("vtkMRMLSliceCompositeNode"):
        node.SetLinkedControl(True)
        node.SetHotLinkedControl(True)
    interaction = slicer.app.applicationLogic().GetInteractionNode()
    interaction.SetCurrentInteractionMode(interaction.ViewTransform)


def jump_to(lps):
    """Centre every slice view and the crosshair on a point given in LPS mm."""
    import slicer

    ras = (-float(lps[0]), -float(lps[1]), float(lps[2]))
    slicer.modules.markups.logic().JumpSlicesToLocation(ras[0], ras[1], ras[2], True)
    crosshair = slicer.mrmlScene.GetFirstNodeByClass("vtkMRMLCrosshairNode")
    if crosshair is not None:
        crosshair.SetCrosshairRAS(*ras)
    lm = slicer.app.layoutManager()
    for i in range(lm.threeDViewCount):
        try:  # turn the 3D view about the site; older Slicer builds lack cameraNode()
            camera = lm.threeDWidget(i).threeDView().cameraNode()
            if camera is not None:
                camera.SetFocalPoint(*ras)
        except AttributeError:
            pass


_TAGS = {"node": None, "observer": None}


def show_site_tags(plan, on_click):
    """Label every planned implant with its FDI number in the views; clicking a
    label selects that site (on_click(fdi)). Replaces earlier tags."""
    import slicer

    node = _TAGS["node"]
    if node is None or slicer.mrmlScene.GetNodeByID(node.GetID()) is None:
        node = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLMarkupsFiducialNode", "Implant sites")
        node.SetHideFromEditors(True)
        node.SetLocked(True)
        d = node.GetDisplayNode()
        d.SetSelectedColor(*_rgb(T.TEXT))
        d.SetColor(*_rgb(T.TEXT))
        d.SetActiveColor(*_rgb(T.ACCENT))
        d.SetGlyphType(slicer.vtkMRMLMarkupsDisplayNode.Circle2D)
        d.SetGlyphScale(1.5)
        d.SetTextScale(3.5)
        d.SetPropertiesLabelVisibility(False)
        _TAGS["node"] = node
    node.RemoveAllControlPoints()
    fdis = []
    for imp in plan:
        x, y, z = imp.platform_lps
        i = node.AddControlPoint(-x, -y, z, str(imp.site_fdi))
        node.SetNthControlPointLocked(i, True)
        fdis.append(imp.site_fdi)
    if _TAGS["observer"] is not None:
        node.RemoveObserver(_TAGS["observer"])

    def clicked(caller, _event):
        i = caller.GetDisplayNode().GetActiveControlPoint()
        if 0 <= i < len(fdis):
            on_click(fdis[i])

    _TAGS["observer"] = node.AddObserver(slicer.vtkMRMLMarkupsNode.PointStartInteractionEvent, clicked)
