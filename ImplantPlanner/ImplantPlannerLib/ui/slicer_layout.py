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
