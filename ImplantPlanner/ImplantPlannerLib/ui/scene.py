"""Show a finished run in the 3D Slicer scene. Slicer only; display, no decisions.

Loads the CBCT, the segmentation, the aligned scans, the planned implants and the
guides from the run's output folder (all in DICOM LPS millimetres), and centres the
slice views on an implant when the workspace selects a site.
"""

from __future__ import annotations

from pathlib import Path

COLOURS = {"implant": (0.85, 0.65, 0.20), "scan": (0.55, 0.80, 0.95), "guide": (0.95, 0.95, 0.90)}
TAG = "ImplantPlannerRun"


def _clear_previous(slicer):
    for node in list(slicer.util.getNodesByClass("vtkMRMLDisplayableNode")):
        if node.GetAttribute(TAG):
            slicer.mrmlScene.RemoveNode(node)


def _model(slicer, path: Path, name: str, colour, opacity=1.0):
    node = slicer.util.loadModel(str(path), properties={"coordinateSystem": slicer.vtkMRMLStorageNode.CoordinateSystemLPS})
    node.SetName(name)
    node.SetAttribute(TAG, "1")
    d = node.GetDisplayNode()
    d.SetColor(*colour)
    d.SetOpacity(opacity)
    d.SetSliceIntersectionVisibility(True)
    return node


def show_results(res, inputs) -> None:
    import slicer

    out = Path(inputs.output_folder)
    _clear_previous(slicer)
    cbct = Path(inputs.cbct)
    if cbct.is_dir():
        # load the series through its first file (ITK reads the whole sorted series)
        first = sorted(p for p in cbct.iterdir() if p.is_file())[0]
        volume = slicer.util.loadVolume(str(first), properties={"singleFile": False})
    else:
        volume = slicer.util.loadVolume(str(cbct))
    volume.SetName("CBCT")
    volume.SetAttribute(TAG, "1")
    seg_path = out / "segmentation.nrrd"
    if seg_path.exists():
        seg = slicer.util.loadSegmentation(str(seg_path))
        seg.SetName("Segmentation")
        seg.SetAttribute(TAG, "1")
        seg.SetReferenceImageGeometryParameterFromVolumeNode(volume)
        try:
            from ..pipeline import Pipeline

            Pipeline._name_segments(seg)
        except Exception:
            pass
        seg.CreateClosedSurfaceRepresentation()
    for jaw, path in sorted(res.aligned_scans.items()):
        _model(slicer, Path(path), f"{jaw.capitalize()} scan (aligned)", COLOURS["scan"], 0.6)
    for p in sorted((out / "plan").glob("implant_*.stl")):
        _model(slicer, p, f"Implant {p.stem.split('_')[-1]}", COLOURS["implant"])
    for p in sorted((out / "guide").glob("*/surgical_guide.stl")):
        _model(slicer, p, f"{p.parent.name.capitalize()} guide", COLOURS["guide"], 0.5)
    slicer.util.setSliceViewerLayers(background=volume, fit=True)
    if res.plans:
        focus_point(res.plans[0].platform_lps)


def focus_point(lps) -> None:
    import slicer

    x, y, z = (float(v) for v in lps)
    slicer.modules.markups.logic().JumpSlicesToLocation(-x, -y, z, True)  # LPS -> RAS


def crosshair_lps() -> tuple[float, float, float]:
    import slicer

    r = slicer.util.getNode("Crosshair").GetCrosshairRAS()
    return (-float(r[0]), -float(r[1]), float(r[2]))
