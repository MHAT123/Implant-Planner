"""Run the intraoral scan alignment inside 3D Slicer and show the result. Slicer only.

The decision logic (and every refusal) lives in registration.py, which is tested
outside Slicer. This file only moves data in and out of the Slicer scene.
"""

from __future__ import annotations

from pathlib import Path

from .models import VolumeGeometry
from .registration import RegistrationResult, register_stl_to_cbct, save_transformed_stl
from .report import dumps


def align_scan(stl_path: str, jaw: str, segmentation_node, volume_node, output_folder: str) -> RegistrationResult:
    """Align one scan to the CBCT. Writes the report always; the aligned STL only if accepted."""
    import slicer

    from .pipeline import Pipeline

    labels = Pipeline._labelmap_array(segmentation_node, volume_node)
    geometry = VolumeGeometry.from_slicer_volume(volume_node)
    result = register_stl_to_cbct(stl_path, labels, geometry, jaw)

    out = Path(output_folder) / "registration"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{jaw}_scan_alignment.json").write_text(dumps(result.report.to_dict()), encoding="utf-8")
    (out / f"{jaw}_scan_alignment.txt").write_text(result.report.to_text() + "\n", encoding="utf-8")

    if result.ok:
        aligned = out / f"{jaw}_scan_aligned_LPS.stl"
        save_transformed_stl(stl_path, aligned, result.matrix)
        model = slicer.util.loadModel(str(aligned), properties={"coordinateSystem": slicer.vtkMRMLStorageNode.CoordinateSystemLPS})
        model.SetName(f"{jaw.capitalize()} scan (aligned)")
        model.GetDisplayNode().SetColor(0.55, 0.80, 0.95)
        model.GetDisplayNode().SetSliceIntersectionVisibility(True)
        model.GetDisplayNode().SetOpacity(0.8)
    return result
