"""Independent check of a CBCT DICOM folder before anything is measured on it.

The geometry is recomputed here from the raw DICOM tags, separately from
Slicer's own loader, so that the two can be compared after loading. Any
disagreement means a measurement could be wrong, and the pipeline stops.
"""

from __future__ import annotations

import hashlib
import os
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .report import CheckReport

# Tolerances in millimetres.
SPACING_TOLERANCE_MM = 0.01
ORIENTATION_TOLERANCE = 1e-4
# Typical dental CBCT voxels are 0.075 to 0.4 mm.
PLAUSIBLE_VOXEL_MM = (0.05, 1.0)
MIN_FIELD_OF_VIEW_MM = 30.0


@dataclass(frozen=True)
class _Slice:
    path: str
    position: tuple[float, float, float]
    orientation: tuple[float, ...]
    pixel_spacing: tuple[float, float] | None
    rows: int
    columns: int
    sop_uid: str
    patient_id: str
    instance_number: int


def _read_header(path: str):
    import pydicom

    try:
        return pydicom.dcmread(path, stop_before_pixels=True, force=False)
    except Exception:  # not DICOM, or unreadable
        return None


def _floats(value) -> tuple[float, ...] | None:
    if value is None:
        return None
    try:
        return tuple(float(v) for v in value)
    except (TypeError, ValueError):
        return None


def find_series(folder: str | os.PathLike) -> dict[str, list[str]]:
    """Return {SeriesInstanceUID: [file paths]} for every DICOM image file in a folder tree."""
    series: dict[str, list[str]] = defaultdict(list)
    for root, _dirs, files in os.walk(folder):
        for name in sorted(files):
            path = os.path.join(root, name)
            ds = _read_header(path)
            if ds is None or "SeriesInstanceUID" not in ds or "Rows" not in ds:
                continue
            series[str(ds.SeriesInstanceUID)].append(path)
    return dict(series)


def pick_cbct_series(series: dict[str, list[str]]) -> str | None:
    """The CBCT is the series with the most image files; ties broken by UID for determinism."""
    if not series:
        return None
    return sorted(series.items(), key=lambda kv: (-len(kv[1]), kv[0]))[0][0]


def check_cbct_folder(folder: str | os.PathLike) -> CheckReport:
    report = CheckReport(subject="CBCT (DICOM)")
    folder = Path(folder)
    if not folder.is_dir():
        report.error("folder-missing", f"Folder not found: {folder}")
        return report

    series = find_series(folder)
    uid = pick_cbct_series(series)
    if uid is None:
        report.error("no-dicom", "No DICOM images found in the folder.")
        return report
    if len(series) > 1:
        report.info(
            "extra-series",
            f"{len(series)} image series found; using the largest ({len(series[uid])} files). "
            "The others are ignored.",
        )
    report.facts["series_instance_uid"] = uid
    return check_cbct_series(series[uid], report)


def check_cbct_series(paths: list[str], report: CheckReport | None = None) -> CheckReport:
    import pydicom

    report = report or CheckReport(subject="CBCT (DICOM)")
    headers = [(p, pydicom.dcmread(p, stop_before_pixels=True)) for p in paths]

    if len(headers) == 1 and int(getattr(headers[0][1], "NumberOfFrames", 1) or 1) > 1:
        return _check_multiframe(headers[0][0], report)

    slices: list[_Slice] = []
    for path, ds in headers:
        pos = _floats(getattr(ds, "ImagePositionPatient", None))
        ori = _floats(getattr(ds, "ImageOrientationPatient", None))
        if pos is None or len(pos) != 3 or ori is None or len(ori) != 6:
            report.error(
                "missing-geometry",
                f"{os.path.basename(path)} has no slice position or orientation; "
                "the scan cannot be measured safely.",
            )
            return report
        ps = _floats(getattr(ds, "PixelSpacing", None))
        slices.append(
            _Slice(
                path=path,
                position=pos,  # type: ignore[arg-type]
                orientation=ori,
                pixel_spacing=(ps[0], ps[1]) if ps and len(ps) == 2 else None,
                rows=int(ds.Rows),
                columns=int(ds.Columns),
                sop_uid=str(getattr(ds, "SOPInstanceUID", "")),
                patient_id=str(getattr(ds, "PatientID", "")),
                instance_number=int(getattr(ds, "InstanceNumber", 0) or 0),
            )
        )

    if len(slices) < 2:
        report.error("too-few-slices", "Only one slice found; a CBCT needs a full stack of slices.")
        return report

    # One patient only.
    patients = sorted({s.patient_id for s in slices})
    if len(patients) > 1:
        report.error("mixed-patients", "The series contains more than one patient ID.")

    # Orientation: identical on every slice and orthonormal.
    ori0 = np.array(slices[0].orientation)
    if any(np.max(np.abs(np.array(s.orientation) - ori0)) > ORIENTATION_TOLERANCE for s in slices):
        report.error("orientation-varies", "Slice orientation differs between slices.")
        return report
    row, col = ori0[:3], ori0[3:]
    if (
        abs(np.linalg.norm(row) - 1) > 1e-3
        or abs(np.linalg.norm(col) - 1) > 1e-3
        or abs(float(np.dot(row, col))) > 1e-3
    ):
        report.error("orientation-invalid", "Slice orientation vectors are not perpendicular unit vectors.")
        return report
    normal = np.cross(row, col)

    # In-plane geometry.
    if any(s.pixel_spacing is None for s in slices):
        report.error("pixel-spacing-missing", "Pixel spacing is missing, so distances cannot be measured.")
        return report
    ps0 = slices[0].pixel_spacing
    assert ps0 is not None
    if any(abs(s.pixel_spacing[0] - ps0[0]) > 1e-6 or abs(s.pixel_spacing[1] - ps0[1]) > 1e-6 for s in slices):  # type: ignore[index]
        report.error("pixel-spacing-varies", "Pixel spacing differs between slices.")
        return report
    if any(v <= 0 for v in ps0):
        report.error("pixel-spacing-invalid", "Pixel spacing is zero or negative.")
        return report
    if len({(s.rows, s.columns) for s in slices}) > 1:
        report.error("size-varies", "Slices have different image sizes.")
        return report

    # Through-plane geometry: sort by distance along the slice normal.
    dist = np.array([float(np.dot(normal, s.position)) for s in slices])
    order = np.argsort(dist, kind="stable")
    slices = [slices[i] for i in order]
    dist = dist[order]
    gaps = np.diff(dist)
    if np.any(gaps < SPACING_TOLERANCE_MM):
        report.error("duplicate-slices", "Two or more slices share the same position.")
        return report
    slice_spacing = float(np.median(gaps))
    deviation = float(np.max(np.abs(gaps - slice_spacing)))
    if deviation > SPACING_TOLERANCE_MM:
        missing = int(np.sum(gaps > 1.5 * slice_spacing))
        detail = f" {missing} slice(s) appear to be missing." if missing else ""
        report.error(
            "spacing-uneven",
            f"Slice spacing is uneven (up to {deviation:.3f} mm off).{detail} "
            "Measurements would be distorted.",
        )
        return report

    # In-plane positions must line up (no shear between slices).
    p0 = np.array(slices[0].position)
    for s, d in zip(slices, dist):
        offset = np.array(s.position) - p0
        in_plane = offset - np.dot(offset, normal) * normal
        if np.max(np.abs(in_plane)) > SPACING_TOLERANCE_MM:
            report.error("slices-shifted", "Slices are shifted sideways relative to each other (sheared stack).")
            return report

    # Header consistency: SpacingBetweenSlices / SliceThickness vs measured.
    first = pydicom.dcmread(slices[0].path, stop_before_pixels=True)
    stated = getattr(first, "SpacingBetweenSlices", None)
    if stated is not None and abs(float(stated) - slice_spacing) > SPACING_TOLERANCE_MM:
        report.warn(
            "header-spacing-mismatch",
            f"Header says {float(stated):.3f} mm between slices but positions show {slice_spacing:.3f} mm; "
            "the measured value from positions is used.",
        )

    voxel = (float(ps0[1]), float(ps0[0]), slice_spacing)  # column, row, slice (x, y, z)
    shape = (slices[0].columns, slices[0].rows, len(slices))
    extent = tuple(v * n for v, n in zip(voxel, shape))
    _sanity_checks(report, voxel, extent, first)

    report.facts.update(
        {
            "voxel_size_mm": [round(v, 6) for v in voxel],
            "dimensions": list(shape),
            "extent_mm": [round(e, 3) for e in extent],
            "slice_count": len(slices),
            "orientation": [round(v, 6) for v in ori0.tolist()],
            "modality": str(getattr(first, "Modality", "")),
            "manufacturer": str(getattr(first, "Manufacturer", "")),
            "model": str(getattr(first, "ManufacturerModelName", "")),
            "fingerprint_sha256": _fingerprint([s.path for s in slices]),
            "sorted_files": [s.path for s in slices],
        }
    )
    report.info(
        "geometry-ok",
        f"{len(slices)} slices, voxel {voxel[0]:.3f} x {voxel[1]:.3f} x {voxel[2]:.3f} mm, "
        f"field of view {extent[0]:.0f} x {extent[1]:.0f} x {extent[2]:.0f} mm.",
    )
    return report


def _check_multiframe(path: str, report: CheckReport) -> CheckReport:
    """Enhanced (single-file, multi-frame) CBCT: geometry from the functional groups."""
    import pydicom

    ds = pydicom.dcmread(path, stop_before_pixels=True)
    try:
        shared = ds.SharedFunctionalGroupsSequence[0]
        frames = ds.PerFrameFunctionalGroupsSequence
        measures = shared.PixelMeasuresSequence[0]
        ps = _floats(measures.PixelSpacing)
        ori = _floats(shared.PlaneOrientationSequence[0].ImageOrientationPatient)
        positions = [
            _floats(f.PlanePositionSequence[0].ImagePositionPatient) for f in frames
        ]
    except (AttributeError, IndexError, KeyError):
        report.error("multiframe-geometry", "Multi-frame file without readable slice geometry.")
        return report
    if not ps or not ori or any(p is None for p in positions):
        report.error("multiframe-geometry", "Multi-frame file without readable slice geometry.")
        return report
    normal = np.cross(np.array(ori[:3]), np.array(ori[3:]))
    dist = np.sort(np.array([float(np.dot(normal, p)) for p in positions]))
    gaps = np.diff(dist)
    if len(gaps) == 0 or np.any(gaps < SPACING_TOLERANCE_MM):
        report.error("duplicate-slices", "Frames are missing or share the same position.")
        return report
    spacing = float(np.median(gaps))
    if float(np.max(np.abs(gaps - spacing))) > SPACING_TOLERANCE_MM:
        report.error("spacing-uneven", "Frame spacing is uneven; measurements would be distorted.")
        return report
    voxel = (float(ps[1]), float(ps[0]), spacing)
    shape = (int(ds.Columns), int(ds.Rows), len(positions))
    extent = tuple(v * n for v, n in zip(voxel, shape))
    _sanity_checks(report, voxel, extent, ds)
    report.facts.update(
        {
            "voxel_size_mm": [round(v, 6) for v in voxel],
            "dimensions": list(shape),
            "extent_mm": [round(e, 3) for e in extent],
            "slice_count": len(positions),
            "multiframe": True,
            "fingerprint_sha256": _fingerprint([path]),
            "sorted_files": [path],
        }
    )
    report.info("geometry-ok", f"Multi-frame CBCT, voxel {voxel[0]:.3f} x {voxel[1]:.3f} x {voxel[2]:.3f} mm.")
    return report


def _sanity_checks(report: CheckReport, voxel, extent, ds) -> None:
    lo, hi = PLAUSIBLE_VOXEL_MM
    if any(v < lo or v > hi for v in voxel):
        report.warn(
            "voxel-unusual",
            f"Voxel size {voxel[0]:.3f} x {voxel[1]:.3f} x {voxel[2]:.3f} mm is outside the usual "
            f"dental CBCT range ({lo}-{hi} mm). Check the export settings.",
        )
    if max(voxel) / min(voxel) > 1.5:
        report.warn("voxel-anisotropic", "Voxels are not cube-shaped; cross-sections will look stretched.")
    if min(extent) < MIN_FIELD_OF_VIEW_MM:
        report.warn("small-fov", f"Field of view is small ({min(extent):.0f} mm in one direction).")
    modality = str(getattr(ds, "Modality", ""))
    if modality and modality not in ("CT",):
        report.warn("modality", f"Modality is '{modality}', not CT.")
    # CBCT grey values are not true Hounsfield units.
    report.info(
        "density-relative",
        "CBCT grey values are not calibrated Hounsfield units; bone density will be reported "
        "as relative values only.",
    )


def _fingerprint(paths: list[str]) -> str:
    """SHA-256 over the raw file bytes in sorted-slice order: same scan, same fingerprint."""
    h = hashlib.sha256()
    for p in paths:
        with open(p, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
    return h.hexdigest()


def compare_with_loaded_volume(report: CheckReport, spacing_xyz, dimensions_xyz) -> CheckReport:
    """Cross-check Slicer's loaded volume against the geometry computed here."""
    out = CheckReport(subject="CBCT loader cross-check")
    expected = report.facts.get("voxel_size_mm")
    dims = report.facts.get("dimensions")
    if not expected or not dims:
        out.error("no-reference", "No reference geometry to compare against.")
        return out
    if sorted(int(d) for d in dimensions_xyz) != sorted(int(d) for d in dims):
        out.error(
            "dimensions-differ",
            f"Loaded volume is {tuple(dimensions_xyz)} voxels but the DICOM check found {tuple(dims)}.",
        )
    diff = max(abs(a - b) for a, b in zip(sorted(spacing_xyz), sorted(expected)))
    if diff > SPACING_TOLERANCE_MM:
        out.error(
            "spacing-differs",
            f"Loaded voxel size {tuple(round(s, 4) for s in spacing_xyz)} mm differs from the DICOM "
            f"check {tuple(expected)} mm.",
        )
    if out.ok:
        out.info("loader-agrees", "Slicer's loaded volume matches the independent DICOM geometry check.")
    return out
