"""Check a 2D X-ray (panoramic or periapical) and decide whether it can be measured.

A 2D X-ray is only measurable when its pixel size is known. DICOM files may
carry it; PNG/JPEG/TIFF never do, so measurements stay disabled until the user
marks a known length (for example an implant of known size) on the image.
"""

from __future__ import annotations

import hashlib
import os
import struct
from pathlib import Path

from .report import CheckReport

RASTER_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}


def check_xray(path: str | os.PathLike) -> CheckReport:
    report = CheckReport(subject="2D X-ray")
    path = Path(path)
    if not path.is_file():
        report.error("file-missing", f"File not found: {path}")
        return report

    report.facts["fingerprint_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    if path.suffix.lower() in RASTER_EXTENSIONS:
        size = _raster_size(path)
        if size:
            report.facts["dimensions"] = list(size)
        report.facts["calibrated"] = False
        report.warn(
            "uncalibrated",
            "This image has no pixel size. Measurements stay disabled until you mark a known length on it.",
        )
        return report
    return _check_dicom_xray(path, report)


def _check_dicom_xray(path: Path, report: CheckReport) -> CheckReport:
    import pydicom

    try:
        ds = pydicom.dcmread(str(path), stop_before_pixels=True)
    except Exception:
        report.error("unreadable", "Not a readable DICOM or image file.")
        return report

    report.facts["modality"] = str(getattr(ds, "Modality", ""))
    report.facts["dimensions"] = [int(getattr(ds, "Columns", 0)), int(getattr(ds, "Rows", 0))]

    pixel_spacing = getattr(ds, "PixelSpacing", None)
    imager_spacing = getattr(ds, "ImagerPixelSpacing", None)
    magnification = getattr(ds, "EstimatedRadiographicMagnificationFactor", None)

    if pixel_spacing is not None:
        spacing = [float(v) for v in pixel_spacing]
        report.facts.update({"pixel_spacing_mm": spacing, "calibrated": True})
        report.info("calibrated", f"Pixel size {spacing[0]:.4f} x {spacing[1]:.4f} mm, corrected at the patient.")
    elif imager_spacing is not None:
        spacing = [float(v) for v in imager_spacing]
        if magnification:
            m = float(magnification)
            spacing = [s / m for s in spacing]
            report.facts.update({"pixel_spacing_mm": spacing, "calibrated": True})
            report.warn(
                "magnification-estimated",
                f"Pixel size corrected by the scanner's estimated magnification ({m:.2f}). "
                "Panoramic magnification varies across the image; treat lengths as approximate.",
            )
        else:
            report.facts.update({"pixel_spacing_mm": spacing, "calibrated": False})
            report.warn(
                "magnification-unknown",
                "Pixel size is at the detector, not the patient, so lengths would be magnified. "
                "Mark a known length to calibrate.",
            )
    else:
        report.facts["calibrated"] = False
        report.warn("uncalibrated", "No pixel size in the file. Mark a known length to calibrate.")
    return report


def _raster_size(path: Path) -> tuple[int, int] | None:
    """Width and height from a PNG or JPEG header, without decoding the image."""
    data = path.read_bytes()
    if data[:8] == b"\x89PNG\r\n\x1a\n" and len(data) >= 24:
        w, h = struct.unpack(">II", data[16:24])
        return w, h
    if data[:2] == b"\xff\xd8":
        i = 2
        while i + 9 < len(data):
            if data[i] != 0xFF:
                i += 1
                continue
            marker = data[i + 1]
            if marker in (0xC0, 0xC1, 0xC2):
                h, w = struct.unpack(">HH", data[i + 5 : i + 9])
                return w, h
            (seg_len,) = struct.unpack(">H", data[i + 2 : i + 4])
            i += 2 + seg_len
    return None
