"""Import a 2D X-ray (periapical or panoramic) and calibrate it.

Runs without Slicer (numpy, pydicom, Pillow, SimpleITK only) so it is tested in CI.

Conventions
-----------
* ``XRayImage.pixels`` is a float64 array indexed ``[row, col]``, grey, with bone
  bright (MONOCHROME1 images are inverted to MONOCHROME2).
* Points on the image are given as ``(x, y) = (col, row)`` pixel coordinates,
  the same order as image viewers and Slicer markups use.
* ``pixel_spacing_mm`` is ``(row_spacing, col_spacing)`` in mm at the patient,
  or ``None`` when the image cannot be measured yet.
* Deterministic: no randomness, float64 maths, results depend only on the file.

The decision whether a DICOM pixel size can be trusted is taken by
``xray_check.check_xray`` (one place for that rule); this module only reads its
facts and adds the pixels.

Kind guess (``"periapical" | "panoramic" | "unknown"``):
1. DICOM Modality ``PX`` (panoramic) -> panoramic; ``IO`` (intra-oral) -> periapical.
2. DICOM ImageType / SeriesDescription / StudyDescription mentioning ``PANO`` -> panoramic.
3. Otherwise by shape: width / height > 1.8 **and** width > 1500 px -> panoramic.
4. Anything else -> unknown (the user says what it is).
"""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import math
import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .report import CheckReport
from .xray_check import RASTER_EXTENSIONS, check_xray

PANORAMIC_MIN_ASPECT = 1.8
PANORAMIC_MIN_WIDTH_PX = 1500

MIN_CALIBRATION_PX = 20.0
MAX_KNOWN_LENGTH_MM = 100.0
PLAUSIBLE_MM_PER_PX = (0.01, 1.0)
DISAGREEMENT_WARN_PERCENT = 5.0


@dataclass
class XRayImage:
    pixels: np.ndarray  # float64 [rows, cols], bone bright
    kind: str  # "periapical" | "panoramic" | "unknown"
    pixel_spacing_mm: tuple[float, float] | None  # (row, col) mm at the patient
    calibration_source: str | None  # "dicom-PixelSpacing", "dicom-ImagerPixelSpacing/magnification", "user-known-length"
    fingerprint_sha256: str
    findings: CheckReport = field(default_factory=lambda: CheckReport(subject="2D X-ray"))
    source_path: str = ""

    @property
    def calibrated(self) -> bool:
        return self.pixel_spacing_mm is not None

    @property
    def shape(self) -> tuple[int, int]:
        return tuple(self.pixels.shape)  # (rows, cols)


# ----------------------------------------------------------------------------- loading
def load_xray(path: str | os.PathLike) -> XRayImage:
    """Read a DICOM or PNG/JPEG/TIFF/BMP X-ray. Raises ValueError with a plain message if it cannot."""
    path = Path(path)
    report = check_xray(path)  # fingerprint + the pixel-size decision
    if not report.ok:
        raise ValueError("; ".join(f.message for f in report.findings) or f"Cannot read {path}")

    if path.suffix.lower() in RASTER_EXTENSIONS:
        pixels, tags = _read_raster(path), {}
        spacing, source = None, None
    else:
        pixels, tags = _read_dicom_pixels(path)
        spacing, source = _spacing_from_report(report, tags)

    report.facts["dimensions"] = [int(pixels.shape[1]), int(pixels.shape[0])]  # (width, height)
    kind = _guess_kind(pixels.shape, tags)
    report.facts["kind"] = kind
    report.info("kind", f"Image type: {kind} ({pixels.shape[1]} x {pixels.shape[0]} px).")
    if kind == "panoramic" and spacing is not None:
        report.warn(
            "panoramic-magnification",
            "Panoramic magnification varies across the image; lengths are approximate away from the centre of the focal trough.",
        )
    return XRayImage(
        pixels=pixels,
        kind=kind,
        pixel_spacing_mm=spacing,
        calibration_source=source,
        fingerprint_sha256=str(report.facts["fingerprint_sha256"]),
        findings=report,
        source_path=str(path),
    )


def _spacing_from_report(report: CheckReport, tags: dict) -> tuple[tuple[float, float] | None, str | None]:
    if not report.facts.get("calibrated"):
        return None, None
    s = report.facts["pixel_spacing_mm"]
    spacing = (float(s[0]), float(s[1]))
    source = "dicom-PixelSpacing" if tags.get("has_pixel_spacing") else "dicom-ImagerPixelSpacing/magnification"
    return spacing, source


def _read_dicom_pixels(path: Path) -> tuple[np.ndarray, dict]:
    import pydicom

    try:
        ds = pydicom.dcmread(str(path))
    except Exception as exc:  # check_xray already read the header, so this is rare
        raise ValueError(f"Not a readable DICOM file: {exc}") from None
    if "PixelData" not in ds:
        raise ValueError("The DICOM file has no image in it.")
    try:
        arr = ds.pixel_array
    except Exception as exc:
        ts = getattr(getattr(ds, "file_meta", None), "TransferSyntaxUID", None)
        name = getattr(ts, "name", str(ts))
        raise ValueError(
            f"The image is compressed ({name}) and cannot be decoded here. "
            f"Export it uncompressed from the X-ray software, or install the matching pydicom plugin. ({exc})"
        ) from None

    frames = int(getattr(ds, "NumberOfFrames", 1) or 1)
    samples = int(getattr(ds, "SamplesPerPixel", 1) or 1)
    if frames > 1:
        raise ValueError(f"The file holds {frames} frames; a single 2D X-ray was expected.")
    pixels = np.asarray(arr, dtype=np.float64)
    if samples > 1:
        # Colour export of a grey X-ray: fixed ITU-R 601 luma weights (deterministic).
        photometric = str(getattr(ds, "PhotometricInterpretation", ""))
        if photometric.startswith("YBR"):
            pixels = pixels[..., 0]
        else:
            pixels = pixels[..., :3] @ np.array([0.299, 0.587, 0.114], dtype=np.float64)
    slope = float(getattr(ds, "RescaleSlope", 1) or 1)
    intercept = float(getattr(ds, "RescaleIntercept", 0) or 0)
    pixels = pixels * slope + intercept
    if str(getattr(ds, "PhotometricInterpretation", "")) == "MONOCHROME1":
        # Bone is dark in MONOCHROME1; mirror the values within their own range.
        pixels = (pixels.max() + pixels.min()) - pixels
    tags = {
        "modality": str(getattr(ds, "Modality", "")).upper(),
        "text": " ".join(
            str(getattr(ds, k, "")) for k in ("ImageType", "SeriesDescription", "StudyDescription", "ProtocolName")
        ).upper(),
        "has_pixel_spacing": getattr(ds, "PixelSpacing", None) is not None,
    }
    return np.ascontiguousarray(pixels, dtype=np.float64), tags


def _read_raster(path: Path) -> np.ndarray:
    from PIL import Image

    try:
        with Image.open(path) as im:
            im.load()
            if getattr(im, "n_frames", 1) > 1:
                im.seek(0)
            mode = im.mode
            if mode in ("I;16", "I;16L", "I;16B", "I;16N", "I", "F"):
                arr = np.array(im)  # keeps 16-bit / 32-bit precision
            elif mode == "L":
                arr = np.array(im)
            else:  # RGB, RGBA, P, LA, 1, CMYK...: Pillow's fixed grey conversion
                arr = np.array(im.convert("L"))
    except Exception as exc:
        raise ValueError(f"Not a readable image file: {exc}") from None
    if arr.ndim != 2:
        raise ValueError("Expected a single grey image.")
    return np.ascontiguousarray(arr, dtype=np.float64)


def _guess_kind(shape: tuple[int, ...], tags: dict) -> str:
    modality = tags.get("modality", "")
    if modality == "PX":
        return "panoramic"
    if modality == "IO":
        return "periapical"
    if "PANO" in tags.get("text", ""):
        return "panoramic"
    rows, cols = int(shape[0]), int(shape[1])
    if rows > 0 and cols / rows > PANORAMIC_MIN_ASPECT and cols > PANORAMIC_MIN_WIDTH_PX:
        return "panoramic"
    return "unknown"


# ----------------------------------------------------------------------------- calibration
def _distance_px(p1, p2) -> tuple[float, float]:
    p1 = np.asarray(p1, dtype=np.float64)
    p2 = np.asarray(p2, dtype=np.float64)
    if p1.shape != (2,) or p2.shape != (2,) or not (np.all(np.isfinite(p1)) and np.all(np.isfinite(p2))):
        raise ValueError("Points must be two finite (x, y) pixel coordinates.")
    d = p2 - p1
    return float(d[0]), float(d[1])  # (dx along columns, dy along rows)


def measure_mm(image: XRayImage, p1_px, p2_px) -> float:
    """Distance between two (x, y) pixel points in mm. Refuses uncalibrated images."""
    if image.pixel_spacing_mm is None:
        raise ValueError("This X-ray is not calibrated. Mark a known length on it before measuring.")
    dx, dy = _distance_px(p1_px, p2_px)
    row_mm, col_mm = image.pixel_spacing_mm
    return float(math.hypot(dx * col_mm, dy * row_mm))


def calibrate_known_length(image: XRayImage, p1_px, p2_px, known_mm: float) -> XRayImage:
    """Return a copy calibrated from a line of known length (isotropic pixel size)."""
    known_mm = float(known_mm)
    if not math.isfinite(known_mm) or known_mm <= 0:
        raise ValueError("The known length must be more than 0 mm.")
    if known_mm > MAX_KNOWN_LENGTH_MM:
        raise ValueError(f"The known length must be at most {MAX_KNOWN_LENGTH_MM:.0f} mm.")
    dx, dy = _distance_px(p1_px, p2_px)
    dist_px = math.hypot(dx, dy)
    if dist_px < MIN_CALIBRATION_PX:
        raise ValueError(
            f"The two points are only {dist_px:.1f} px apart; place them at least {MIN_CALIBRATION_PX:.0f} px apart."
        )
    mm_per_px = known_mm / dist_px
    lo, hi = PLAUSIBLE_MM_PER_PX
    if not lo <= mm_per_px <= hi:
        raise ValueError(
            f"That gives {mm_per_px:.4f} mm per pixel, outside the plausible {lo}-{hi} mm range for a dental X-ray. "
            "Check the points and the known length."
        )

    report = copy.deepcopy(image.findings)
    report.findings = [f for f in report.findings if f.code not in ("uncalibrated", "magnification-unknown")]
    if image.pixel_spacing_mm is not None:
        previous_mm = measure_mm(image, p1_px, p2_px)
        diff = abs(previous_mm - known_mm) / known_mm * 100.0
        report.facts["calibration_disagreement_percent"] = diff
        msg = (
            f"The file's own pixel size ({image.calibration_source}) measures this line as {previous_mm:.2f} mm "
            f"against the known {known_mm:.2f} mm ({diff:.1f}% difference)."
        )
        if diff > DISAGREEMENT_WARN_PERCENT:
            report.warn("calibration-disagrees", msg)
        else:
            report.info("calibration-agrees", msg)
    if image.kind == "panoramic":
        report.warn(
            "panoramic-calibration-local",
            "Magnification varies across a panoramic, so this calibration is only valid near the reference object.",
        )
    report.info(
        "calibrated-known-length",
        f"Calibrated from a {known_mm:.2f} mm reference over {dist_px:.1f} px: {mm_per_px:.4f} mm per pixel.",
    )
    report.facts.update(
        {
            "calibrated": True,
            "pixel_spacing_mm": [mm_per_px, mm_per_px],
            "calibration_reference": {
                "p1_px": [float(v) for v in p1_px],
                "p2_px": [float(v) for v in p2_px],
                "known_mm": known_mm,
            },
        }
    )
    return dataclasses.replace(
        image,
        pixels=image.pixels.copy(),
        pixel_spacing_mm=(mm_per_px, mm_per_px),
        calibration_source="user-known-length",
        findings=report,
    )


# ----------------------------------------------------------------------------- SimpleITK
CALIBRATED_KEY = "ImplantPlanner.calibrated"


def to_sitk(image: XRayImage):
    """2D SimpleITK image (x = column, y = row). Uncalibrated: spacing 1.0 and metadata calibrated=0."""
    import SimpleITK as sitk

    out = sitk.GetImageFromArray(image.pixels)  # float64, size (cols, rows)
    if image.pixel_spacing_mm is None:
        out.SetSpacing((1.0, 1.0))
        out.SetMetaData(CALIBRATED_KEY, "0")
    else:
        row_mm, col_mm = image.pixel_spacing_mm
        out.SetSpacing((float(col_mm), float(row_mm)))
        out.SetMetaData(CALIBRATED_KEY, "1")
    out.SetMetaData("ImplantPlanner.kind", image.kind)
    out.SetMetaData("ImplantPlanner.calibration_source", image.calibration_source or "")
    return out


def fingerprint(path: str | os.PathLike) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
