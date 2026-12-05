"""Find the inputs of a case in one dropped folder, and where the planner keeps its files.

Drop a folder holding the CBCT (DICOM files in any sub-folder, or one NIfTI/NRRD/GIPL/MHA
volume), optional intraoral scans (STL) and an optional X-ray (PNG/JPEG/TIFF or a single
DICOM image). ``discover`` sorts them out. The walk is sorted, so the same folder always
gives the same choice; every choice is written down in ``notes``.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path

VOLUME_SUFFIXES = (".nii", ".nii.gz", ".nrrd", ".nhdr", ".gipl", ".gipl.gz", ".mha", ".mhd")
IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")
LABEL_WORDS = re.compile(r"(label|segment|seg\b|seg_|_seg|mask)", re.I)
UPPER_WORDS = re.compile(r"(upper|maxill|oberkiefer|\bok\b|_ok\b|\bmax\b|_max\b|superior)", re.I)
LOWER_WORDS = re.compile(r"(lower|mandib|unterkiefer|\buk\b|_uk\b|\bmand\b|_mand\b|inferior)", re.I)
SKIP_DIRS = {".git", "__pycache__", "models", "plan", "registration", "guide"}
MAX_DEPTH = 5


def planner_home() -> Path:
    """Folder for the AI model, the segmentation cache and settings (~/.implant-planner)."""
    env = os.environ.get("IMPLANT_PLANNER_HOME")
    return Path(env).expanduser() if env else Path.home() / ".implant-planner"


def default_output_for(case_path: str | os.PathLike) -> Path:
    """'<case folder> plan' next to the case, so results sit beside the scan."""
    p = Path(case_path).resolve()
    if p.is_file():
        base = p.name
        for s in VOLUME_SUFFIXES:
            if base.lower().endswith(s):
                base = base[: -len(s)]
                break
        return p.parent / f"{base} plan"
    return p.parent / f"{p.name} plan"


def guess_jaw(path: str | os.PathLike) -> str:
    """'upper', 'lower' or '' from the file name (and its parent folder's name)."""
    p = Path(path)
    text = f"{p.parent.name} {p.stem}".replace("-", "_").replace(" ", "_")
    up, low = bool(UPPER_WORDS.search(text)), bool(LOWER_WORDS.search(text))
    if up and not low:
        return "upper"
    if low and not up:
        return "lower"
    return ""


def _is_dicom(path: Path) -> bool:
    if path.suffix.lower() == ".dcm":
        return True
    if path.suffix:
        return False
    try:
        with open(path, "rb") as f:
            f.seek(128)
            return f.read(4) == b"DICM"
    except OSError:
        return False


def _dicom_modality(path: Path) -> str:
    try:
        import pydicom

        return str(pydicom.dcmread(str(path), stop_before_pixels=True, specific_tags=["Modality"]).get("Modality", ""))
    except Exception:
        return ""


@dataclass
class CaseFiles:
    cbct: str = ""
    labels: str = ""
    scans: list[str] = field(default_factory=list)
    xray: str = ""
    notes: list[str] = field(default_factory=list)


def discover(folder: str | os.PathLike) -> CaseFiles:
    root = Path(folder)
    found = CaseFiles()
    if root.is_file():
        name = root.name.lower()
        if name.endswith(VOLUME_SUFFIXES):
            found.cbct = str(root)
        else:
            found.notes.append(f"{root.name} is not a CBCT volume; give the DICOM folder instead.")
        return found
    if not root.is_dir():
        found.notes.append(f"{root} does not exist.")
        return found

    dicom_dirs: dict[Path, list[Path]] = {}
    volumes, label_vols, scans, images, ignored = [], [], [], [], []
    for dirpath, dirnames, filenames in os.walk(root):
        d = Path(dirpath)
        depth = len(d.relative_to(root).parts)
        if (d / "run_report.json").exists() and d != root:
            dirnames[:] = []  # an earlier output folder
            continue
        dirnames[:] = sorted(n for n in dirnames if n not in SKIP_DIRS and not n.startswith(".")) if depth < MAX_DEPTH else []
        for name in sorted(filenames):
            p = d / name
            low = name.lower()
            if name.startswith("."):
                continue
            if low.endswith(VOLUME_SUFFIXES):
                (label_vols if LABEL_WORDS.search(name) else volumes).append(p)
            elif low.endswith(".stl"):
                scans.append(p)
            elif low.endswith(IMAGE_SUFFIXES):
                images.append(p)
            elif _is_dicom(p):
                dicom_dirs.setdefault(d, []).append(p)
            elif low.endswith((".ply", ".obj", ".dcm.zip", ".zip")):
                ignored.append(p)

    # CBCT: the DICOM folder with the most files (ties: first in sorted order).
    series = sorted(((len(v), k) for k, v in dicom_dirs.items() if len(v) >= 10), key=lambda t: (-t[0], str(t[1])))
    if series:
        found.cbct = str(series[0][1])
        if len(series) > 1:
            found.notes.append(f"Several DICOM series found; using the largest ({series[0][0]} files in "
                               f"{series[0][1].relative_to(root) or '.'}).")
    elif volumes:
        found.cbct = str(volumes[0])
        if len(volumes) > 1:
            found.notes.append(f"Several volume files found; using {volumes[0].name}.")
    if label_vols:
        found.labels = str(label_vols[0])
        found.notes.append(f"Using the existing segmentation {label_vols[0].name} (no AI run needed).")

    found.scans = [str(p) for p in scans]

    # X-ray: an image file, or a single DICOM file that is not part of the CBCT series.
    xrays = list(images)
    for d, files in sorted(dicom_dirs.items(), key=lambda t: str(t[0])):
        if str(d) == found.cbct:
            continue
        if len(files) <= 2:
            xrays.extend(f for f in files if _dicom_modality(f) not in ("CT",))
    if xrays:
        found.xray = str(xrays[0])
        if len(xrays) > 1:
            found.notes.append(f"Several X-rays found; using {xrays[0].name} (one X-ray per run).")
    for p in ignored:
        found.notes.append(f"Ignored {p.name}: only STL scans are read (export the scan as STL).")
    if not found.cbct:
        found.notes.append("No CBCT found: the folder needs DICOM files (any sub-folder) or a NIfTI/NRRD/GIPL volume.")
    return found
