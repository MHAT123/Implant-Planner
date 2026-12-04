"""The DentalSegmentator AI model: find it, download it once, pick the device.

The weights (CC BY 4.0, Dot et al.) come from the DentalSegmentator GitHub release and
are checked against a fixed SHA-256 before use, so every computer runs the same model.
"""

from __future__ import annotations

import hashlib
import importlib.util
import os
import shutil
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path
from typing import Callable

from .casefiles import planner_home
from .friendly import PlannerError

MODEL_URL = ("https://github.com/gaudot/SlicerDentalSegmentator/releases/download/"
             "v1.0.0-alpha/Dataset111_453CT_v100.zip")
MODEL_SHA256 = "779fc3fffb4ee3caa371f7602520c5a254ad8d8618aead98e79d69e9874b7d35"
MODEL_DIRNAME = "Dataset111_453CT"


def _has_checkpoint(folder: Path) -> bool:
    return folder.is_dir() and any(folder.glob("**/fold_0/checkpoint_final.pth"))


def find_model(explicit: str = "") -> str:
    """Path of an installed model folder, or '' if there is none."""
    candidates = [explicit, os.environ.get("IMPLANT_PLANNER_MODEL", ""), str(planner_home() / "models" / MODEL_DIRNAME)]
    for c in candidates:
        if c and _has_checkpoint(Path(c)):
            return str(Path(c))
    return ""


def download_model(log: Callable[[str], None] = print, dest_root: Path | None = None) -> str:
    """Download and unpack the model once (about 230 MB). Returns its folder."""
    dest_root = dest_root or planner_home() / "models"
    target = dest_root / MODEL_DIRNAME
    if _has_checkpoint(target):
        return str(target)
    dest_root.mkdir(parents=True, exist_ok=True)
    log("Downloading the AI segmentation model once (about 230 MB)...")
    with tempfile.TemporaryDirectory(dir=dest_root) as tmp:
        zpath = Path(tmp) / "model.zip"
        h = hashlib.sha256()
        try:
            with urllib.request.urlopen(MODEL_URL, timeout=60) as r, open(zpath, "wb") as f:
                total = int(r.headers.get("Content-Length") or 0)
                done, last = 0, -1
                for chunk in iter(lambda: r.read(1 << 20), b""):
                    f.write(chunk)
                    h.update(chunk)
                    done += len(chunk)
                    pct = int(100 * done / total) if total else -1
                    if pct >= 0 and pct // 10 != last:
                        last = pct // 10
                        log(f"  {pct}%")
        except OSError as exc:
            raise PlannerError(
                "Could not download the AI model (no internet connection, or GitHub is blocked). Connect to the "
                f"internet and run again, or download {MODEL_URL} by hand and unzip it into {dest_root}.") from exc
        if h.hexdigest() != MODEL_SHA256:
            raise PlannerError("The downloaded AI model is damaged or not the expected version (checksum mismatch). "
                               "Run again to download it again.")
        with zipfile.ZipFile(zpath) as z:
            z.extractall(tmp)
        shutil.move(str(Path(tmp) / MODEL_DIRNAME), str(target))
    log(f"AI model ready in {target}.")
    return str(target)


def nnunet_installed() -> bool:
    return importlib.util.find_spec("nnunetv2") is not None


def python_executable() -> str:
    """The Python that has nnU-Net installed (inside Slicer: PythonSlicer)."""
    if "slicer" in sys.modules:
        exe = shutil.which("PythonSlicer")
        if exe:
            return exe
        try:
            import slicer  # noqa: F401

            cand = Path(slicer.app.applicationDirPath()) / ("PythonSlicer.exe" if os.name == "nt" else "PythonSlicer")
            if cand.exists():
                return str(cand)
        except Exception:
            pass
    return sys.executable


def resolve_device(device: str) -> str:
    """'auto' -> 'cuda' with an NVIDIA GPU, else 'cpu'. (Apple 'mps' only when asked: less tested.)"""
    if device != "auto":
        return device
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
    except Exception:
        pass
    return "cpu"
