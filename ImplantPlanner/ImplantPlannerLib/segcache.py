"""Cache of AI segmentations, so a re-run of the same scan skips the slow step.

The key is the SHA-256 of: the CBCT fingerprint (raw bytes of every slice, or of the
volume file), the model fingerprint (its checkpoint and plans files) and every
inference setting (fold, TTA, step size, device). Any change to any of them is a cache
miss. The cached label map is stored with the SHA-256 of its voxels and checked on read;
a damaged entry is ignored and recomputed. Reusing a cached result gives the same voxels
the AI produced the first time, so a re-run is always identical to the first run.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np

CACHE_VERSION = 1


def _sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def model_fingerprint(model_folder: str | os.PathLike, cache_dir: Path | None = None) -> str:
    """SHA-256 over the model's checkpoint(s), plans.json and dataset.json.

    Hashing a 250 MB checkpoint takes about a second; the result is remembered per
    (path, size, modification time) in cache_dir/model_fingerprints.json.
    """
    root = Path(model_folder)
    files = sorted(p for p in root.rglob("*") if p.is_file() and p.name in (
        "checkpoint_final.pth", "plans.json", "dataset.json"))
    if not files:
        return "no-model-files"
    memo_path = cache_dir / "model_fingerprints.json" if cache_dir else None
    memo = {}
    if memo_path and memo_path.exists():
        try:
            memo = json.loads(memo_path.read_text())
        except (OSError, ValueError):
            memo = {}
    h = hashlib.sha256()
    changed = False
    for p in files:
        st = p.stat()
        k = f"{p.resolve()}|{st.st_size}|{st.st_mtime_ns}"
        if k not in memo:
            memo[k] = _sha_file(p)
            changed = True
        h.update(p.relative_to(root).as_posix().encode() + b"\0" + memo[k].encode() + b"\0")
    if memo_path and changed:
        try:
            memo_path.parent.mkdir(parents=True, exist_ok=True)
            memo_path.write_text(json.dumps(memo, indent=1, sort_keys=True))
        except OSError:
            pass
    return h.hexdigest()


def cache_key(cbct_fingerprint: str, model_fp: str, settings: dict) -> str:
    blob = json.dumps({"v": CACHE_VERSION, "cbct": cbct_fingerprint, "model": model_fp, "settings": settings},
                      sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()


def labels_digest(labels: np.ndarray) -> str:
    a = np.ascontiguousarray(labels, dtype=np.uint8)
    h = hashlib.sha256(str(a.shape).encode())
    h.update(a.tobytes())
    return h.hexdigest()


class SegmentationCache:
    def __init__(self, folder: str | os.PathLike):
        self.folder = Path(folder) / "segmentation"

    def _paths(self, key: str) -> tuple[Path, Path]:
        return self.folder / f"{key}.nrrd", self.folder / f"{key}.json"

    def get(self, key: str, reference_image) -> np.ndarray | None:
        import SimpleITK as sitk

        img_p, meta_p = self._paths(key)
        if not (img_p.exists() and meta_p.exists()):
            return None
        try:
            meta = json.loads(meta_p.read_text())
            arr = sitk.GetArrayFromImage(sitk.ReadImage(str(img_p))).astype(np.uint8)
        except Exception:
            return None
        if tuple(arr.shape) != tuple(reference_image.GetSize()[::-1]) or labels_digest(arr) != meta.get("labels_sha256"):
            return None
        return arr

    def put(self, key: str, labels: np.ndarray, reference_image, info: dict) -> None:
        import SimpleITK as sitk

        self.folder.mkdir(parents=True, exist_ok=True)
        img_p, meta_p = self._paths(key)
        img = sitk.GetImageFromArray(np.ascontiguousarray(labels, dtype=np.uint8))
        img.CopyInformation(reference_image)
        tmp = img_p.with_suffix(".tmp.nrrd")
        sitk.WriteImage(img, str(tmp), True)  # compressed: the cache is not an output
        os.replace(tmp, img_p)
        meta_p.write_text(json.dumps(dict(info, labels_sha256=labels_digest(labels)), indent=1, sort_keys=True))
