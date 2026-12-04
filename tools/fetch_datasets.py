#!/usr/bin/env python3
"""Download open dental test data for the Implant Planner.

Stdlib only (Python 3.10+). Run it on your own machine:

    python tools/fetch_datasets.py --list
    python tools/fetch_datasets.py slicer-cbct-dental-surgery
    python tools/fetch_datasets.py dentex --dest data
    python tools/fetch_datasets.py toothfairy2          # manual: prints instructions, exit 2

Each dataset lands in ``<dest>/<id>/``. Downloads are resumable and skipped when a
file with the right checksum is already present. Archives are extracted with a guard
against absolute paths, ``..`` members and links. Afterwards ``MANIFEST.json`` lists
every file with its SHA-256, and for CBCT datasets ``cases.json`` lists the cases
(image, labels, label map) so a test harness can iterate over them.

Our label values (see ``OUR_LABELS``): 1 maxilla, 2 mandible, 3 upper teeth,
4 lower teeth, 5 mandibular canal.

Manual datasets (registration required): the script prints the steps and the expected
layout and exits with code 2. Once the files are in place, run the same command again:
it then indexes them (MANIFEST.json, cases.json) and exits 0.

See docs/DATASETS.md for licences, citations and what was verified.
"""

from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
import re
import shutil
import sys
import tarfile
import time
import urllib.error
import urllib.request
import zipfile
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Iterable

USER_AGENT = "implant-planner-fetch/1.0"
CHUNK = 1 << 20
RETRIES = 4
TIMEOUT = 60

EXIT_OK = 0
EXIT_ERROR = 1
EXIT_MANUAL = 2

OUR_LABELS = {
    "maxilla": 1,
    "mandible": 2,
    "upper_teeth": 3,
    "lower_teeth": 4,
    "mandibular_canal": 5,
}

SLICER_DATA = "https://github.com/Slicer/SlicerTestingData/releases/download/SHA256/"

IMAGE_EXTS = (".nii.gz", ".nii", ".nrrd", ".nhdr", ".mha", ".mhd", ".gipl.gz", ".gipl")
MESH_EXTS = (".stl", ".obj", ".ply", ".vtp", ".vtk")
XRAY_EXTS = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".dcm")


# --------------------------------------------------------------------------- model


@dataclass(frozen=True)
class RemoteFile:
    """One file to download: where from, where to, and how to check it."""

    url: str
    name: str  # path relative to the dataset's download folder
    size: int | None = None
    algo: str | None = None  # "sha256" or "md5"
    digest: str | None = None


@dataclass
class Dataset:
    id: str
    kind: str  # cbct / ios / xray / model
    access: str  # direct / manual
    licence: str
    size: str
    url: str
    title: str
    tests: str
    citation: str
    # direct datasets: either a fixed file list or a Zenodo record id
    files: list[RemoteFile] = field(default_factory=list)
    zenodo_record: str | None = None
    # glob patterns (on Zenodo file keys) downloaded by default; --all-files lifts it
    default_patterns: list[str] = field(default_factory=lambda: ["*"])
    join_parts: str | None = None  # name of a zip split into .001, .002 ... parts
    manual_steps: list[str] = field(default_factory=list)
    expected_layout: str = ""
    # how to label cases: name -> our value (None = let discovery decide)
    label_map: dict[str, int] | None = None
    label_map_from_dataset_json: bool = False
    note: str = ""


def slicer_file(sha256: str, name: str, size: int) -> RemoteFile:
    return RemoteFile(SLICER_DATA + sha256, name, size, "sha256", sha256)


DATASETS: list[Dataset] = [
    Dataset(
        id="slicer-cbct-dental-surgery",
        kind="cbct",
        access="direct",
        licence="3D Slicer sample data (no licence stated)",
        size="60 MB",
        url="https://github.com/Slicer/SlicerTestingData/releases",
        title="3D Slicer 'CBCTDentalSurgery' sample: pre- and post-operative dental CBCT",
        tests="CBCT loading, orientation and segmentation smoke test (no expert labels)",
        citation="3D Slicer SampleData module, https://github.com/Slicer/Slicer "
        "(Modules/Scripted/SampleData/SampleData.py)",
        files=[
            slicer_file(
                "7bfa16945629c319a439f414cfb7edddd2a97ba97753e12eede3b56a0eb09968",
                "PreDentalSurgery.gipl.gz",
                24774961,
            ),
            slicer_file(
                "4cdc3dc35519bb57daeef4e5df89c00849750e778809e94971d3876f95cc7bbd",
                "PostDentalSurgery.gipl.gz",
                35396040,
            ),
        ],
        note="GIPL, 360x360x330 voxels at 0.5 mm. Hosted on GitHub: usable in CI.",
    ),
    Dataset(
        id="slicer-cbct-head",
        kind="cbct",
        access="direct",
        licence="Donated to 3D Slicer, 'to be used without any restrictions'",
        size="164 MB",
        url="https://github.com/Slicer/SlicerTestingData/releases",
        title="3D Slicer 'CBCTMRHead' sample, CBCT volume only (DZ-CBCT.nrrd)",
        tests="High-resolution (0.25 mm) head CBCT, oblique direction matrix; loader and "
        "segmentation smoke test (no expert labels)",
        citation="3D Slicer SampleData module, https://github.com/Slicer/Slicer",
        files=[
            slicer_file(
                "4ce7aa75278b5a7b757ed0c8d7a6b3caccfc3e2973b020532456dbc8f3def7db",
                "DZ-CBCT.nrrd",
                164112846,
            )
        ],
        note="NRRD, 667x667x433 voxels at ~0.25 mm with a rotated direction matrix.",
    ),
    Dataset(
        id="dentalsegmentator-model",
        kind="model",
        access="direct",
        licence="CC BY 4.0",
        size="230 MB",
        url="https://zenodo.org/records/10829675",
        title="DentalSegmentator nnU-Net v2 weights (Dataset112_DentalSegmentator_v100)",
        tests="Pins the exact model the planner runs (offline installs, reproducible runs). "
        "The training/test scans of the paper are NOT public.",
        citation="Dot G, et al. DentalSegmentator: robust open source deep learning-based "
        "CT and CBCT image segmentation. J Dent. 2024. doi:10.1016/j.jdent.2024.105130",
        zenodo_record="10829675",
        label_map={"1": 1, "2": 2, "3": 3, "4": 4, "5": 5},
        note="Model labels: 1 upper skull (we call it maxilla), 2 mandible, 3 upper teeth, "
        "4 lower teeth, 5 mandibular canal.",
    ),
    Dataset(
        id="toothfairy2",
        kind="cbct",
        access="manual",
        licence="CC BY-NC-SA 4.0",
        size="~ 40 GB (480 CBCT, MHA)",
        url="https://ditto.ing.unimore.it/toothfairy2",
        title="ToothFairy2: multi-structure CBCT segmentation (jaws, canals, sinuses, "
        "teeth in FDI numbering)",
        tests="CBCT segmentation of maxilla, mandible, teeth and inferior alveolar canals "
        "against expert labels",
        citation="Bolelli F, et al. Segmenting Maxillofacial Structures in CBCT Volumes. "
        "CVPR 2025.",
        manual_steps=[
            "Open https://ditto.ing.unimore.it/toothfairy2 and sign up / sign in.",
            "Accept the licence (CC BY-NC-SA 4.0, research use) and download the dataset "
            "archive(s).",
            "Extract them so the nnU-Net folders sit directly in {dest}: "
            "imagesTr/, labelsTr/ and dataset.json.",
            "Run this command again: it checks the layout and writes MANIFEST.json and "
            "cases.json.",
        ],
        expected_layout=(
            "{dest}/\n"
            "  dataset.json            (label names -> values)\n"
            "  imagesTr/<case>_0000.mha\n"
            "  labelsTr/<case>.mha"
        ),
        label_map_from_dataset_json=True,
        note="The site says ToothFairy2 is frozen and recommends ToothFairy3.",
    ),
    Dataset(
        id="toothfairy3",
        kind="cbct",
        access="manual",
        licence="CC BY-NC-SA 4.0 (check site)",
        size="large (CBCT, MHA/NIfTI)",
        url="https://ditto.ing.unimore.it/toothfairy3",
        title="ToothFairy3: CBCT multi-structure segmentation incl. inferior alveolar canals",
        tests="CBCT segmentation of jaws, teeth and canals against expert labels",
        citation="See 'How to cite' on https://ditto.ing.unimore.it/toothfairy3",
        manual_steps=[
            "Open https://ditto.ing.unimore.it/toothfairy3 and sign up / sign in.",
            "Accept the licence and download the dataset archive(s).",
            "Extract them so imagesTr/, labelsTr/ and dataset.json sit directly in {dest}.",
            "Run this command again to index the cases.",
        ],
        expected_layout=(
            "{dest}/\n"
            "  dataset.json\n"
            "  imagesTr/<case>_0000.(mha|nii.gz)\n"
            "  labelsTr/<case>.(mha|nii.gz)"
        ),
        label_map_from_dataset_json=True,
    ),
    Dataset(
        id="toothfairy",
        kind="cbct",
        access="manual",
        licence="CC BY-NC-SA 4.0 (check site)",
        size="~ 15 GB (443 CBCT, NumPy)",
        url="https://ditto.ing.unimore.it/toothfairy",
        title="ToothFairy (2023): inferior alveolar canal in CBCT (dense + sparse labels)",
        tests="Mandibular canal segmentation against dense expert labels",
        citation="Cipriano M, et al. Deep Segmentation of the Mandibular Canal: a New 3D "
        "Annotated Dataset of CBCT Volumes. IEEE Access 2022;10:11500-11510.",
        manual_steps=[
            "Open https://ditto.ing.unimore.it/toothfairy and sign up / sign in.",
            "Download and extract the dataset into {dest}.",
            "Cases with dense labels have data.npy and gt_alpha.npy; the image is a "
            "NumPy array, so convert to NIfTI before use (not done by this script).",
            "Run this command again to write MANIFEST.json and cases.json.",
        ],
        expected_layout=(
            "{dest}/\n"
            "  Dataset/<case>/data.npy\n"
            "  Dataset/<case>/gt_alpha.npy      (dense canal label, value 1)"
        ),
        label_map={"1": OUR_LABELS["mandibular_canal"]},
    ),
    Dataset(
        id="teeth3ds",
        kind="ios",
        access="manual",
        licence="CC BY-NC-ND 4.0",
        size="~ 4 GB (1800 scans, OBJ)",
        url="https://osf.io/xctdy/",
        title="Teeth3DS+ / 3DTeethSeg22: intraoral scans (OBJ) with per-vertex FDI labels",
        tests="Intraoral scan loading (OBJ), unit/scale checks, tooth labels",
        citation="Ben-Hamadou A, et al. Teeth3DS+: An Extended Benchmark for Intraoral 3D "
        "Scans Analysis. arXiv:2210.06094. 3DTeethSeg'22: arXiv:2305.18277.",
        manual_steps=[
            "Open https://osf.io/xctdy/ (the link given by "
            "https://github.com/abenhamadou/3DTeethSeg22_challenge).",
            "Download all six data parts (OSF 'Download as zip' per folder).",
            "Extract and merge them into {dest} so each patient folder holds "
            "<ID>_lower.obj / <ID>_upper.obj and the matching .json labels.",
            "Run this command again to write MANIFEST.json.",
        ],
        expected_layout=(
            "{dest}/\n"
            "  lower/<ID>/<ID>_lower.obj + <ID>_lower.json\n"
            "  upper/<ID>/<ID>_upper.obj + <ID>_upper.json"
        ),
        note="OSF may allow anonymous download, but this was not verified; kept manual.",
    ),
    Dataset(
        id="dentex",
        kind="xray",
        access="direct",
        licence="CC BY 4.0",
        size="150 MB (11.1 GB --all-files)",
        url="https://zenodo.org/records/7812323",
        title="DENTEX 2023: panoramic X-rays with FDI enumeration and diagnosis boxes",
        tests="2D panoramic X-ray import and the 'uncalibrated PNG' safety check",
        citation="Hamamci IE, et al. DENTEX: An Abnormal Tooth Detection with Dental "
        "Enumeration and Diagnosis Benchmark for Panoramic X-rays. arXiv:2305.19112 "
        "(data: doi:10.5281/zenodo.7812323)",
        zenodo_record="7812323",
        default_patterns=["validation_data.zip"],
    ),
    Dataset(
        id="sts-tooth",
        kind="xray",
        access="direct",
        licence="CC BY 4.0",
        size="31.8 GB (15-part zip)",
        url="https://zenodo.org/records/10597292",
        title="STS-Tooth: panoramic X-rays (4000, 900 masks) and CBCT tooth masks",
        tests="X-ray import at scale; CBCT tooth masks (teeth only, no jaws or canal)",
        citation="Wang Y, et al. STS-Tooth: A multi-modal dental dataset for "
        "semi-supervised deep learning image segmentation. "
        "doi:10.5281/zenodo.10597292",
        zenodo_record="10597292",
        join_parts="SD-Tooth.zip",
        note="Split zip parts are byte-concatenated before extraction (unverified that "
        "this works for this archive; 7-Zip can be used instead).",
    ),
    Dataset(
        id="tufts-dental",
        kind="xray",
        access="manual",
        licence="Research use after registration (see site)",
        size="~ 1000 panoramic X-rays",
        url="https://tdd.ece.tufts.edu/",
        title="Tufts Dental Database: panoramic X-rays with expert masks and eye-gaze",
        tests="Panoramic X-ray import, tooth/abnormality masks",
        citation="Panetta K, et al. Tufts Dental Database: A Multimodal Panoramic X-Ray "
        "Dataset for Benchmarking Diagnostic Systems. IEEE JBHI 2022;26(4):1650-1659.",
        manual_steps=[
            "Open https://tdd.ece.tufts.edu/ and request access (registration form).",
            "Download the archive you are sent a link to and extract it into {dest}.",
            "Run this command again to write MANIFEST.json.",
        ],
        expected_layout="{dest}/Radiographs/*.JPG plus the mask folders from the archive",
    ),
]

BY_ID = {d.id: d for d in DATASETS}


# --------------------------------------------------------------------------- helpers


def log(msg: str) -> None:
    print(msg, flush=True)


def human(n: int | None) -> str:
    if n is None:
        return "?"
    size = float(n)
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024:
            return f"{size:.0f} {unit}" if unit == "B" else f"{size:.1f} {unit}"
        size /= 1024
    return f"{size:.1f} TB"


def file_hash(path: Path, algo: str) -> str:
    h = hashlib.new(algo)
    with path.open("rb") as f:
        for block in iter(lambda: f.read(CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def request(url: str, headers: dict[str, str] | None = None) -> urllib.request.Request:
    h = {"User-Agent": USER_AGENT}
    h.update(headers or {})
    return urllib.request.Request(url, headers=h)


def get_json(url: str) -> dict:
    last: Exception | None = None
    for attempt in range(RETRIES):
        try:
            with urllib.request.urlopen(
                request(url, {"Accept": "application/json"}), timeout=TIMEOUT
            ) as r:
                return json.load(r)
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as e:
            last = e
            time.sleep(2**attempt)
    raise RuntimeError(f"could not read {url}: {last}")


def zenodo_files(record: str) -> list[RemoteFile]:
    """List a Zenodo record's files with their checksums, from the REST API."""
    data = get_json(f"https://zenodo.org/api/records/{record}")
    out: list[RemoteFile] = []
    for f in data.get("files", []):
        key = f.get("key") or f.get("filename")
        checksum = f.get("checksum", "")
        algo, _, digest = checksum.partition(":")
        link = (f.get("links") or {}).get("self") or (
            f"https://zenodo.org/api/records/{record}/files/{key}/content"
        )
        out.append(
            RemoteFile(link, key, f.get("size"), algo.lower() or None, digest or None)
        )
    if not out:
        raise RuntimeError(f"Zenodo record {record} lists no files (restricted?)")
    return sorted(out, key=lambda r: r.name)


def safe_relpath(name: str) -> PurePosixPath:
    p = PurePosixPath(name.replace("\\", "/"))
    if p.is_absolute() or ".." in p.parts or (p.parts and ":" in p.parts[0]):
        raise RuntimeError(f"unsafe path in download list: {name!r}")
    return p


# --------------------------------------------------------------------------- download


def verified(path: Path, rf: RemoteFile) -> bool:
    if not path.is_file():
        return False
    if rf.size is not None and path.stat().st_size != rf.size:
        return False
    if rf.algo and rf.digest:
        return file_hash(path, rf.algo) == rf.digest.lower()
    return rf.size is not None  # size match is all we can check


def download(rf: RemoteFile, dest_dir: Path) -> Path:
    """Download with resume (HTTP Range) and verify; skip if already correct."""
    target = dest_dir / Path(*safe_relpath(rf.name).parts)
    target.parent.mkdir(parents=True, exist_ok=True)
    if verified(target, rf):
        log(f"  ok (already present)  {rf.name}")
        return target
    part = target.with_name(target.name + ".part")
    if target.exists():
        target.replace(part)  # wrong or unverifiable: try to resume from it

    for attempt in range(RETRIES):
        have = part.stat().st_size if part.exists() else 0
        if rf.size is not None and have > rf.size:
            part.unlink()
            have = 0
        headers = {"Range": f"bytes={have}-"} if have else {}
        try:
            with urllib.request.urlopen(request(rf.url, headers), timeout=TIMEOUT) as r:
                status = getattr(r, "status", 200)
                mode = "ab" if (have and status == 206) else "wb"
                if mode == "wb":
                    have = 0
                total = rf.size
                done = have
                last_report = time.monotonic()
                with part.open(mode) as f:
                    for block in iter(lambda: r.read(CHUNK), b""):
                        f.write(block)
                        done += len(block)
                        if time.monotonic() - last_report > 5:
                            log(f"    {rf.name}: {human(done)} / {human(total)}")
                            last_report = time.monotonic()
            break
        except urllib.error.HTTPError as e:
            if e.code == 416 and have:  # range not satisfiable: file complete or bad
                break
            if e.code in (401, 403, 404):
                raise RuntimeError(f"{rf.url}: HTTP {e.code}") from e
            log(f"    retry {attempt + 1}/{RETRIES} after HTTP {e.code}")
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            log(f"    retry {attempt + 1}/{RETRIES} after {e}")
        time.sleep(2**attempt)
    else:
        raise RuntimeError(f"download failed after {RETRIES} attempts: {rf.url}")

    part.replace(target)
    if rf.size is not None and target.stat().st_size != rf.size:
        target.replace(part)
        raise RuntimeError(
            f"{rf.name}: size {target.stat().st_size if target.exists() else '?'} "
            f"!= expected {rf.size}; partial kept, rerun to resume"
        )
    if rf.algo and rf.digest:
        got = file_hash(target, rf.algo)
        if got != rf.digest.lower():
            target.unlink()
            raise RuntimeError(
                f"{rf.name}: {rf.algo} mismatch (got {got}, expected {rf.digest}); "
                "deleted, rerun to download again"
            )
        log(f"  ok ({rf.algo} verified)  {rf.name}")
    else:
        log(f"  ok (no checksum published)  {rf.name}")
    return target


# --------------------------------------------------------------------------- extract


def _check_member(name: str, root: Path) -> Path:
    p = PurePosixPath(name.replace("\\", "/"))
    if p.is_absolute() or ".." in p.parts or (p.parts and ":" in p.parts[0]):
        raise RuntimeError(f"refusing unsafe archive member {name!r}")
    out = (root / Path(*p.parts)).resolve() if p.parts else root.resolve()
    if out != root.resolve() and root.resolve() not in out.parents:
        raise RuntimeError(f"refusing archive member outside target {name!r}")
    return out


def extract(archive: Path, into: Path) -> None:
    """Extract zip/tar safely. Marks success with a stamp file so reruns skip it."""
    stamp = into / f".extracted-{archive.name}"
    if stamp.exists():
        log(f"  extracted earlier  {archive.name}")
        return
    into.mkdir(parents=True, exist_ok=True)
    log(f"  extracting {archive.name} -> {into}")
    if zipfile.is_zipfile(archive):
        with zipfile.ZipFile(archive) as z:
            for info in z.infolist():
                out = _check_member(info.filename, into)
                mode = (info.external_attr >> 16) & 0o170000
                if mode == 0o120000:  # symlink
                    raise RuntimeError(f"refusing symlink in archive: {info.filename}")
                if info.is_dir():
                    out.mkdir(parents=True, exist_ok=True)
                    continue
                out.parent.mkdir(parents=True, exist_ok=True)
                with z.open(info) as src, out.open("wb") as dst:
                    shutil.copyfileobj(src, dst, CHUNK)
    elif tarfile.is_tarfile(archive):
        with tarfile.open(archive) as t:
            for m in t.getmembers():
                _check_member(m.name, into)
                if not (m.isfile() or m.isdir()):
                    raise RuntimeError(f"refusing link/device in archive: {m.name}")
            if hasattr(tarfile, "data_filter"):
                t.extractall(into, filter="data")
            else:  # pragma: no cover - Python < 3.10.12
                t.extractall(into)  # members already checked above
    else:
        raise RuntimeError(f"not a zip or tar archive: {archive}")
    stamp.write_text("ok\n")


def is_archive(path: Path) -> bool:
    n = path.name.lower()
    return n.endswith((".zip", ".tar", ".tar.gz", ".tgz", ".tar.bz2", ".tar.xz"))


def join_split_zip(parts: list[Path], out: Path) -> Path:
    if out.exists():
        return out
    log(f"  joining {len(parts)} parts -> {out.name}")
    tmp = out.with_name(out.name + ".part")
    with tmp.open("wb") as dst:
        for p in sorted(parts):
            with p.open("rb") as src:
                shutil.copyfileobj(src, dst, CHUNK)
    tmp.replace(out)
    return out


# --------------------------------------------------------------------------- index


def strip_ext(name: str, exts: Iterable[str]) -> str:
    low = name.lower()
    for e in sorted(exts, key=len, reverse=True):
        if low.endswith(e):
            return name[: -len(e)]
    return name


LABEL_HINT = re.compile(
    r"(?<![a-z])(labels?|seg|segmentation|masks?|gt|annotations?)(?![a-z])", re.I
)


def map_from_label_names(labels: dict[str, object]) -> dict[str, int]:
    """Map dataset label names (nnU-Net dataset.json 'labels') to our values.

    Keyword rules, case-insensitive: lower jaw/mandible -> mandible; upper jaw/maxilla
    -> maxilla; alveolar canal/mandibular canal -> canal; teeth named 'upper'/'lower'
    or numbered in FDI 11-28 / 31-48 -> upper/lower teeth. Anything else (sinus,
    pharynx, crowns, implants, ...) is left out and so maps to background.
    """
    out: dict[str, int] = {}
    for name, value in labels.items():
        if isinstance(value, list):  # region-based nnU-Net labels: skip
            continue
        try:
            v = int(value)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            continue
        n = name.lower()
        ours: int | None = None
        if "canal" in n and ("alveolar" in n or "mandibular" in n):
            ours = OUR_LABELS["mandibular_canal"]
        elif "lower jaw" in n or "mandible" in n:
            ours = OUR_LABELS["mandible"]
        elif "sinus" not in n and ("upper jaw" in n or re.search(r"\bmaxilla\b", n)):
            ours = OUR_LABELS["maxilla"]
        elif any(k in n for k in ("incisor", "canine", "premolar", "molar", "tooth", "teeth")):
            if "upper" in n:
                ours = OUR_LABELS["upper_teeth"]
            elif "lower" in n:
                ours = OUR_LABELS["lower_teeth"]
        if ours is None and v in range(11, 49) and v % 10 in range(1, 9):
            # FDI-numbered tooth with a name the rules above did not catch
            ours = OUR_LABELS["upper_teeth"] if v < 30 else OUR_LABELS["lower_teeth"]
        if ours is not None:
            out[str(v)] = ours
    return dict(sorted(out.items(), key=lambda kv: int(kv[0])))


def discover_cases(root: Path, ds: Dataset, max_cases: int | None) -> list[dict]:
    """Best-effort pairing of CBCT images with label files.

    1. nnU-Net layout: imagesTr|imagesTs/<case>_0000.<ext> with labelsTr|labelsTs/<case>.<ext>.
    2. ToothFairy (2023): <case>/data.npy with <case>/gt_alpha.npy.
    3. Otherwise: every volume file; one whose path contains label/seg/mask/gt is a label
       and is paired with the image whose name matches after removing those words;
       images with no match get "labels": null.
    """
    label_map: dict[str, int] | None = ds.label_map
    if ds.label_map_from_dataset_json:
        dj = next(iter(sorted(root.rglob("dataset.json"))), None)
        if dj is not None:
            try:
                label_map = map_from_label_names(json.loads(dj.read_text()).get("labels", {}))
            except (json.JSONDecodeError, OSError) as e:
                log(f"  warning: could not read {dj}: {e}")

    files = sorted(p for p in root.rglob("*") if p.is_file() and not p.name.startswith("."))
    rel = lambda p: p.relative_to(root).as_posix()  # noqa: E731
    cases: dict[str, dict] = {}

    # 1. nnU-Net
    for img in files:
        if img.parent.name not in ("imagesTr", "imagesTs"):
            continue
        stem = strip_ext(img.name, IMAGE_EXTS)
        if not stem.endswith("_0000"):
            continue
        case = stem[: -len("_0000")]
        lab_dir = img.parent.parent / img.parent.name.replace("images", "labels")
        lab = next(
            (lab_dir / (case + e) for e in IMAGE_EXTS if (lab_dir / (case + e)).is_file()),
            None,
        )
        cases[case] = {"case": case, "image": rel(img), "labels": rel(lab) if lab else None}

    # 2. ToothFairy numpy
    if not cases:
        for img in files:
            if img.name == "data.npy":
                gt = img.parent / "gt_alpha.npy"
                case = img.parent.name
                cases[case] = {
                    "case": case,
                    "image": rel(img),
                    "labels": rel(gt) if gt.is_file() else None,
                }

    # 3. generic
    if not cases:
        vols = [p for p in files if p.name.lower().endswith(IMAGE_EXTS)]
        labels = [p for p in vols if LABEL_HINT.search(rel(p))]
        images = [p for p in vols if p not in labels]
        key = lambda p: re.sub(r"[_\-.]+", "", LABEL_HINT.sub("", strip_ext(p.name, IMAGE_EXTS))).lower()  # noqa: E731
        by_key = {key(p): p for p in labels}
        for img in images:
            case = strip_ext(img.name, IMAGE_EXTS)
            if case in cases:
                case = rel(img)
            lab = by_key.get(key(img))
            cases[case] = {"case": case, "image": rel(img), "labels": rel(lab) if lab else None}

    out = []
    for c in sorted(cases.values(), key=lambda c: c["case"]):
        c["label_map"] = label_map if c["labels"] else None
        out.append(c)
    return out[:max_cases] if max_cases else out


def write_manifest(root: Path, ds: Dataset) -> int:
    entries = []
    for p in sorted(root.rglob("*")):
        if not p.is_file() or p.name in ("MANIFEST.json",) or p.name.endswith(".part"):
            continue
        if p.name.startswith(".extracted-"):
            continue
        entries.append(
            {"path": p.relative_to(root).as_posix(), "size": p.stat().st_size,
             "sha256": file_hash(p, "sha256")}
        )
    manifest = {
        "dataset": ds.id,
        "title": ds.title,
        "source": ds.url,
        "licence": ds.licence,
        "files": entries,
    }
    (root / "MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return len(entries)


def finish(root: Path, ds: Dataset, max_cases: int | None) -> None:
    if ds.kind == "cbct":
        cases = discover_cases(root, ds, max_cases)
        (root / "cases.json").write_text(json.dumps(cases, indent=2) + "\n")
        labelled = sum(1 for c in cases if c["labels"])
        log(f"  cases.json: {len(cases)} cases, {labelled} with labels")
    log("  hashing files for MANIFEST.json ...")
    n = write_manifest(root, ds)
    log(f"  MANIFEST.json: {n} files")


# --------------------------------------------------------------------------- commands


def print_table() -> None:
    cols = ["id", "kind", "access", "licence", "size", "url"]
    rows = [[d.id, d.kind, d.access, d.licence, d.size, d.url] for d in DATASETS]
    widths = [max(len(c), *(len(r[i]) for r in rows)) for i, c in enumerate(cols)]
    widths[3] = min(widths[3], 34)
    fmt = lambda r: "  ".join(  # noqa: E731
        (v if len(v) <= w else v[: w - 1] + "~").ljust(w) for v, w in zip(r, widths)
    )
    log(fmt(cols))
    log(fmt(["-" * w for w in widths]))
    for r in rows:
        log(fmt(r))


def has_user_data(root: Path) -> bool:
    return root.is_dir() and any(
        p.is_file() and p.name not in ("MANIFEST.json", "cases.json") for p in root.rglob("*")
    )


def run_manual(ds: Dataset, root: Path, max_cases: int | None) -> int:
    if has_user_data(root):
        log(f"{ds.id}: found files in {root}; indexing them.")
        finish(root, ds, max_cases)
        return EXIT_OK
    log(f"{ds.id} needs a manual download (registration): {ds.url}")
    log(f"Licence: {ds.licence}\n")
    for i, step in enumerate(ds.manual_steps, 1):
        log(f"  {i}. {step.format(dest=root)}")
    log("\nExpected layout:\n")
    for line in ds.expected_layout.format(dest=root).splitlines():
        log("    " + line)
    if ds.note:
        log(f"\nNote: {ds.note}")
    log(f"\nThen run again: python {Path(sys.argv[0]).as_posix()} {ds.id} "
        f"--dest {root.parent}")
    return EXIT_MANUAL


def run_direct(ds: Dataset, root: Path, max_cases: int | None, all_files: bool) -> int:
    root.mkdir(parents=True, exist_ok=True)
    dl = root / "downloads"
    files = list(ds.files)
    if ds.zenodo_record:
        log(f"  listing Zenodo record {ds.zenodo_record} ...")
        files = zenodo_files(ds.zenodo_record)
        if not all_files:
            files = [
                f for f in files if any(fnmatch.fnmatch(f.name, p) for p in ds.default_patterns)
            ]
    if not files:
        raise RuntimeError("nothing to download (check --all-files / record contents)")
    total = sum(f.size or 0 for f in files)
    log(f"  {len(files)} file(s), {human(total)}")

    got = [download(f, dl) for f in files]

    archives = [p for p in got if is_archive(p)]
    if ds.join_parts:
        parts = [p for p in got if p.name.startswith(ds.join_parts + ".")]
        if parts:
            archives.append(join_split_zip(parts, dl / ds.join_parts))
    for a in archives:
        extract(a, root / "extracted" / strip_ext(a.name, (".zip", ".tar.gz", ".tgz", ".tar")))
    finish(root, ds, max_cases)
    return EXIT_OK


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Download open dental test datasets into <dest>/<id>/.",
        epilog="See docs/DATASETS.md for licences and citations.",
    )
    ap.add_argument("dataset", nargs="?", help="dataset id (see --list)")
    ap.add_argument("--list", action="store_true", help="list datasets and exit")
    ap.add_argument("--dest", default="data", help="destination folder (default: data)")
    ap.add_argument("--max-cases", type=int, default=None,
                    help="only list the first N cases in cases.json")
    ap.add_argument("--all-files", action="store_true",
                    help="download every file of a Zenodo record, not just the default subset")
    args = ap.parse_args(argv)

    if args.list or not args.dataset:
        print_table()
        return EXIT_OK
    ds = BY_ID.get(args.dataset)
    if ds is None:
        log(f"unknown dataset {args.dataset!r}; use --list")
        return EXIT_ERROR
    if args.max_cases is not None and args.max_cases < 1:
        log("--max-cases must be >= 1")
        return EXIT_ERROR
    root = Path(args.dest) / ds.id
    log(f"{ds.id}: {ds.title}\n  licence: {ds.licence}\n  into: {root}")
    try:
        if ds.access == "manual":
            return run_manual(ds, root, args.max_cases)
        return run_direct(ds, root, args.max_cases, args.all_files)
    except (RuntimeError, OSError, zipfile.BadZipFile, tarfile.TarError) as e:
        log(f"error: {e}")
        return EXIT_ERROR
    except KeyboardInterrupt:
        log("interrupted; rerun to resume")
        return EXIT_ERROR


if __name__ == "__main__":
    sys.exit(main())
