"""The case library: every case saved on this computer, reopened where it was left.

Patient data stays local. The library is one folder (default ``~/.implant-planner/cases``;
change it in the workspace, or with ``IMPLANT_PLANNER_CASES``) holding one folder per case::

    IP-0007/
        case.json        reference, patient label, inputs, sites, stage, manual adjustments
        inputs/cbct/     copy of the CBCT (DICOM files, or one volume file)
        inputs/scans/    copies of the intraoral scans (STL, full or partial)
        inputs/xray/     copy of the X-ray
        plan/            the automatic run's output (run_report, REPORT.html, plan, guide, ...)

Inputs are *copied* in, so a case still opens when the CD or USB stick is gone, and the whole
library can be backed up or moved as one folder (paths in case.json are relative).

Import takes whatever the dentist drops: a folder from the scanner (DICOM in any sub-folder,
even one series spread over several folders), a .zip export, single STL files, an X-ray image
or DICOM, or a NIfTI/NRRD volume. ``classify`` sorts it out with fixed, sorted rules, so the
same drop always gives the same case; every choice is written down as a note.

No Qt and no Slicer here: tested on its own and used by the workspace and the launcher.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
import re
import shutil
import tempfile
import zipfile
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .casefiles import (IMAGE_SUFFIXES, LABEL_WORDS, VOLUME_SUFFIXES, _dicom_modality, _is_dicom, discover,
                        guess_jaw, planner_home)

CASE_FILE = "case.json"
FORMAT = "implant-planner/case"
VERSION = 1
ID_PREFIX = "IP-"
PATH_KEYS = ("cbct", "labels", "upper", "lower", "xray", "output", "folder")
MIN_SERIES_FILES = 10


@dataclass
class CaseSummary:
    """One case: what the case list and header show, and where its files are."""

    case_id: str                     # "IP-0142"
    patient: str = ""                # initials or practice reference (editable)
    scan_date: str = ""              # ISO date of the CBCT, from the DICOM header
    scan: str = ""                   # "CBCT 0.3 mm, 400 x 400 x 280"
    inputs: dict = field(default_factory=dict)   # cbct / upper / lower / scans / xray / labels / sites / output
    missing_teeth: tuple = ()        # FDI numbers
    sites: tuple = ()                # FDI numbers with a planned implant
    status: str = "unmeasured"       # worst clearance status of the plan as shown
    stage: str = "import"            # step the case was left on
    modified: str = ""               # local time of the last save, "2026-12-05 10:41"
    created: str = ""
    folder: str = ""                 # the case's folder in the library ("" = not saved)
    adjusted: dict = field(default_factory=dict)  # "36" -> implant dict: the dentist's manual changes


# ------------------------------------------------------------------ settings --

def settings_path() -> Path:
    return planner_home() / "settings.json"


def load_settings() -> dict:
    try:
        return json.loads(settings_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def save_setting(key: str, value) -> None:
    s = load_settings()
    s[key] = value
    settings_path().parent.mkdir(parents=True, exist_ok=True)
    settings_path().write_text(json.dumps(s, indent=2, sort_keys=True), encoding="utf-8")


def library_root() -> Path:
    env = os.environ.get("IMPLANT_PLANNER_CASES")
    if env:
        return Path(env).expanduser()
    chosen = load_settings().get("cases_folder")
    return Path(chosen).expanduser() if chosen else planner_home() / "cases"


def _now() -> str:
    return _dt.datetime.now().strftime("%Y-%m-%d %H:%M")


# ------------------------------------------------------------------ classify --

@dataclass
class Dropped:
    """What a drop holds, sorted into roles. Paths point at the dropped files (not yet copied)."""

    cbct_files: list[str] = field(default_factory=list)  # DICOM slices of one series
    cbct_volume: str = ""                                 # or one volume file
    labels: str = ""
    scans: list[str] = field(default_factory=list)
    xray: str = ""
    dicom_meta: dict = field(default_factory=dict)        # PatientName / PatientID / StudyDate of the CBCT
    source_name: str = ""                                 # name of the dropped folder or .zip
    notes: list[str] = field(default_factory=list)

    @property
    def has_cbct(self) -> bool:
        return bool(self.cbct_files or self.cbct_volume)


def _series_uid(path: Path) -> str:
    try:
        import pydicom

        ds = pydicom.dcmread(str(path), stop_before_pixels=True,
                             specific_tags=["SeriesInstanceUID", "Modality"])
        return str(ds.get("SeriesInstanceUID", ""))
    except Exception:
        return ""


def _dicom_meta(path: Path) -> dict:
    try:
        import pydicom

        ds = pydicom.dcmread(str(path), stop_before_pixels=True,
                             specific_tags=["PatientName", "PatientID", "StudyDate", "AcquisitionDate", "SeriesDate"])
    except Exception:
        return {}
    date = str(ds.get("StudyDate", "") or ds.get("AcquisitionDate", "") or ds.get("SeriesDate", "") or "")
    return {"name": str(ds.get("PatientName", "") or ""), "id": str(ds.get("PatientID", "") or ""),
            "date": f"{date[:4]}-{date[4:6]}-{date[6:8]}" if re.fullmatch(r"\d{8}", date) else ""}


def initials(dicom_name: str) -> str:
    """'DOE^JOHN' -> 'J.D.' (given names first, then family name). '' when there is no name."""
    parts = [p.strip() for p in str(dicom_name).replace(",", "^").split("^")]
    family, given = (parts + ["", ""])[:2]
    letters = [w[0].upper() for w in given.split() if w[:1].isalpha()] + \
              [w[0].upper() for w in family.split() if w[:1].isalpha()]
    return "".join(f"{c}." for c in letters[:3])


def patient_label(meta: dict, fallback: str = "") -> str:
    """Initials plus the practice's patient ID when the scanner wrote one; else the fallback."""
    ini = initials(meta.get("name", ""))
    pid = meta.get("id", "").strip()
    if pid.upper() in ("", "ANON", "ANONYMOUS", "NONE", "UNKNOWN", "0"):
        pid = ""
    label = "  ·  ".join(x for x in (ini, f"ID {pid}" if pid else "") if x)
    return label or fallback


def _safe_extract(zip_path: Path, dest: Path) -> None:
    """Unzip, refusing entries that would land outside dest (zip-slip)."""
    dest = dest.resolve()
    with zipfile.ZipFile(zip_path) as zf:
        for info in sorted(zf.infolist(), key=lambda i: i.filename):
            target = (dest / info.filename).resolve()
            if dest not in target.parents and target != dest:
                raise ValueError(f"{zip_path.name} contains an unsafe path ({info.filename}); not imported.")
            if info.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info) as src, open(target, "wb") as dst:
                shutil.copyfileobj(src, dst)


def _walk_files(root: Path) -> list[Path]:
    out = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if not d.startswith(".") and d != "__MACOSX")
        out += [Path(dirpath) / f for f in sorted(filenames) if not f.startswith(".")]
    return out


def _full_series(root: Path, chosen_dir: Path) -> list[Path]:
    """Every DICOM file under root of the same series as the files in chosen_dir.

    CD exports often split one series over several folders; discover() picks the largest
    folder, and this gathers the rest of that series so no slice is left behind."""
    first = next((p for p in sorted(chosen_dir.iterdir()) if p.is_file() and _is_dicom(p)), None)
    uid = _series_uid(first) if first else ""
    if not uid:
        return sorted(p for p in chosen_dir.iterdir() if p.is_file() and _is_dicom(p))
    return [p for p in _walk_files(root) if _is_dicom(p) and _series_uid(p) == uid]


def classify(paths: list[str], scratch: Path) -> Dropped:
    """Sort dropped files and folders into CBCT, scans, X-ray and label map.

    scratch: an empty folder where .zip files are unpacked (the caller removes it).
    Deterministic: inputs are taken in sorted order and ties go to the first."""
    d = Dropped()
    loose_dicom: list[Path] = []
    folders: list[Path] = []
    n_zip = 0
    for raw in sorted(str(p) for p in paths):
        p = Path(raw)
        low = p.name.lower()
        if p.is_dir():
            folders.append(p)
            d.source_name = d.source_name or p.name
        elif low.endswith(".zip"):
            n_zip += 1
            dest = scratch / f"zip{n_zip}"
            try:
                _safe_extract(p, dest)
                folders.append(dest)
                d.source_name = d.source_name or p.stem
                d.notes.append(f"Unpacked {p.name}.")
            except (zipfile.BadZipFile, ValueError, OSError) as exc:
                d.notes.append(f"Could not open {p.name}: {exc}")
        elif low.endswith(".stl"):
            d.scans.append(str(p))
        elif low.endswith(VOLUME_SUFFIXES):
            if LABEL_WORDS.search(p.name):
                d.labels = d.labels or str(p)
            elif not d.cbct_volume:
                d.cbct_volume = str(p)
            else:
                d.notes.append(f"Several volume files given; using {Path(d.cbct_volume).name}.")
        elif low.endswith(IMAGE_SUFFIXES):
            if d.xray:
                d.notes.append(f"Several X-rays given; using {Path(d.xray).name} (one X-ray per case).")
            else:
                d.xray = str(p)
        elif p.is_file() and _is_dicom(p):
            loose_dicom.append(p)
        elif p.exists():
            d.notes.append(f"Ignored {p.name}: not a CBCT, an STL scan or an X-ray "
                           "(export intraoral scans as STL).")
        else:
            d.notes.append(f"{p} does not exist.")

    # Loose DICOM files: a series when there are enough of one series, else an X-ray.
    if loose_dicom:
        by_uid: dict[str, list[Path]] = {}
        for p in loose_dicom:
            by_uid.setdefault(_series_uid(p), []).append(p)
        big = sorted(((len(v), k) for k, v in by_uid.items() if len(v) >= MIN_SERIES_FILES), key=lambda t: (-t[0], t[1]))
        if big:
            d.cbct_files = [str(p) for p in sorted(by_uid[big[0][1]])]
        for uid, files in sorted(by_uid.items()):
            if big and uid == big[0][1]:
                continue
            if len(files) <= 2 and not d.xray and _dicom_modality(files[0]) != "CT":
                d.xray = str(files[0])
            elif len(files) > 2 and not big:
                d.notes.append(f"Only {len(files)} DICOM slices given: a CBCT needs the whole series "
                               "(drop the folder instead).")

    for root in folders:
        found = discover(root)
        if found.cbct and not d.has_cbct:
            c = Path(found.cbct)
            if c.is_dir():
                series = _full_series(root, c)
                d.cbct_files = [str(p) for p in series]
                extra = len(series) - sum(1 for p in c.iterdir() if p.is_file() and _is_dicom(p))
                if extra > 0:
                    d.notes.append(f"The CBCT series continues in other folders: {extra} more slices gathered.")
            else:
                d.cbct_volume = str(c)
        elif found.cbct:
            d.notes.append(f"{root.name}: a second CBCT was found and not used (one CBCT per case).")
        if found.labels and not d.labels:
            d.labels = found.labels
        d.scans += [s for s in found.scans if s not in d.scans]
        if found.xray and not d.xray:
            d.xray = found.xray
        d.notes += [n for n in found.notes if not n.startswith(("No CBCT found", "Several DICOM series",
                                                                  "Using the existing segmentation"))]
    if d.cbct_files:
        d.dicom_meta = _dicom_meta(Path(d.cbct_files[0]))
    if d.labels:
        d.notes.append(f"Using the existing segmentation {Path(d.labels).name} (no AI run needed).")
    return d


# ------------------------------------------------------------------- library --

def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _unique(folder: Path, name: str) -> Path:
    p = folder / name
    n = 2
    while p.exists():
        stem, suf = (name[:-len(".nii.gz")], ".nii.gz") if name.lower().endswith(".nii.gz") else (Path(name).stem, Path(name).suffix)
        p = folder / f"{stem}_{n}{suf}"
        n += 1
    return p


class CaseLibrary:
    """All saved cases in one local folder."""

    def __init__(self, root: str | os.PathLike | None = None):
        self.root = Path(root) if root else library_root()

    # ---------------------------------------------------------------- listing
    def case_dir(self, case: CaseSummary | str) -> Path:
        cid = case if isinstance(case, str) else case.case_id
        return self.root / cid

    def list_cases(self) -> list[CaseSummary]:
        """Every case, most recently changed first (ties: newest reference first)."""
        if not self.root.is_dir():
            return []
        cases = []
        for d in sorted(self.root.iterdir()):
            if d.is_dir() and (d / CASE_FILE).is_file():
                try:
                    cases.append(self.load(d.name))
                except (OSError, ValueError, TypeError):
                    continue  # a damaged case.json never hides the other cases
        return sorted(cases, key=lambda c: (c.modified, c.case_id), reverse=True)

    def next_id(self) -> str:
        n = 0
        if self.root.is_dir():
            for d in self.root.iterdir():
                m = re.fullmatch(re.escape(ID_PREFIX) + r"(\d+)", d.name)
                if m:
                    n = max(n, int(m.group(1)))
        return f"{ID_PREFIX}{n + 1:04d}"

    # ------------------------------------------------------------ create/save
    def create(self, patient: str = "") -> CaseSummary:
        self.root.mkdir(parents=True, exist_ok=True)
        while True:
            cid = self.next_id()
            try:
                (self.root / cid).mkdir()
                break
            except FileExistsError:  # another window made the same number: take the next
                continue
        case = CaseSummary(case_id=cid, patient=patient, created=_now(), folder=str(self.root / cid))
        case.inputs["output"] = str(self.root / cid / "plan")
        self.save(case)
        return case

    def save(self, case: CaseSummary) -> None:
        folder = self.case_dir(case)
        folder.mkdir(parents=True, exist_ok=True)
        case.folder = str(folder)
        case.modified = _now()
        data = asdict(case)
        data.pop("folder")
        data["inputs"] = self._relative_inputs(case.inputs, folder)
        data["missing_teeth"] = list(case.missing_teeth)
        data["sites"] = list(case.sites)
        data = {"format": FORMAT, "version": VERSION, **data}
        tmp = folder / (CASE_FILE + ".tmp")
        tmp.write_text(json.dumps(data, indent=2, sort_keys=True, default=_jsonable) + "\n", encoding="utf-8")
        os.replace(tmp, folder / CASE_FILE)  # never a half-written case.json

    def load(self, case_id: str) -> CaseSummary:
        folder = self.case_dir(case_id)
        data = json.loads((folder / CASE_FILE).read_text(encoding="utf-8"))
        data.pop("format", None)
        data.pop("version", None)
        known = set(CaseSummary.__dataclass_fields__)
        case = CaseSummary(**{k: v for k, v in data.items() if k in known})
        case.case_id = folder.name
        case.folder = str(folder)
        case.missing_teeth = tuple(case.missing_teeth)
        case.sites = tuple(case.sites)
        case.inputs = self._absolute_inputs(case.inputs, folder)
        case.inputs.setdefault("output", str(folder / "plan"))
        return case

    def rename(self, case: CaseSummary, patient: str) -> None:
        case.patient = patient.strip()
        self.save(case)

    def delete(self, case: CaseSummary | str) -> None:
        """Remove the case and all its files from this computer (the caller asks first)."""
        folder = self.case_dir(case).resolve()
        if folder.parent != self.root.resolve() or not (folder / CASE_FILE).exists():
            raise ValueError(f"{folder} is not a case of this library")
        shutil.rmtree(folder)

    @staticmethod
    def _relative_inputs(inputs: dict, folder: Path) -> dict:
        def rel(v):
            if not isinstance(v, str) or not v:
                return v
            try:
                return Path(v).resolve().relative_to(folder.resolve()).as_posix()
            except ValueError:
                return v

        out = {}
        for k, v in inputs.items():
            if k in PATH_KEYS:
                out[k] = rel(v)
            elif k == "scans":
                out[k] = [rel(x) for x in v]
            else:
                out[k] = v
        return out

    @staticmethod
    def _absolute_inputs(inputs: dict, folder: Path) -> dict:
        def ab(v):
            if not isinstance(v, str) or not v or Path(v).is_absolute():
                return v
            return str(folder / v)

        out = {}
        for k, v in inputs.items():
            if k in PATH_KEYS:
                out[k] = ab(v)
            elif k == "scans":
                out[k] = [ab(x) for x in v]
            else:
                out[k] = v
        return out

    # ----------------------------------------------------------------- import
    def import_paths(self, case: CaseSummary, paths: list[str], role: str = "") -> list[str]:
        """Copy dropped files/folders into the case. Returns plain-language notes.

        role forces the kind for a single chosen file: "cbct", "upper", "lower", "xray".
        A new CBCT replaces the old one and clears what belonged to it (plan sites typed in
        its coordinates, manual adjustments); scans are added beside the ones already there."""
        folder = self.case_dir(case)
        inputs_dir = folder / "inputs"
        inputs_dir.mkdir(parents=True, exist_ok=True)
        scratch = Path(tempfile.mkdtemp(prefix=".import-", dir=str(folder)))
        try:
            if role in ("upper", "lower"):
                dropped = Dropped(scans=[str(p) for p in paths])
            elif role == "xray":
                dropped = Dropped(xray=str(paths[0]) if paths else "")
            else:
                dropped = classify(paths, scratch)
            notes = list(dropped.notes)
            if dropped.has_cbct:
                notes += self._take_cbct(case, dropped, inputs_dir)
            if dropped.labels:
                dst_dir = inputs_dir / "labels"
                shutil.rmtree(dst_dir, ignore_errors=True)
                dst_dir.mkdir()
                dst = dst_dir / Path(dropped.labels).name
                shutil.copy2(dropped.labels, dst)
                case.inputs["labels"] = str(dst)
            for s in dropped.scans:
                notes += self._take_scan(case, Path(s), inputs_dir / "scans", role if role in ("upper", "lower") else "")
            if dropped.xray:
                dst_dir = inputs_dir / "xray"
                shutil.rmtree(dst_dir, ignore_errors=True)
                dst_dir.mkdir()
                dst = dst_dir / Path(dropped.xray).name
                shutil.copy2(dropped.xray, dst)
                case.inputs["xray"] = str(dst)
                notes.append(f"X-ray {dst.name} added.")
            if not (dropped.has_cbct or dropped.scans or dropped.xray or dropped.labels):
                notes.append("Nothing to import was found. Drop the CBCT folder (DICOM), STL scans or an X-ray.")
        finally:
            shutil.rmtree(scratch, ignore_errors=True)
        if (dropped.has_cbct or dropped.scans or dropped.xray) and case.stage not in ("import",):
            notes.append("Inputs changed: run the automatic plan again to update the plan.")
            case.stage = "import"
        self.save(case)
        return notes

    def _take_cbct(self, case: CaseSummary, dropped: Dropped, inputs_dir: Path) -> list[str]:
        dst = inputs_dir / "cbct"
        had = bool(case.inputs.get("cbct"))
        shutil.rmtree(dst, ignore_errors=True)
        dst.mkdir()
        if dropped.cbct_files:
            # Names are made unique and kept in sorted order; the slice order itself comes
            # from the DICOM positions (dicom_check), never from the file names.
            used: set[str] = set()
            for src in dropped.cbct_files:
                name = Path(src).name
                if name in used:
                    name = f"{len(used):05d}_{name}"
                used.add(name)
                shutil.copy2(src, dst / name)
            case.inputs["cbct"] = str(dst)
            text = f"CBCT added: {len(dropped.cbct_files)} DICOM slices."
        else:
            target = dst / Path(dropped.cbct_volume).name
            shutil.copy2(dropped.cbct_volume, target)
            case.inputs["cbct"] = str(target)
            text = f"CBCT added: {target.name}."
        meta = dropped.dicom_meta
        if meta.get("date"):
            case.scan_date = meta["date"]
        if not case.patient:
            case.patient = patient_label(meta, dropped.source_name)
        notes = [text]
        if had:
            for k in ("sites", "selected_sites"):
                case.inputs.pop(k, None)
            case.adjusted = {}
            case.sites, case.missing_teeth, case.status, case.scan = (), (), "unmeasured", ""
            notes.append("The CBCT was replaced: sites and manual changes made on the old scan were cleared.")
        return notes

    def _take_scan(self, case: CaseSummary, src: Path, scans_dir: Path, role: str) -> list[str]:
        scans_dir.mkdir(parents=True, exist_ok=True)
        digest = _sha(src)
        existing = [case.inputs.get("upper"), case.inputs.get("lower"), *case.inputs.get("scans", [])]
        for e in existing:
            if e and Path(e).is_file() and _sha(Path(e)) == digest:
                return [f"{src.name} is already in this case."]
        dst = _unique(scans_dir, src.name)
        shutil.copy2(src, dst)
        jaw = role or guess_jaw(src)
        if jaw and not case.inputs.get(jaw):
            case.inputs[jaw] = str(dst)
            return [f"{jaw.capitalize()} scan {dst.name} added."]
        case.inputs.setdefault("scans", []).append(str(dst))
        where = f"another {jaw} scan" if jaw else "jaw found automatically when aligning"
        return [f"Scan {dst.name} added ({where})."]

    def remove_input(self, case: CaseSummary, key: str) -> None:
        """Take one input out of the case (its copy is deleted)."""
        paths = case.inputs.get(key)
        case.inputs.pop(key, None)
        folder = self.case_dir(case).resolve()
        for p in ([paths] if isinstance(paths, str) else list(paths or [])):
            if p and folder in Path(p).resolve().parents:
                (shutil.rmtree if Path(p).is_dir() else os.remove)(p)
        if key == "cbct":
            case.adjusted = {}
        self.save(case)


def all_scans(inputs: dict) -> list[tuple[str, str]]:
    """[(jaw or '', path)] for every scan of the case, upper and lower first."""
    rows = [(j, inputs[j]) for j in ("upper", "lower") if inputs.get(j)]
    rows += [(guess_jaw(s), s) for s in inputs.get("scans", [])]
    return rows


def _jsonable(o):
    try:
        import numpy as np

        if isinstance(o, np.generic):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
    except ImportError:
        pass
    if isinstance(o, (set, tuple)):
        return list(o)
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"not JSON serialisable: {type(o).__name__}")


# -------------------------------------------------------------------- export --

ZIP_DATE = (2000, 1, 1, 0, 0, 0)


def deterministic_zip(folder: Path, zip_path: Path) -> Path:
    """Zip a folder with sorted entries and fixed dates: same files, same .zip bytes."""
    folder = Path(folder)
    tmp = zip_path.with_suffix(".zip.tmp")
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        # Sorted by the "/" path, case-sensitive, so Windows and macOS/Linux give the same .zip.
        for p in sorted((q for q in folder.rglob("*") if q.is_file()), key=lambda q: q.relative_to(folder).as_posix()):
            if p.is_file():
                info = zipfile.ZipInfo(f"{folder.name}/{p.relative_to(folder).as_posix()}", ZIP_DATE)
                info.compress_type = zipfile.ZIP_DEFLATED
                info.external_attr = 0o644 << 16
                zf.writestr(info, p.read_bytes())
    os.replace(tmp, zip_path)
    return zip_path


def export_name(case: CaseSummary) -> str:
    label = re.sub(r"[^A-Za-z0-9._ -]+", "", case.patient.replace("·", " ")).strip()
    label = re.sub(r"\s+", " ", label)
    # Windows drops trailing dots and spaces from folder names ("J.D." -> "J.D"): never end on one.
    return (f"{case.case_id} {label}" if label else case.case_id).rstrip(". ")
