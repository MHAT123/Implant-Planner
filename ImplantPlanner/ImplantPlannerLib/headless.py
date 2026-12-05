"""Headless pipeline: the same checks and outputs as the Slicer module, without Slicer.

Used for batch runs, CI and the determinism/accuracy harness (tools/run_pipeline.py,
tools/evaluate.py). Nothing here imports Slicer, Qt or VTK.

Steps:
1. Check every input (DICOM folder via dicom_check; NIfTI/NRRD/GIPL volumes are read
   with SimpleITK and their geometry recorded). Any ERROR stops the run.
2. Segment: either read a label map the user supplies (--labels) or run DentalSegmentator's
   nnU-Net model (--nnunet-model) with the same fixed settings as the Slicer module
   (fold 0, no test-time augmentation, step size 0.5).
3. Check the segmentation (segmentation_check).
4. Export one STL per structure in DICOM LPS millimetres (marching cubes, fixed settings,
   binary STL with a fixed header) and a JSON + text report with SHA-256 of every
   input and output. The report holds no timestamps, so two runs on the same input
   give byte-identical output folders.
5. Later stages, in order: intraoral scan alignment, implant sites (automatic detection
   when that module is installed, plus any manual --site points), implant planning,
   surgical guide design and a plain-language summary (REPORT.html). See STAGES below.

``run`` takes optional ``progress`` and ``cancel`` callbacks so the same code drives the
command line and the Run button of the clinical workspace.
"""

from __future__ import annotations

import hashlib
import importlib
import os
import shutil
import struct
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np

from .report import CheckReport, dumps
from .segmentation_check import LABELS, check_segmentation

APP_VERSION = "0.1.0"
VOLUME_SUFFIXES = (".nii", ".nii.gz", ".nrrd", ".nhdr", ".gipl", ".gipl.gz", ".mha", ".mhd")
# Fixed surface settings (see pipeline.py): same label map -> same mesh.
SURFACE_SMOOTHING_SIGMA_MM = 0.5
STL_HEADER = b"ImplantPlanner headless export (LPS mm)".ljust(80, b"\0")


@dataclass
class HeadlessInputs:
    cbct: str  # DICOM folder or a volume file
    output_folder: str
    labels: str = ""  # precomputed label map (same grid as the CBCT)
    nnunet_model: str = ""  # folder holding DentalSegmentator's nnU-Net results (Dataset111_...)
    device: str = "cpu"
    upper_stl: str = ""
    lower_stl: str = ""
    scans: list[str] = field(default_factory=list)  # STL scans whose jaw is found automatically
    xray: str = ""
    export_stl: bool = True
    sites: list[str] = field(default_factory=list)  # "FDI:x,y,z" in LPS mm
    auto_sites: bool = True  # use automatic site detection when that module is installed
    selected_sites: list[int] | None = None  # dentist's confirmed detected sites; None = automatic choice
    design_guide: bool = True  # design a guide for every jaw with implants and an aligned scan
    cbct_guide: bool = False  # no scan for a jaw: guide on the CBCT tooth surface (LOWER PRECISION)
    cache_dir: str = ""  # segmentation cache; "" = no cache (the CLI passes ~/.implant-planner/cache)


@dataclass
class HeadlessResult:
    reports: list[CheckReport] = field(default_factory=list)
    outputs_sha256: dict[str, str] = field(default_factory=dict)
    stages: dict[str, Any] = field(default_factory=dict)
    output_folder: str = ""
    stopped: str = ""  # plain-language reason the run stopped early ("" = ran to the end)
    labels: Any = None  # the label map used (numpy), for the workspace; not written to the report
    geometry: Any = None
    image: Any = None
    sites: list = field(default_factory=list)  # ToothSite objects used for planning
    plans: list = field(default_factory=list)  # PlannedImplant objects
    aligned_scans: dict = field(default_factory=dict)  # jaw -> aligned STL path
    dentition: Any = None  # site_detection.Dentition (every tooth and candidate site), when detected

    @property
    def ok(self) -> bool:
        return all(r.ok for r in self.reports) and not self.stopped


# ----- progress ------------------------------------------------------------------------
# (key, title, weight). Weights only shape the progress bar; the AI step dominates.
STEPS: list[tuple[str, str, float]] = [
    ("check", "Check every input", 2),
    ("segment", "Segment jaws, teeth and canals", 60),
    ("export", "Save 3D models", 4),
    ("align", "Align scans to the CBCT", 8),
    ("sites", "Find implant sites", 3),
    ("plan", "Plan implants", 8),
    ("guide", "Design the surgical guide", 12),
    ("report", "Write the report", 3),
]
STEP_TITLES = {k: t for k, t, _ in STEPS}


class Cancelled(Exception):
    pass


class Progress:
    """Calls callback(dict(step, title, state, message, fraction)).

    state: running, done, skipped, warning, failed. fraction: 0..1 of the whole run.
    """

    def __init__(self, callback: Callable[[dict], None] | None, cancel: Callable[[], bool] | None = None):
        self.callback = callback
        self.cancel = cancel
        self.states: dict[str, str] = {}
        self._total = sum(w for _, _, w in STEPS)

    def fraction(self) -> float:
        done = sum(w for k, _, w in STEPS if self.states.get(k, "running") != "running" and k in self.states)
        return round(done / self._total, 4)

    def __call__(self, step: str, state: str, message: str = "") -> None:
        self.states[step] = state
        if self.callback:
            self.callback({"step": step, "title": STEP_TITLES.get(step, step), "state": state,
                           "message": message, "fraction": self.fraction()})

    def check_cancel(self) -> None:
        if self.cancel and self.cancel():
            raise Cancelled()


def sha256_file(path: str | os.PathLike) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def is_volume_file(path: str) -> bool:
    return Path(path).is_file() and str(path).lower().endswith(VOLUME_SUFFIXES)


# ----- step 1: inputs ---------------------------------------------------------------
def read_cbct(path: str):
    """Returns (SimpleITK image, CheckReport)."""
    import SimpleITK as sitk

    if is_volume_file(path):
        report = CheckReport(subject="CBCT (volume file)")
        img = sitk.ReadImage(str(path))
        report.facts.update(_geometry_facts(img))
        report.facts["file_sha256"] = sha256_file(path)
        _volume_sanity(img, report)
        return img, report

    from .dicom_check import check_cbct_folder

    report = check_cbct_folder(path)
    if not report.ok:
        return None, report
    reader = sitk.ImageSeriesReader()
    uid = report.facts.get("series_instance_uid")
    files = reader.GetGDCMSeriesFileNames(str(path), uid) if uid else reader.GetGDCMSeriesFileNames(str(path))
    reader.SetFileNames(files)
    img = reader.Execute()
    from .dicom_check import compare_with_loaded_volume

    cross = compare_with_loaded_volume(report, img.GetSpacing(), img.GetSize())
    report.findings.extend(cross.findings)
    return img, report


def _geometry_facts(img) -> dict[str, Any]:
    return {
        "size_xyz": list(img.GetSize()),
        "spacing_mm": [round(float(s), 6) for s in img.GetSpacing()],
        "origin_lps_mm": [round(float(o), 6) for o in img.GetOrigin()],
        "direction": [round(float(d), 6) for d in img.GetDirection()],
    }


def _volume_sanity(img, report: CheckReport) -> None:
    if img.GetDimension() != 3:
        report.error("not-3d", f"Expected a 3D volume, got {img.GetDimension()}D.")
        return
    sp = img.GetSpacing()
    if min(sp) < 0.05 or max(sp) > 2.0:
        report.error("voxel-size", f"Voxel size {sp} mm is outside the CBCT range 0.05-2 mm.")
    elif max(sp) / min(sp) > 1.05:
        report.warn("anisotropic", f"Voxels are not cubic ({sp} mm).")
    extent = [s * n for s, n in zip(sp, img.GetSize())]
    if min(extent) < 30:
        report.warn("small-fov", f"Field of view {[round(e) for e in extent]} mm may not cover the jaw.")
    report.info("volume-read", f"Read {img.GetSize()} voxels at {tuple(round(s, 3) for s in sp)} mm.")


# ----- step 2: segmentation -----------------------------------------------------------
def load_labels(path: str, reference) -> tuple[np.ndarray | None, CheckReport]:
    import SimpleITK as sitk

    report = CheckReport(subject="Label map (supplied)")
    lab = sitk.ReadImage(str(path))
    report.facts["file_sha256"] = sha256_file(path)
    if lab.GetSize() != reference.GetSize():
        report.error("grid", f"Label map size {lab.GetSize()} differs from the CBCT {reference.GetSize()}.")
        return None, report
    if not np.allclose(lab.GetSpacing(), reference.GetSpacing(), atol=1e-3) or not np.allclose(
        lab.GetOrigin(), reference.GetOrigin(), atol=1e-2
    ):
        report.error("grid", "Label map spacing or origin differs from the CBCT.")
        return None, report
    arr = sitk.GetArrayFromImage(lab)
    values = sorted(int(v) for v in np.unique(arr))
    unknown = [v for v in values if v != 0 and v not in LABELS]
    if unknown:
        report.error("label-values", f"Unexpected label values {unknown}; expected 0-5.")
        return None, report
    report.info("labels-read", f"Label values present: {values}.")
    return arr.astype(np.uint8), report


NNUNET_ENTRY = ("import sys; from nnunetv2.inference.predict_from_raw_data import "
                "predict_entry_point_modelfolder as m; sys.argv[0] = 'nnUNetv2_predict_from_modelfolder'; m()")


def _nnunet_command() -> list[str] | None:
    """Command that runs nnU-Net's predictor, whether or not its script is on PATH."""
    from .ai_model import nnunet_installed, python_executable

    if nnunet_installed():
        return [python_executable(), "-c", NNUNET_ENTRY]
    exe = shutil.which("nnUNetv2_predict_from_modelfolder")
    return [exe] if exe else None


def _model_dir(model_folder: str) -> Path:
    model = Path(model_folder)
    cand = sorted(model.glob("**/nnUNetTrainer*__nnUNetPlans__3d_fullres"))
    return cand[0] if cand else model


def run_nnunet(img, model_folder: str, device: str, log: Callable[[str], None],
               cancel: Callable[[], bool] | None = None) -> tuple[np.ndarray | None, CheckReport]:
    """Runs DentalSegmentator's nnU-Net v2 model on one image with fixed settings."""
    import time

    import SimpleITK as sitk

    from .ai_model import resolve_device

    report = CheckReport(subject="Automatic segmentation (nnU-Net)")
    base = _nnunet_command()
    if base is None:
        report.error("nnunet-missing", "The AI segmentation software (nnU-Net) is not installed. Run the installer "
                                       "(install.py) once, or give an existing segmentation with --labels.")
        return None, report
    model = _model_dir(model_folder)
    device = resolve_device(device)
    settings = {"model": model.name, "folds": "0", "tta": False, "step_size": 0.5, "device": device}
    report.facts["inference"] = settings
    with tempfile.TemporaryDirectory() as tmp:
        src, dst = Path(tmp, "in"), Path(tmp, "out")
        src.mkdir()
        sitk.WriteImage(img, str(src / "case_0000.nii.gz"))
        cmd = base + ["-i", str(src), "-o", str(dst), "-m", str(model), "-f", "0",
                      "-step_size", "0.5", "--disable_tta", "-device", device,
                      "-npp", "1", "-nps", "1"]
        log(f"Running the AI segmentation on {device.upper()} "
            f"({'about a minute' if device == 'cuda' else '15 to 60 minutes on CPU; later runs of this scan reuse it'})...")
        env = dict(os.environ, PYTHONHASHSEED="0", CUBLAS_WORKSPACE_CONFIG=":4096:8",
                   nnUNet_raw=tmp, nnUNet_preprocessed=tmp, nnUNet_results=tmp)
        logf = Path(tmp, "nnunet.log")
        with open(logf, "w", encoding="utf-8", errors="replace") as lf:
            proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env)
            while proc.poll() is None:
                if cancel and cancel():
                    proc.terminate()
                    try:
                        proc.wait(10)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                    raise Cancelled()
                time.sleep(0.5)
        tail = logf.read_text(encoding="utf-8", errors="replace")[-3000:]
        out_file = dst / "case.nii.gz"
        if proc.returncode != 0 or not out_file.exists():
            hint = ""
            if "out of memory" in tail.lower():
                hint = " The graphics card ran out of memory: run again with the AI device set to CPU."
            elif "No module named" in tail:
                hint = " Part of the AI software is missing: run the installer (install.py) again."
            report.error("inference", "The AI segmentation failed." + hint + " Technical detail: " + tail[-800:])
            return None, report
        out = sitk.ReadImage(str(out_file))
    return sitk.GetArrayFromImage(out).astype(np.uint8), report


def segment_with_cache(img, cbct_fingerprint: str, inputs: "HeadlessInputs", log: Callable[[str], None],
                       cancel: Callable[[], bool] | None = None) -> tuple[np.ndarray | None, CheckReport]:
    """run_nnunet, but a scan segmented before with the same model and settings is reused."""
    from .ai_model import resolve_device
    from .segcache import SegmentationCache, cache_key, model_fingerprint

    if not inputs.cache_dir:
        return run_nnunet(img, inputs.nnunet_model, inputs.device, log, cancel)
    device = resolve_device(inputs.device)
    cache_root = Path(inputs.cache_dir)
    settings = {"folds": "0", "tta": False, "step_size": 0.5, "device": device}
    key = cache_key(cbct_fingerprint, model_fingerprint(inputs.nnunet_model, cache_root), settings)
    cache = SegmentationCache(cache_root)
    hit = cache.get(key, img)
    if hit is not None:
        rep = CheckReport(subject="Automatic segmentation (nnU-Net)")
        rep.facts["inference"] = dict(settings, model=_model_dir(inputs.nnunet_model).name)
        log("This scan was segmented before with the same AI model and settings: reusing that result.")
        return hit, rep
    labels, rep = run_nnunet(img, inputs.nnunet_model, inputs.device, log, cancel)
    if labels is not None:
        try:
            cache.put(key, labels, img, {"settings": settings, "cbct_fingerprint": cbct_fingerprint})
        except OSError as exc:
            log(f"(Could not save the segmentation for re-use: {exc}. The result is not affected.)")
    return labels, rep


# ----- step 4: export ----------------------------------------------------------------
def labels_to_meshes(labels: np.ndarray, img) -> dict[str, np.ndarray]:
    """Marching cubes per label, in LPS mm. Returns {name: (n, 3, 3) triangles}."""
    from scipy.ndimage import gaussian_filter
    from skimage.measure import marching_cubes

    spacing_zyx = np.array(img.GetSpacing()[::-1], dtype=np.float64)
    direction = np.asarray(img.GetDirection(), dtype=np.float64).reshape(3, 3)
    origin = np.asarray(img.GetOrigin(), dtype=np.float64)
    sigma_vox = SURFACE_SMOOTHING_SIGMA_MM / spacing_zyx
    meshes: dict[str, np.ndarray] = {}
    for value, name in sorted(LABELS.items()):
        mask = labels == value
        if not mask.any():
            continue
        # Crop to the structure (+margin) for speed; offsets are added back below.
        idx = np.argwhere(mask)
        lo = np.maximum(idx.min(0) - 3, 0)
        hi = np.minimum(idx.max(0) + 4, labels.shape)
        sub = mask[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]].astype(np.float64)
        sub = np.pad(sub, 1)
        field_ = gaussian_filter(sub, sigma=sigma_vox, mode="constant")
        verts, faces, _, _ = marching_cubes(field_, level=0.5, method="lewiner")
        verts = verts - 1 + lo  # undo pad and crop: voxel (k, j, i)
        ijk = verts[:, ::-1]  # -> (i, j, k)
        lps = (ijk * np.asarray(img.GetSpacing())) @ direction.T + origin
        # marching_cubes on z-y-x gives faces wound for that axis order; flip so normals point out.
        tris = lps[faces[:, ::-1]]
        meshes[name] = tris
    return meshes


def write_binary_stl(path: Path, tris: np.ndarray) -> None:
    tris = np.asarray(tris, dtype=np.float64)
    n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    norm = np.linalg.norm(n, axis=1, keepdims=True)
    n = np.divide(n, norm, out=np.zeros_like(n), where=norm > 0)
    rec = np.zeros(len(tris), dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
    rec["n"] = n
    rec["v"] = tris
    with open(path, "wb") as f:
        f.write(STL_HEADER)
        f.write(struct.pack("<I", len(tris)))
        f.write(rec.tobytes())


def safe_name(name: str) -> str:
    return "".join(c if c.isalnum() else "_" for c in name).strip("_")


# ----- later stages ----------------------------------------------------------------------
# Each entry: (key, progress step, module, function). The function is called as fn(context)
# with a dict {"image", "labels", "geometry", "output_folder", "inputs", "results", "log"}
# and returns a JSON-serialisable dict. A stage may return {"skipped": "<plain reason>"}.
# Stages share results through the context ("aligned_scans", "sites", "plans").
# Missing modules are reported as "not installed", not as errors.
STAGES: list[tuple[str, str, str, str]] = [
    ("scan_alignment", "align", ".headless_stages", "align_scans"),
    ("implant_sites", "sites", ".headless_stages", "find_sites"),
    ("implant_planning", "plan", ".headless_stages", "plan_implants"),
    ("surgical_guide", "guide", ".headless_stages", "design_guides"),
]


def _stage_state(result: dict) -> tuple[str, str]:
    """(progress state, short message) for a finished stage."""
    if result.get("status") == "failed":
        return "failed", result.get("detail", "")
    if result.get("status") == "not installed":
        return "skipped", "not installed"
    r = result.get("result", {})
    if "skipped" in r:
        return "skipped", r["skipped"]
    if r.get("attention"):
        return "warning", "; ".join(r["attention"])
    return "done", r.get("message", "")


def run_stages(context: dict[str, Any], log: Callable[[str], None], progress: Progress | None = None) -> dict[str, Any]:
    from .friendly import explain, technical

    progress = progress or Progress(None)
    results: dict[str, Any] = {}
    context["results"] = results
    context.setdefault("log", log)
    for key, step, module, func in STAGES:
        progress.check_cancel()
        try:
            mod = importlib.import_module(module, package=__package__)
            fn = getattr(mod, func)
        except (ImportError, AttributeError) as exc:
            results[key] = {"status": "not installed", "detail": str(exc)}
            progress(step, "skipped", "not installed")
            continue
        log(f"{STEP_TITLES[step]}...")
        progress(step, "running")
        try:
            results[key] = {"status": "ok", "result": fn(context)}
        except Cancelled:
            raise
        except Exception as exc:  # report, do not crash the batch
            results[key] = {"status": "failed", "detail": explain(exc, STEP_TITLES[step].lower())}
            context.setdefault("debug", []).append(f"[{key}]\n{technical(exc)}")
        state, msg = _stage_state(results[key])
        if msg:
            log(f"  {msg}")
        progress(step, state, msg)
    return results


# ----- orchestration ------------------------------------------------------------------
def run(inputs: HeadlessInputs, log: Callable[[str], None] = print,
        progress: Callable[[dict], None] | None = None, cancel: Callable[[], bool] | None = None) -> HeadlessResult:
    """The whole case in one call. Never raises for clinical or input problems: they are
    in the result and the report. progress/cancel: see Progress."""
    from .friendly import explain, technical

    prog = Progress(progress, cancel)
    res = HeadlessResult(output_folder=str(inputs.output_folder))
    out = Path(inputs.output_folder)
    debug: list[str] = []
    try:
        out.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        res.stopped = explain(exc, "creating the output folder")
        log(res.stopped)
        return res
    try:
        _run(inputs, res, out, log, prog, debug)
    except Cancelled:
        res.stopped = "Stopped by the user before the end. The results below are incomplete."
        log(res.stopped)
    except Exception as exc:
        res.stopped = explain(exc)
        debug.append(technical(exc))
        log(res.stopped)
    _write_reports(inputs, res, out, log, prog, debug)
    return res


def _run(inputs: HeadlessInputs, res: HeadlessResult, out: Path, log, prog: Progress, debug: list[str]) -> None:
    from .models import VolumeGeometry

    log("Checking the CBCT...")
    prog("check", "running")
    img, cbct_report = read_cbct(inputs.cbct)
    res.reports.append(cbct_report)
    for label, path in (("Upper intraoral scan", inputs.upper_stl), ("Lower intraoral scan", inputs.lower_stl)):
        if path:
            from .stl_check import check_stl

            res.reports.append(check_stl(path, label=label))
    for path in inputs.scans:
        from .stl_check import check_stl

        res.reports.append(check_stl(path, label=f"Intraoral scan {Path(path).name}"))
    if inputs.xray:
        from .xray_check import check_xray

        res.reports.append(check_xray(inputs.xray))
    prog("check", "done" if res.ok else "failed", "" if res.ok else "an input did not pass its check")
    prog.check_cancel()

    labels = None
    if res.ok and img is not None:
        prog("segment", "running")
        if inputs.labels:
            labels, rep = load_labels(inputs.labels, img)
        elif inputs.nnunet_model:
            fp = cbct_report.facts.get("fingerprint_sha256") or cbct_report.facts.get("file_sha256") or ""
            labels, rep = segment_with_cache(img, fp, inputs, log, prog.cancel)
        else:
            rep = CheckReport(subject="Segmentation")
            rep.error("no-segmentation", "No AI model and no segmentation given. Run the installer once (it downloads "
                                         "the model), or give --labels.")
        res.reports.append(rep)
    else:
        prog("segment", "skipped", "inputs did not pass")

    if labels is not None:
        seg_report = check_segmentation(labels, tuple(img.GetSpacing()))
        res.reports.append(seg_report)
        prog("segment", "done" if seg_report.ok else "failed", "" if seg_report.ok else "segmentation needs review")
        prog.check_cancel()
        import SimpleITK as sitk

        res.labels, res.image = labels, img
        res.geometry = VolumeGeometry.from_sitk(img)
        lab_img = sitk.GetImageFromArray(labels)
        lab_img.CopyInformation(img)
        # useCompression=False: gzip timestamps would make the file differ run to run.
        sitk.WriteImage(lab_img, str(out / "segmentation.nrrd"), False)
        if inputs.export_stl:
            prog("export", "running")
            (out / "models").mkdir(exist_ok=True)
            for name, tris in labels_to_meshes(labels, img).items():
                write_binary_stl(out / "models" / f"{safe_name(name)}.stl", tris)
            prog("export", "done")
        else:
            prog("export", "skipped", "turned off")
        if res.ok:
            ctx = {
                "image": img,
                "labels": labels,
                "geometry": res.geometry,
                "output_folder": str(out),
                "inputs": inputs,
                "log": log,
            }
            try:
                res.stages = run_stages(ctx, log, prog)
            finally:
                res.stages = ctx.get("results", res.stages)
                res.sites = list(ctx.get("sites") or [])
                res.plans = list(ctx.get("plans") or [])
                res.aligned_scans = dict(ctx.get("aligned_scans") or {})
                res.dentition = ctx.get("dentition")
                debug.extend(ctx.get("debug", []))
    elif res.ok is False and "segment" not in prog.states:
        prog("segment", "skipped")


def _write_reports(inputs: HeadlessInputs, res: HeadlessResult, out: Path, log, prog: Progress, debug: list[str]) -> None:
    from .summary import write_summary

    prog("report", "running")
    for p in sorted(out.rglob("*")):
        rel = p.relative_to(out).as_posix()
        if p.is_file() and not rel.startswith(("run_report", "REPORT", "summary", "run_debug")):
            res.outputs_sha256[rel] = sha256_file(p)

    # The output folder is left out: it differs between runs but does not change any result.
    inputs_dict = {k: v for k, v in vars(inputs).items() if k not in ("output_folder", "cache_dir")}

    def _name(k, v):
        if k == "scans":
            return [Path(x).name for x in v]
        return Path(v).name if isinstance(v, str) and v else v

    report = {
        "app": "ImplantPlanner (headless)",
        "app_version": APP_VERSION,
        "inputs": {k: _name(k, v) for k, v in inputs_dict.items()},
        "checks": [r.to_dict() for r in res.reports],
        "all_checks_passed": res.ok,
        "stages": res.stages,
        "outputs_sha256": res.outputs_sha256,
    }
    if res.stopped:
        report["stopped"] = res.stopped
    for c in report["checks"]:
        c["facts"].pop("sorted_files", None)
    (out / "run_report.json").write_text(dumps(report) + "\n", encoding="utf-8")
    (out / "run_report.txt").write_text("\n\n".join(r.to_text() for r in res.reports) + "\n", encoding="utf-8")
    summary_paths = write_summary(report, out)
    if debug:
        (out / "run_debug.log").write_text("\n\n".join(debug) + "\n", encoding="utf-8")
    elif (out / "run_debug.log").exists():
        (out / "run_debug.log").unlink()
    prog("report", "done")
    verdict = report_verdict(report)
    log(f"{verdict['headline']} Open {summary_paths[0]} for the full report.")


def report_verdict(report: dict) -> dict:
    """Overall result in plain words: state 'ready' | 'review' | 'stopped' and a headline."""
    from .summary import verdict

    return verdict(report)
