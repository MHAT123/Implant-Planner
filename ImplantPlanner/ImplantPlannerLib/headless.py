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
5. Optional later stages (implant planning, guide design, registration) are run when
   their modules are present; see STAGES below.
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
    xray: str = ""
    export_stl: bool = True
    sites: list[str] = field(default_factory=list)  # "FDI:x,y,z" in LPS mm


@dataclass
class HeadlessResult:
    reports: list[CheckReport] = field(default_factory=list)
    outputs_sha256: dict[str, str] = field(default_factory=dict)
    stages: dict[str, Any] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return all(r.ok for r in self.reports)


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


def run_nnunet(img, model_folder: str, device: str, log: Callable[[str], None]) -> tuple[np.ndarray | None, CheckReport]:
    """Runs DentalSegmentator's nnU-Net v2 model on one image with fixed settings."""
    import SimpleITK as sitk

    report = CheckReport(subject="Automatic segmentation (nnU-Net)")
    exe = shutil.which("nnUNetv2_predict_from_modelfolder")
    if exe is None:
        report.error("nnunet-missing", "nnunetv2 is not installed (pip install nnunetv2).")
        return None, report
    model = Path(model_folder)
    cand = sorted(model.glob("**/nnUNetTrainer*__nnUNetPlans__3d_fullres"))
    if cand:
        model = cand[0]
    settings = {"model": model.name, "folds": "0", "tta": False, "step_size": 0.5, "device": device}
    report.facts["inference"] = settings
    with tempfile.TemporaryDirectory() as tmp:
        src, dst = Path(tmp, "in"), Path(tmp, "out")
        src.mkdir()
        sitk.WriteImage(img, str(src / "case_0000.nii.gz"))
        cmd = [exe, "-i", str(src), "-o", str(dst), "-m", str(model), "-f", "0",
               "-step_size", "0.5", "--disable_tta", "-device", device,
               "-npp", "1", "-nps", "1"]
        log("Running nnU-Net: " + " ".join(cmd))
        env = dict(os.environ, PYTHONHASHSEED="0", CUBLAS_WORKSPACE_CONFIG=":4096:8")
        proc = subprocess.run(cmd, capture_output=True, text=True, env=env)
        if proc.returncode != 0:
            report.error("inference", "nnU-Net failed: " + proc.stderr[-2000:])
            return None, report
        out = sitk.ReadImage(str(dst / "case.nii.gz"))
    return sitk.GetArrayFromImage(out).astype(np.uint8), report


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


# ----- later stages (filled in as stages 2-4 land) -------------------------------------
# Each entry: (key, module, function). The function is called as fn(context) with a dict
# {"image", "labels", "geometry", "output_folder", "inputs", "results"} and returns a
# JSON-serialisable dict. Missing modules are reported as "not installed", not as errors.
STAGES: list[tuple[str, str, str]] = [
    ("implant_planning", ".headless_stages", "plan_implants"),
]


def run_stages(context: dict[str, Any], log: Callable[[str], None]) -> dict[str, Any]:
    results: dict[str, Any] = {}
    context["results"] = results
    for key, module, func in STAGES:
        try:
            mod = importlib.import_module(module, package=__package__)
        except ImportError as exc:
            results[key] = {"status": "not installed", "detail": str(exc)}
            continue
        log(f"Running stage: {key}")
        try:
            results[key] = {"status": "ok", "result": getattr(mod, func)(context)}
        except Exception as exc:  # report, do not crash the batch
            results[key] = {"status": "failed", "detail": f"{type(exc).__name__}: {exc}"}
    return results


# ----- orchestration ------------------------------------------------------------------
def run(inputs: HeadlessInputs, log: Callable[[str], None] = print) -> HeadlessResult:
    from .models import VolumeGeometry

    res = HeadlessResult()
    out = Path(inputs.output_folder)
    out.mkdir(parents=True, exist_ok=True)

    log("Checking the CBCT...")
    img, cbct_report = read_cbct(inputs.cbct)
    res.reports.append(cbct_report)
    for label, path in (("Upper intraoral scan", inputs.upper_stl), ("Lower intraoral scan", inputs.lower_stl)):
        if path:
            from .stl_check import check_stl

            res.reports.append(check_stl(path, label=label))
    if inputs.xray:
        from .xray_check import check_xray

        res.reports.append(check_xray(inputs.xray))

    labels = None
    if res.ok and img is not None:
        if inputs.labels:
            labels, rep = load_labels(inputs.labels, img)
        elif inputs.nnunet_model:
            labels, rep = run_nnunet(img, inputs.nnunet_model, inputs.device, log)
        else:
            rep = CheckReport(subject="Segmentation")
            rep.error("no-segmentation", "Give --labels or --nnunet-model.")
        res.reports.append(rep)

    if labels is not None:
        seg_report = check_segmentation(labels, tuple(img.GetSpacing()))
        res.reports.append(seg_report)
        import SimpleITK as sitk

        lab_img = sitk.GetImageFromArray(labels)
        lab_img.CopyInformation(img)
        # useCompression=False: gzip timestamps would make the file differ run to run.
        sitk.WriteImage(lab_img, str(out / "segmentation.nrrd"), False)
        if inputs.export_stl:
            (out / "models").mkdir(exist_ok=True)
            for name, tris in labels_to_meshes(labels, img).items():
                write_binary_stl(out / "models" / f"{safe_name(name)}.stl", tris)
        if res.ok:
            ctx = {
                "image": img,
                "labels": labels,
                "geometry": VolumeGeometry.from_sitk(img),
                "output_folder": str(out),
                "inputs": inputs,
            }
            res.stages = run_stages(ctx, log)

    for p in sorted(out.rglob("*")):
        rel = p.relative_to(out).as_posix()
        if p.is_file() and not rel.startswith("run_report"):
            res.outputs_sha256[rel] = sha256_file(p)

    # The output folder is left out: it differs between runs but does not change any result.
    inputs_dict = {k: v for k, v in vars(inputs).items() if k != "output_folder"}
    report = {
        "app": "ImplantPlanner (headless)",
        "app_version": APP_VERSION,
        "inputs": {k: (Path(v).name if isinstance(v, str) and v else v) for k, v in inputs_dict.items()},
        "checks": [r.to_dict() for r in res.reports],
        "all_checks_passed": res.ok,
        "stages": res.stages,
        "outputs_sha256": res.outputs_sha256,
    }
    for c in report["checks"]:
        c["facts"].pop("sorted_files", None)
    (out / "run_report.json").write_text(dumps(report) + "\n", encoding="utf-8")
    (out / "run_report.txt").write_text("\n\n".join(r.to_text() for r in res.reports) + "\n", encoding="utf-8")
    log(f"Report saved to {out / 'run_report.txt'} ({'PASSED' if res.ok else 'FAILED'}).")
    return res
