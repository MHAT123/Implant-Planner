"""Align an intraoral scan (STL) to the CBCT, automatically and deterministically.

How it works
------------
1. **Target**: the exposed tooth surface from the CBCT segmentation (label 3 upper
   teeth or 4 lower teeth). For every tooth voxel face that touches background
   (label 0) we take the face centre, in LPS mm. Faces touching bone are roots in
   their sockets, which the intraoral scanner cannot see, so they are left out.
2. **Source**: the STL vertices, rounded to 1 micrometre, de-duplicated and thinned
   on a fixed 0.4 mm grid (first point per cell in sorted order).
3. **Initial alignment** (no randomness): centroids are matched and the principal
   axes of both point clouds are aligned. Principal axes have sign ambiguities and
   scans are partial, so a fixed list of candidate starts is tried: the 4 proper
   axis sign combinations, each also rotated by -20, 0 and +20 degrees about every
   axis. Each start runs a short ICP; the best few are refined fully.
4. **ICP**: trimmed point-to-point ICP (scipy cKDTree + Kabsch/SVD, float64). Only
   pairs closer than an adaptive cut-off are used, so gum, palate and scan
   artefacts that do not exist in the CBCT tooth surface are ignored.
5. **Accuracy report and refusal**: RMS of the matched scan points, how much of the
   scan matched (overlap), how much of the CBCT crown surface the scan covers
   (coverage) and, if a second clearly different solution scores almost as well,
   an ambiguity flag. Any metric outside its limit is an ERROR: the transform is
   still reported but must not be used.

Every number is computed in float64, every list has a fixed order, and no random
numbers or clocks are used: the same inputs always give the same transform.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Iterable

import numpy as np

from .models import VolumeGeometry
from .report import CheckReport, Level

TEETH_LABEL = {"upper": 3, "lower": 4}

# Limits. CBCT voxels are 0.2-0.5 mm and the segmentation surface is voxel-based,
# so a good fit is typically 0.1-0.3 mm RMS.
MAX_RMS_MM = 0.5  # above: refuse
WARN_RMS_MM = 0.3  # above: warn
INLIER_MM = 1.0  # a scan point within this distance of the CBCT tooth surface counts as matched
MIN_OVERLAP = 0.25  # fraction of scan points that must match (rest is gum/palate)
MIN_COVERAGE = 0.50  # fraction of CBCT crown surface the aligned scan must cover
AMBIGUITY_ROT_DEG = 5.0  # a competing solution this different...
AMBIGUITY_SCORE = 1.10  # ...scoring within 10 % of the best makes the result ambiguous
SOURCE_GRID_MM = 0.4
MAX_ITER = 60
TOL_MM = 1e-6


@dataclass
class RegistrationResult:
    matrix: np.ndarray  # 4x4, maps scan coordinates to CBCT LPS mm
    rms_mm: float
    overlap: float
    coverage: float
    report: CheckReport
    candidates: list[dict] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.report.ok

    def apply(self, points: np.ndarray) -> np.ndarray:
        return transform_points(self.matrix, points)


# ----------------------------------------------------------------------------- helpers
def transform_points(matrix: np.ndarray, points: np.ndarray) -> np.ndarray:
    points = np.asarray(points, dtype=np.float64)
    return points @ matrix[:3, :3].T + matrix[:3, 3]


def rigid_matrix(rotation: np.ndarray, translation: Iterable[float]) -> np.ndarray:
    m = np.eye(4)
    m[:3, :3] = rotation
    m[:3, 3] = np.asarray(translation, dtype=np.float64)
    return m


def rotation_about(axis: int, degrees: float) -> np.ndarray:
    a = np.deg2rad(degrees)
    c, s = np.cos(a), np.sin(a)
    i, j = [k for k in range(3) if k != axis]
    r = np.eye(3)
    r[i, i], r[i, j], r[j, i], r[j, j] = c, -s, s, c
    return r


def rotation_angle_deg(r: np.ndarray) -> float:
    return float(np.degrees(np.arccos(np.clip((np.trace(r) - 1) / 2, -1.0, 1.0))))


def kabsch(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Best rigid transform (4x4) mapping src onto dst (least squares)."""
    cs, cd = src.mean(axis=0), dst.mean(axis=0)
    h = (src - cs).T @ (dst - cd)
    u, _, vt = np.linalg.svd(h)
    d = np.sign(np.linalg.det(vt.T @ u.T)) or 1.0
    r = vt.T @ np.diag([1.0, 1.0, d]) @ u.T
    return rigid_matrix(r, cd - r @ cs)


def grid_thin(points: np.ndarray, cell_mm: float) -> np.ndarray:
    """Keep one point per grid cell (the first in lexicographic order). Deterministic."""
    pts = np.unique(np.round(np.asarray(points, dtype=np.float64), 3), axis=0)  # sorted
    keys = np.floor(pts / cell_mm).astype(np.int64)
    _, first = np.unique(keys, axis=0, return_index=True)
    return pts[np.sort(first)]


# ----------------------------------------------------------------------------- target
def crown_surface_points(labels: np.ndarray, geometry: VolumeGeometry, jaw: str) -> np.ndarray:
    """Centres of tooth voxel faces that touch background, in LPS mm, sorted."""
    tooth = labels == TEETH_LABEL[jaw]
    background = labels == 0
    out = []
    for axis in range(3):  # array axes are (k, j, i)
        for step in (-1, 1):
            nb = np.zeros_like(background)
            src = [slice(None)] * 3
            dst = [slice(None)] * 3
            if step == 1:
                src[axis], dst[axis] = slice(1, None), slice(None, -1)
            else:
                src[axis], dst[axis] = slice(None, -1), slice(1, None)
            nb[tuple(dst)] = background[tuple(src)]
            kji = np.argwhere(tooth & nb).astype(np.float64)
            kji[:, axis] += 0.5 * step
            out.append(kji[:, ::-1])  # -> (i, j, k)
    if not out or sum(len(o) for o in out) == 0:
        return np.zeros((0, 3))
    ijk = np.concatenate(out)
    lps = geometry.ijk_to_lps(ijk)
    return np.unique(np.round(lps, 4), axis=0)


def stl_points(path: str | os.PathLike) -> np.ndarray:
    from .stl_check import read_stl

    tris = read_stl(path)
    return grid_thin(tris.reshape(-1, 3), SOURCE_GRID_MM)


# ----------------------------------------------------------------------------- ICP
def _icp(src: np.ndarray, tree, tgt: np.ndarray, start: np.ndarray, iters: int):
    m = start.copy()
    cut = None
    prev = np.inf
    for _ in range(iters):
        moved = transform_points(m, src)
        d, idx = tree.query(moved, k=1)
        med = float(np.median(d))
        cut = max(3.0 * med, INLIER_MM) if cut is None else max(min(cut, 3.0 * med), INLIER_MM)
        keep = d < cut
        if keep.sum() < 10:
            break
        step = kabsch(moved[keep], tgt[idx[keep]])
        m = step @ m
        err = float(np.sqrt(np.mean(d[keep] ** 2)))
        if abs(prev - err) < TOL_MM:
            break
        prev = err
    return m


def _score(src, tree, m):
    d, _ = tree.query(transform_points(m, src), k=1)
    inl = d < INLIER_MM
    overlap = float(inl.mean())
    rms = float(np.sqrt(np.mean(d[inl] ** 2))) if inl.any() else np.inf
    # Lower is better: RMS of matched points, penalised when little of the scan matches.
    return rms / max(overlap, 1e-6), rms, overlap


def _principal_axes(p: np.ndarray) -> np.ndarray:
    c = p - p.mean(axis=0)
    w, v = np.linalg.eigh(c.T @ c / len(p))
    v = v[:, np.argsort(-w)]  # largest variance first
    # Fix each eigenvector's sign deterministically: largest |component| positive.
    for col in range(3):
        if v[np.argmax(np.abs(v[:, col])), col] < 0:
            v[:, col] *= -1
    if np.linalg.det(v) < 0:
        v[:, 2] *= -1
    return v


def candidate_starts(src: np.ndarray, tgt: np.ndarray) -> list[np.ndarray]:
    """Fixed, ordered list of initial transforms (the 'fixed-seed' initial alignment)."""
    vs, vt = _principal_axes(src), _principal_axes(tgt)
    cs, ct = src.mean(axis=0), tgt.mean(axis=0)
    starts = []
    for flips in ((1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)):
        base = vt @ np.diag(flips) @ vs.T
        for axis in range(3):
            for deg in (0.0, -20.0, 20.0):
                if deg == 0.0 and axis > 0:
                    continue
                r = rotation_about(axis, deg) @ base
                starts.append(rigid_matrix(r, ct - r @ cs))
    return starts


def register_points(
    source: np.ndarray,
    target: np.ndarray,
    label: str = "Intraoral scan to CBCT alignment",
) -> RegistrationResult:
    """Register scan points (source) to CBCT crown surface points (target)."""
    from scipy.spatial import cKDTree

    report = CheckReport(subject=label)
    source = np.asarray(source, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    if len(source) < 50 or len(target) < 50:
        report.error(
            "too-few-points",
            f"Not enough surface to align (scan {len(source)} points, CBCT teeth {len(target)} points).",
        )
        return RegistrationResult(np.eye(4), np.inf, 0.0, 0.0, report)

    tree = cKDTree(target)
    coarse_src = grid_thin(source, 1.5)
    results = []
    for n, start in enumerate(candidate_starts(source, target)):
        m = _icp(coarse_src, tree, target, start, 20)
        s, rms, ov = _score(coarse_src, tree, m)
        results.append((s, n, m))
    results.sort(key=lambda t: (t[0], t[1]))  # stable tie-break on candidate number

    refined = []
    for _, n, m in results[:4]:
        m = _icp(source, tree, target, m, MAX_ITER)
        s, rms, ov = _score(source, tree, m)
        refined.append((s, n, m, rms, ov))
    refined.sort(key=lambda t: (t[0], t[1]))
    best_s, best_n, best_m, rms, overlap = refined[0]

    # Coverage: how much of the CBCT crown surface lies under the aligned scan.
    moved = transform_points(best_m, source)
    d_back, _ = cKDTree(moved).query(target, k=1)
    coverage = float(np.mean(d_back < INLIER_MM))

    # Ambiguity: a clearly different solution that scores almost as well.
    ambiguous = None
    for s, n, m, _, _ in refined[1:]:
        diff = m @ np.linalg.inv(best_m)
        if rotation_angle_deg(diff[:3, :3]) > AMBIGUITY_ROT_DEG and s <= best_s * AMBIGUITY_SCORE:
            ambiguous = (n, s, rotation_angle_deg(diff[:3, :3]))
            break

    report.facts.update(
        {
            "matrix_scan_to_cbct_lps": np.round(best_m, 6).tolist(),
            "rms_mm": round(rms, 4),
            "overlap_fraction": round(overlap, 4),
            "coverage_fraction": round(coverage, 4),
            "scan_points_used": int(len(source)),
            "cbct_surface_points": int(len(target)),
            "candidate_starts": len(results),
            "chosen_start": int(best_n),
            "limits": {
                "max_rms_mm": MAX_RMS_MM,
                "warn_rms_mm": WARN_RMS_MM,
                "inlier_mm": INLIER_MM,
                "min_overlap": MIN_OVERLAP,
                "min_coverage": MIN_COVERAGE,
            },
        }
    )

    if not np.isfinite(rms) or rms > MAX_RMS_MM:
        report.error(
            "rms-too-high",
            f"Fit error {rms:.2f} mm is above the {MAX_RMS_MM} mm limit. The scan is not aligned; "
            "align it manually or check that the scan and CBCT are of the same patient and jaw.",
        )
    elif rms > WARN_RMS_MM:
        report.warn("rms-high", f"Fit error {rms:.2f} mm is acceptable but above {WARN_RMS_MM} mm. Check visually.")
    if overlap < MIN_OVERLAP:
        report.error(
            "low-overlap",
            f"Only {overlap:.0%} of the scan matches the CBCT teeth (minimum {MIN_OVERLAP:.0%}).",
        )
    if coverage < MIN_COVERAGE:
        report.error(
            "low-coverage",
            f"The scan covers only {coverage:.0%} of the CBCT crown surface (minimum {MIN_COVERAGE:.0%}). "
            "Wrong jaw, wrong patient, or a very partial scan.",
        )
    if ambiguous is not None:
        report.error(
            "ambiguous",
            f"Two different alignments ({ambiguous[2]:.0f} degrees apart) fit almost equally well. "
            "Refusing to choose automatically.",
        )
    if report.ok:
        report.info(
            "aligned",
            f"Aligned: fit error {rms:.2f} mm RMS, {overlap:.0%} of scan matched, "
            f"{coverage:.0%} of CBCT crown surface covered.",
        )
    report.info(
        "metal-note",
        "Metal crowns and fillings blur the CBCT tooth surface; fit error is measured on the teeth as segmented.",
    )
    return RegistrationResult(best_m, rms, overlap, coverage, report,
                              [{"start": int(n), "score": round(float(s), 6)} for s, n, *_ in refined])


def register_stl_to_cbct(
    stl_path: str | os.PathLike,
    labels: np.ndarray,
    geometry: VolumeGeometry,
    jaw: str,
) -> RegistrationResult:
    """Full step: read the STL, extract the CBCT crown surface, register, report."""
    from .stl_check import check_stl

    label = f"{jaw.capitalize()} intraoral scan to CBCT alignment"
    pre = check_stl(stl_path, label=label)
    if not pre.ok:
        return RegistrationResult(np.eye(4), np.inf, 0.0, 0.0, pre)
    target = crown_surface_points(labels, geometry, jaw)
    result = register_points(stl_points(stl_path), target, label=label)
    result.report.facts["stl_fingerprint_sha256"] = pre.facts.get("fingerprint_sha256")
    return result


def save_transformed_stl(src_path, dst_path, matrix: np.ndarray) -> None:
    """Write the scan moved into CBCT LPS coordinates (binary STL, same triangle order)."""
    import struct

    from .stl_check import read_stl

    tris = read_stl(src_path)
    moved = transform_points(matrix, tris.reshape(-1, 3)).reshape(-1, 3, 3)
    n = np.cross(moved[:, 1] - moved[:, 0], moved[:, 2] - moved[:, 0])
    ln = np.linalg.norm(n, axis=1, keepdims=True)
    n = np.divide(n, ln, out=np.zeros_like(n), where=ln > 0)
    rec = np.zeros(len(moved), dtype=[("normal", "<f4", (3,)), ("v", "<f4", (3, 3)), ("attr", "<u2")])
    rec["normal"], rec["v"] = n, moved
    with open(dst_path, "wb") as f:
        f.write(b"ImplantPlanner aligned scan (LPS mm)".ljust(80, b" "))
        f.write(struct.pack("<I", len(moved)))
        f.write(rec.tobytes())


__all__ = [
    "RegistrationResult",
    "register_points",
    "register_stl_to_cbct",
    "crown_surface_points",
    "save_transformed_stl",
    "Level",
]
