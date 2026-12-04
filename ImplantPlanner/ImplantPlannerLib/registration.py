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
TIGHT_CUT_MM = 0.5  # final refinement: only pairs closer than this steer the fit
INLIER_MM = 1.0  # a scan point within this distance of the CBCT tooth surface counts as matched
MIN_OVERLAP = 0.25  # fraction of scan points that must match (rest is gum/palate)
MIN_COVERAGE = 0.50  # full arch: fraction of CBCT crown surface the aligned scan must cover
# Partial scans (quadrant, sextant, a few teeth) cover less of the jaw. They are accepted
# when, inside the region they span, they cover most of the CBCT tooth surface, and they
# match enough tooth (about two teeth) to fix the position.
REGION_MM = 4.0  # CBCT crown points this close to the aligned scan form "the scanned region"
MIN_LOCAL_COVERAGE = 0.65
MAX_RMS_PARTIAL_MM = 0.40  # partial scans have less shape to lock onto: stricter fit limit
MIN_MATCHED_AREA_MM2 = 150.0
ANCHOR_GRID_MM = 5.0
UP_ANCHOR_GRID_MM = 8.0  # spacing of candidate scan centres on the CBCT crown surface
COARSE_ITER = 10
COARSE_SCAN_MM = 2.5  # scan thinning for the coarse search
COARSE_TARGET_MM = 1.0  # CBCT surface thinning for the coarse search
REFINE_DISTINCT = 8
JITTER_SEEDS = 12
JITTER_DEG = (-30.0, -15.0, 15.0, 30.0)
AMBIGUITY_MM = 2.0  # or moved this far at the scan centre...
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
def _icp(src: np.ndarray, tree, tgt: np.ndarray, start: np.ndarray, iters: int, fixed_cut: float | None = None):
    m = start.copy()
    cut = None
    prev = np.inf
    for _ in range(iters):
        moved = transform_points(m, src)
        d, idx = tree.query(moved, k=1, workers=-1)
        med = float(np.median(d))
        if fixed_cut is not None:
            cut = fixed_cut
        else:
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


def surface_normals(points: np.ndarray, tree, k: int = 12) -> np.ndarray:
    """Unit normals from the k nearest neighbours (smallest principal axis). Sign is irrelevant
    for point-to-plane ICP. Deterministic (eigh on fixed neighbourhoods)."""
    _, idx = tree.query(points, k=min(k, len(points)), workers=-1)
    nb = points[idx] - points[idx].mean(axis=1, keepdims=True)
    cov = np.einsum("nki,nkj->nij", nb, nb)
    _, v = np.linalg.eigh(cov)
    return v[:, :, 0]


def _rodrigues(w: np.ndarray) -> np.ndarray:
    """Rotation matrix for the rotation vector w (radians), right-handed."""
    theta = float(np.linalg.norm(w))
    if theta < 1e-12:
        return np.eye(3)
    k = w / theta
    kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(theta) * kx + (1 - np.cos(theta)) * kx @ kx


def _icp_plane(src: np.ndarray, tree, tgt: np.ndarray, normals: np.ndarray, start: np.ndarray, iters: int):
    """Trimmed point-to-plane ICP (linearised small-angle step). Converges from further away
    than point-to-point, so it is used for the coarse search."""
    m = start.copy()
    cut = None
    for _ in range(iters):
        moved = transform_points(m, src)
        d, idx = tree.query(moved, k=1, workers=-1)
        med = float(np.median(d))
        cut = max(3.0 * med, INLIER_MM) if cut is None else max(min(cut, 3.0 * med), INLIER_MM)
        keep = d < cut
        if keep.sum() < 10:
            break
        p, q, n = moved[keep], tgt[idx[keep]], normals[idx[keep]]
        c = p.mean(axis=0)  # linearise about the scan centre, not the far-away origin
        pc = p - c
        a = np.hstack([np.cross(pc, n), n])
        b = np.einsum("ij,ij->i", q - p, n)
        x = np.linalg.solve(a.T @ a + 1e-9 * np.eye(6), a.T @ b)
        w = np.clip(x[:3], -0.2, 0.2)  # at most ~11 degrees per axis per step
        r = _rodrigues(w)
        step = rigid_matrix(r, c + x[3:] - r @ c)
        m = step @ m
        if np.linalg.norm(x) < 1e-7:
            break
    return m


def _score(src, tree, m):
    d, _ = tree.query(transform_points(m, src), k=1, workers=-1)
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
    """Fixed, ordered list of whole-arch initial transforms (the 'fixed-seed' initial alignment)."""
    vs, vt = _principal_axes(src), _principal_axes(tgt)
    cs, ct = src.mean(axis=0), tgt.mean(axis=0)
    starts = []
    for flips in FLIPS:
        base = vt @ np.diag(flips) @ vs.T
        for axis in range(3):
            for deg in (0.0, -20.0, 20.0):
                if deg == 0.0 and axis > 0:
                    continue
                r = rotation_about(axis, deg) @ base
                starts.append(rigid_matrix(r, ct - r @ cs))
    return starts


FLIPS = ((1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1))


def partial_starts(src: np.ndarray, tgt: np.ndarray, tree) -> list[np.ndarray]:
    """Starts for a scan that covers only part of the arch (quadrant, sextant, a few teeth).

    The CBCT crown surface is thinned on a fixed 4 mm grid; each grid point is a possible
    centre for the scan. Around each centre, the CBCT patch the size of the scan gives
    local principal axes, and the scan's axes are matched to them (4 sign choices).
    Fixed grid, fixed order: deterministic.
    """
    cs = src.mean(axis=0)
    vs = _principal_axes(src)
    radius = float(np.max(np.linalg.norm(src - cs, axis=1)))
    radius = min(max(radius, 6.0), 40.0)
    starts = []
    for centre in grid_thin(tgt, ANCHOR_GRID_MM):
        idx = tree.query_ball_point(centre, radius)
        if len(idx) < 20:
            continue
        patch = tgt[np.sort(np.asarray(idx))]
        pc = patch.mean(axis=0)
        vt = _principal_axes(patch)
        for flips in FLIPS:
            r = vt @ np.diag(flips) @ vs.T
            starts.append(rigid_matrix(r, pc - r @ cs))
    return starts


def _rotation_between(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Smallest rotation taking unit vector a onto unit vector b."""
    a = a / np.linalg.norm(a)
    b = b / np.linalg.norm(b)
    v = np.cross(a, b)
    c = float(np.dot(a, b))
    if np.linalg.norm(v) < 1e-9:
        if c > 0:
            return np.eye(3)
        perp = np.cross(a, [1.0, 0.0, 0.0] if abs(a[0]) < 0.9 else [0.0, 1.0, 0.0])
        return _rodrigues(np.pi * perp / np.linalg.norm(perp))
    return _rodrigues(np.arctan2(np.linalg.norm(v), c) * v / np.linalg.norm(v))


def up_starts(src: np.ndarray, tgt: np.ndarray, tree, source_up: np.ndarray, target_up: np.ndarray,
              signs: tuple[float, ...] = (1.0, -1.0)) -> list[np.ndarray]:
    """Starts that use the occlusal direction, for partial scans.

    An intraoral scan is an open surface whose normals face the scanner, so its mean normal
    points roughly occlusally; in the CBCT (patient coordinates) the occlusal direction of
    the lower teeth is superior and of the upper teeth inferior. With that direction matched
    only the turn about it is unknown: 12 fixed turns (30 degrees apart), at CBCT tooth
    surface anchors on a fixed 8 mm grid, both normal signs (in case the STL winding is
    inverted). Fixed lists, fixed order: deterministic.
    """
    cs = src.mean(axis=0)
    radius = float(np.max(np.linalg.norm(src - cs, axis=1)))
    radius = min(max(radius, 6.0), 40.0)
    starts = []
    for sign in signs:
        r0 = _rotation_between(sign * np.asarray(source_up, dtype=np.float64), np.asarray(target_up, dtype=np.float64))
        for centre in grid_thin(tgt, UP_ANCHOR_GRID_MM):
            idx = tree.query_ball_point(centre, radius)
            if len(idx) < 20:
                continue
            pc = tgt[np.sort(np.asarray(idx))].mean(axis=0)
            for k in range(12):
                r = _rodrigues(np.radians(30.0 * k) * np.asarray(target_up, dtype=np.float64)) @ r0
                starts.append(rigid_matrix(r, pc - r @ cs))
    return starts


def _pose_distance(a: np.ndarray, b: np.ndarray, src_centre: np.ndarray) -> tuple[float, float]:
    """(rotation degrees, mm moved at the scan centre) between two poses."""
    diff = a @ np.linalg.inv(b)
    ca, cb = transform_points(a, src_centre[None])[0], transform_points(b, src_centre[None])[0]
    return rotation_angle_deg(diff[:3, :3]), float(np.linalg.norm(ca - cb))


def _distinct(pose, chosen, centre) -> bool:
    for m in chosen:
        deg, mm = _pose_distance(pose, m, centre)
        if deg <= AMBIGUITY_ROT_DEG and mm <= AMBIGUITY_MM:
            return False
    return True


def register_points(
    source: np.ndarray,
    target: np.ndarray,
    label: str = "Intraoral scan to CBCT alignment",
    target_point_area_mm2: float = 0.25,
    source_up: np.ndarray | None = None,
    target_up: np.ndarray | None = None,
) -> RegistrationResult:
    """Register scan points (source) to CBCT crown surface points (target).

    Works for full-arch and partial scans. Whole-arch starts and partial-scan starts
    are both tried; the best fit wins. The scan is then classed as "full arch"
    (covers at least MIN_COVERAGE of the CBCT crown surface) or "partial", and the
    matching acceptance limits are applied.
    """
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
    coarse_src = grid_thin(source, COARSE_SCAN_MM)
    coarse_tgt = grid_thin(target, COARSE_TARGET_MM)
    coarse_tree = cKDTree(coarse_tgt)
    coarse_n = surface_normals(coarse_tgt, coarse_tree)
    centre = source.mean(axis=0)

    def coarse(start, plane_only):
        runs = [] if plane_only else [_icp(coarse_src, coarse_tree, coarse_tgt, start, COARSE_ITER)]
        runs.append(_icp_plane(coarse_src, coarse_tree, coarse_tgt, coarse_n, start, COARSE_ITER))
        return runs

    def search(starts, plane_only, first_id):
        """Coarse ICP from every start, a fixed jitter around the best distinct poses,
        then full refinement of the best distinct poses. Returns refined candidates."""
        results, k = [], first_id
        for start in starts:
            for m in coarse(start, plane_only):
                results.append((_score(coarse_src, tree, m)[0], k, m))  # scored on the full surface
                k += 1
        results.sort(key=lambda t: (t[0], t[1]))  # stable tie-break on candidate number
        seeds = []
        for s, n, m in results:
            if _distinct(m, [q[2] for q in seeds], centre):
                seeds.append((s, n, m))
            if len(seeds) == JITTER_SEEDS:
                break
        for s0, n0, m0 in seeds:
            c = transform_points(m0, centre[None])[0]
            for axis in range(3):
                for deg in JITTER_DEG:
                    r = rotation_about(axis, deg)
                    jitter = rigid_matrix(r, c - r @ c)
                    for m in coarse(jitter @ m0, False):
                        results.append((_score(coarse_src, tree, m)[0], k, m))
                        k += 1
        results.sort(key=lambda t: (t[0], t[1]))
        picked = []
        for s, n, m in results:
            if _distinct(m, [q[2] for q in picked], centre):
                picked.append((s, n, m))
            if len(picked) == REFINE_DISTINCT:
                break
        out = []
        for _, n, m in picked:
            m = _icp(source, tree, target, m, MAX_ITER)
            # Final pass with a tight cut-off: only scan points on the teeth steer the fit,
            # so gum, vestibule and palate near the teeth cannot pull it off.
            m = _icp(source, tree, target, m, MAX_ITER, fixed_cut=TIGHT_CUT_MM)
            s, rms, ov = _score(source, tree, m)
            out.append((s, n, m, rms, ov))
        return out, k

    def good_enough(cands, full_arch_only):
        s, n, m, rms, ov = min(cands, key=lambda t: (t[0], t[1]))
        d_back, _ = cKDTree(transform_points(m, source)).query(target, k=1, workers=-1)
        cov = float(np.mean(d_back < INLIER_MM))
        if full_arch_only:
            return cov >= MIN_COVERAGE and rms <= WARN_RMS_MM and ov >= MIN_OVERLAP
        local = float(np.sum(d_back < INLIER_MM) / max(np.sum(d_back < REGION_MM), 1))
        return rms <= WARN_RMS_MM and ov >= MIN_OVERLAP and local >= MIN_LOCAL_COVERAGE

    # Stage 1: whole-arch starts. Stage 2 (if stage 1 did not give a good full-arch fit):
    # occlusal-direction starts. Stage 3 (if still no good fit): local principal-axis
    # starts all over the dentition. The stages run in a fixed order with fixed lists.
    stages_run = ["whole arch"]
    refined, next_id = search(candidate_starts(source, target), False, 0)
    n_starts = len(candidate_starts(source, target))
    if not good_enough(refined, True):
        if source_up is not None and target_up is not None and np.linalg.norm(source_up) > 0:
            # The scan's own normals first; the reversed direction only if that fails
            # (an STL written with inverted triangle winding).
            for sign, name in ((1.0, "occlusal direction"), (-1.0, "occlusal direction, reversed normals")):
                ups = up_starts(source, coarse_tgt, coarse_tree, source_up, target_up, signs=(sign,))
                more, next_id = search(ups, True, next_id)
                refined += more
                n_starts += len(ups)
                stages_run.append(name)
                if good_enough(refined, False):
                    break
        if not good_enough(refined, False):
            loc = partial_starts(source, coarse_tgt, coarse_tree)
            more, next_id = search(loc, False, next_id)
            refined += more
            n_starts += len(loc)
            stages_run.append("local axes")
    refined.sort(key=lambda t: (t[0], t[1]))
    # Keep one candidate per distinct pose (stages can converge to the same fit).
    uniq = []
    for cand in refined:
        if _distinct(cand[2], [q[2] for q in uniq], centre):
            uniq.append(cand)
    refined = uniq
    best_s, best_n, best_m, rms, overlap = refined[0]

    # Coverage: how much of the CBCT crown surface lies under the aligned scan,
    # over the whole jaw and over the region the scan spans.
    moved = transform_points(best_m, source)
    d_back, _ = cKDTree(moved).query(target, k=1, workers=-1)
    covered = d_back < INLIER_MM
    coverage = float(np.mean(covered))
    region = d_back < REGION_MM
    local_coverage = float(covered.sum() / max(region.sum(), 1))
    matched_area = float(covered.sum() * target_point_area_mm2)
    partial = coverage < MIN_COVERAGE
    # Which side(s) of the patient the scan covers (LPS: +x is the patient's left),
    # measured from the CBCT dentition's own midline.
    mid_x = float(np.median(target[:, 0]))
    cov_x = target[covered, 0]
    sides = []
    if len(cov_x):
        if np.mean(cov_x < mid_x - 3.0) > 0.15:
            sides.append("right")
        if np.mean(cov_x > mid_x + 3.0) > 0.15:
            sides.append("left")
        if not sides:
            sides = ["front"]

    # Ambiguity: a clearly different pose that scores almost as well.
    ambiguous = None
    for s, n, m, _, _ in refined[1:]:
        deg, mm = _pose_distance(m, best_m, centre)
        if (deg > AMBIGUITY_ROT_DEG or mm > AMBIGUITY_MM) and s <= best_s * AMBIGUITY_SCORE:
            ambiguous = (n, s, deg, mm)
            break

    report.facts.update(
        {
            "matrix_scan_to_cbct_lps": np.round(best_m, 6).tolist(),
            "scan_extent": "partial" if partial else "full arch",
            "patient_sides": sides,
            "rms_mm": round(rms, 4),
            "overlap_fraction": round(overlap, 4),
            "coverage_fraction": round(coverage, 4),
            "local_coverage_fraction": round(local_coverage, 4),
            "matched_crown_area_mm2": round(matched_area, 1),
            "scan_points_used": int(len(source)),
            "cbct_surface_points": int(len(target)),
            "candidate_starts": n_starts,
            "search_stages": stages_run,
            "chosen_start": int(best_n),
            "runner_up_score_ratio": round(float(refined[1][0] / best_s), 4) if len(refined) > 1 else None,
            "limits": {
                "max_rms_mm": MAX_RMS_MM,
                "warn_rms_mm": WARN_RMS_MM,
                "inlier_mm": INLIER_MM,
                "min_overlap": MIN_OVERLAP,
                "min_coverage_full_arch": MIN_COVERAGE,
                "min_local_coverage_partial": MIN_LOCAL_COVERAGE,
                "max_rms_mm_partial": MAX_RMS_PARTIAL_MM,
                "min_matched_area_mm2_partial": MIN_MATCHED_AREA_MM2,
                "ambiguity_score_ratio": AMBIGUITY_SCORE,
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
    if partial:
        if np.isfinite(rms) and MAX_RMS_PARTIAL_MM < rms <= MAX_RMS_MM:
            report.error(
                "rms-too-high",
                f"Fit error {rms:.2f} mm is above the {MAX_RMS_PARTIAL_MM} mm limit for a partial scan. "
                "The scan is not aligned; scan more teeth or align it manually.",
            )
        if matched_area < MIN_MATCHED_AREA_MM2:
            report.error(
                "too-little-tooth",
                f"The scan matches only {matched_area:.0f} mm^2 of tooth surface (minimum "
                f"{MIN_MATCHED_AREA_MM2:.0f} mm^2, about two teeth). Scan at least two teeth next to the site.",
            )
        if local_coverage < MIN_LOCAL_COVERAGE:
            report.error(
                "low-coverage",
                f"Where the scan sits, it covers only {local_coverage:.0%} of the CBCT tooth surface "
                f"(minimum {MIN_LOCAL_COVERAGE:.0%}). Wrong jaw, wrong patient, or teeth changed since the CBCT.",
            )
        elif report.ok:
            report.info(
                "partial-scan",
                f"Partial scan: it covers {coverage:.0%} of the CBCT crown surface. "
                "Guides and checks only use the scanned area.",
            )
    if ambiguous is not None:
        report.error(
            "ambiguous",
            f"Two different positions ({ambiguous[2]:.0f} degrees, {ambiguous[3]:.1f} mm apart) fit almost equally "
            "well. Refusing to choose automatically; scan more teeth or name the jaw.",
        )
    if report.ok:
        report.info(
            "aligned",
            f"Aligned: fit error {rms:.2f} mm RMS, {overlap:.0%} of scan matched, "
            f"{(local_coverage if partial else coverage):.0%} of the "
            f"{'scanned region of the ' if partial else ''}CBCT crown surface covered.",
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
    from .stl_check import read_stl

    tris = read_stl(stl_path)
    source_up = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]).sum(axis=0)
    # Occlusal direction in the CBCT: lower teeth face superior (+z in LPS), upper inferior.
    target_up = np.array([0.0, 0.0, 1.0 if jaw == "lower" else -1.0])
    sp = sorted(float(v) for v in geometry.spacing)
    face_area = (sp[0] * sp[1] + sp[0] * sp[2] + sp[1] * sp[2]) / 3.0
    result = register_points(stl_points(stl_path), target, label=label, target_point_area_mm2=face_area,
                             source_up=source_up, target_up=target_up)
    result.report.facts["stl_fingerprint_sha256"] = pre.facts.get("fingerprint_sha256")
    result.report.facts["region"] = describe_region(jaw, result.report.facts)
    return result


QUADRANT = {("upper", "right"): 1, ("upper", "left"): 2, ("lower", "left"): 3, ("lower", "right"): 4}


def describe_region(jaw: str, facts: dict) -> str:
    """Plain words for what the scan covers, e.g. 'full lower arch' or 'lower right (Q4)'."""
    if facts.get("scan_extent") == "full arch":
        return f"full {jaw} arch"
    sides = facts.get("patient_sides") or []
    if sides == ["front"]:
        return f"{jaw} front teeth"
    if len(sides) == 2:
        return f"{jaw} front and both sides (partial)"
    if len(sides) == 1:
        return f"{jaw} {sides[0]} (Q{QUADRANT[(jaw, sides[0])]})"
    return f"{jaw} (partial)"


def merge_stls(paths: list[str | os.PathLike], dst: str | os.PathLike) -> None:
    """Concatenate several aligned scans of one jaw into one STL (in the given order)."""
    import struct

    from .stl_check import read_stl

    tris = np.concatenate([read_stl(p) for p in paths]) if paths else np.zeros((0, 3, 3))
    n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    ln = np.linalg.norm(n, axis=1, keepdims=True)
    n = np.divide(n, ln, out=np.zeros_like(n), where=ln > 0)
    rec = np.zeros(len(tris), dtype=[("normal", "<f4", (3,)), ("v", "<f4", (3, 3)), ("attr", "<u2")])
    rec["normal"], rec["v"] = n, tris
    with open(dst, "wb") as f:
        f.write(b"ImplantPlanner merged aligned scans (LPS mm)".ljust(80, b" "))
        f.write(struct.pack("<I", len(tris)))
        f.write(rec.tobytes())


def site_scan_support(scan_tris_lps: np.ndarray, platform_lps, axis_lps, radius_mm: float = 12.0) -> dict:
    """How well a scan covers an implant site, for the guide.

    Works in the plane across the implant axis. Returns the distance from the implant axis
    to the nearest scan point, and the widest open arc (degrees) around the site with no
    scan surface within radius_mm. A site between scanned teeth has scan on opposite sides
    (open arc well under 180 degrees, or about 180 for a hole one tooth wide); a site
    past the end of a partial scan has scan on one side only (open arc over 200 degrees).
    """
    pts = np.asarray(scan_tris_lps, dtype=np.float64).reshape(-1, 3)
    a = np.asarray(axis_lps, dtype=np.float64)
    a = a / np.linalg.norm(a)
    rel = pts - np.asarray(platform_lps, dtype=np.float64)
    across = rel - np.outer(rel @ a, a)
    dist = np.linalg.norm(across, axis=1)
    near = dist <= radius_mm
    u = np.cross(a, [1.0, 0.0, 0.0] if abs(a[0]) < 0.9 else [0.0, 1.0, 0.0])
    u /= np.linalg.norm(u)
    v = np.cross(a, u)
    ang = np.sort(np.degrees(np.arctan2(across[near] @ v, across[near] @ u)))
    if len(ang) == 0:
        open_arc = 360.0
    else:
        gaps = np.diff(np.concatenate([ang, [ang[0] + 360.0]]))
        open_arc = float(gaps.max())
    return {
        "nearest_scan_mm": float(dist.min()) if len(dist) else float("inf"),
        "open_arc_deg": round(open_arc, 1),
    }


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
