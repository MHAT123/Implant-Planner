"""Measurement helpers for the viewer (pure numpy, LPS mm, deterministic)."""

from __future__ import annotations

import numpy as np

from .models import VolumeGeometry


def distance_mm(a, b) -> float:
    return float(np.linalg.norm(np.asarray(b, np.float64) - np.asarray(a, np.float64)))


def angle_deg(a, vertex, b) -> float:
    """Angle at vertex between rays vertex->a and vertex->b."""
    u = np.asarray(a, np.float64) - np.asarray(vertex, np.float64)
    v = np.asarray(b, np.float64) - np.asarray(vertex, np.float64)
    c = float(np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v)))
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


def label_points(labels: np.ndarray, geometry: VolumeGeometry, value: int) -> np.ndarray:
    """LPS centres of all voxels with this label, in fixed (C) order."""
    kji = np.argwhere(labels == value)
    return geometry.ijk_to_lps(kji[:, ::-1].astype(np.float64))


def nearest_label_distance(point_lps, labels: np.ndarray, geometry: VolumeGeometry, value: int = 5,
                           chunk: int = 200_000) -> tuple[float, np.ndarray | None]:
    """(distance mm, nearest voxel centre LPS) from a point to a label (default: mandibular canal).

    Measured to voxel centres, so the true surface distance is up to half a voxel
    diagonal smaller; the clearance this reports is therefore not an underestimate
    of the risk by more than that. Returns (inf, None) if the label is absent.
    """
    pts = label_points(labels, geometry, value)
    if len(pts) == 0:
        return float("inf"), None
    p = np.asarray(point_lps, np.float64)
    best, best_i = np.inf, -1
    for s in range(0, len(pts), chunk):
        d = np.linalg.norm(pts[s : s + chunk] - p, axis=1)
        i = int(np.argmin(d))  # first minimum: deterministic tie-break
        if d[i] < best:
            best, best_i = float(d[i]), s + i
    return best, pts[best_i]


def line_profile(volume: np.ndarray, geometry: VolumeGeometry, a, b, step_mm: float = 0.1) -> tuple[np.ndarray, np.ndarray]:
    """Grey values along a line (trilinear). Returns (distance from a in mm, values)."""
    from .reformat import sample

    a = np.asarray(a, np.float64)
    b = np.asarray(b, np.float64)
    length = np.linalg.norm(b - a)
    s = np.arange(0.0, length + 1e-9, step_mm)
    pts = a + np.outer(s / max(length, 1e-12), b - a)
    return s, sample(volume, geometry, pts, order=1)


def mean_density(volume: np.ndarray, geometry: VolumeGeometry, centre_lps, radius_mm: float) -> float:
    """Mean grey value in a sphere (CBCT grey values are not calibrated Hounsfield units)."""
    c = geometry.lps_to_ijk(np.asarray(centre_lps, np.float64)[None])[0]
    sp = np.asarray(geometry.spacing, np.float64)
    r = np.ceil(radius_mm / sp).astype(int)
    lo = np.maximum(np.floor(c).astype(int) - r, 0)
    hi = np.minimum(np.ceil(c).astype(int) + r, np.array(volume.shape[::-1]) - 1)
    kk, jj, ii = np.mgrid[lo[2] : hi[2] + 1, lo[1] : hi[1] + 1, lo[0] : hi[0] + 1]
    ijk = np.stack([ii, jj, kk], axis=-1).reshape(-1, 3).astype(np.float64)
    d = np.linalg.norm(geometry.ijk_to_lps(ijk) - geometry.ijk_to_lps(c[None])[0], axis=1)
    sel = d <= radius_mm
    if not sel.any():
        return float("nan")
    v = volume[kk.ravel()[sel], jj.ravel()[sel], ii.ravel()[sel]]
    return float(np.mean(v.astype(np.float64)))
