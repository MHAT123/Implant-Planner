"""Automatic dental arch curve detection.

Works on plain numpy arrays (no Slicer) so it is testable and deterministic.

Method (no randomness, no iteration-to-convergence):

1. Build a 3D mask of the jaw: teeth labels if present, otherwise jaw bone
   labels, otherwise (no segmentation) a fixed-percentile intensity threshold.
2. Take the axial slab that holds the dense part of that mask and convert the
   voxels to patient LPS mm.
3. Put a centre point inside the U (60% of the way from the incisors to the
   last molars, mid left-right) and cast rays forward every 2 degrees. For each angular bin the
   median radius of the mask points is one arch sample. The arch is U-shaped and
   opens posteriorly, so every ray crosses it once.
4. Smooth radius(angle) (running-median outlier rejection, 5-bin moving
   average), trim the ends to where the curve still touches the mask, and resample the curve
   at a fixed arc-length step, ordered from the patient's RIGHT to LEFT.
"""

from __future__ import annotations

import numpy as np

from .models import ArchCurve, Jaw, VolumeGeometry

# Label values (see segmentation_check.LABELS)
MAXILLA, MANDIBLE, UPPER_TEETH, LOWER_TEETH, CANAL = 1, 2, 3, 4, 5

ANGLE_STEP_DEG = 2.0
SMOOTH_BINS = 5
OUTLIER_MM = 3.0
END_TRIM_MM = 1.0
MIN_POINTS_PER_BIN = 5
DEFAULT_STEP_MM = 0.5
CENTRE_DEPTH_FRACTION = 0.6
# Intensity fallback: voxels above this percentile of the non-zero intensities
# are treated as dense tissue (enamel, dentine, cortical bone).
FALLBACK_PERCENTILE = 99.8


class ArchDetectionError(RuntimeError):
    pass


def jaw_mask(labels: np.ndarray | None, jaw: Jaw, volume: np.ndarray | None = None) -> tuple[np.ndarray, str]:
    """Return (mask, source) for one jaw. source says what the mask was built from."""
    if labels is not None:
        teeth = labels == (UPPER_TEETH if jaw == "upper" else LOWER_TEETH)
        if np.count_nonzero(teeth) >= 500:
            return teeth, "teeth segmentation"
        bone = labels == (MAXILLA if jaw == "upper" else MANDIBLE)
        if np.count_nonzero(bone) >= 500:
            return bone, "jaw bone segmentation"
    if volume is None:
        raise ArchDetectionError(f"No {jaw} teeth or jaw in the segmentation and no CBCT to fall back on.")
    nz = volume[volume > 0]
    if nz.size == 0:
        raise ArchDetectionError("CBCT is empty.")
    thr = float(np.percentile(nz.astype(np.float64), FALLBACK_PERCENTILE))
    return volume >= thr, f"intensity threshold ({FALLBACK_PERCENTILE:g}th percentile = {thr:.0f})"


def _dense_slab(mask: np.ndarray, jaw: Jaw, split_k: int | None) -> np.ndarray:
    """Restrict the mask to the axial slab (k range) where it is densest.

    For the intensity fallback both jaws are in one mask; split_k separates them
    (upper jaw = slices above split_k in index space is resolved by the caller
    through the geometry, so here we just keep the requested half).
    """
    counts = mask.reshape(mask.shape[0], -1).sum(axis=1).astype(np.float64)
    if split_k is not None:
        keep = np.zeros_like(counts, dtype=bool)
        if jaw == "upper":
            keep[split_k:] = True
        else:
            keep[:split_k] = True
        counts = np.where(keep, counts, 0.0)
    if counts.max() <= 0:
        raise ArchDetectionError("Jaw mask is empty.")
    # Slab = contiguous slices around the peak with at least 30% of the peak count.
    peak = int(np.argmax(counts))  # argmax: first max, deterministic
    lo = peak
    while lo > 0 and counts[lo - 1] >= 0.3 * counts[peak]:
        lo -= 1
    hi = peak
    while hi < len(counts) - 1 and counts[hi + 1] >= 0.3 * counts[peak]:
        hi += 1
    out = np.zeros_like(mask, dtype=bool)
    out[lo : hi + 1] = mask[lo : hi + 1]
    return out


def detect_arch(
    labels: np.ndarray | None,
    geometry: VolumeGeometry,
    jaw: Jaw,
    volume: np.ndarray | None = None,
    step_mm: float = DEFAULT_STEP_MM,
) -> tuple[ArchCurve, dict]:
    """Detect the arch centre line of one jaw.

    labels / volume: arrays indexed [k, j, i]. Returns (ArchCurve, facts) where
    facts records how the curve was obtained (for the run report).
    """
    mask, source = jaw_mask(labels, jaw, volume)
    split_k = None
    if source.startswith("intensity"):
        split_k = _occlusal_split(mask, geometry)
    mask = _dense_slab(mask, jaw, split_k)

    kji = np.argwhere(mask)  # sorted (C order): deterministic
    if len(kji) < 200:
        raise ArchDetectionError(f"Too few {jaw} jaw voxels to find the arch ({len(kji)}).")
    pts = geometry.ijk_to_lps(kji[:, ::-1].astype(np.float64))

    # Anterior = -y in LPS.
    x_mid = 0.5 * (np.percentile(pts[:, 0], 2) + np.percentile(pts[:, 0], 98))
    y_front = float(np.percentile(pts[:, 1], 2))
    y_back = float(np.percentile(pts[:, 1], 98))
    # Centre inside the U, so rays cross the posterior segments roughly at right angles.
    centre = np.array([x_mid, y_front + CENTRE_DEPTH_FRACTION * (y_back - y_front)])
    d = pts[:, :2] - centre
    # angle 0 = patient right (-x), 90 = anterior (-y), 180 = patient left (+x);
    # posterior-right is slightly below 0, posterior-left above 180 (range -90..270).
    ang = np.degrees(np.arctan2(-d[:, 1], -d[:, 0]))
    ang = np.where(ang < -90.0, ang + 360.0, ang)
    rad = np.hypot(d[:, 0], d[:, 1])

    edges = np.arange(-90.0, 270.0 + ANGLE_STEP_DEG, ANGLE_STEP_DEG)
    a_s, r_s, z_s = [], [], []
    for a0, a1 in zip(edges[:-1], edges[1:]):
        sel = (ang >= a0) & (ang < a1)
        if np.count_nonzero(sel) < MIN_POINTS_PER_BIN:
            continue
        a_s.append(0.5 * (a0 + a1))
        r_s.append(float(np.median(rad[sel])))
        z_s.append(float(np.median(pts[sel, 2])))
    if len(a_s) < SMOOTH_BINS + 5:
        raise ArchDetectionError(f"Arch too short or patchy to fit ({len(a_s)} angular samples).")
    a_s, r_s, z_s = map(np.asarray, (a_s, r_s, z_s))

    # Smooth radius(angle): drop samples far from a running median (missing tooth,
    # metal streak), then a fixed 5-bin moving average. No iterative fitting.
    t = np.radians(a_s)
    med = _running(r_s, SMOOTH_BINS, np.median)
    keep = np.abs(r_s - med) <= OUTLIER_MM
    rk = _running(r_s[keep], SMOOTH_BINS, np.mean)
    tt = np.linspace(t[keep].min(), t[keep].max(), 600)
    rr = np.interp(tt, t[keep], rk)
    xy = centre + np.stack([-rr * np.cos(tt), -rr * np.sin(tt)], axis=1)
    # Trim the ends where the curve has run past the last tooth / bone voxel.
    sub = pts[:: max(1, len(pts) // 20000), :2]
    near = np.array([np.min(np.hypot(sub[:, 0] - x, sub[:, 1] - y)) for x, y in xy]) <= END_TRIM_MM
    if not near.any():
        raise ArchDetectionError("Fitted arch does not pass through the jaw.")
    i0, i1 = int(np.argmax(near)), len(near) - 1 - int(np.argmax(near[::-1]))
    xy = xy[i0 : i1 + 1]
    # Occlusal plane: least-squares z = a x + b y + c through per-bin points.
    bx = centre[0] - rk * np.cos(t[keep])
    by = centre[1] - rk * np.sin(t[keep])
    A = np.stack([bx, by, np.ones_like(bx)], axis=1)
    (pa, pb, pc), *_ = np.linalg.lstsq(A, z_s[keep], rcond=None)
    z = pa * xy[:, 0] + pb * xy[:, 1] + pc
    dense = np.column_stack([xy, z])
    normal = np.array([-pa, -pb, 1.0])
    normal /= np.linalg.norm(normal)

    points = resample_polyline(dense, step_mm)
    curve = ArchCurve(jaw=jaw, points=points, step_mm=step_mm, plane_normal=tuple(float(v) for v in normal))
    facts = {
        "jaw": jaw,
        "source": source,
        "angular_samples": int(len(a_s)),
        "samples_used": int(np.count_nonzero(keep)),
        "length_mm": round(curve.length_mm, 1),
        "slab_z_mm": [round(float(pts[:, 2].min()), 1), round(float(pts[:, 2].max()), 1)],
        "plane_tilt_deg": round(float(np.degrees(np.arccos(abs(normal[2])))), 1),
    }
    return curve, facts


def _occlusal_split(mask: np.ndarray, geometry: VolumeGeometry) -> int:
    """Index k between the two dense bands of a both-jaw mask (for the intensity fallback).

    Uses the per-slice count profile: the occlusal plane is the lowest-count slice
    between the two highest peaks. Falls back to the peak itself if only one band.
    """
    counts = mask.reshape(mask.shape[0], -1).sum(axis=1).astype(np.float64)
    kern = np.ones(5) / 5.0
    sm = np.convolve(counts, kern, mode="same")
    peak = int(np.argmax(sm))
    # Search for a second peak at least 8 mm away.
    sz = abs(geometry.matrix[2, 2]) or 1.0
    gap = int(round(8.0 / sz))
    other = sm.copy()
    other[max(0, peak - gap) : peak + gap + 1] = 0
    second = int(np.argmax(other))
    if other[second] < 0.3 * sm[peak]:
        return peak
    lo, hi = sorted((peak, second))
    return lo + int(np.argmin(sm[lo : hi + 1]))


def _running(v: np.ndarray, width: int, fn) -> np.ndarray:
    """Centred running statistic with a window that shrinks at the ends (deterministic)."""
    h = width // 2
    return np.array([fn(v[max(0, i - h) : i + h + 1]) for i in range(len(v))], dtype=np.float64)


def resample_polyline(points: np.ndarray, step_mm: float) -> np.ndarray:
    """Resample an ordered polyline at a fixed arc-length step (linear interpolation)."""
    points = np.asarray(points, dtype=np.float64)
    seg = np.linalg.norm(np.diff(points, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    n = int(np.floor(s[-1] / step_mm)) + 1
    target = np.arange(n) * step_mm
    return np.stack([np.interp(target, s, points[:, c]) for c in range(3)], axis=1)


def arc_length_of_point(curve: ArchCurve, lps) -> tuple[float, float]:
    """(arc length along the curve of the closest curve point, distance to the curve) in mm."""
    p = np.asarray(lps, dtype=np.float64)
    d = np.linalg.norm(curve.points - p, axis=1)
    i = int(np.argmin(d))
    return i * curve.step_mm, float(d[i])
