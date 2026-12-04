"""Segmentation accuracy against a reference label map (no Slicer needed).

Per label: Dice, 95th-percentile Hausdorff distance (HD95) and average symmetric
surface distance (ASSD), in mm, computed on the voxel grid with exact Euclidean
distance transforms (scipy). Deterministic: no sampling.
"""
from __future__ import annotations

import numpy as np

from .segmentation_check import LABELS


def _surface(mask: np.ndarray) -> np.ndarray:
    from scipy.ndimage import binary_erosion

    return mask & ~binary_erosion(mask, structure=np.ones((3, 3, 3), bool), border_value=0)


def surface_distances(a: np.ndarray, b: np.ndarray, spacing_zyx) -> tuple[np.ndarray, np.ndarray]:
    """Distances (mm) from a's surface voxels to b's surface and back."""
    from scipy.ndimage import distance_transform_edt

    sa, sb = _surface(a), _surface(b)
    # Crop to the joint bounding box (+2) to keep this fast on full CBCTs.
    idx = np.argwhere(a | b)
    lo = np.maximum(idx.min(0) - 2, 0)
    hi = np.minimum(idx.max(0) + 3, a.shape)
    sl = tuple(slice(l, h) for l, h in zip(lo, hi))
    sa, sb = sa[sl], sb[sl]
    dt_b = distance_transform_edt(~sb, sampling=spacing_zyx)
    dt_a = distance_transform_edt(~sa, sampling=spacing_zyx)
    return dt_b[sa], dt_a[sb]


def compare(pred: np.ndarray, ref: np.ndarray, spacing_xyz, labels=None) -> dict[str, dict[str, float | None]]:
    if pred.shape != ref.shape:
        raise ValueError(f"shape mismatch {pred.shape} vs {ref.shape}")
    spacing_zyx = tuple(float(s) for s in spacing_xyz[::-1])
    voxel = float(np.prod(spacing_xyz))
    out: dict[str, dict[str, float | None]] = {}
    for value in sorted(labels or LABELS):
        name = LABELS.get(value, str(value))
        p, r = pred == value, ref == value
        np_, nr = int(p.sum()), int(r.sum())
        row: dict[str, float | None] = {
            "pred_mm3": round(np_ * voxel, 1),
            "ref_mm3": round(nr * voxel, 1),
        }
        if np_ == 0 and nr == 0:
            row.update(dice=None, hd95_mm=None, assd_mm=None)
        elif np_ == 0 or nr == 0:
            row.update(dice=0.0, hd95_mm=None, assd_mm=None)
        else:
            inter = int(np.count_nonzero(p & r))
            d1, d2 = surface_distances(p, r, spacing_zyx)
            both = np.concatenate([d1, d2])
            row.update(
                dice=round(2 * inter / (np_ + nr), 4),
                hd95_mm=round(float(np.percentile(both, 95)), 3),
                assd_mm=round(float(both.mean()), 3),
            )
        out[name] = row
    return out
