"""Synthetic dental arch with known teeth, for the site-detection tests.

Deterministic (no random numbers). 0.5 mm grid. One jaw per phantom: a parabolic
arch of teeth with Wheeler mean widths, numbered FDI 7-7 (no third molars), set in a
U-shaped jaw bone with a flat crest. Crowns (2.5-7.5 mm above the crest) touch; roots
and necks are 1.5 mm apart (interdental bone and papilla). Removing a tooth leaves healed bone up to the crest.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

SPACING = 0.5
SHAPE_ZYX = (90, 150, 170)  # 45 x 75 x 85 mm
ORIGIN = (-42.5, -20.0, -30.0)  # LPS mm of voxel (0, 0, 0)
CREST_Z = {"lower": -8.0, "upper": 8.0}  # crest height (mm)
WIDTH = {
    "upper": {1: 8.5, 2: 6.5, 3: 7.5, 4: 7.0, 5: 6.5, 6: 10.0, 7: 9.0},
    "lower": {1: 5.0, 2: 5.5, 3: 7.0, 4: 7.0, 5: 7.0, 6: 11.0, 7: 10.5},
}


def _curve():
    # y = 0.022 * x^2 (anterior = -y, apex at y=0), dense polyline, arc length from the apex
    x = np.arange(-40.0, 40.0001, 0.05)
    y = 0.022 * x ** 2
    pts = np.stack([x, y], 1)
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    s -= s[np.argmin(np.abs(x))]
    return pts, s


def tooth_centres(jaw: str) -> dict[int, float]:
    """FDI -> arc length of the tooth centre (mm, negative = patient right)."""
    qr, ql = (1, 2) if jaw == "upper" else (4, 3)
    out = {}
    for q, sign in ((qr, -1.0), (ql, 1.0)):
        acc = 0.0
        for d in range(1, 8):
            w = WIDTH[jaw][d]
            out[q * 10 + d] = sign * (acc + w / 2)
            acc += w
    return out


def make(jaw: str = "lower", missing=(), with_canal: bool = True):
    """Return (labels [z,y,x] uint8, VolumeGeometry, truth dict)."""
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ImplantPlanner"))
    from ImplantPlannerLib.models import VolumeGeometry

    geom = VolumeGeometry(ORIGIN, (SPACING,) * 3)
    nz, ny, nx = SHAPE_ZYX
    xs = ORIGIN[0] + SPACING * np.arange(nx)
    ys = ORIGIN[1] + SPACING * np.arange(ny)
    zs = ORIGIN[2] + SPACING * np.arange(nz)
    X, Y = np.meshgrid(xs, ys)  # [y, x]
    pts, s_curve = _curve()
    d, i = cKDTree(pts).query(np.stack([X.ravel(), Y.ravel()], 1))
    S = s_curve[i].reshape(X.shape)
    D = d.reshape(X.shape)
    labels = np.zeros(SHAPE_ZYX, np.uint8)
    crest = CREST_Z[jaw]
    occl = 1.0 if jaw == "lower" else -1.0  # direction of the occlusal surface along z
    H = occl * (zs - crest)  # height above the crest, per slice (+ = toward the crown)
    bone_label, teeth_label = (2, 4) if jaw == "lower" else (1, 3)
    centres = tooth_centres(jaw)
    in_arch = (np.abs(S) <= 60.0)
    # jaw bone: 14 mm wide, from the crest 22 mm apically
    bone_xy = in_arch & (D <= 7.0)
    for k in range(nz):
        if -22.0 <= H[k] < 0.0:
            labels[k][bone_xy] = bone_label
    for fdi, sc in sorted(centres.items()):
        if fdi in missing:
            continue
        w = WIDTH[jaw][fdi % 10]
        half_bl = 3.0 if fdi % 10 <= 2 else (3.5 if fdi % 10 == 3 else (4.0 if fdi % 10 <= 5 else 5.0))
        ds = np.abs(S - sc)
        crown_xy = (ds < w / 2) & (D <= half_bl)
        root_xy = (ds < w / 2 - 0.75) & (D <= half_bl - 0.8)
        for k in range(nz):
            if 2.5 <= H[k] < 7.5:
                labels[k][crown_xy] = teeth_label
            elif -12.0 <= H[k] < 2.5:
                labels[k][root_xy] = teeth_label
    if with_canal and jaw == "lower":
        for k in range(nz):
            if abs(H[k] + 14.0) <= 1.2:
                canal = (np.abs(S) >= 22.0) & (np.abs(S) <= 58.0) & (np.abs(D) <= 1.2)
                labels[k][canal] = 5
    truth = {"centres_s": centres, "crest_z": crest, "missing": tuple(sorted(missing))}
    return labels, geom, truth


def point_at_s(s: float) -> np.ndarray:
    pts, sc = _curve()
    return np.array([np.interp(s, sc, pts[:, 0]), np.interp(s, sc, pts[:, 1])])
