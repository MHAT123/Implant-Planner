"""Panoramic (curved planar) reformat and cross-sections perpendicular to the arch.

Pure numpy, deterministic (fixed trilinear / nearest-neighbour sampling, float64).
Every output image carries the LPS position of every pixel, so measurements made
on the 2D images can be mapped back to the patient (and are in true mm).

Image conventions:
* Panoramic: rows top->bottom = superior->inferior (along the occlusal plane
  normal); columns left->right = patient RIGHT->LEFT along the arch (as a
  dentist reads an OPG: patient's right on the viewer's left).
* Cross-section: rows top->bottom = superior->inferior; columns left->right =
  LINGUAL->BUCCAL. Pixel size is isotropic (pixel_mm) in both images.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .models import ArchCurve, VolumeGeometry


def sample(volume: np.ndarray, geometry: VolumeGeometry, lps: np.ndarray, order: int = 1, fill: float = 0.0) -> np.ndarray:
    """Sample volume[k, j, i] at LPS points (..., 3). order 1 = trilinear, 0 = nearest."""
    lps = np.asarray(lps, dtype=np.float64)
    shape = lps.shape[:-1]
    ijk = geometry.lps_to_ijk(lps.reshape(-1, 3))
    nk, nj, ni = volume.shape
    lim = np.array([ni - 1, nj - 1, nk - 1], dtype=np.float64)
    inside = np.all((ijk >= -1e-6) & (ijk <= lim + 1e-6), axis=1)
    out = np.full(ijk.shape[0], fill, dtype=np.float64)
    if not inside.any():
        return out.reshape(shape)
    q = np.clip(ijk[inside], 0.0, lim)
    if order == 0:
        r = np.floor(q + 0.5).astype(np.int64)
        r = np.minimum(r, lim.astype(np.int64))
        out[inside] = volume[r[:, 2], r[:, 1], r[:, 0]]
        return out.reshape(shape)
    f = np.floor(q).astype(np.int64)
    f = np.minimum(f, np.maximum(lim.astype(np.int64) - 1, 0))
    w = q - f
    i0, j0, k0 = f[:, 0], f[:, 1], f[:, 2]
    i1 = np.minimum(i0 + 1, ni - 1)
    j1 = np.minimum(j0 + 1, nj - 1)
    k1 = np.minimum(k0 + 1, nk - 1)
    wx, wy, wz = w[:, 0], w[:, 1], w[:, 2]
    v = volume
    c00 = v[k0, j0, i0] * (1 - wx) + v[k0, j0, i1] * wx
    c10 = v[k0, j1, i0] * (1 - wx) + v[k0, j1, i1] * wx
    c01 = v[k1, j0, i0] * (1 - wx) + v[k1, j0, i1] * wx
    c11 = v[k1, j1, i0] * (1 - wx) + v[k1, j1, i1] * wx
    c0 = c00 * (1 - wy) + c10 * wy
    c1 = c01 * (1 - wy) + c11 * wy
    out[inside] = c0 * (1 - wz) + c1 * wz
    return out.reshape(shape)


def arch_frames(curve: ArchCurve) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per curve point: (tangent, buccal, up) unit vectors.

    up = occlusal plane normal (superior), tangent along the curve (right->left),
    buccal = tangent x up, which points away from the arch centre (cheek/lip side).
    """
    up = np.asarray(curve.plane_normal, dtype=np.float64)
    up = up / np.linalg.norm(up)
    t = curve.tangents()
    t = t - np.outer(t @ up, up)
    t /= np.linalg.norm(t, axis=1, keepdims=True)
    b = np.cross(t, up)
    b /= np.linalg.norm(b, axis=1, keepdims=True)
    return t, b, np.broadcast_to(up, t.shape).copy()


@dataclass
class ReformatImage:
    """A 2D reformatted image with the LPS position of every pixel."""

    image: np.ndarray  # (rows, cols) float64
    lps: np.ndarray  # (rows, cols, 3) pixel centre positions
    pixel_mm: float
    kind: str  # "panoramic" or "cross-section"
    arc_mm: float | None = None  # cross-sections: position along the arch

    def pixel_to_lps(self, row: float, col: float) -> np.ndarray:
        """Bilinear map from (row, col) (may be fractional) to LPS."""
        r = float(np.clip(row, 0, self.lps.shape[0] - 1))
        c = float(np.clip(col, 0, self.lps.shape[1] - 1))
        r0, c0 = int(min(np.floor(r), self.lps.shape[0] - 2)), int(min(np.floor(c), self.lps.shape[1] - 2))
        r0, c0 = max(r0, 0), max(c0, 0)
        wr, wc = r - r0, c - c0
        p = self.lps
        return ((1 - wr) * ((1 - wc) * p[r0, c0] + wc * p[r0, c0 + 1])
                + wr * ((1 - wc) * p[r0 + 1, c0] + wc * p[r0 + 1, c0 + 1]))


def panoramic(
    volume: np.ndarray,
    geometry: VolumeGeometry,
    curve: ArchCurve,
    above_mm: float = 20.0,
    below_mm: float = 25.0,
    pixel_mm: float = 0.25,
    slab_mm: float = 10.0,
    mode: str = "mean",
    buccal_offset_mm: float = 0.0,
) -> ReformatImage:
    """Curved planar reformat along the arch, averaged (or MIP) through a buccal-lingual slab."""
    from .arch import resample_polyline

    pts = resample_polyline(curve.points, pixel_mm)
    sub = ArchCurve(curve.jaw, pts, pixel_mm, curve.plane_normal)
    _, b, up = arch_frames(sub)
    heights = np.arange(above_mm, -below_mm - 1e-9, -pixel_mm)  # top row = superior
    centre = pts + buccal_offset_mm * b
    grid = centre[None, :, :] + heights[:, None, None] * up[None, :, :]  # (rows, cols, 3)
    n_slab = max(1, int(round(slab_mm / pixel_mm)) + 1) if slab_mm > 0 else 1
    offsets = np.linspace(-slab_mm / 2, slab_mm / 2, n_slab) if n_slab > 1 else np.array([0.0])
    acc = None
    for off in offsets:  # fixed order
        v = sample(volume, geometry, grid + off * b[None, :, :], order=1)
        if acc is None:
            acc = v
        elif mode == "mip":
            acc = np.maximum(acc, v)
        else:
            acc = acc + v
    if mode != "mip":
        acc = acc / len(offsets)
    return ReformatImage(acc, grid, pixel_mm, "panoramic")


def cross_section(
    volume: np.ndarray,
    geometry: VolumeGeometry,
    curve: ArchCurve,
    arc_mm: float,
    width_mm: float = 30.0,
    above_mm: float = 20.0,
    below_mm: float = 25.0,
    pixel_mm: float = 0.2,
    thickness_mm: float = 0.0,
    order: int = 1,
) -> ReformatImage:
    """Slice perpendicular to the arch at a given arc length (0 = patient-right end)."""
    t, b, up = arch_frames(curve)
    n = len(curve.points)
    s = float(np.clip(arc_mm / curve.step_mm, 0, n - 1))
    i0 = int(min(np.floor(s), n - 2))
    w = s - i0
    p = (1 - w) * curve.points[i0] + w * curve.points[i0 + 1]
    tt = (1 - w) * t[i0] + w * t[i0 + 1]
    tt /= np.linalg.norm(tt)
    u = up[0]
    bb = np.cross(tt, u)
    bb /= np.linalg.norm(bb)
    heights = np.arange(above_mm, -below_mm - 1e-9, -pixel_mm)
    cols = np.arange(-width_mm / 2, width_mm / 2 + 1e-9, pixel_mm)  # lingual -> buccal
    grid = p + heights[:, None, None] * u + cols[None, :, None] * bb
    if thickness_mm > 0:
        offs = np.linspace(-thickness_mm / 2, thickness_mm / 2, max(2, int(round(thickness_mm / pixel_mm)) + 1))
        img = sum(sample(volume, geometry, grid + o * tt, order=order) for o in offs) / len(offs)
    else:
        img = sample(volume, geometry, grid, order=order)
    return ReformatImage(img, grid, pixel_mm, "cross-section", arc_mm=float(arc_mm))


def cross_sections(volume, geometry, curve, spacing_mm: float = 1.0, **kw) -> list[ReformatImage]:
    """Evenly spaced cross-sections along the whole arch (fixed positions 0, spacing, 2*spacing...)."""
    positions = np.arange(0.0, curve.length_mm + 1e-9, spacing_mm)
    return [cross_section(volume, geometry, curve, float(a), **kw) for a in positions]


def label_overlay(labels: np.ndarray, geometry: VolumeGeometry, ref: ReformatImage, label_value: int) -> np.ndarray:
    """Boolean mask of where a label (e.g. 5 = mandibular canal) lies in a reformatted image.

    Panoramic images use the same slab as the image would need, so callers who want
    the canal visible through the whole slab should pass a label map pre-dilated or
    use canal_projection().
    """
    lab = sample(labels, geometry, ref.lps, order=0, fill=0)
    return lab == label_value


def canal_projection(labels: np.ndarray, geometry: VolumeGeometry, curve: ArchCurve, pano: ReformatImage,
                     slab_mm: float = 10.0, label_value: int = 5) -> np.ndarray:
    """Canal mask for the panoramic image: any canal voxel within the slab (like a MIP of the label)."""
    from .arch import resample_polyline

    pts = resample_polyline(curve.points, pano.pixel_mm)
    sub = ArchCurve(curve.jaw, pts, pano.pixel_mm, curve.plane_normal)
    _, b, _ = arch_frames(sub)
    n = max(2, int(round(slab_mm / pano.pixel_mm)) + 1)
    out = np.zeros(pano.image.shape, dtype=bool)
    for off in np.linspace(-slab_mm / 2, slab_mm / 2, n):
        out |= sample(labels, geometry, pano.lps + off * b[None, :, :], order=0) == label_value
    return out
