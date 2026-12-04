"""Neodent GM Helix implant library and parametric implant meshes.

Pure python + numpy (no Slicer imports) so it can be unit-tested headless.

Local implant frame (used by implant_mesh and safety_envelope_radius):
    * platform centre at the origin,
    * long axis along +z, pointing from the platform toward the apex,
    * apex centre at (0, 0, length_mm).

The body is a simplified tapered model: cylindrical coronal part at the nominal
diameter, then a linear taper to the published apex diameter, closed by a
spherical-cap dome at the tip. Optional shallow helical thread ridges modulate
the radius (never above the nominal radius). It is a planning envelope, not a
manufacturer CAD model.
"""

from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np

from .models import ImplantSpec

DEFAULT_LIBRARY_PATH = Path(__file__).resolve().parents[1] / "Resources" / "neodent_gm_helix.json"

# Fraction of the length that stays cylindrical at the nominal diameter before
# the taper starts (simplified "hybrid contour": cylindrical coronal, conical apical).
CYLINDRICAL_FRACTION = 0.35
THREAD_PITCH_MM = 1.2  # simplified, NOT a published value (used only for visual ridges)
THREAD_DEPTH_MM = 0.15  # inward modulation depth of the ridges (visual only)


def _load_json(path=None) -> dict:
    p = Path(path) if path is not None else DEFAULT_LIBRARY_PATH
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


def load_library(path=None) -> list[ImplantSpec]:
    """All implants in the library, sorted by (diameter, length, reference)."""
    data = _load_json(path)
    system = str(data.get("system", "Neodent GM Helix"))
    specs = []
    for item in data["implants"]:
        specs.append(
            ImplantSpec(
                system=system,
                reference=str(item.get("reference", "")),
                diameter_mm=float(item["diameter_mm"]),
                length_mm=float(item["length_mm"]),
                apex_diameter_mm=float(item["apex_diameter_mm"]),
                platform_diameter_mm=float(item["platform_diameter_mm"]),
            )
        )
    specs.sort(key=lambda s: (s.diameter_mm, s.length_mm, s.reference))
    return specs


def library_sources(path=None) -> list[dict]:
    """The source documents cited by the library JSON."""
    return [dict(s) for s in _load_json(path).get("sources", [])]


# ----------------------------------------------------------------------------- geometry


def _profile_params(spec: ImplantSpec):
    L = float(spec.length_mm)
    r_top = 0.5 * float(spec.diameter_mm)
    r_apex = min(0.5 * float(spec.apex_diameter_mm), r_top)
    # dome: spherical cap of base radius r_apex; cap height limited so it fits.
    h_dome = min(r_apex, 0.25 * L)
    z_cyl = CYLINDRICAL_FRACTION * L
    z_dome = L - h_dome  # where the taper meets the dome
    if z_cyl > z_dome:
        z_cyl = z_dome
    return L, r_top, r_apex, h_dome, z_cyl, z_dome


def safety_envelope_radius(spec: ImplantSpec, z) -> np.ndarray | float:
    """Outer body radius (mm) at depth z (mm) along the axis, z=0 at the platform.

    Returns 0 outside [0, length]. Vectorised over z. This is the envelope
    (thread crests), i.e. the radius to use for clearance checks.
    """
    L, r_top, r_apex, h_dome, z_cyl, z_dome = _profile_params(spec)
    zz = np.asarray(z, dtype=np.float64)
    r = np.zeros_like(zz)
    in_cyl = (zz >= 0) & (zz <= z_cyl)
    r[in_cyl] = r_top
    in_taper = (zz > z_cyl) & (zz <= z_dome)
    if z_dome > z_cyl:
        t = (zz[in_taper] - z_cyl) / (z_dome - z_cyl)
        r[in_taper] = r_top + (r_apex - r_top) * t
    in_dome = (zz > z_dome) & (zz <= L)
    if h_dome > 0:
        # ellipsoidal cap: r = r_apex * sqrt(1 - ((z - z_dome)/h_dome)^2)
        u = (zz[in_dome] - z_dome) / h_dome
        r[in_dome] = r_apex * np.sqrt(np.clip(1.0 - u * u, 0.0, 1.0))
    if np.ndim(z) == 0:
        return float(r)
    return r


def implant_mesh(spec: ImplantSpec, segments: int = 48, rings: int | None = None, threads: bool = True):
    """Closed, watertight triangle mesh of the implant body in the local frame.

    Returns (vertices float64 (N,3), faces int64 (M,3)), outward-facing
    (counter-clockwise seen from outside). Fully deterministic.
    """
    segments = int(segments)
    if segments < 3:
        raise ValueError("segments must be >= 3")
    L, r_top, r_apex, h_dome, z_cyl, z_dome = _profile_params(spec)
    if rings is None:
        rings = max(16, int(np.ceil(L / 0.25)))
    rings = int(rings)
    n_dome = max(4, segments // 8)

    # Axial stations of the side wall (excluding the apex point), from platform down.
    z_body = np.linspace(0.0, z_dome, rings + 1)
    u = np.linspace(0.0, 1.0, n_dome + 1)[1:-1]  # interior dome rings (exclude 0 and pole)
    z_cap = z_dome + h_dome * np.sin(0.5 * np.pi * u)  # denser near the base, smooth to pole
    z_st = np.concatenate([z_body, z_cap])
    r_st = np.asarray(safety_envelope_radius(spec, z_st), dtype=np.float64)

    theta = 2.0 * np.pi * np.arange(segments, dtype=np.float64) / segments
    cos_t, sin_t = np.cos(theta), np.sin(theta)

    radius = np.repeat(r_st[:, None], segments, axis=1)
    if threads and THREAD_DEPTH_MM > 0:
        # helical (double-lead look) ridge: inward modulation, zero at platform & dome.
        phase = 2.0 * np.pi * (z_st[:, None] / THREAD_PITCH_MM) - 2.0 * theta[None, :]
        groove = 0.5 * (1.0 - np.cos(phase))  # 0 at crest, 1 at root
        fade = np.clip(np.minimum(z_st / 1.0, (z_dome - z_st) / 0.5), 0.0, 1.0)
        depth = np.minimum(THREAD_DEPTH_MM, 0.25 * r_st)
        radius = radius - (depth * fade)[:, None] * groove

    n_st = len(z_st)
    verts = np.empty((n_st * segments + 2, 3), dtype=np.float64)
    verts[: n_st * segments, 0] = (radius * cos_t[None, :]).ravel()
    verts[: n_st * segments, 1] = (radius * sin_t[None, :]).ravel()
    verts[: n_st * segments, 2] = np.repeat(z_st, segments)
    top_c = n_st * segments
    apex_c = top_c + 1
    verts[top_c] = (0.0, 0.0, 0.0)
    verts[apex_c] = (0.0, 0.0, L)

    faces = []
    j = np.arange(segments)
    jn = (j + 1) % segments
    # Platform cap (normal -z). Seen from -z (outside), CCW order: centre, next, current.
    faces.append(np.stack([np.full(segments, top_c), jn, j], axis=1))
    # Side wall quads between station i and i+1.
    for i in range(n_st - 1):
        a = i * segments + j
        b = i * segments + jn
        c = (i + 1) * segments + jn
        d = (i + 1) * segments + j
        faces.append(np.stack([a, b, c], axis=1))
        faces.append(np.stack([a, c, d], axis=1))
    # Apex fan (normal +z).
    last = (n_st - 1) * segments
    faces.append(np.stack([last + j, last + jn, np.full(segments, apex_c)], axis=1))
    faces = np.concatenate(faces, axis=0).astype(np.int64)
    return verts, faces


def mesh_volume(vertices, faces) -> float:
    """Signed volume via the divergence theorem (positive for outward normals)."""
    v = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces)
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0)


def _frame_from_axis(axis: np.ndarray) -> np.ndarray:
    """Rotation matrix whose third column is `axis`; deterministic roll.

    The local +x is the component of a fixed reference direction (LPS +x, or +y
    when the axis is nearly parallel to x) orthogonal to the axis.
    """
    w = axis / np.linalg.norm(axis)
    ref = np.array([1.0, 0.0, 0.0]) if abs(w[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u = ref - np.dot(ref, w) * w
    u /= np.linalg.norm(u)
    v = np.cross(w, u)
    return np.stack([u, v, w], axis=1)


def place_mesh(vertices, platform_lps, apex_lps) -> np.ndarray:
    """Map local-frame vertices to LPS: origin -> platform, +z -> (apex - platform).

    Only rotation + translation (no scaling): the local tip (0,0,L) lands on
    apex_lps when |apex - platform| == L.
    """
    p = np.asarray(platform_lps, dtype=np.float64)
    a = np.asarray(apex_lps, dtype=np.float64)
    axis = a - p
    if np.linalg.norm(axis) <= 0:
        raise ValueError("platform and apex must differ")
    R = _frame_from_axis(axis)
    return np.asarray(vertices, dtype=np.float64) @ R.T + p


def write_stl(path, vertices, faces, name: str = "implant") -> Path:
    """Write a binary STL (little endian, float32) with per-facet normals."""
    v = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    tri = v[f]  # (M,3,3)
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    ln = np.linalg.norm(n, axis=1, keepdims=True)
    n = np.divide(n, ln, out=np.zeros_like(n), where=ln > 0)
    rec = np.zeros(len(f), dtype=np.dtype([("n", "<f4", (3,)), ("v", "<f4", (3, 3)), ("attr", "<u2")]))
    rec["n"] = n
    rec["v"] = tri
    label = str(name)
    if label.lower().startswith("solid"):  # avoid being mistaken for ASCII STL
        label = "binary " + label
    header = label.encode("ascii", "replace")[:80].ljust(80, b" ")
    path = Path(path)
    with open(path, "wb") as fh:
        fh.write(header)
        fh.write(struct.pack("<I", len(f)))
        fh.write(rec.tobytes())
    return path
