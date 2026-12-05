"""CBCT-only surgical guide: the guide seats on the tooth crowns as seen on the CBCT,
for cases without an intraoral scan. LOWER PRECISION than a scan-based guide.

Why lower precision: the CBCT tooth surface is only as sharp as its voxels (typically
0.2-0.4 mm, 0.5 mm on many scans), metal crowns and fillings blur it, and the gum is not
visible at all. So the guide is tooth-supported only, its fit gap (intaglio offset) is
widened to half a voxel (at least 0.25 mm), and every output says "CBCT-only, lower
precision": the STL file name, the guide report and REPORT.html. Check the fit on a
printed model, or on the teeth, before using it.

How: the teeth label of the jaw is smoothed (the same fixed settings as the exported
models) and meshed; only the exposed crown surface is kept (triangles whose outside
neighbour is air, not bone or the other jaw's teeth). Over each implant site the gum is
not visible, so a stand-in gum surface is added: the top of the bone crest raised by
ASSUMED_MUCOSA_MM (4 mm, at the thick end of usual crest mucosa), so the sleeve housing
stops above the gum instead of reaching into it. If the gum is thicker, the guide will
not seat: a fit check shows it at once. Deterministic.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .models import VolumeGeometry

LABEL_TEETH = {"upper": 3, "lower": 4}
MIN_OFFSET_MM = 0.25
ASSUMED_MUCOSA_MM = 4.0
GUM_RADIUS_MM = 10.0  # covers the sleeve housing (up to about 5 mm radius) with room to spare
LABEL_BONE = {"upper": 1, "lower": 2}
STL_NAME = "surgical_guide_CBCT-only_LOWER-PRECISION.stl"
BANNER = ("CBCT-ONLY GUIDE, LOWER PRECISION: built from the CBCT tooth surface because there was no intraoral "
          "scan for this jaw. Fit depends on the CBCT voxel size and on metal artefacts; the gum is not seen. "
          "Check the fit on a printed model or in the mouth before surgery.")


def guide_offset_mm(geometry: VolumeGeometry) -> float:
    return round(max(MIN_OFFSET_MM, 0.5 * float(max(geometry.spacing))), 3)


def crown_surface(labels: np.ndarray, geometry: VolumeGeometry, jaw: str) -> tuple[np.ndarray, np.ndarray]:
    """(vertices LPS mm, faces) of the exposed crown surface of one jaw's teeth."""
    from scipy.ndimage import gaussian_filter
    from skimage.measure import marching_cubes

    teeth = labels == LABEL_TEETH[jaw]
    if not teeth.any():
        raise ValueError(f"No {jaw} teeth in the segmentation, so a CBCT-only guide cannot rest on teeth")
    idx = np.argwhere(teeth)
    lo = np.maximum(idx.min(0) - 3, 0)
    hi = np.minimum(idx.max(0) + 4, labels.shape)
    sub = teeth[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]].astype(np.float64)
    sp_zyx = np.asarray(geometry.spacing[::-1], dtype=np.float64)
    field = gaussian_filter(np.pad(sub, 1), sigma=0.5 / sp_zyx, mode="constant")
    verts, faces, _, _ = marching_cubes(field, level=0.5, method="lewiner")
    verts = verts - 1 + lo  # voxel (k, j, i)

    # keep a triangle when the voxel one step outside it is air (exposed crown)
    from scipy.ndimage import map_coordinates

    tri = verts[faces]
    c = tri.mean(axis=1)  # (k, j, i)
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    ln = np.linalg.norm(n, axis=1, keepdims=True)
    n = np.divide(n, ln, out=np.zeros_like(n), where=ln > 0)
    pad = c - lo + 1  # position in the padded field
    f_plus = map_coordinates(field, (pad + 1.5 * n).T, order=1, mode="constant")
    f_minus = map_coordinates(field, (pad - 1.5 * n).T, order=1, mode="constant")
    agree = f_plus <= f_minus  # n points outward (to lower tooth field)
    n_out = np.where(agree[:, None], n, -n)
    # Exposed crown: air just outside, and no bone within about 1.5 mm (roots sit in the
    # unlabelled ligament space next to bone, which must not count as air).
    from scipy.ndimage import binary_dilation

    bone = (labels == 1) | (labels == 2)
    reach = max(1, int(round(1.5 / float(min(geometry.spacing)))))
    near_bone = binary_dilation(bone, iterations=reach)
    probe = np.rint(c + 1.5 * n_out).astype(int)
    probe = np.clip(probe, 0, np.asarray(labels.shape) - 1)
    pk, pj, pi = probe[:, 0], probe[:, 1], probe[:, 2]
    keep = (labels[pk, pj, pi] == 0) & ~near_bone[pk, pj, pi]
    # (k, j, i) -> LPS (i, j, k) reverses handedness: an outward kji winding is inward in LPS
    faces = np.where(agree[:, None], faces[:, ::-1], faces)
    faces = faces[keep]
    used, inv = np.unique(faces, return_inverse=True)
    lps = geometry.ijk_to_lps(verts[used][:, ::-1])
    return lps, inv.reshape(-1, 3)


def gum_patches(labels: np.ndarray, geometry: VolumeGeometry, jaw: str, sites_lps,
                mucosa_mm: float = ASSUMED_MUCOSA_MM, radius_mm: float = GUM_RADIUS_MM):
    """Stand-in gum over each site: the bone crest within radius_mm, raised by mucosa_mm."""
    from scipy.ndimage import gaussian_filter
    from skimage.measure import marching_cubes

    occl = np.array([0.0, 0.0, 1.0]) if jaw == "lower" else np.array([0.0, 0.0, -1.0])
    bone = labels == LABEL_BONE[jaw]
    sp = np.asarray(geometry.spacing, dtype=np.float64)
    all_v, all_f, base = [], [], 0
    for site in sites_lps:
        ijk = np.rint(geometry.lps_to_ijk(site)).astype(int)
        r = np.ceil((radius_mm + 3.0) / sp[:2]).astype(int)
        j0, j1 = max(ijk[1] - r[1], 0), min(ijk[1] + r[1] + 1, labels.shape[1])
        i0, i1 = max(ijk[0] - r[0], 0), min(ijk[0] + r[0] + 1, labels.shape[2])
        sub = bone[:, j0:j1, i0:i1].astype(np.float64)
        if not sub.any():
            continue
        field = gaussian_filter(np.pad(sub, 1), sigma=0.5 / sp[::-1], mode="constant")
        verts, faces, _, _ = marching_cubes(field, level=0.5, method="lewiner")
        verts = verts - 1 + np.array([0, j0, i0])
        lps = geometry.ijk_to_lps(verts[:, ::-1])
        tri = lps[faces]
        n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        c = tri.mean(axis=1)
        horiz = np.linalg.norm((c - np.asarray(site))[:, :2], axis=1)
        keep = horiz <= radius_mm
        if not keep.any():
            continue
        # top layer only: the crest, not the bone surface below it
        cz = c @ occl
        cells = np.floor(c[:, :2] / 1.0).astype(int)  # 1 mm columns
        # keep every kept face whose centroid is within 1 mm of its column's top
        best = {}
        for k in np.nonzero(keep)[0]:
            key = (cells[k, 0], cells[k, 1])
            best[key] = max(best.get(key, -1e9), cz[k])
        keep &= np.array([keep[k] and cz[k] >= best.get((cells[k, 0], cells[k, 1]), 1e9) - 1.0 for k in range(len(c))])
        f = faces[keep]
        used, inv = np.unique(f, return_inverse=True)
        v = lps[used] + mucosa_mm * occl
        f = inv.reshape(-1, 3)
        # wind so normals face occlusally
        t2 = v[f]
        nn = np.cross(t2[:, 1] - t2[:, 0], t2[:, 2] - t2[:, 0]) @ occl
        f = np.where((nn < 0)[:, None], f[:, ::-1], f)
        all_v.append(v)
        all_f.append(f + base)
        base += len(v)
    if not all_v:
        return np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64)
    return np.concatenate(all_v), np.concatenate(all_f)


def write_crown_surface(labels, geometry: VolumeGeometry, jaw: str, path: Path, sites_lps=()) -> dict:
    """Crowns from the CBCT plus stand-in gum over the sites, as one STL (LPS mm)."""
    from .guide import write_binary_stl

    v, f = crown_surface(labels, geometry, jaw)
    if len(f) < 1000:
        raise ValueError(f"Too little exposed {jaw} tooth surface on the CBCT for a tooth-supported guide")
    gv, gf = gum_patches(labels, geometry, jaw, sites_lps)
    if len(gf):
        f = np.concatenate([f, gf + len(v)])
        v = np.concatenate([v, gv])
    sha = write_binary_stl(path, v, f, header=f"CBCT {jaw} crowns + assumed gum (LPS mm), CBCT-only guide")
    return {"triangles": int(len(f)), "gum_triangles": int(len(gf)), "sha256": sha}


def mark_report(out: Path, rep: dict, geometry: VolumeGeometry) -> dict:
    """Rename the STL and label both guide reports as CBCT-only, lower precision."""
    import json

    src = out / "surgical_guide.stl"
    dst = out / STL_NAME
    if src.exists():
        src.replace(dst)
    rep = dict(rep)
    rep["source"] = "CBCT only (no intraoral scan): LOWER PRECISION"
    rep["precision_note"] = BANNER
    rep["cbct_voxel_mm"] = [round(float(s), 4) for s in geometry.spacing]
    rep.setdefault("output", {})["guide_stl"] = STL_NAME
    (out / "guide_report.json").write_text(json.dumps(rep, indent=2, sort_keys=True))
    txt = out / "guide_report.txt"
    body = txt.read_text() if txt.exists() else ""
    txt.write_text(BANNER + "\n\n" + body.replace("OK TO PRINT", "OK TO PRINT (CBCT-only, lower precision: check the fit)"))
    return rep
