"""Case file for the browser planner (web/): one ``.ipcase`` file per jaw.

The browser cannot run the AI segmentation, site detection or placement search. This module
packs what those stages produced (for one jaw) together with the scanner's own voxels, so the
browser can show the case and re-measure every adjustment with the planner's own rules:

* the CBCT around the jaw, untouched 16-bit voxels in up to 7 blocks that follow the arch
  (lossless), plus a half-resolution copy of the box for the surroundings;
* the planner's distance maps (canal, roots, bone wall, bone depth) around each planned site,
  stored in 0.001 mm steps rounded down, so a clearance in the browser is never larger than
  the planner's own;
* the label map in the box (so the browser can build the same maps for an implant it adds);
* the arch line, the canal outline, 3D surfaces, the aligned intraoral scan and the guide;
* the automatic plan, safety report and guide report.

File layout (little endian)::

    b"IPCASE01"  uint32 header_length  header (UTF-8 JSON)  blob bytes...

``header["blobs"][name] = {"offset", "length", "raw_length", "encoding": "zlib"}``; offsets
count from the first byte after the header. Everything is deterministic: the same inputs give
the same file, byte for byte.
"""

from __future__ import annotations

import hashlib
import json
import struct
import zlib
from pathlib import Path

import numpy as np
from scipy import ndimage

MAGIC = b"IPCASE01"
FORMAT = "implant-planner/web-case"
VERSION = 1
LABEL_MAXILLA, LABEL_MANDIBLE, LABEL_UPPER_TEETH, LABEL_LOWER_TEETH, LABEL_CANAL = 1, 2, 3, 4, 5
FIELD_Q = 1000.0  # distance maps in 0.001 mm steps
FIELD_BIAS = 0.5  # stored value = floor((d + bias) * q), so -0.5 mm .. 32.2 mm
FIELD_HALF_XY_MM, FIELD_UP_MM, FIELD_DOWN_MM = 12.0, 4.0, 26.0
CANAL_SDF_MIN, CANAL_SDF_STEP = -3.0, 0.025
MESH_SCALE = 20  # mesh vertices in 0.05 mm steps (int16)


# --------------------------------------------------------------------------- encoding

def code16(v: np.ndarray) -> bytes:
    """int16 [z,y,x] -> running difference along x, then low-byte plane + high-byte plane.

    Undone in the browser (decode16 in web/js/caseio.js); lossless and compresses ~2x better.
    """
    d = v.astype(np.int32)
    d[..., 1:] -= v[..., :-1].astype(np.int32)
    u = (d & 0xFFFF).astype(np.uint16)
    return (u & 255).astype(np.uint8).tobytes() + (u >> 8).astype(np.uint8).tobytes()


def write_package(path, header: dict, blobs: dict[str, bytes]) -> int:
    """Write an .ipcase file; returns its size in bytes."""
    names = sorted(blobs)
    body, table, off = [], {}, 0
    for n in names:
        raw = blobs[n]
        z = zlib.compress(raw, 6)
        table[n] = {"offset": off, "length": len(z), "raw_length": len(raw), "encoding": "zlib"}
        body.append(z)
        off += len(z)
    header = dict(header, blobs=table)
    h = json.dumps(header, separators=(",", ":"), sort_keys=True).encode("utf-8")
    with open(path, "wb") as f:
        f.write(MAGIC + struct.pack("<I", len(h)) + h)
        for b in body:
            f.write(b)
    return Path(path).stat().st_size


def read_package(path) -> tuple[dict, dict[str, bytes]]:
    """Read an .ipcase file (for tests and tools)."""
    data = Path(path).read_bytes()
    if data[:8] != MAGIC:
        raise ValueError("Not an implant planner case file.")
    n = struct.unpack("<I", data[8:12])[0]
    header = json.loads(data[12:12 + n].decode("utf-8"))
    base = 12 + n
    blobs = {k: zlib.decompress(data[base + b["offset"]: base + b["offset"] + b["length"]]) for k, b in header["blobs"].items()}
    return header, blobs


# --------------------------------------------------------------------------- meshes

def _mesh_from_mask(mask, geom, sigma_mm: float, target_faces: int):
    from skimage import measure

    sp = np.asarray(geom.spacing, dtype=np.float64)
    kk = np.nonzero(mask.any(axis=(1, 2)))[0]
    jj = np.nonzero(mask.any(axis=(0, 2)))[0]
    ii = np.nonzero(mask.any(axis=(0, 1)))[0]
    if not len(kk):
        return None
    o = np.array([max(kk.min() - 4, 0), max(jj.min() - 4, 0), max(ii.min() - 4, 0)])
    sub = mask[o[0]:kk.max() + 5, o[1]:jj.max() + 5, o[2]:ii.max() + 5]
    f = ndimage.gaussian_filter(sub.astype(np.float32), sigma_mm / sp[::-1])
    try:
        import fast_simplification  # optional: better meshes at the same size
    except ImportError:
        fast_simplification = None
    step = 1 if fast_simplification else max(1, int(round(0.5 / float(sp.min()))))
    v, fc, _, _ = measure.marching_cubes(f, 0.5, step_size=step)
    v = geom.ijk_to_lps((v + o)[:, ::-1]).astype(np.float32)
    if fast_simplification and len(fc) > target_faces:
        v, fc = fast_simplification.simplify(v, fc, target_reduction=1 - target_faces / len(fc))
    return np.asarray(v, np.float32), np.asarray(fc)


def _decimate(v, f, target_faces):
    try:
        import fast_simplification
    except ImportError:
        return v, f
    if len(f) > target_faces:
        v, f = fast_simplification.simplify(np.asarray(v, np.float32), np.asarray(f), target_reduction=1 - target_faces / len(f))
    return v, f


def _pack_mesh(v, f) -> tuple[bytes, dict]:
    vv = np.round(np.asarray(v, np.float64) * MESH_SCALE).astype(np.int16)
    big = len(vv) > 65535
    ff = np.asarray(f).astype(np.uint32 if big else np.uint16)
    return vv.tobytes() + ff.tobytes(), {"nv": int(len(vv)), "nf": int(len(ff)), "idx32": bool(big)}


def _stl_vertices_faces(path):
    """Unique vertices + faces of an STL (exact float32 match)."""
    from .stl_check import read_stl

    tris = np.asarray(read_stl(path), dtype=np.float32).reshape(-1, 3)
    v, inv = np.unique(tris, axis=0, return_inverse=True)
    return v, inv.reshape(-1, 3)


# --------------------------------------------------------------------------- builder

def _sites_for(plan_implants, labels, geom, image, jaw, dentition_sites):
    """ToothSite objects for the planned implants: the detector's own site when it found one,
    otherwise a site built at the planned platform (as for a manual --site point)."""
    from . import placement as P

    out = {}
    by_fdi = {int(s.fdi): s for s in dentition_sites if s.jaw == jaw}
    for im in plan_implants:
        fdi = int(im["site_fdi"])
        if fdi in by_fdi:
            out[fdi] = by_fdi[fdi]
        else:
            out[fdi] = P.site_from_point(labels, geom, jaw, fdi, im["platform_lps"])
    return out


def build_case(cbct_img, labels: np.ndarray, plan_folder, jaw: str, name: str = "", source: str = "",
               max_hi_voxels: float = 40e6, verify: dict | None = None, log=print) -> tuple[dict, dict[str, bytes]]:
    """Header + blobs for one jaw of a planner run. ``plan_folder`` is the run's output folder."""
    import SimpleITK as sitk

    from . import placement as P
    from . import reformat as R
    from .arch import detect_arch, resample_polyline
    from .implant_library import CYLINDRICAL_FRACTION, load_library
    from .models import VolumeGeometry

    pf = Path(plan_folder)
    vol = sitk.GetArrayFromImage(cbct_img)
    geom = VolumeGeometry.from_sitk(cbct_img)
    sp = np.asarray(geom.spacing, dtype=np.float64)
    if vol.shape != labels.shape:
        raise ValueError(f"Label map {labels.shape} does not match the CBCT {vol.shape}.")
    vol = np.clip(vol, -32768, 32767).astype(np.int16)
    labels = labels.astype(np.uint8)
    if geom.matrix[2, 2] <= 0:
        raise ValueError("The CBCT's slice order runs from top to bottom; this exporter expects bottom to top.")
    lower = jaw == "lower"
    bone_l, teeth_l = (LABEL_MANDIBLE, LABEL_LOWER_TEETH) if lower else (LABEL_MAXILLA, LABEL_UPPER_TEETH)

    plan_path = pf / "plan" / f"plan_{jaw}.json"
    plan = json.loads(plan_path.read_text(encoding="utf-8")) if plan_path.exists() else {
        "format": "implant-planner/guide-plan", "version": 1, "frame": "LPS", "units": "mm", "jaw": jaw, "implants": []}
    implants = [im for im in plan.get("implants", []) if im.get("status") != "not-possible"]

    dentition_sites = []
    try:
        from . import site_detection as SD

        dentition_sites = SD.detect_dentition(labels, geom, vol).sites(None)
    except Exception as exc:  # the browser case still works without the detector's sites
        log(f"Site detection not available ({exc}); using the planned positions.")
    sites = _sites_for(implants, labels, geom, vol, jaw, dentition_sites)

    # ---------- crop: the jaw's teeth + sites, with margin
    teeth = np.argwhere(labels == teeth_l)
    if not len(teeth):
        raise ValueError(f"No {jaw} teeth in the segmentation.")
    k_t0, j0, i0 = teeth.min(0)
    k_t1, j1, i1 = teeth.max(0)
    for s in sites.values():
        c = np.round(geom.lps_to_ijk(s.crest_lps)).astype(int)
        i0, i1, j0, j1 = min(i0, c[0]), max(i1, c[0]), min(j0, c[1]), max(j1, c[1])

    def grow(lo, hi, m, n):
        return max(int(lo - m), 0), min(int(hi + m) + 1, n)

    i0, i1 = grow(i0, i1, 11.0 / sp[0], labels.shape[2])
    j0, j1 = grow(j0, j1, 11.0 / sp[1], labels.shape[1])
    if lower:
        bone_k = np.nonzero((labels[:, j0:j1, i0:i1] == LABEL_MANDIBLE).any(axis=(1, 2)))[0]
        k0 = max(int(bone_k.min() - 2.0 / sp[2]), 0) if len(bone_k) else max(int(k_t0 - 30 / sp[2]), 0)
        k1 = min(int(k_t1 + 6.0 / sp[2]) + 1, labels.shape[0])
    else:
        k0 = max(int(k_t0 - 6.0 / sp[2]), 0)
        k1 = min(int(k_t1 + 16.0 / sp[2]) + 1, labels.shape[0])
    i1 -= (i1 - i0) % 2
    j1 -= (j1 - j0) % 2
    k1 -= (k1 - k0) % 2
    nx, ny, nz = i1 - i0, j1 - j0, k1 - k0
    log(f"box {nx} x {ny} x {nz} voxels ({nx * sp[0]:.0f} x {ny * sp[1]:.0f} x {nz * sp[2]:.0f} mm)")
    box = vol[k0:k1, j0:j1, i0:i1]
    lab = labels[k0:k1, j0:j1, i0:i1]
    lo = box.reshape(nz // 2, 2, ny // 2, 2, nx // 2, 2).astype(np.int32).mean(axis=(1, 3, 5)).round().astype(np.int16)

    # ---------- full detail: blocks that follow the U of the jaw, so the empty middle costs nothing
    if lower:
        jawm = np.isin(lab, (LABEL_MANDIBLE, LABEL_LOWER_TEETH, LABEL_CANAL))
        jawm[min(nz, int(k_t1 - k0 + 2.0 / sp[2])):] = False  # not the ramus above the teeth
    else:
        occ2 = ndimage.binary_dilation((lab == LABEL_UPPER_TEETH).any(axis=0), iterations=max(1, int(round(4.0 / sp[0]))))
        jawm = np.broadcast_to(occ2, lab.shape).copy()
    pad = int(round(4.0 / sp[0]))

    def block(mask3, jlo, jhi, ilo, ihi):
        sub = mask3[:, jlo:jhi, ilo:ihi]
        kk = np.nonzero(sub.any(axis=(1, 2)))[0]
        jj = np.nonzero(sub.any(axis=(0, 2)))[0]
        ii = np.nonzero(sub.any(axis=(0, 1)))[0]
        if not len(kk):
            return None
        o = [max(ilo + ii.min() - pad, 0), max(jlo + jj.min() - pad, 0), max(kk.min() - pad, 0)]
        e = [min(ilo + ii.max() + pad + 1, nx), min(jlo + jj.max() + pad + 1, ny), min(kk.max() + pad + 1, nz)]
        return o, e

    occ = jawm.any(axis=0)
    xs_all = np.nonzero(occ.any(axis=0))[0]
    mid = int(np.round(np.median(np.nonzero(occ)[1]))) if occ.any() else nx // 2
    bl = []
    if len(xs_all):
        def gap_at(row):
            xs = np.nonzero(row)[0]
            left, right = xs[xs < mid], xs[xs >= mid]
            return (right.min() - left.max()) if len(left) and len(right) else 0
        gaps = np.array([gap_at(r) for r in occ])
        rows = np.nonzero(occ.any(axis=1))[0]
        front, back = int(rows.min()), int(rows.max()) + 1
        split = next((j for j in range(front, ny) if gaps[j] * sp[0] >= 14.0), None)
        if split is not None and back - split > 8:
            over = 6
            b0 = block(jawm, 0, split, 0, nx)
            if b0:
                b0[1][1] = min(split + over, ny)
                bl.append(b0)
            cuts = [int(round(x)) for x in np.linspace(split, back, 4)]
            for ilo, ihi in ((0, mid), (mid, nx)):
                for c0, c1 in zip(cuts[:-1], cuts[1:]):
                    b = block(jawm, c0, c1, ilo, ihi)
                    if b:
                        b[0][1] = max(c0 - over, 0)
                        b[1][1] = min(c1 + over, ny)
                        bl.append(b)
        else:
            b = block(jawm, 0, ny, 0, nx)
            if b:
                bl.append(b)
    bricks, hi_parts, nbytes = [], [], 0
    for o, e in bl:
        b = box[o[2]:e[2], o[1]:e[1], o[0]:e[0]]
        bricks.append({"offset": [int(x) for x in o], "dims": [int(x) for x in b.shape[::-1]], "byte": nbytes})
        part = code16(b)
        hi_parts.append(part)
        nbytes += len(part)
    nvox = sum(int(np.prod(b["dims"])) for b in bricks)
    if nvox > max_hi_voxels:
        raise ValueError(f"The full-detail region is {nvox / 1e6:.0f} million voxels, more than the browser limit "
                         f"({max_hi_voxels / 1e6:.0f} million). Use a scan with a smaller field of view or larger voxels.")

    def shelf(wmax):
        x = y = rowh = 0
        pos = []
        for b in sorted(range(len(bricks)), key=lambda i: (-bricks[i]["dims"][1], i)):
            w, h = bricks[b]["dims"][0], bricks[b]["dims"][1]
            if x + w > wmax:
                x, y, rowh = 0, y + rowh, 0
            pos.append((b, x, y))
            x += w
            rowh = max(rowh, h)
        W = max(px + bricks[b]["dims"][0] for b, px, _ in pos)
        return W * (y + rowh), W, y + rowh, pos

    atlas = [1, 1, 1]
    if bricks:
        mx = max(b["dims"][0] for b in bricks)
        _, AW, AH, pos = min((shelf(w) for w in range(mx, 3 * mx, 2)), key=lambda t: (t[0], t[1]))
        for b, px, py in pos:
            bricks[b]["at"] = [int(px), int(py), 0]
        atlas = [int(AW), int(AH), int(max(b["dims"][2] for b in bricks))]
    log(f"full detail: {len(bricks)} blocks, {nvox / 1e6:.1f} million of {nx * ny * nz / 1e6:.1f} million voxels")
    org = geom.ijk_to_lps([i0, j0, k0])
    M = geom.matrix

    # ---------- canal as a signed distance field (mm) at half resolution, for a smooth outline
    blobs: dict[str, bytes] = {"vol_hi": b"".join(hi_parts), "vol_lo": code16(lo)}
    cl = lab == LABEL_CANAL
    samp = (sp[2], sp[1], sp[0])
    if lower and cl.any():
        sdf = np.where(cl, -(ndimage.distance_transform_edt(cl, sampling=samp) - 0.5 * sp.max()),
                       ndimage.distance_transform_edt(~cl, sampling=samp) - 0.5 * sp.max())
        sdf = ndimage.gaussian_filter(sdf.astype(np.float32), 0.35 / sp[::-1])
        sdf = sdf.reshape(nz // 2, 2, ny // 2, 2, nx // 2, 2).mean(axis=(1, 3, 5))
        blobs["canal"] = np.clip(np.round((sdf - CANAL_SDF_MIN) / CANAL_SDF_STEP), 0, 255).astype(np.uint8).tobytes()
    blobs["labels"] = lab.tobytes()

    # ---------- arch frames
    curve, _ = detect_arch(labels, geom, jaw)
    pts25 = resample_polyline(curve.points, 0.25)
    _, b25, u25 = R.arch_frames(type(curve)(curve.jaw, pts25, 0.25, curve.plane_normal))
    up = np.asarray(u25[0], dtype=np.float64)
    if up[2] < 0:
        up = -up
    arch = {"pts": np.round(pts25, 3).tolist(), "b": np.round(b25, 5).tolist(), "up": np.round(up, 6).tolist(), "px": 0.25}

    # ---------- the planner's distance maps around each site
    library = load_library()
    margins = P.load_margins()
    fields_bin, fsites = [], {}
    off = 0
    rng = np.random.default_rng(20261205)
    done = []
    for im in implants:
        fdi = int(im["site_fdi"])
        s = sites[fdi]
        F = P.build_fields(labels, geom, s)
        c = geom.lps_to_ijk(np.array(s.crest_lps)) - F.offset_ijk
        lo_c = np.maximum(np.round(c - [FIELD_HALF_XY_MM / sp[0], FIELD_HALF_XY_MM / sp[1],
                                        (FIELD_DOWN_MM if lower else FIELD_UP_MM) / sp[2]]).astype(int), 0)
        hi_c = np.minimum(np.round(c + [FIELD_HALF_XY_MM / sp[0], FIELD_HALF_XY_MM / sp[1],
                                        (FIELD_UP_MM if lower else FIELD_DOWN_MM) / sp[2]]).astype(int) + 1,
                          F.maps["canal"].shape[::-1])
        dims = (hi_c - lo_c).tolist()
        names = ["canal", "teeth", "wall", "bone_depth"]
        qmaps = {}
        start = off
        for n in names:
            sub = F.maps[n][lo_c[2]:hi_c[2], lo_c[1]:hi_c[1], lo_c[0]:hi_c[0]]
            q = np.clip(np.floor((sub + FIELD_BIAS) * FIELD_Q), 0, 32767).astype(np.int16)
            qmaps[n] = q.astype(np.float64) / FIELD_Q - FIELD_BIAS
            part = code16(q)
            fields_bin.append(part)
            off += len(part)
        origin_ijk = (F.offset_ijk + lo_c).tolist()
        fsites[str(fdi)] = {"crest": [float(x) for x in s.crest_lps], "axis": [float(x) for x in s.axis_lps],
                            "buccal": [float(x) for x in s.buccal_lps], "origin_ijk": origin_ijk, "dims": dims,
                            "maps": names, "offset": start, "gap": float(s.gap_mesiodistal_mm),
                            "max_diameter": P.max_diameter_for(fdi)}
        if verify is not None:  # test vectors: the engine's own evaluate() on the shipped maps
            Fq = P._Field(geom, np.array(origin_ijk, float), qmaps)
            plat0, apex0 = np.array(im["platform_lps"]), np.array(im["apex_lps"])
            ax = (apex0 - plat0) / np.linalg.norm(apex0 - plat0)
            spec0 = next(x for x in library if x.reference == im["spec"]["reference"] and x.diameter_mm == im["spec"]["diameter_mm"]
                         and x.length_mm == im["spec"]["length_mm"])
            b, m = P._perp_frame(ax, np.array(s.buccal_lps))
            vs = []
            for t in range(40):
                spec = spec0 if t == 0 else library[int(rng.integers(len(library)))]
                if not (8 <= spec.length_mm <= 16):
                    spec = spec0
                d = np.zeros(3) if t == 0 else rng.uniform(-2.5, 2.5, 3)
                tl = np.zeros(2) if t == 0 else np.tan(np.radians(rng.uniform(-12, 12, 2)))
                plat = plat0 + d[0] * b + d[1] * m + d[2] * ax
                axis = P._unit(ax + tl[0] * b + tl[1] * m)
                cand = P.Candidate(0, plat, axis, 0, 0)
                vs.append({"ref": spec.reference, "d": spec.diameter_mm, "L": spec.length_mm, "platform": plat.tolist(),
                           "axis": axis.tolist(), "engine": P.evaluate(spec, cand, F, margins, []),
                           "engine_on_shipped_maps": P.evaluate(spec, cand, Fq, margins, [])})
            verify.setdefault("poses", {})[str(fdi)] = vs
            verify["limits"] = P._limits(margins)
        done.append(fdi)
    blobs["fields"] = b"".join(fields_bin)

    # ---------- 3D surfaces
    meshes = {}
    for nm, lv, sg, tg in [("bone", bone_l, 0.45, 150000), ("teeth", teeth_l, 0.3, 120000)] + ([("canal", LABEL_CANAL, 0.45, 16000)] if lower else []):
        mask = labels == lv
        if nm == "bone":  # only the part of the bone inside the box (the upper skull is large)
            mask = np.zeros_like(mask)
            mask[k0:k1, j0:j1, i0:i1] = lab == lv
        r = _mesh_from_mask(mask, geom, sg, tg)
        if r is not None:
            blobs["mesh_" + nm], meshes[nm] = _pack_mesh(*r)
            log(f"surface {nm}: {meshes[nm]['nf']} triangles")
    guide_report = ""
    gdir = pf / "guide" / jaw
    if (gdir / "surgical_guide.stl").exists():
        v, f = _decimate(*_stl_vertices_faces(gdir / "surgical_guide.stl"), 60000)
        blobs["mesh_guide"], meshes["guide"] = _pack_mesh(v, f)
        guide_report = (gdir / "guide_report.txt").read_text(encoding="utf-8")
    scans = []
    reg = pf / "registration"
    if reg.exists():
        for p in sorted(reg.glob("*_aligned_LPS.stl")):
            al = p.with_name(p.name.replace("_aligned_LPS.stl", "_alignment.json"))
            info = json.loads(al.read_text(encoding="utf-8")) if al.exists() else {}
            sj = info.get("jaw") or ("upper" if "upper" in p.name else "lower" if "lower" in p.name else "")
            if sj and sj != jaw:
                continue
            v, f = _decimate(*_stl_vertices_faces(p), 150000)
            key = f"scan{len(scans)}"
            blobs["mesh_" + key], meshes[key] = _pack_mesh(v, f)
            scans.append({"mesh": key, "name": p.name.replace("_aligned_LPS.stl", ""), "aligned": True})

    # ---------- grey-value landmarks for the contrast presets (scanner units, not calibrated HU)
    def pct(mask, q):
        return float(np.percentile(box[mask][::7], q)) if mask.any() else 0.0
    some = box[::3, ::3, ::3]
    soft = pct((lab == 0) & (box > np.percentile(some, 40)), 50)
    grey = {"air": float(np.percentile(some, 2)), "soft": soft, "bone": pct(lab == bone_l, 50), "cortex": pct(lab == bone_l, 95),
            "teeth": pct(lab == teeth_l, 50), "enamel": pct(lab == teeth_l, 97)}

    def read(p):
        return p.read_text(encoding="utf-8") if p.exists() else ""

    plan_bytes = plan_path.read_bytes() if plan_path.exists() else b""
    header = {
        "format": FORMAT, "version": VERSION, "kind": "planner", "jaw": jaw,
        "name": name or f"{jaw.capitalize()} jaw", "source": source,
        "spacing": sp.tolist(), "scan_dims": list(vol.shape[::-1]),
        "vol": {"dims": [nx, ny, nz], "origin": org.tolist(), "matrix": M.tolist(), "crop_ijk": [int(i0), int(j0), int(k0)],
                "bricks": bricks, "atlas": atlas, "hi_voxels": nvox, "lo_factor": 2},
        "full": {"origin": [float(x) for x in geom.origin], "matrix": M.tolist()},
        "canal": {"min": CANAL_SDF_MIN, "step": CANAL_SDF_STEP} if "canal" in blobs else None,
        "labels": {"dims": [nx, ny, nz], "values": {"maxilla": 1, "mandible": 2, "upper_teeth": 3, "lower_teeth": 4, "canal": 5}},
        "grey": grey, "arch": arch,
        "fields": {"q": FIELD_Q, "bias": FIELD_BIAS, "sites": fsites, "cyl_fraction": CYLINDRICAL_FRACTION,
                   "sample_step": P.SAMPLE_STEP_MM, "crest_skip": P.CREST_BONE_SKIP_MM},
        "library": [{"ref": s.reference, "d": s.diameter_mm, "L": s.length_mm, "ad": s.apex_diameter_mm, "pd": s.platform_diameter_mm}
                    for s in library],
        "limits": P._limits(margins), "margins": margins,
        "meshes": {"scale": MESH_SCALE, "items": meshes}, "scans": scans,
        "plan": plan, "plan_sha256": hashlib.sha256(plan_bytes).hexdigest(),
        "report": read(pf / "plan" / "safety_report.txt"), "guide_report": guide_report,
        "sites_report": read(pf / "sites" / "sites_report.txt"),
    }
    return header, blobs
