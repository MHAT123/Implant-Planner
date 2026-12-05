"""Tooth-supported surgical guide: design and watertight STL export.

Input
  * an intraoral scan (STL) of the jaw being operated on, already in the same
    patient LPS millimetre frame as the plan (the registration stage puts it there);
  * a guide plan JSON (see ``load_plan`` / ``save_plan``) holding the planned implants.

Output
  * a closed, watertight, consistently wound guide mesh (binary STL, LPS mm),
  * a list of sleeves (Neodent GM NGS) with the H9/H11 offset chosen per implant,
  * findings for the clinician.

Method (deterministic, no randomness):
  1. Work in a "guide frame" whose +w axis is the path of insertion (occlusal direction).
  2. Rasterise the scan into a height map h(u, v): the highest scan point along the
     path of insertion. A height map blocks out every undercut, so the guide always
     seats along that path.
  3. In a voxel grid, compute d = distance to the blocked-out scan, and build the guide
     as a signed implicit field: a shell between d = offset and d = offset + thickness,
     limited to the top ``cover_depth_mm`` of the teeth, plus a housing per sleeve,
     minus a bore per sleeve and minus inspection windows over cusp tips.
  4. Marching cubes on the padded field gives a closed surface (watertight by
     construction). Tiny loose pieces are removed and reported.

The guide is NOT a medical device. Print fit, sleeve dimensions and the plan must be
checked by the clinician before surgery.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import struct
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import numpy as np
from scipy import ndimage

from .models import Finding, ImplantSpec, PlannedImplant

PLAN_FORMAT = "implant-planner/guide-plan"
PLAN_VERSION = 1
_RESOURCES = Path(__file__).resolve().parents[1] / "Resources"
FIELD_REACH_MM = 2.0  # the field is clipped to +-2 mm before meshing (see design_guide)


# --------------------------------------------------------------------------- plan I/O

def implant_to_dict(p: PlannedImplant) -> dict:
    d = asdict(p)
    d["platform_lps"] = [float(x) for x in p.platform_lps]
    d["apex_lps"] = [float(x) for x in p.apex_lps]
    return d


def implant_from_dict(d: dict) -> PlannedImplant:
    spec = ImplantSpec(**d["spec"])
    findings = [Finding(**f) for f in d.get("findings", [])]
    return PlannedImplant(
        site_fdi=int(d["site_fdi"]),
        spec=spec,
        platform_lps=tuple(float(x) for x in d["platform_lps"]),
        apex_lps=tuple(float(x) for x in d["apex_lps"]),
        status=d.get("status", "planned"),
        clearances_mm=dict(d.get("clearances_mm", {})),
        findings=findings,
        reason=d.get("reason", ""),
    )


@dataclass
class GuidePlan:
    """What the guide needs from the planning stage.

    JSON layout (``save_plan`` writes it, ``load_plan`` reads it)::

        {
          "format": "implant-planner/guide-plan", "version": 1,
          "frame": "LPS", "units": "mm",
          "jaw": "upper" | "lower",
          "insertion_direction_lps": null | [x, y, z],   # occlusal direction; null = from jaw
          "implants": [ PlannedImplant as dict (models.py), ... ],
          "sleeve_overrides": {"<site_fdi>": {"sleeve": "narrow|regular|wide", "offset": "H9|H11"}},
          "windows_lps": null | [[x, y, z], ...]          # null = automatic over cusp tips
        }
    """

    jaw: str
    implants: list[PlannedImplant]
    insertion_direction_lps: tuple[float, float, float] | None = None
    sleeve_overrides: dict[str, dict] = field(default_factory=dict)
    windows_lps: list[tuple[float, float, float]] | None = None


def save_plan(path: str | os.PathLike, plan: GuidePlan) -> None:
    data = {
        "format": PLAN_FORMAT,
        "version": PLAN_VERSION,
        "frame": "LPS",
        "units": "mm",
        "jaw": plan.jaw,
        "insertion_direction_lps": list(plan.insertion_direction_lps) if plan.insertion_direction_lps else None,
        "implants": [implant_to_dict(p) for p in plan.implants],
        "sleeve_overrides": plan.sleeve_overrides,
        "windows_lps": [list(w) for w in plan.windows_lps] if plan.windows_lps is not None else None,
    }
    Path(path).write_text(json.dumps(data, indent=2, sort_keys=True))


def load_plan(path: str | os.PathLike) -> GuidePlan:
    data = json.loads(Path(path).read_text())
    if data.get("format") != PLAN_FORMAT:
        raise ValueError(f"Not a guide plan (format is {data.get('format')!r}).")
    if int(data.get("version", 0)) != PLAN_VERSION:
        raise ValueError(f"Unsupported guide plan version {data.get('version')}.")
    if data.get("frame", "LPS") != "LPS" or data.get("units", "mm") != "mm":
        raise ValueError("Guide plan must be in LPS millimetres.")
    if data.get("jaw") not in ("upper", "lower"):
        raise ValueError("Guide plan 'jaw' must be 'upper' or 'lower'.")
    ins = data.get("insertion_direction_lps")
    win = data.get("windows_lps")
    return GuidePlan(
        jaw=data["jaw"],
        implants=[implant_from_dict(d) for d in data.get("implants", [])],
        insertion_direction_lps=tuple(float(x) for x in ins) if ins else None,
        sleeve_overrides={str(k): v for k, v in (data.get("sleeve_overrides") or {}).items()},
        windows_lps=[tuple(float(x) for x in w) for w in win] if win is not None else None,
    )


# --------------------------------------------------------------------------- settings

def load_sleeve_table(path: str | os.PathLike | None = None) -> dict:
    return json.loads(Path(path or _RESOURCES / "guide_sleeves.json").read_text())


@dataclass(frozen=True)
class GuideSettings:
    intaglio_offset_mm: float = 0.10
    shell_thickness_mm: float = 2.5
    cover_depth_mm: float = 5.0
    sleeve_wall_mm: float = 1.5
    sleeve_fit_clearance_mm: float = 0.05
    window_diameter_mm: float = 3.0
    window_count: int = 4
    window_min_spacing_mm: float = 12.0
    voxel_mm: float = 0.2

    @classmethod
    def from_table(cls, table: dict, **overrides) -> "GuideSettings":
        base = {k: v for k, v in table.get("guide_defaults", {}).items() if k in cls.__dataclass_fields__}
        base.update(overrides)
        return cls(**base)


@dataclass
class SleeveChoice:
    site_fdi: int
    sleeve: str
    reference: str
    colour: str
    inner_mm: float
    outer_mm: float
    stop_mm: float
    height_mm: float
    offset: str  # "H9" / "H11"
    offset_mm: float
    verified: bool
    top_lps: tuple[float, float, float]
    bottom_lps: tuple[float, float, float]
    axis_lps: tuple[float, float, float]  # unit, apex -> platform (coronal)


@dataclass
class GuideResult:
    vertices_lps: np.ndarray  # (n, 3) float64
    faces: np.ndarray  # (m, 3) int64
    sleeves: list[SleeveChoice]
    windows_lps: list[tuple[float, float, float]]
    findings: list[Finding]
    checks: dict


# --------------------------------------------------------------------------- helpers

def _unit(v) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    n = np.linalg.norm(v)
    if n == 0:
        raise ValueError("Zero-length direction.")
    return v / n


def guide_frame(occlusal_lps) -> np.ndarray:
    """Rotation R (rows u, v, w) with w = occlusal direction. p_guide = R @ p_lps."""
    w = _unit(occlusal_lps)
    a = np.array([1.0, 0.0, 0.0]) if abs(w[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u = _unit(a - a.dot(w) * w)
    v = np.cross(w, u)
    return np.vstack([u, v, w])


def default_sleeve_for(diameter_mm: float, table: dict) -> str:
    """Regular sleeve for Helix 3.5-4.3, wide for 5.0 and up (manual's table)."""
    for name in ("regular", "wide", "narrow"):
        fits = table["sleeves"][name]["fits_helix_diameters_mm"]
        if any(abs(diameter_mm - f) < 1e-6 for f in fits):
            return name
    return "wide" if diameter_mm >= 5.0 else "regular"


def _sample_triangles(tris: np.ndarray, step: float) -> np.ndarray:
    """Deterministic points on every triangle, no further apart than ``step``."""
    e = np.stack([tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 1], tris[:, 0] - tris[:, 2]], axis=1)
    longest = np.linalg.norm(e, axis=2).max(axis=1)
    n = np.clip(np.ceil(longest / step).astype(int), 1, 200)
    out = [tris.reshape(-1, 3)]
    for k in np.unique(n):
        sel = tris[n == k]
        i, j = np.meshgrid(np.arange(k + 1), np.arange(k + 1), indexing="ij")
        m = (i + j) <= k
        a = i[m] / k
        b = j[m] / k
        wts = np.stack([1 - a - b, a, b], axis=1)  # (p, 3)
        out.append(np.einsum("pk,tkc->tpc", wts, sel).reshape(-1, 3))
    return np.concatenate(out, axis=0)


def write_binary_stl(path: str | os.PathLike, vertices: np.ndarray, faces: np.ndarray,
                     header: str = "implant-planner surgical guide (LPS mm)") -> str:
    """Write a binary STL with a fixed header (byte-identical for identical input). Returns SHA-256."""
    tri = vertices[faces].astype(np.float64)
    nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    ln = np.linalg.norm(nrm, axis=1, keepdims=True)
    nrm = np.divide(nrm, ln, out=np.zeros_like(nrm), where=ln > 0)
    rec = np.zeros(len(faces), dtype=[("n", "<f4", (3,)), ("v", "<f4", (3, 3)), ("a", "<u2")])
    rec["n"] = nrm
    rec["v"] = tri
    data = header.encode("ascii")[:80].ljust(80, b" ") + struct.pack("<I", len(faces)) + rec.tobytes()
    Path(path).write_bytes(data)
    return hashlib.sha256(data).hexdigest()


# --------------------------------------------------------------------------- design

def design_guide(scan_tris_lps: np.ndarray, plan: GuidePlan, settings: GuideSettings | None = None,
                 sleeve_table: dict | None = None) -> GuideResult:
    table = sleeve_table or load_sleeve_table()
    s = settings or GuideSettings.from_table(table)
    findings: list[Finding] = []
    vox = float(s.voxel_mm)
    off = float(s.intaglio_offset_mm)
    thick = float(s.shell_thickness_mm)

    tris = np.asarray(scan_tris_lps, dtype=np.float64)
    if tris.ndim != 3 or tris.shape[1:] != (3, 3) or len(tris) == 0:
        raise ValueError("Scan must be an (n, 3, 3) triangle array with at least one triangle.")

    # ---- path of insertion
    if plan.insertion_direction_lps is not None:
        occl = _unit(plan.insertion_direction_lps)
    else:
        occl = np.array([0.0, 0.0, -1.0]) if plan.jaw == "upper" else np.array([0.0, 0.0, 1.0])
    nrm = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    mean_n = nrm.sum(axis=0)
    if np.linalg.norm(mean_n) > 0 and np.dot(_unit(mean_n), occl) < 0:
        findings.append(Finding("WARNING", "insertion-direction",
                                "The scan surface faces away from the path of insertion. Check the jaw "
                                "('upper'/'lower') or that the scan is registered to the CBCT."))
    R = guide_frame(occl)

    # ---- sleeves (positions only; offset chosen after the distance field exists)
    active = [p for p in plan.implants if p.status != "not-possible"]
    active.sort(key=lambda p: p.site_fdi)
    for p in plan.implants:
        if p.status == "not-possible":
            findings.append(Finding("INFO", "implant-skipped", f"Site {p.site_fdi}: plan says not possible; no sleeve."))
    proto = []
    for p in active:
        plat = np.asarray(p.platform_lps, dtype=np.float64)
        axis = _unit(plat - np.asarray(p.apex_lps, dtype=np.float64))
        if np.dot(axis, occl) < math.cos(math.radians(45)):
            findings.append(Finding("WARNING", "steep-axis",
                                    f"Site {p.site_fdi}: implant axis is more than 45 degrees from the path of "
                                    "insertion; the drill may not enter the sleeve."))
        ov = plan.sleeve_overrides.get(str(p.site_fdi), {})
        name = ov.get("sleeve") or default_sleeve_for(p.spec.diameter_mm, table)
        if name not in table["sleeves"]:
            raise ValueError(f"Site {p.site_fdi}: unknown sleeve {name!r}.")
        proto.append((p, plat, axis, name, ov.get("offset")))

    # ---- height map in the guide frame
    pts = _sample_triangles(tris, step=vox * 0.5) @ R.T
    sleeve_extent = []
    max_h = max(table["offsets_mm"].values())
    for p, plat, axis, name, _ in proto:
        sl = table["sleeves"][name]
        rh = sl["outer_mm"] / 2 + s.sleeve_fit_clearance_mm + s.sleeve_wall_mm
        for t in (0.0, max_h):
            c = R @ (plat + axis * t)
            sleeve_extent.append(c + rh)
            sleeve_extent.append(c - rh)
    margin = off + thick + 2 * vox + 1.0
    lo = pts.min(axis=0) - margin
    hi = pts.max(axis=0) + margin
    if sleeve_extent:
        se = np.asarray(sleeve_extent)
        lo[:2] = np.minimum(lo[:2], se[:, :2].min(axis=0) - 1.0)
        hi[:2] = np.maximum(hi[:2], se[:, :2].max(axis=0) + 1.0)
    nu = int(math.ceil((hi[0] - lo[0]) / vox)) + 1
    nv = int(math.ceil((hi[1] - lo[1]) / vox)) + 1
    iu = np.rint((pts[:, 0] - lo[0]) / vox).astype(np.int64)
    iv = np.rint((pts[:, 1] - lo[1]) / vox).astype(np.int64)
    h = np.full((nv, nu), -np.inf)
    np.maximum.at(h, (iv, iu), pts[:, 2])
    covered = np.isfinite(h)

    # fill enclosed holes (scan gaps) with the lowest height on their rim: the guide then
    # never rests on invented surface
    holes = ndimage.binary_fill_holes(covered) & ~covered
    lab, nlab = ndimage.label(holes)
    big_holes = 0.0
    for k in range(1, nlab + 1):
        m = lab == k
        rim = ndimage.binary_dilation(m) & covered
        h[m] = h[rim].min()
        area = m.sum() * vox * vox
        if area > 4.0:
            big_holes += area
    if big_holes > 0:
        findings.append(Finding("INFO", "scan-holes",
                                f"Filled {big_holes:.0f} mm^2 of holes in the scan at their lowest edge "
                                "(the guide does not touch these areas)."))
    hfill = np.where(np.isfinite(h), h, -1e6)

    # reference "top of teeth" height around each point; guide covers cover_depth below it
    rr = int(math.ceil((off + thick + 1.0) / vox))
    yy, xx = np.mgrid[-rr:rr + 1, -rr:rr + 1]
    disk = (xx * xx + yy * yy) <= rr * rr
    zref = ndimage.grey_dilation(hfill, footprint=disk, mode="constant", cval=-1e6)
    valid_top = zref > -1e5

    w_lo = float(np.min(zref[valid_top]) - s.cover_depth_mm - 2.0)
    w_lo = max(w_lo, float(pts[:, 2].min()) - margin)
    w_hi = float(h[covered].max()) + off + thick + 1.0
    for e in sleeve_extent:
        w_hi = max(w_hi, float(e[2]) + 1.0)
    nw = int(math.ceil((w_hi - w_lo) / vox)) + 1
    if nu * nv * nw > 60_000_000:
        raise ValueError(f"Guide grid too large ({nu}x{nv}x{nw}); increase voxel_mm.")

    W = w_lo + vox * np.arange(nw, dtype=np.float64)  # (nw,)
    U = lo[0] + vox * np.arange(nu, dtype=np.float64)
    V = lo[1] + vox * np.arange(nv, dtype=np.float64)

    solid = W[:, None, None] <= hfill[None, :, :]  # blocked-out scan, (w, v, u)
    d_out = ndimage.distance_transform_edt(~solid, sampling=vox)
    d_in = ndimage.distance_transform_edt(solid, sampling=vox)
    d = np.where(solid, -(d_in - 0.5 * vox), d_out - 0.5 * vox)
    del d_out, d_in, solid
    # straight above the scan the exact distance along the path of insertion is known;
    # use it where it is smaller (tightens the fit on occlusal surfaces)
    d_vert = W[:, None, None] - hfill[None, :, :]
    d = np.where(d_vert > 0, np.minimum(d, d_vert), d)
    del d_vert

    f = np.maximum(off - d, d - (off + thick))  # shell, negative inside
    cover = np.where(valid_top, zref - s.cover_depth_mm, 1e6)
    f = np.maximum(f, cover[None, :, :] - W[:, None, None])

    # Sleeve housings and bores only change the field near their axis: beyond FIELD_REACH
    # mm from the cylinder the change is clipped away below (f is clipped to +-2 mm before
    # meshing), so each is evaluated in a box around its axis instead of the whole grid.
    def axis_box(top, a_g, radius):
        """(sw, sv, su, P) for the voxels within radius of the infinite line through top along a_g."""
        reach = radius + FIELD_REACH_MM + 2 * vox
        aw = abs(float(a_g[2]))
        if aw < 0.3:  # nearly horizontal axis: use the whole grid
            sw, sv, su = slice(0, nw), slice(0, nv), slice(0, nu)
        else:
            s0 = (W[0] - top[2]) / a_g[2]
            s1 = (W[-1] - top[2]) / a_g[2]
            ends = np.array([top + a_g * s0, top + a_g * s1])
            half = reach / aw
            ulo, uhi = ends[:, 0].min() - half, ends[:, 0].max() + half
            vlo, vhi = ends[:, 1].min() - half, ends[:, 1].max() + half
            su = slice(max(int(math.floor((ulo - lo[0]) / vox)), 0), min(int(math.ceil((uhi - lo[0]) / vox)) + 1, nu))
            sv = slice(max(int(math.floor((vlo - lo[1]) / vox)), 0), min(int(math.ceil((vhi - lo[1]) / vox)) + 1, nv))
            sw = slice(0, nw)
        gw, gv, gu = np.meshgrid(W[sw], V[sv], U[su], indexing="ij")
        return sw, sv, su, np.stack([gu, gv, gw], axis=-1)

    # ---- sleeves: choose offset, add housing, cut bore
    sleeves: list[SleeveChoice] = []
    bores = []
    for p, plat, axis, name, forced in proto:
        sl = table["sleeves"][name]
        a_g = R @ axis
        plat_g = R @ plat
        r_bore = sl["outer_mm"] / 2 + s.sleeve_fit_clearance_mm
        r_house = r_bore + s.sleeve_wall_mm
        height = float(table["sleeve_height_mm"])
        options = [forced] if forced else sorted(table["offsets_mm"], key=lambda k: table["offsets_mm"][k])
        chosen = None
        for opt in options:
            hmm = float(table["offsets_mm"][opt])
            top = plat_g + a_g * hmm
            bot = plat_g + a_g * (hmm - height)
            # metal sleeve volume (radius r_bore, bottom..top) must stay clear of the scan
            samples = []
            for t in np.linspace(0.0, height, 9):
                c = bot + a_g * t
                e1 = np.cross(a_g, [1.0, 0, 0]) if abs(a_g[0]) < 0.9 else np.cross(a_g, [0, 1.0, 0])
                e1 = _unit(e1)
                e2 = np.cross(a_g, e1)
                for ang in np.linspace(0, 2 * np.pi, 24, endpoint=False):
                    for rad in (0.0, r_bore * 0.5, r_bore):
                        samples.append(c + rad * (math.cos(ang) * e1 + math.sin(ang) * e2))
            samples = np.asarray(samples)
            idx = np.rint((samples[:, [2, 1, 0]] - [w_lo, lo[1], lo[0]]) / vox).astype(int)
            inside = np.all((idx >= 0) & (idx < [nw, nv, nu]), axis=1)
            dd = np.full(len(samples), np.inf)
            dd[inside] = d[idx[inside, 0], idx[inside, 1], idx[inside, 2]]
            if np.all(dd > off):
                chosen = (opt, hmm, top, bot)
                break
        if chosen is None:
            opt = options[-1]
            hmm = float(table["offsets_mm"][opt])
            chosen = (opt, hmm, plat_g + a_g * hmm, plat_g + a_g * (hmm - height))
            findings.append(Finding("ERROR", "sleeve-collision",
                                    f"Site {p.site_fdi}: the {name} sleeve at {opt} hits the teeth or gum. "
                                    "Use a narrower sleeve, change the axis, or move the implant."))
        opt, hmm, top, bot = chosen
        if not sl.get("verified", False):
            findings.append(Finding("WARNING", "sleeve-unverified",
                                    f"Site {p.site_fdi}: {name} sleeve ({sl['reference']}) outer diameter "
                                    f"{sl['outer_mm']} mm is not fully verified. " + sl.get("_note", "Measure the sleeve before printing.")))

        sw, sv, su, Pb = axis_box(top, a_g, r_house)
        rel = Pb - top
        del Pb
        t = rel @ a_g  # <= 0 below the top
        r = np.linalg.norm(rel - t[..., None] * a_g, axis=-1)
        house = np.maximum(r - r_house, t)  # column from the sleeve top down to the tissue
        f[sw, sv, su] = np.minimum(f[sw, sv, su], house)
        del rel, t, r, house
        bores.append((r_bore, top, a_g))

        top_l = R.T @ top
        bot_l = R.T @ bot
        sleeves.append(SleeveChoice(
            site_fdi=p.site_fdi, sleeve=name, reference=sl["reference"], colour=sl["colour"],
            inner_mm=sl["inner_mm"], outer_mm=sl["outer_mm"], stop_mm=sl["stop_mm"], height_mm=height,
            offset=opt, offset_mm=hmm, verified=bool(sl.get("verified", False)),
            top_lps=tuple(float(x) for x in top_l), bottom_lps=tuple(float(x) for x in bot_l),
            axis_lps=tuple(float(x) for x in axis)))

    # sleeves too close to each other
    for i in range(len(sleeves)):
        for j in range(i + 1, len(sleeves)):
            a, b = sleeves[i], sleeves[j]
            gap = np.linalg.norm(np.subtract(a.top_lps, b.top_lps)) - (a.stop_mm + b.stop_mm) / 2
            if gap < 0.5:
                findings.append(Finding("WARNING", "sleeves-close",
                                        f"Sleeves at {a.site_fdi} and {b.site_fdi} are {gap:.1f} mm apart at the top "
                                        "(stops may touch). Consider the narrow sleeve."))

    # ---- inspection windows
    r_win = s.window_diameter_mm / 2
    if plan.windows_lps is not None:
        win_g = [R @ np.asarray(wp, dtype=np.float64) for wp in plan.windows_lps]
    else:
        win_g = []
        if s.window_count > 0:
            rp = int(math.ceil(2.0 / vox))
            yy, xx = np.mgrid[-rp:rp + 1, -rp:rp + 1]
            hmax = ndimage.maximum_filter(hfill, footprint=(xx * xx + yy * yy) <= rp * rp, mode="nearest")
            cand = covered & (h >= hmax) & (h >= zref - 1.0)
            jv, iu_ = np.nonzero(cand)
            order = np.lexsort((iu_, jv, -h[jv, iu_]))
            keep_out = []
            for sc in sleeves:
                rh = sc.outer_mm / 2 + s.sleeve_fit_clearance_mm + s.sleeve_wall_mm
                keep_out.append((R @ np.asarray(sc.top_lps), R @ np.asarray(sc.bottom_lps), rh))
            for k in order:
                c = np.array([U[iu_[k]], V[jv[k]], h[jv[k], iu_[k]]])
                ok = True
                for top, bot, rh in keep_out:
                    # distance in the (u, v) plane to the sleeve's footprint (and to the drill path below)
                    for q in (top, bot):
                        if np.linalg.norm(c[:2] - q[:2]) < rh + r_win + 2.0:
                            ok = False
                if ok and all(np.linalg.norm(c[:2] - q[:2]) >= s.window_min_spacing_mm for q in win_g):
                    win_g.append(c)
                if len(win_g) >= s.window_count:
                    break
        if len(win_g) < s.window_count:
            findings.append(Finding("INFO", "windows",
                                    f"Placed {len(win_g)} of {s.window_count} inspection windows (not enough "
                                    "separate cusp tips away from the sleeves)."))
    for c in win_g:
        # vertical windows: the field change depends on (u, v) only
        rv = np.hypot(U[None, :] - c[0], V[:, None] - c[1])
        np.maximum(f, (r_win - rv)[None, :, :], out=f)

    # ---- bores and final tissue clearance
    for r_bore, top, a_g in bores:
        sw, sv, su, Pb = axis_box(top, a_g, r_bore)
        rel = Pb - top
        del Pb
        t = rel @ a_g
        r = np.linalg.norm(rel - t[..., None] * a_g, axis=-1)
        f[sw, sv, su] = np.maximum(f[sw, sv, su], r_bore - r)
        del rel, t, r
    np.maximum(f, off - d, out=f)

    # bore must be fully open (checked on the field, before meshing)
    bore_ok = True
    for (r_bore, top, a_g), sc in zip(bores, sleeves):
        for tt in np.linspace(-sc.offset_mm, 2.0, 40):
            c = top + a_g * tt
            idx = np.rint((c[[2, 1, 0]] - [w_lo, lo[1], lo[0]]) / vox).astype(int)
            if np.all((idx >= 0) & (idx < [nw, nv, nu])) and f[tuple(idx)] < 0:
                bore_ok = False

    # ---- mesh
    from skimage.measure import marching_cubes

    # keep the level set off the grid nodes: a value of exactly 0 makes zero-area triangles
    # and pinched (non-manifold) edges
    # (1 micrometre margin keeps every vertex well apart after float32 rounding in the STL)
    f = np.clip(f, -FIELD_REACH_MM, FIELD_REACH_MM)
    f[np.abs(f) < 1e-3] = 1e-3
    fp = np.pad(f, 1, mode="constant", constant_values=1.0)
    if fp.min() >= 0:
        raise ValueError("The guide is empty: check that the scan and the jaw/path of insertion match.")
    verts, faces, _, _ = marching_cubes(fp, level=0.0, spacing=(vox, vox, vox), method="lewiner")
    del fp
    verts = verts - vox  # undo padding
    verts_g = np.stack([verts[:, 2] + lo[0], verts[:, 1] + lo[1], verts[:, 0] + w_lo], axis=1)
    verts_l = verts_g @ R  # R orthonormal: p_lps = R.T @ p_guide
    faces = faces.astype(np.int64)

    verts_l, faces, mesh_checks, removed = _clean_mesh(verts_l, faces)
    if removed:
        findings.append(Finding("INFO", "loose-pieces",
                                f"Removed {removed} loose piece(s) smaller than 5% of the guide."))
    if not mesh_checks["watertight"]:
        findings.append(Finding("ERROR", "not-watertight", "The guide mesh is not watertight. Do not print."))
    if mesh_checks["bodies"] != 1:
        findings.append(Finding("WARNING", "several-bodies",
                                f"The guide has {mesh_checks['bodies']} separate pieces. Check the coverage."))
    if not bore_ok:
        findings.append(Finding("ERROR", "bore-blocked", "A sleeve bore is not fully open. Do not print."))

    # clearance to the scan: no guide vertex may be closer than offset (minus voxel tolerance)
    from scipy.spatial import cKDTree
    tree = cKDTree(_sample_triangles(tris, step=vox * 0.5))
    dist, _ = tree.query(verts_l, k=1)
    min_clear = float(dist.min())
    if min_clear < off - vox:
        findings.append(Finding("WARNING", "clearance",
                                f"Closest guide point is {min_clear:.2f} mm from the scan, under the "
                                f"{off:.2f} mm offset (tolerance {vox:.2f} mm)."))

    checks = dict(mesh_checks)
    checks.update({
        "bores_open": bore_ok,
        "min_clearance_to_scan_mm": round(min_clear, 3),
        "intaglio_offset_mm": off,
        "shell_thickness_mm": thick,
        "voxel_mm": vox,
        "grid": [int(nu), int(nv), int(nw)],
        "occlusal_direction_lps": [float(x) for x in occl],
    })
    windows_lps = [tuple(float(x) for x in (R.T @ c)) for c in win_g]
    return GuideResult(verts_l, faces, sleeves, windows_lps, findings, checks)


def _clean_mesh(verts: np.ndarray, faces: np.ndarray):
    """Drop loose pieces < 5% of the largest, fix outward orientation, and check the result."""
    import trimesh

    # check exactly what the STL will hold: float32 coordinates, coincident points merged,
    # zero-area triangles dropped (that is what a slicer sees)
    verts = verts.astype(np.float32).astype(np.float64)
    mesh = trimesh.Trimesh(verts, faces, process=False, validate=False)
    mesh.merge_vertices(merge_tex=True, merge_norm=True)
    mesh.update_faces(mesh.nondegenerate_faces(height=1e-9))
    mesh.update_faces(mesh.unique_faces())
    mesh.remove_unreferenced_vertices()
    parts = mesh.split(only_watertight=False)
    removed = 0
    if len(parts) > 1:
        vols = [abs(pp.volume) for pp in parts]
        big = max(vols)
        keep = [pp for pp, v in zip(parts, vols) if v >= 0.05 * big]
        removed = len(parts) - len(keep)
        # stable order: by centroid
        keep.sort(key=lambda pp: tuple(np.round(pp.vertices.mean(axis=0), 6)))
        mesh = trimesh.util.concatenate(keep)
    if mesh.volume < 0:
        mesh.invert()
    bodies = len(mesh.split(only_watertight=False))
    checks = {
        "watertight": bool(mesh.is_watertight),
        "winding_consistent": bool(mesh.is_winding_consistent),
        "volume_mm3": round(float(mesh.volume), 2),
        "triangles": int(len(mesh.faces)),
        "bodies": int(bodies),
        "bounding_box_mm": [round(float(x), 2) for x in mesh.extents],
    }
    return np.asarray(mesh.vertices, dtype=np.float64), np.asarray(mesh.faces, dtype=np.int64), checks, removed


def stl_closed_check(path: str | os.PathLike) -> dict:
    """Independent check of a written STL: every edge shared by exactly two triangles, in
    opposite directions (closed and consistently wound), and no zero-area triangles."""
    from .stl_check import read_stl

    tris = read_stl(path).astype(np.float32)
    # + 0 turns -0.0 into 0.0, so equal coordinates have equal bytes; then weld by bytes.
    flat = np.ascontiguousarray(tris.reshape(-1, 3) + np.float32(0))
    _, inv = np.unique(flat.view(np.dtype((np.void, 12))).ravel(), return_inverse=True)
    f = inv.reshape(-1, 3).astype(np.int64)
    degenerate = int(((f[:, 0] == f[:, 1]) | (f[:, 1] == f[:, 2]) | (f[:, 0] == f[:, 2])).sum())
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    n = np.int64(f.max() + 1) if len(f) else np.int64(1)
    # one int64 per edge (a * n + b) instead of a row-wise unique: same counts, much faster
    _, dcount = np.unique(e[:, 0] * n + e[:, 1], return_counts=True)
    es = np.sort(e, axis=1)
    _, ucount = np.unique(es[:, 0] * n + es[:, 1], return_counts=True)
    closed = bool(np.all(ucount == 2))
    consistent = bool(np.all(dcount == 1))
    return {"stl_closed": closed and degenerate == 0, "stl_consistent_winding": consistent,
            "stl_degenerate_triangles": degenerate, "stl_triangles": int(len(f))}


# --------------------------------------------------------------------------- report / CLI

def result_report(result: GuideResult, scan_path: str, plan_path: str, stl_path: str, stl_sha: str) -> dict:
    def sha(p):
        return hashlib.sha256(Path(p).read_bytes()).hexdigest()

    return {
        # File names only: the same case in another folder gives the same report bytes.
        "inputs": {"scan": {"path": Path(scan_path).name, "sha256": sha(scan_path)},
                   "plan": {"path": Path(plan_path).name, "sha256": sha(plan_path)}},
        "output": {"guide_stl": Path(stl_path).name, "sha256": stl_sha},
        "checks": result.checks,
        "sleeves": [asdict(sc) for sc in result.sleeves],
        "windows_lps": [list(w) for w in result.windows_lps],
        "findings": [asdict(f) for f in result.findings],
        "ok_to_print": not any(f.level == "ERROR" for f in result.findings),
    }


def run(scan_path, plan_path, out_dir, settings: GuideSettings | None = None) -> dict:
    from .stl_check import read_stl

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tris = read_stl(scan_path)
    plan = load_plan(plan_path)
    result = design_guide(tris, plan, settings)
    stl = out / "surgical_guide.stl"
    digest = write_binary_stl(stl, result.vertices_lps, result.faces)
    file_check = stl_closed_check(stl)
    result.checks.update(file_check)
    if not (file_check["stl_closed"] and file_check["stl_consistent_winding"]):
        result.findings.append(Finding("ERROR", "stl-not-closed",
                                       "The written STL is not closed and consistently wound. Do not print."))
    rep = result_report(result, scan_path, plan_path, stl, digest)
    (out / "guide_report.json").write_text(json.dumps(rep, indent=2, sort_keys=True))
    lines = ["Surgical guide report", "=====================", ""]
    lines.append("OK TO PRINT" if rep["ok_to_print"] else "DO NOT PRINT: see errors below")
    lines.append("")
    for sc in result.sleeves:
        lines.append(f"Site {sc.site_fdi}: {sc.sleeve} sleeve {sc.reference} ({sc.colour}), "
                     f"inner {sc.inner_mm} mm, {sc.offset} (top {sc.offset_mm:.0f} mm above platform)"
                     + ("" if sc.verified else "  [sleeve size NOT verified]"))
    lines.append("")
    for k, v in sorted(result.checks.items()):
        lines.append(f"{k}: {v}")
    lines.append("")
    for fd in result.findings:
        lines.append(f"[{fd.level}] {fd.code}: {fd.message}")
    lines.append("")
    lines.append(f"guide STL sha256: {digest}")
    (out / "guide_report.txt").write_text("\n".join(lines) + "\n")
    return rep


def main(argv=None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description="Design a tooth-supported surgical guide.")
    ap.add_argument("scan", help="intraoral scan STL, in LPS mm (registered to the CBCT)")
    ap.add_argument("plan", help="guide plan JSON")
    ap.add_argument("out", help="output folder")
    ap.add_argument("--voxel", type=float, default=None, help="voxel size in mm (default 0.2)")
    ap.add_argument("--offset", type=float, default=None, help="intaglio offset in mm")
    ap.add_argument("--thickness", type=float, default=None, help="shell thickness in mm")
    a = ap.parse_args(argv)
    ov = {}
    if a.voxel is not None:
        ov["voxel_mm"] = a.voxel
    if a.offset is not None:
        ov["intaglio_offset_mm"] = a.offset
    if a.thickness is not None:
        ov["shell_thickness_mm"] = a.thickness
    settings = GuideSettings.from_table(load_sleeve_table(), **ov)
    rep = run(a.scan, a.plan, a.out, settings)
    print(json.dumps({"ok_to_print": rep["ok_to_print"], "checks": rep["checks"]}, indent=2))
    return 0 if rep["ok_to_print"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
