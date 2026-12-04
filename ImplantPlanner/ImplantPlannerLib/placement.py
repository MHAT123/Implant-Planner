"""Autonomous, deterministic implant placement (stage 4).

Given a label map (stage 1 segmentation), its geometry and one or more missing-tooth
sites (models.ToothSite), choose a Neodent GM Helix implant size, platform position
and axis for every site, respecting the approved safety margins
(Resources/safety_margins.json), and explain the choice in a per-implant safety report.

How it works, in plain words:

1. Around each site, distance maps (mm) are computed once: to the mandibular canal,
   to the teeth of that jaw (roots), and to the edge of the jaw bone.
2. A fixed grid of candidate axes is tried: the site axis (or the prosthetic axis
   through the planned crown centre, when a scan is available) tilted 0-15 degrees in
   8 fixed directions, with the platform shifted up to 1 mm in fixed steps.
3. Every library implant is tested on every candidate. Clearances are measured from
   the implant's outer envelope (centre-line distance minus body radius, which never
   over-estimates the true clearance).
4. A candidate is accepted only if every clearance meets its margin. Among accepted
   ones the choice is lexicographic: widest diameter allowed for that tooth type, then
   length closest to the preferred length, then smallest deviation from the prosthetic
   axis, then smallest shift, then candidate index. No randomness, float64 throughout.

Not a medical device: every plan must be reviewed by the clinician.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
from scipy import ndimage

from .implant_library import load_library, safety_envelope_radius
from .models import Finding, ImplantSpec, PlannedImplant, ToothSite, VolumeGeometry

_RESOURCES = Path(__file__).resolve().parent.parent / "Resources"

LABEL_MAXILLA, LABEL_MANDIBLE, LABEL_UPPER_TEETH, LABEL_LOWER_TEETH, LABEL_CANAL = 1, 2, 3, 4, 5

# Widest diameter considered per tooth type (mm). Conservative textbook ranges for
# single-tooth replacement; the engine never exceeds them even if bone allows.
MAX_DIAMETER_BY_TOOTH = {
    1: 4.3,  # central incisor (upper); lower incisors are capped below
    2: 3.75,  # lateral incisor
    3: 4.3,  # canine
    4: 4.3,  # first premolar
    5: 4.3,  # second premolar
    6: 5.0,  # first molar
    7: 5.0,  # second molar
    8: 5.0,  # third molar
}
LOWER_INCISOR_MAX_DIAMETER = 3.5
PREFERRED_LENGTH_MM = 11.5
MIN_LENGTH_MM = 8.0
MAX_LENGTH_MM = 16.0  # never choose the "Long" zygomatic-style lengths automatically

TILTS_DEG = (0.0, 5.0, 10.0, 15.0)
AZIMUTHS_DEG = tuple(float(a) for a in range(0, 360, 45))
SHIFTS_MM = (0.0, 0.5, 1.0)
SAMPLE_STEP_MM = 0.25
CREST_BONE_SKIP_MM = 1.5  # bone-wall check starts this far below the platform (crest remodelling zone)


def load_margins(path=None) -> dict:
    data = json.loads(Path(path or _RESOURCES / "safety_margins.json").read_text())
    return {k: float(v) for k, v in data.items() if not k.startswith("_")}


def max_diameter_for(fdi: int) -> float:
    tooth = fdi % 10
    if fdi // 10 in (3, 4) and tooth in (1, 2):
        return LOWER_INCISOR_MAX_DIAMETER
    return MAX_DIAMETER_BY_TOOTH.get(tooth, 4.3)


# --------------------------------------------------------------------------- distance fields


@dataclass
class _Field:
    """Distance maps on a cropped ROI, sampled by trilinear interpolation in LPS mm."""

    geometry: VolumeGeometry
    offset_ijk: np.ndarray  # (i, j, k) of the ROI corner in the full volume
    maps: dict[str, np.ndarray]  # name -> [z, y, x] distances in mm

    def sample(self, name: str, points_lps: np.ndarray) -> np.ndarray:
        ijk = self.geometry.lps_to_ijk(points_lps) - self.offset_ijk
        coords = np.stack([ijk[:, 2], ijk[:, 1], ijk[:, 0]])  # z, y, x
        # Outside the ROI counts as 0 distance (fails safe).
        return ndimage.map_coordinates(self.maps[name], coords, order=1, mode="constant", cval=0.0)


def canal_raw(roi: np.ndarray) -> np.ndarray:
    return roi == LABEL_CANAL


def _edt(mask: np.ndarray, sampling, absent_value: float) -> np.ndarray:
    """Distance (mm) from every voxel to the nearest True voxel of mask."""
    if not mask.any():
        return np.full(mask.shape, absent_value, dtype=np.float64)
    return ndimage.distance_transform_edt(~mask, sampling=sampling).astype(np.float64)


def build_fields(labels: np.ndarray, geometry: VolumeGeometry, site: ToothSite, roi_mm: float = 30.0,
                 exclude_lps: list[tuple] | None = None) -> _Field:
    sp = np.asarray(geometry.spacing, dtype=np.float64)
    centre = np.round(geometry.lps_to_ijk(site.crest_lps)).astype(int)
    half = np.ceil(roi_mm / sp).astype(int)
    shape_xyz = np.array(labels.shape[::-1])
    lo = np.clip(centre - half, 0, shape_xyz - 1)
    hi = np.clip(centre + half + 1, 1, shape_xyz)
    roi = labels[lo[2]:hi[2], lo[1]:hi[1], lo[0]:hi[0]]
    sampling = (sp[2], sp[1], sp[0])  # z, y, x

    bone_label = LABEL_MANDIBLE if site.jaw == "lower" else LABEL_MAXILLA
    teeth_label = LABEL_LOWER_TEETH if site.jaw == "lower" else LABEL_UPPER_TEETH
    bone = roi == bone_label
    # The automatic bone label has unlabelled marrow spaces inside the jaw. Close 1-voxel
    # cracks and fill enclosed holes slice by slice (axial and coronal) so the bone wall is
    # measured to the real outer cortex. The canal keeps its own, separate margin.
    bone = ndimage.binary_closing(bone | canal_raw(roi), structure=np.ones((3, 3, 3), bool), iterations=1, border_value=0)
    for ax in (0, 1):
        bone = np.stack([ndimage.binary_fill_holes(sl) for sl in np.moveaxis(bone, ax, 0)], axis=ax)
    bone &= ~(roi == teeth_label)
    teeth = roi == teeth_label
    canal = roi == LABEL_CANAL
    # Inside-bone depth: distance from a bone voxel to the nearest non-bone voxel.
    # Teeth count as "not bone" so roots are respected separately by their own margin.
    bone_depth = ndimage.distance_transform_edt(bone, sampling=sampling).astype(np.float64)
    # Horizontal wall thickness: 2D distance to the bone edge within each axial slice, so the
    # crest (top of the ridge) does not count as a "wall". Valid because axes stay within 15 deg
    # of the ridge axis on roughly axial scans.
    wall = np.stack([ndimage.distance_transform_edt(sl, sampling=sampling[1:]) for sl in bone]).astype(np.float64)
    maps = {
        "canal": _edt(canal, sampling, 1e3),
        "teeth": _edt(teeth, sampling, 1e3),
        "bone_depth": bone_depth,
        "wall": wall,
    }
    # Voxel-centre distances over-estimate the distance to a voxel's edge by up to half a voxel;
    # subtract it so every clearance errs on the safe side.
    half_voxel = 0.5 * float(max(sp))
    maps = {k: v - half_voxel for k, v in maps.items()}
    return _Field(geometry, lo.astype(np.float64), maps)


# --------------------------------------------------------------------------- geometry helpers


def _unit(v) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    return v / np.linalg.norm(v)


def _perp_frame(axis: np.ndarray, buccal: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    b = buccal - axis * np.dot(buccal, axis)
    if np.linalg.norm(b) < 1e-6:
        b = np.array([1.0, 0.0, 0.0]) - axis * axis[0]
    b = _unit(b)
    m = np.cross(axis, b)
    return b, m


def _segment_distance(p1, q1, p2, q2) -> float:
    """Shortest distance between segments p1-q1 and p2-q2 (deterministic closed form + clamping)."""
    d1, d2, r = q1 - p1, q2 - p2, p1 - p2
    a, e, f = np.dot(d1, d1), np.dot(d2, d2), np.dot(d2, r)
    c, b = np.dot(d1, r), np.dot(d1, d2)
    denom = a * e - b * b
    s = np.clip((b * f - c * e) / denom, 0.0, 1.0) if denom > 1e-12 else 0.0
    t = (b * s + f) / e
    if t < 0.0:
        t, s = 0.0, np.clip(-c / a, 0.0, 1.0)
    elif t > 1.0:
        t, s = 1.0, np.clip((b - c) / a, 0.0, 1.0)
    return float(np.linalg.norm((p1 + d1 * s) - (p2 + d2 * t)))


@dataclass(frozen=True)
class Candidate:
    index: int
    platform: np.ndarray
    axis: np.ndarray
    tilt_deg: float
    shift_mm: float


def candidate_axes(site: ToothSite, prosthetic_axis=None) -> list[Candidate]:
    base = _unit(prosthetic_axis if prosthetic_axis is not None else site.axis_lps)
    buccal = _unit(site.buccal_lps)
    b, m = _perp_frame(base, buccal)
    crest = np.asarray(site.crest_lps, dtype=np.float64)
    out: list[Candidate] = []
    idx = 0
    for shift in SHIFTS_MM:
        shift_dirs = [(0.0, 0.0)] if shift == 0.0 else [(math.cos(math.radians(a)), math.sin(math.radians(a))) for a in AZIMUTHS_DEG]
        for sx, sy in shift_dirs:
            platform = crest + shift * (sx * b + sy * m)
            for tilt in TILTS_DEG:
                azs = (0.0,) if tilt == 0.0 else AZIMUTHS_DEG
                for az in azs:
                    t, a = math.radians(tilt), math.radians(az)
                    axis = _unit(math.cos(t) * base + math.sin(t) * (math.cos(a) * b + math.sin(a) * m))
                    out.append(Candidate(idx, platform, axis, tilt, shift))
                    idx += 1
    return out


# --------------------------------------------------------------------------- evaluation


def evaluate(spec: ImplantSpec, cand: Candidate, fields: _Field, margins: dict,
             others: list[PlannedImplant]) -> dict[str, float]:
    """Clearances (mm, measured from the implant surface) for one implant on one axis."""
    z = np.arange(0.0, spec.length_mm + 1e-9, SAMPLE_STEP_MM)
    pts = cand.platform[None, :] + z[:, None] * cand.axis[None, :]
    r = np.asarray(safety_envelope_radius(spec, z), dtype=np.float64)
    r = np.maximum(r, spec.apex_diameter_mm / 2.0 * 0.5)
    res = {
        "mandibular canal": float(np.min(fields.sample("canal", pts) - r)),
        "adjacent roots": float(np.min(fields.sample("teeth", pts) - r)),
    }
    deep = z >= CREST_BONE_SKIP_MM
    res["bone wall"] = float(np.min(fields.sample("wall", pts[deep]) - r[deep])) if deep.any() else 0.0
    res["bone below apex"] = float(fields.sample("bone_depth", pts[-1:])[0])
    apex = cand.platform + spec.length_mm * cand.axis
    if others:
        res["nearest implant"] = float(min(
            _segment_distance(cand.platform, apex, np.asarray(o.platform_lps), np.asarray(o.apex_lps))
            - spec.diameter_mm / 2.0 - o.spec.diameter_mm / 2.0
            for o in others))
    return res


def _limits(margins: dict) -> dict[str, float]:
    return {
        "mandibular canal": margins["mandibular_canal_mm"],
        "adjacent roots": margins["adjacent_root_mm"],
        "bone wall": min(margins.get("buccal_bone_mm", 1.0), margins.get("lingual_bone_mm", 1.0)),
        "nearest implant": margins["between_implants_mm"],
        "bone below apex": 1.0,
    }


def plan_site(site: ToothSite, labels: np.ndarray, geometry: VolumeGeometry, library: list[ImplantSpec] | None = None,
              margins: dict | None = None, others: list[PlannedImplant] | None = None,
              crown_centre_lps=None) -> PlannedImplant:
    """Plan one implant. crown_centre_lps (from an aligned intraoral scan / wax-up) makes it prosthetically driven."""
    library = library or load_library()
    margins = margins or load_margins()
    others = others or []
    limits = _limits(margins)
    findings: list[Finding] = list(site.findings)

    prosthetic_axis = None
    if crown_centre_lps is not None:
        crown = np.asarray(crown_centre_lps, dtype=np.float64)
        prosthetic_axis = _unit(np.asarray(site.crest_lps) - crown)
        findings.append(Finding("INFO", "PROSTHETIC_AXIS", "Axis aimed through the planned crown centre from the scan."))
    else:
        findings.append(Finding("WARNING", "NO_PROSTHETIC_AXIS",
                                "No crown position from a scan: axis follows the bone ridge, not the restoration."))

    if site.limit_structure == "mandibular canal" and site.jaw == "lower" and not (labels == LABEL_CANAL).any():
        findings.append(Finding("ERROR", "CANAL_MISSING", "Mandibular canal is not segmented; nerve clearance cannot be checked."))

    fields = build_fields(labels, geometry, site)
    cands = candidate_axes(site, prosthetic_axis)
    dmax = max_diameter_for(site.fdi)
    gap_cap = site.gap_mesiodistal_mm - 2.0 * margins["adjacent_root_mm"] if site.gap_mesiodistal_mm > 0 else dmax
    specs = sorted(
        (s for s in library if MIN_LENGTH_MM <= s.length_mm <= MAX_LENGTH_MM and s.diameter_mm <= min(dmax, gap_cap) + 1e-9),
        key=lambda s: (-s.diameter_mm, abs(s.length_mm - PREFERRED_LENGTH_MM), -s.length_mm, s.reference))

    best = None
    best_key = None
    near_miss = None  # (worst shortfall, spec, cand, clearances)
    tried = 0
    for spec in specs:
        for cand in cands:
            tried += 1
            cl = evaluate(spec, cand, fields, margins, others)
            short = min(cl[k] - limits[k] for k in cl)
            if short >= 0.0:
                key = (-spec.diameter_mm, abs(spec.length_mm - PREFERRED_LENGTH_MM), -spec.length_mm,
                       cand.tilt_deg, cand.shift_mm, cand.index)
                if best_key is None or key < best_key:
                    best, best_key = (spec, cand, cl), key
            elif near_miss is None or short > near_miss[0] + 1e-12:
                near_miss = (short, spec, cand, cl)
        if best is not None:
            # Widest feasible diameter found; only lengths of this diameter can still compete,
            # and they are already covered because specs are grouped by diameter.
            if spec is specs[-1] or specs[specs.index(spec) + 1].diameter_mm != spec.diameter_mm:
                break

    if best is None:
        if near_miss is None:
            cap = min(dmax, gap_cap)
            why = (f"No GM Helix size up to {cap:.2f} mm wide and 8-16 mm long fits this site."
                   if cap > 0 else
                   f"The space between the neighbouring teeth is only {site.gap_mesiodistal_mm:.1f} mm at crown level: "
                   f"is tooth {site.fdi} still there, or is the site point on the wrong tooth?")
            return PlannedImplant(site.fdi, library[0], tuple(site.crest_lps), tuple(site.crest_lps), "not-possible",
                                  {}, findings + [Finding("ERROR", "NO_SIZE", "No library implant fits this gap.")], why)
        short, spec, cand, cl = near_miss
        failing = sorted(k for k in cl if cl[k] < limits[k])
        findings.append(Finding("ERROR", "NO_SAFE_POSITION",
                                "No size/axis met every margin. Closest attempt fails: "
                                + ", ".join(f"{k} {cl[k]:.2f} mm < {limits[k]:.1f} mm" for k in failing)))
        apex = cand.platform + spec.length_mm * cand.axis
        return PlannedImplant(site.fdi, spec, tuple(cand.platform.tolist()), tuple(apex.tolist()), "not-possible",
                              {k: round(v, 3) for k, v in sorted(cl.items())}, findings,
                              f"Tried {tried} size/axis combinations; none kept all margins (limited by {', '.join(failing)}). "
                              "Consider grafting, a sinus lift or a different site.")

    spec, cand, cl = best
    apex = cand.platform + spec.length_mm * cand.axis
    status = "planned"
    if any(f.level == "ERROR" for f in findings):
        status = "needs-review"
    if spec.length_mm < 10.0:
        findings.append(Finding("WARNING", "SHORT_IMPLANT", f"Only {spec.length_mm:g} mm fits; short implant."))
    if spec.reference == "":
        findings.append(Finding("WARNING", "REF_UNVERIFIED", "Article number for this size is not verified in the catalogue."))
    for k in sorted(cl):
        if cl[k] - limits[k] < 0.5:
            findings.append(Finding("WARNING", "TIGHT_MARGIN", f"{k}: {cl[k]:.2f} mm, within 0.5 mm of the {limits[k]:.1f} mm limit."))
    reason = (f"Neodent GM Helix {spec.diameter_mm:g} x {spec.length_mm:g} mm"
              f"{' (ref ' + spec.reference + ')' if spec.reference else ''}: widest diameter allowed for tooth {site.fdi} "
              f"(cap {min(dmax, gap_cap):.2f} mm) that keeps every margin, length closest to {PREFERRED_LENGTH_MM:g} mm. "
              f"Axis tilted {cand.tilt_deg:g} deg from the {'prosthetic' if prosthetic_axis is not None else 'ridge'} axis, "
              f"platform shifted {cand.shift_mm:g} mm. {tried} combinations checked.")
    return PlannedImplant(site.fdi, spec, tuple(cand.platform.tolist()), tuple(apex.tolist()), status,
                          {k: round(v, 3) for k, v in sorted(cl.items())}, findings, reason)


def plan_all(sites: list[ToothSite], labels, geometry, crowns: dict[int, tuple] | None = None, **kw) -> list[PlannedImplant]:
    """Plan sites in FDI order; each later implant keeps 3 mm from the earlier ones."""
    crowns = crowns or {}
    planned: list[PlannedImplant] = []
    for site in sorted(sites, key=lambda s: s.fdi):
        ok = [p for p in planned if p.status != "not-possible"]
        planned.append(plan_site(site, labels, geometry, others=ok, crown_centre_lps=crowns.get(site.fdi), **kw))
    return planned


# --------------------------------------------------------------------------- sites from a label map


def site_from_point(labels: np.ndarray, geometry: VolumeGeometry, jaw: str, fdi: int, point_lps,
                    arch_centre_lps=None) -> ToothSite:
    """Build a ToothSite at an (x, y) LPS position: crest = top of the jaw bone in that column.

    Used for tests and as a fallback until stage 3 site detection is merged. Assumes a
    roughly axial scan (z = superior); the axis is straight up/down.
    """
    bone_label = LABEL_MANDIBLE if jaw == "lower" else LABEL_MAXILLA
    teeth_label = LABEL_LOWER_TEETH if jaw == "lower" else LABEL_UPPER_TEETH
    ijk = np.round(geometry.lps_to_ijk(point_lps)).astype(int)
    col = labels[:, ijk[1] - 2:ijk[1] + 3, ijk[0] - 2:ijk[0] + 3] == bone_label
    zs = np.nonzero(col.any(axis=(1, 2)))[0]
    if zs.size == 0:
        raise ValueError(f"No {jaw} jaw bone under {point_lps}.")
    k = int(zs.max() if jaw == "lower" else zs.min())
    # direction of +k in LPS
    up = geometry.ijk_to_lps([0, 0, 1]) - geometry.ijk_to_lps([0, 0, 0])
    up = _unit(up)
    axis = -up if jaw == "lower" else up  # apical
    crest = geometry.ijk_to_lps([ijk[0], ijk[1], k])
    if arch_centre_lps is None:
        mask = labels == teeth_label
        idx = np.argwhere(mask)[:, ::-1].mean(axis=0)
        arch_centre_lps = geometry.ijk_to_lps(idx)
    b = crest - np.asarray(arch_centre_lps, dtype=np.float64)
    b = b - axis * np.dot(b, axis)
    buccal = _unit(b)
    md = _unit(np.cross(axis, buccal))
    # mesiodistal gap at crown level: walk along md both ways until teeth are hit
    crown_pt = crest - 3.0 * axis
    teeth = labels == teeth_label
    gap = 0.0
    step = float(min(geometry.spacing))
    ends = []
    for sgn in (1.0, -1.0):
        d = 0.0
        hit = None
        while d < 15.0:
            d += step
            p = np.round(geometry.lps_to_ijk(crown_pt + sgn * d * md)).astype(int)
            if np.any(p < 0) or np.any(p >= np.array(labels.shape[::-1])):
                break
            if teeth[p[2], p[1], p[0]]:
                hit = d
                break
        ends.append(hit)
    findings = []
    if None in ends:
        findings.append(Finding("WARNING", "GAP_OPEN", "No neighbouring tooth found on one side within 15 mm."))
        gap = 0.0
    else:
        gap = float(ends[0] + ends[1])
    return ToothSite(fdi=fdi, jaw=jaw, crest_lps=tuple(crest.tolist()), axis_lps=tuple(axis.tolist()),
                     buccal_lps=tuple(buccal.tolist()), gap_mesiodistal_mm=gap,
                     limit_structure="mandibular canal" if jaw == "lower" else "sinus floor", findings=findings)


# --------------------------------------------------------------------------- output


def implant_to_dict(p: PlannedImplant) -> dict:
    d = asdict(p)
    d["platform_lps"] = list(p.platform_lps)
    d["apex_lps"] = list(p.apex_lps)
    return d


def save_plan(path, plans: list[PlannedImplant], jaw: str) -> None:
    """Write the plan in the surgical-guide plan format (implant-planner/guide-plan v1)."""
    data = {
        "format": "implant-planner/guide-plan",
        "version": 1,
        "frame": "LPS",
        "units": "mm",
        "jaw": jaw,
        "insertion_direction_lps": None,
        "implants": [implant_to_dict(p) for p in plans if p.status != "not-possible"],
        "sleeve_overrides": {},
        "windows_lps": None,
    }
    Path(path).write_text(json.dumps(data, indent=2, sort_keys=True))


def safety_report(plans: list[PlannedImplant], margins: dict | None = None) -> str:
    margins = margins or load_margins()
    limits = _limits(margins)
    lines = ["IMPLANT SAFETY REPORT (Neodent GM Helix, automatic plan - clinician review required)", ""]
    for p in plans:
        lines.append(f"Site {p.site_fdi}: {p.status.upper()}")
        lines.append(f"  Implant: {p.spec.system} {p.spec.diameter_mm:g} x {p.spec.length_mm:g} mm, ref {p.spec.reference or 'unverified'}")
        lines.append(f"  Platform (LPS mm): {', '.join(f'{v:.2f}' for v in p.platform_lps)}")
        lines.append(f"  Apex (LPS mm):     {', '.join(f'{v:.2f}' for v in p.apex_lps)}")
        for k, v in sorted(p.clearances_mm.items()):
            ok = "OK  " if v >= limits.get(k, 0.0) else "FAIL"
            lines.append(f"  [{ok}] {k:<17} {v:7.2f} mm  (minimum {limits.get(k, 0.0):.1f} mm)")
        lines.append(f"  Why: {p.reason}")
        for f in p.findings:
            lines.append(f"  {f.level}: {f.message}")
        lines.append("")
    return "\n".join(lines)
