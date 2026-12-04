"""Automatic, deterministic detection of missing-tooth (implant) sites.

Input: the stage 1 label map (DentalSegmentator labels 1-5) and its geometry.
Output: every tooth found with its FDI number, every gap measured, and one
``models.ToothSite`` per proposed implant site for the placement engine.
The dentist confirms or deselects sites (``Dentition.sites(selected_fdis)``).

How it works, in plain words (no AI beyond the stage 1 segmentation, no randomness):

1. **Arch.** The arch centre line of each jaw is a smooth curve through the teeth:
   from a point inside the U, the median distance to tooth voxels every 3 degrees,
   fitted with a 4th-degree polynomial of the angle (least squares, one outlier pass),
   so it bridges gaps without bending into them. Every tooth voxel and every jaw-bone voxel near the arch gets two coordinates:
   *s*, the distance along the arch (patient's right to left), and *h*, the height
   above or below the occlusal plane (positive toward the occlusal surface).
2. **Bone crest.** For each 0.5 mm step along the arch the crest is the most occlusal
   jaw bone (99th percentile of *h*), smoothed with a 9.5 mm running median.
3. **Teeth.** Neighbouring crowns touch, but at the level of the bone crest
   (1.5 mm below to 1 mm above it) teeth are separated by interdental bone. The
   number of tooth voxels in that band, per 0.5 mm of arch, drops to (near) zero
   between teeth. Each tooth is a run of that profile above 30% of its typical
   peak; two runs are one tooth unless the dip between them falls below 50% of the
   smaller peak. Each dip is a cut between two teeth.
4. **Gaps.** At crown level (1.5-7 mm above the crest) a run of the arch with no
   tooth at all, at least 3 mm long, between two teeth is a gap; its length along
   the arch is the mesiodistal space. The closest 3D distances between the two
   facing crowns and between the two roots are measured too; a single-tooth site never
   gets more space than crown-to-crown.
5. **Numbering.** The sequence of teeth and gaps is matched to the 16 FDI positions
   of the jaw by dynamic programming. Cost terms: each tooth's width against the
   textbook mean width of the position (Wheeler), each gap's length against the
   summed widths of the positions it would hold, the midline (between 11/21 or 31/41)
   against the most anterior point of the arch, and fixed penalties for treating two
   runs as one tooth or one run as two teeth. Ties keep the first solution found
   (fixed loop order), so the result is reproducible.
6. **Sites.** Each missing position inside a gap becomes a candidate site at its share
   of the gap. Missing positions behind the last tooth (free-end) up to the second
   molar become candidates where there is a jaw-bone crest at most 5 mm off the last
   tooth's crest. Each site gets crest point, implant axis (perpendicular to the
   occlusal plane), buccal direction, ridge centring, bone width at 2/4/6 mm below the
   crest, bone height to the canal or bone edge and, with a CBCT, a relative density.
7. **Selection** (the dentist can override every one):
   * third molars are never proposed;
   * a gap narrower than the narrowest library implant plus the root margin on both
     sides (3.5 + 2 x 1.5 = 6.5 mm) is not proposed;
   * in a span of three or more missing teeth only the two end positions are
     selected (the middle ones are pontics of a bridge);
   * a free-end first molar (or any free-end position mesial of it) is selected; a free-end
     second molar only when the opposing second molar is present.

Not a medical device: every site must be confirmed by the clinician.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field

import numpy as np

from .arch import ArchDetectionError, _running, resample_polyline
from .models import ArchCurve, Finding, Jaw, ToothSite, VolumeGeometry

LABEL_MAXILLA, LABEL_MANDIBLE, LABEL_UPPER_TEETH, LABEL_LOWER_TEETH, LABEL_CANAL = 1, 2, 3, 4, 5
TEETH_LABEL = {"upper": LABEL_UPPER_TEETH, "lower": LABEL_LOWER_TEETH}
BONE_LABEL = {"upper": LABEL_MAXILLA, "lower": LABEL_MANDIBLE}

# Mean crown mesiodistal widths (mm), Wheeler's Dental Anatomy, by tooth digit 1-8.
TOOTH_WIDTH_MM = {
    "upper": {1: 8.5, 2: 6.5, 3: 7.5, 4: 7.0, 5: 6.5, 6: 10.0, 7: 9.0, 8: 8.5},
    "lower": {1: 5.0, 2: 5.5, 3: 7.0, 4: 7.0, 5: 7.0, 6: 11.0, 7: 10.5, 8: 10.0},
}
QUADRANTS = {"upper": (1, 2), "lower": (4, 3)}  # (patient right, patient left)

BIN_MM = 0.5  # profile step along the arch
ARCH_RADIUS_MM = 10.0  # tooth/bone voxels further than this from the arch line are ignored
BONE_RADIUS_MM = 6.0
CREST_SMOOTH_BINS = 19  # 9.5 mm running median
CERVICAL_BAND_MM = (-1.5, 1.0)  # relative to the crest (+ = occlusal)
CROWN_BAND_MM = (1.5, 7.0)
CORE_FRACTION = 0.30  # of the 90th percentile of the profile
DIP_FRACTION = 0.5  # a dip below this fraction of the smaller peak separates two teeth
GAP_MIN_MM = 3.0  # crown-level space at least this long is a gap
FREE_END_MAX_CREST_STEP_MM = 5.0
MIN_TEETH_VOXELS = 500

# Numbering costs (dimensionless, squared z-scores and fixed penalties).
SD_TOOTH_MM = 1.5
SD_GAP_MM = (1.5, 0.75)  # sd = a + b * number of positions in the gap
SD_MIDLINE_MM = 4.0
SKIP_COST = 6.0  # a position skipped without a gap (closed space)
MERGE_COST = 3.0  # two runs treated as one tooth
SPLIT_COST = 3.0  # one run treated as two teeth
MAX_GAP_POSITIONS = 6

MIN_IMPLANT_DIAMETER_MM = 3.5  # narrowest Neodent GM Helix in the library
LINE_STEP_MM = 0.25


# --------------------------------------------------------------------------- results


@dataclass
class Tooth:
    fdi: int
    jaw: Jaw
    s_range_mm: tuple[float, float]  # along the arch, at the cut/crown edges
    width_mm: float
    centre_lps: tuple[float, float, float]
    voxels: int
    has_crown: bool = True
    has_root: bool = True
    findings: list[Finding] = field(default_factory=list)


@dataclass
class Gap:
    jaw: Jaw
    s_range_mm: tuple[float, float]
    crown_gap_mm: float  # free space along the arch at crown level (arc length)
    cervical_gap_mm: float  # free space along the arch at the bone crest level
    positions: tuple[int, ...]  # FDI numbers of the missing teeth in it (may be empty: a diastema)
    mesial_fdi: int | None = None
    distal_fdi: int | None = None
    kind: str = "bounded"  # "bounded" | "free-end"
    root_gap_mm: float | None = None  # closest 3D distance between the neighbours' roots/necks
    contact_gap_mm: float | None = None  # closest 3D distance between the neighbours' crowns
    right_fdi: int | None = None  # neighbouring tooth on the patient's right / left
    left_fdi: int | None = None


@dataclass
class CandidateSite:
    fdi: int
    jaw: Jaw
    selected: bool
    reason: str  # why it is (not) selected, in plain words
    kind: str  # "bounded" | "free-end"
    site: ToothSite | None  # None when no crest/bone was found
    span: tuple[int, ...] = ()  # FDI numbers of the whole gap


@dataclass
class JawResult:
    jaw: Jaw
    teeth: list[Tooth] = field(default_factory=list)
    gaps: list[Gap] = field(default_factory=list)
    candidates: list[CandidateSite] = field(default_factory=list)
    findings: list[Finding] = field(default_factory=list)
    facts: dict = field(default_factory=dict)
    frame: "_Frame | None" = field(default=None, repr=False, compare=False)


@dataclass
class Dentition:
    jaws: dict[str, JawResult] = field(default_factory=dict)

    @property
    def teeth(self) -> list[Tooth]:
        return sorted((t for j in self.jaws.values() for t in j.teeth), key=lambda t: t.fdi)

    @property
    def candidates(self) -> list[CandidateSite]:
        return sorted((c for j in self.jaws.values() for c in j.candidates), key=lambda c: c.fdi)

    @property
    def findings(self) -> list[Finding]:
        return [f for k in sorted(self.jaws) for f in self.jaws[k].findings]

    def present_fdis(self) -> list[int]:
        return [t.fdi for t in self.teeth]

    def selected_fdis(self) -> list[int]:
        return [c.fdi for c in self.candidates if c.selected and c.site is not None]

    def sites(self, selected_fdis=None) -> list[ToothSite]:
        """ToothSites for the placement engine, sorted by FDI.

        selected_fdis=None uses the automatic selection; otherwise exactly the given
        candidate FDIs (the dentist's confirmed set). Unknown FDIs raise ValueError.
        """
        cands = {c.fdi: c for c in self.candidates}
        if selected_fdis is None:
            chosen = self.selected_fdis()
        else:
            chosen = sorted({int(f) for f in selected_fdis})
            unknown = [f for f in chosen if f not in cands or cands[f].site is None]
            if unknown:
                raise ValueError(f"No detected site for tooth {', '.join(map(str, unknown))}.")
        return [cands[f].site for f in chosen]

    def chart_states(self, selected_fdis=None) -> dict[int, str]:
        """FDI -> 'present' | 'missing' | 'site' for the workspace tooth chart."""
        states = {}
        for jaw, (qr, ql) in QUADRANTS.items():
            if jaw not in self.jaws:
                continue
            for q in (qr, ql):
                for d in range(1, 9):
                    states[q * 10 + d] = "missing"
        for t in self.teeth:
            states[t.fdi] = "present"
        chosen = set(self.selected_fdis() if selected_fdis is None else selected_fdis)
        for c in self.candidates:
            if c.fdi in chosen:
                states[c.fdi] = "site"
        return states

    def tooth_coordinates(self, labels: np.ndarray, geometry: VolumeGeometry, jaw: str):
        """(voxel indices [k,j,i], FDI per voxel, height above the crest in mm) for one jaw's teeth."""
        jr = self.jaws.get(jaw)
        kji = np.argwhere(np.asarray(labels) == TEETH_LABEL[jaw])
        if jr is None or jr.frame is None or not jr.teeth or len(kji) == 0:
            return kji, np.zeros(len(kji), np.int16), np.zeros(len(kji))
        fr = jr.frame
        s, h, _ = _arch_coords(fr.curve, fr.occlusal, geometry.ijk_to_lps(kji[:, ::-1].astype(np.float64)))
        runs = sorted(jr.teeth, key=lambda t: t.s_range_mm[0])
        edges = np.array([t.s_range_mm[1] for t in runs[:-1]])
        fdi = np.array([t.fdi for t in runs], np.int16)[np.searchsorted(edges, s, side="right")]
        return kji, fdi, h - fr.crest[fr.bins(s)]

    def instance_map(self, labels: np.ndarray, geometry: VolumeGeometry) -> np.ndarray:
        """Label map of the same shape holding each tooth voxel's FDI number (0 elsewhere)."""
        out = np.zeros(np.shape(labels), np.uint8)
        for jaw in sorted(self.jaws):
            kji, fdi, _ = self.tooth_coordinates(labels, geometry, jaw)
            out[kji[:, 0], kji[:, 1], kji[:, 2]] = fdi
        return out

    def to_dict(self) -> dict:
        def site_d(s: ToothSite | None):
            if s is None:
                return None
            return {
                "fdi": s.fdi, "jaw": s.jaw, "crest_lps": _r(s.crest_lps), "axis_lps": _r(s.axis_lps),
                "buccal_lps": _r(s.buccal_lps), "gap_mesiodistal_mm": round(s.gap_mesiodistal_mm, 2),
                "bone_width_mm": {k: round(v, 2) for k, v in sorted(s.bone_width_mm.items())},
                "bone_height_mm": round(s.bone_height_mm, 2), "limit_structure": s.limit_structure,
                "density_relative": None if s.density_relative is None else round(s.density_relative, 1),
                "neighbours": dict(sorted(s.neighbours.items())),
                "findings": [f.__dict__ for f in s.findings],
            }

        out = {"format": "implant-planner/dentition", "version": 1, "frame": "LPS", "units": "mm", "jaws": {}}
        for k in sorted(self.jaws):
            j = self.jaws[k]
            out["jaws"][k] = {
                "facts": j.facts,
                "findings": [f.__dict__ for f in j.findings],
                "teeth": [{"fdi": t.fdi, "s_range_mm": _r(t.s_range_mm), "width_mm": round(t.width_mm, 2),
                           "centre_lps": _r(t.centre_lps), "voxels": t.voxels, "has_crown": t.has_crown,
                           "has_root": t.has_root, "findings": [f.__dict__ for f in t.findings]} for t in j.teeth],
                "gaps": [{"s_range_mm": _r(g.s_range_mm), "crown_gap_mm": round(g.crown_gap_mm, 2),
                          "root_gap_mm": None if g.root_gap_mm is None else round(g.root_gap_mm, 2),
                          "contact_gap_mm": None if g.contact_gap_mm is None else round(g.contact_gap_mm, 2),
                          "cervical_gap_mm": round(g.cervical_gap_mm, 2), "positions": list(g.positions),
                          "mesial_fdi": g.mesial_fdi, "distal_fdi": g.distal_fdi, "kind": g.kind} for g in j.gaps],
                "candidates": [{"fdi": c.fdi, "selected": c.selected, "reason": c.reason, "kind": c.kind,
                                "span": list(c.span), "site": site_d(c.site)} for c in j.candidates],
            }
        return out

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, sort_keys=True)

    def report(self) -> str:
        """Plain-text summary for the run report."""
        lines = ["MISSING-TOOTH SITE DETECTION (automatic - clinician must confirm every site)", ""]
        for k in ("upper", "lower"):
            if k not in self.jaws:
                continue
            j = self.jaws[k]
            lines.append(f"{k.capitalize()} jaw: teeth found {' '.join(str(t.fdi) for t in j.teeth) or 'none'}")
            for g in j.gaps:
                what = ", ".join(map(str, g.positions)) if g.positions else "no missing tooth (spacing)"
                lines.append(f"  Gap {g.kind} {g.s_range_mm[0]:.1f}-{g.s_range_mm[1]:.1f} mm along the arch: "
                             f"{g.crown_gap_mm:.1f} mm along the arch at crown level"
                             + (f", crowns {g.contact_gap_mm:.1f} mm apart" if g.contact_gap_mm is not None else "")
                             + (f", roots {g.root_gap_mm:.1f} mm apart" if g.root_gap_mm is not None else "") + f" -> {what}")
            for c in j.candidates:
                lines.append(f"  [{'x' if c.selected else ' '}] {c.fdi}: {c.reason}")
                if c.site is not None:
                    s = c.site
                    widths = ", ".join(f"{d} {w:.1f}" for d, w in sorted(s.bone_width_mm.items()))
                    lines.append(f"        space {s.gap_mesiodistal_mm:.1f} mm, bone height {s.bone_height_mm:.1f} mm "
                                 f"to {s.limit_structure}, width {widths} mm")
            for f in j.findings:
                lines.append(f"  {f.level}: {f.message}")
            lines.append("")
        return "\n".join(lines)


def _r(v, nd=2):
    return [round(float(x), nd) for x in v]


# --------------------------------------------------------------------------- public API


def detect_sites(labels: np.ndarray, geometry: VolumeGeometry, image: np.ndarray | None = None) -> list[ToothSite]:
    """ToothSites the detector selects, sorted by FDI ([] when nothing is missing)."""
    return detect_dentition(labels, geometry, image).sites()


def detect_dentition(labels: np.ndarray, geometry: VolumeGeometry, image: np.ndarray | None = None,
                     jaws: tuple[str, ...] = ("upper", "lower")) -> Dentition:
    """Teeth with FDI numbers, gaps and candidate implant sites for each jaw."""
    labels = np.asarray(labels)
    dent = Dentition()
    for jaw in jaws:
        dent.jaws[jaw] = _analyse_jaw(labels, geometry, jaw, image)
    _select(dent)
    return dent


# --------------------------------------------------------------------------- per jaw


@dataclass
class _Frame:
    """Arch coordinates for one jaw."""

    curve: ArchCurve
    occlusal: np.ndarray  # unit vector toward the occlusal surface
    s0: float  # s of profile bin 0
    nbins: int
    crest: np.ndarray  # crest height per bin (h, mm)

    def bins(self, s):
        return np.clip(np.floor((np.asarray(s) - self.s0) / BIN_MM).astype(int), 0, self.nbins - 1)

    def s_of_bin(self, b):
        return self.s0 + BIN_MM * np.asarray(b, dtype=np.float64)


ARCH_BIN_DEG = 3.0
ARCH_POLY_DEGREE = 4
ARCH_OUTLIER_MM = 3.0
ARCH_MIN_POINTS = 20


def fit_tooth_arch(teeth_mask: np.ndarray, geometry: VolumeGeometry, jaw: Jaw, step_mm: float = 0.5):
    """Smooth arch centre line through the teeth of one jaw (see step 1 of the module notes)."""
    kji = np.argwhere(teeth_mask)
    if len(kji) < MIN_TEETH_VOXELS:
        raise ArchDetectionError(f"Too few {jaw} tooth voxels ({len(kji)}).")
    stride = max(1, len(kji) // 200000)
    pts = geometry.ijk_to_lps(kji[::stride, ::-1].astype(np.float64))
    x_mid = 0.5 * (np.percentile(pts[:, 0], 2) + np.percentile(pts[:, 0], 98))
    y_front = float(np.percentile(pts[:, 1], 2))
    y_back = float(np.percentile(pts[:, 1], 98))
    centre = np.array([x_mid, y_front + 0.6 * (y_back - y_front)])
    d = pts[:, :2] - centre
    ang = np.degrees(np.arctan2(-d[:, 1], -d[:, 0]))  # 0 = patient right, 90 = anterior
    ang = np.where(ang < -90.0, ang + 360.0, ang)
    rad = np.hypot(d[:, 0], d[:, 1])
    edges = np.arange(-90.0, 270.0 + ARCH_BIN_DEG, ARCH_BIN_DEG)
    b = np.digitize(ang, edges) - 1
    a_s, r_s, z_s = [], [], []
    for k in range(len(edges) - 1):
        sel = b == k
        if np.count_nonzero(sel) >= ARCH_MIN_POINTS:
            a_s.append(0.5 * (edges[k] + edges[k + 1]))
            r_s.append(float(np.median(rad[sel])))
            z_s.append(float(np.median(pts[sel, 2])))
    if len(a_s) < ARCH_POLY_DEGREE + 4:
        raise ArchDetectionError(f"{jaw} teeth cover too little of an arch ({len(a_s)} angular samples).")
    a_s, r_s, z_s = map(np.asarray, (a_s, r_s, z_s))
    t_lo, t_hi = float(a_s.min()), float(a_s.max())

    def basis(a):
        u = (np.asarray(a) - 0.5 * (t_lo + t_hi)) / max(0.5 * (t_hi - t_lo), 1e-9)
        return np.vander(u, ARCH_POLY_DEGREE + 1)

    keep = np.ones(len(a_s), bool)
    for _ in range(2):  # fit, drop samples > 3 mm off, refit (fixed: two passes)
        coef, *_ = np.linalg.lstsq(basis(a_s[keep]), r_s[keep], rcond=None)
        keep = np.abs(basis(a_s) @ coef - r_s) <= ARCH_OUTLIER_MM
        if keep.sum() < ARCH_POLY_DEGREE + 2:
            keep[:] = True
    coef, *_ = np.linalg.lstsq(basis(a_s[keep]), r_s[keep], rcond=None)
    tt = np.linspace(t_lo, t_hi, 2000)
    rr = basis(tt) @ coef
    th = np.radians(tt)
    xy = centre + np.stack([-rr * np.cos(th), -rr * np.sin(th)], axis=1)
    th_k = np.radians(a_s[keep])
    rk = basis(a_s[keep]) @ coef
    bx, by = centre[0] - rk * np.cos(th_k), centre[1] - rk * np.sin(th_k)
    A = np.stack([bx, by, np.ones_like(bx)], axis=1)
    (pa, pb, pc), *_ = np.linalg.lstsq(A, z_s[keep], rcond=None)
    z = pa * xy[:, 0] + pb * xy[:, 1] + pc
    normal = np.array([-pa, -pb, 1.0])
    normal /= np.linalg.norm(normal)
    points = resample_polyline(np.column_stack([xy, z]), step_mm)
    curve = ArchCurve(jaw=jaw, points=points, step_mm=step_mm, plane_normal=tuple(float(v) for v in normal))
    facts = {"jaw": jaw, "source": "teeth, polar polynomial fit", "angular_samples": int(len(a_s)),
             "samples_used": int(keep.sum()), "length_mm": round(curve.length_mm, 1),
             "plane_tilt_deg": round(float(np.degrees(np.arccos(abs(normal[2])))), 1)}
    return curve, facts


def _arch_coords(curve: ArchCurve, occlusal: np.ndarray, pts: np.ndarray):
    """(s, h, distance) of LPS points: arc length, height along `occlusal`, in-plane distance."""
    from scipy.spatial import cKDTree

    P = curve.points
    T = curve.tangents()
    d, i = cKDTree(P[:, :2]).query(pts[:, :2])
    rel = pts - P[i]
    s = i * curve.step_mm + np.einsum("ij,ij->i", rel[:, :2], T[i, :2])
    # Beyond the ends, projection along the end tangent; inside, nearest point.
    inner = (i > 0) & (i < len(P) - 1)
    s = np.where(inner, i * curve.step_mm, s)
    h = rel @ occlusal
    return s, h, d


def _voxels_lps(mask: np.ndarray, geometry: VolumeGeometry) -> np.ndarray:
    return geometry.ijk_to_lps(np.argwhere(mask)[:, ::-1].astype(np.float64))


def _analyse_jaw(labels, geometry, jaw, image) -> JawResult:
    res = JawResult(jaw=jaw)
    teeth_mask = labels == TEETH_LABEL[jaw]
    n_teeth = int(np.count_nonzero(teeth_mask))
    res.facts["tooth_voxels"] = n_teeth
    if n_teeth < MIN_TEETH_VOXELS:
        if np.count_nonzero(labels == BONE_LABEL[jaw]) >= MIN_TEETH_VOXELS:
            res.findings.append(Finding("WARNING", "EDENTULOUS",
                                        f"No {jaw} teeth in the segmentation: fully edentulous jaw. "
                                        "Site positions for a full-arch plan are not chosen automatically."))
        else:
            res.findings.append(Finding("INFO", "NO_JAW", f"No {jaw} jaw in the scan."))
        return res
    try:
        curve, afacts = fit_tooth_arch(teeth_mask, geometry, jaw)
    except ArchDetectionError as e:
        res.findings.append(Finding("ERROR", "NO_ARCH", f"{jaw} arch not found: {e}"))
        return res
    normal = np.asarray(curve.plane_normal, dtype=np.float64)  # superior-ish
    occlusal = normal if jaw == "lower" else -normal
    res.facts["arch"] = afacts

    tpts = _voxels_lps(teeth_mask, geometry)
    ts, th, td = _arch_coords(curve, occlusal, tpts)
    keep = td <= ARCH_RADIUS_MM
    tpts, ts, th = tpts[keep], ts[keep], th[keep]
    bpts = _voxels_lps(labels == BONE_LABEL[jaw], geometry)
    bs, bh, bd = _arch_coords(curve, occlusal, bpts)
    near = bd <= BONE_RADIUS_MM
    bs, bh = bs[near], bh[near]

    s0 = math.floor(min(float(ts.min()), 0.0) / BIN_MM) * BIN_MM - 2 * BIN_MM
    s1 = max(float(ts.max()), curve.length_mm) + 2 * BIN_MM
    nbins = int(math.ceil((s1 - s0) / BIN_MM)) + 1
    frame = _Frame(curve, occlusal, s0, nbins, np.zeros(nbins))

    # 2. crest per bin
    crest = np.full(nbins, np.nan)
    if bs.size:
        bb = frame.bins(bs)
        order = np.lexsort((bh, bb))
        bb, bh_sorted = bb[order], bh[order]
        starts = np.searchsorted(bb, np.arange(nbins), "left")
        ends = np.searchsorted(bb, np.arange(nbins), "right")
        for b in range(nbins):
            if ends[b] - starts[b] >= 3:
                crest[b] = float(np.percentile(bh_sorted[starts[b]:ends[b]], 99))
    ok = ~np.isnan(crest)
    if not ok.any():
        res.findings.append(Finding("ERROR", "NO_BONE", f"No {jaw} jaw bone along the arch; cannot find the crest."))
        return res
    crest = np.interp(np.arange(nbins), np.nonzero(ok)[0], crest[ok])
    crest = _running(crest, CREST_SMOOTH_BINS, np.median)
    frame.crest = crest
    res.frame = frame

    tb = frame.bins(ts)
    rel = th - crest[tb]
    cerv = _profile(tb[(rel >= CERVICAL_BAND_MM[0]) & (rel <= CERVICAL_BAND_MM[1])], nbins)
    crown = np.bincount(tb[(rel >= CROWN_BAND_MM[0]) & (rel <= CROWN_BAND_MM[1])], minlength=nbins).astype(np.float64)
    res.facts["profile_bin_mm"] = BIN_MM

    # 3./4. runs, cuts and gaps
    segs = _segments(cerv, crown, frame)
    # Gap widths in 3D as well: closest distance between the facing crowns (and roots) of
    # the two neighbouring teeth, minus one voxel (distance between voxel centres -> free space).
    vox = float(np.mean(geometry.spacing))
    for seg in segs:
        if seg["kind"] != "gap":
            continue
        a_side = (ts >= seg["s0"] - 6.0) & (ts < seg["s0"] + 0.5)
        b_side = (ts > seg["s1"] - 0.5) & (ts <= seg["s1"] + 6.0)
        crown_sel = (rel >= CROWN_BAND_MM[0]) & (rel <= CROWN_BAND_MM[1])
        root_sel = rel <= CERVICAL_BAND_MM[1]
        c3 = _min_distance(tpts[a_side & crown_sel], tpts[b_side & crown_sel])
        r3 = _min_distance(tpts[a_side & root_sel], tpts[b_side & root_sel])
        seg["contact"] = None if c3 is None else max(0.0, c3 - vox)
        seg["root"] = None if r3 is None else max(0.0, r3 - vox)
    if not any(s["kind"] == "tooth" for s in segs):
        res.findings.append(Finding("ERROR", "NO_TEETH_RUNS", f"No separate {jaw} teeth found along the arch."))
        return res

    # 5. numbering
    s_apex = _apex_s(curve)
    res.facts["midline_s_mm"] = round(s_apex, 2)
    assign, cost = _number(segs, jaw, s_apex)
    res.facts["numbering_cost"] = round(cost, 3)

    positions = _positions(jaw)
    teeth_runs = []  # (fdi, s_a, s_b)
    for seg, pos in assign:
        if seg["kind"] == "tooth":
            if len(pos) == 1:
                teeth_runs.append((positions[pos[0]], seg["s0"], seg["s1"], seg.get("merged", False)))
            else:  # one run, two teeth: split at the deepest dip near the expected boundary
                mu = [TOOTH_WIDTH_MM[jaw][positions[p] % 10] for p in pos]
                cut = _split_point(cerv, frame, seg["s0"], seg["s1"], mu[0] / sum(mu))
                teeth_runs.append((positions[pos[0]], seg["s0"], cut, False))
                teeth_runs.append((positions[pos[1]], cut, seg["s1"], False))
                res.findings.append(Finding("INFO", "SPLIT_RUN",
                                            f"Teeth {positions[pos[0]]} and {positions[pos[1]]} were one run at the crest; "
                                            f"split at {cut:.1f} mm along the arch."))
    # Instances: every tooth voxel goes to the run its s falls in (runs are contiguous).
    edges = np.array([r[2] for r in teeth_runs[:-1]])
    inst = np.searchsorted(edges, ts, side="right")
    for n, (fdi, sa, sb, merged) in enumerate(teeth_runs):
        sel = inst == n
        sel &= (ts >= sa - 3.0) & (ts <= sb + 3.0)
        cnt = int(np.count_nonzero(sel))
        centre = tpts[sel].mean(axis=0) if cnt else _point_at(curve, 0.5 * (sa + sb))
        r = rel[sel]
        tooth = Tooth(fdi, jaw, (round(float(sa), 2), round(float(sb), 2)), float(sb - sa),
                      tuple(float(v) for v in centre), cnt,
                      has_crown=bool(np.count_nonzero(r > 2.0) >= 50), has_root=bool(np.count_nonzero(r < -3.0) >= 50))
        if merged:
            tooth.findings.append(Finding("INFO", "MERGED_RUNS", "Two runs at the crest were counted as one tooth "
                                          "(furcation or segmentation break)."))
        if not tooth.has_root:
            tooth.findings.append(Finding("WARNING", "NO_ROOT", f"Tooth {fdi} has no root in the bone: pontic, "
                                          "crown on an implant or segmentation error. Check on the CBCT."))
        if not tooth.has_crown:
            tooth.findings.append(Finding("WARNING", "NO_CROWN", f"Tooth {fdi} has no crown: residual root? Check on the CBCT."))
        res.teeth.append(tooth)
    res.teeth.sort(key=lambda t: t.fdi)

    # gaps
    fdi_at = {}
    for seg, pos in assign:
        if seg["kind"] == "gap":
            fdis = tuple(positions[p] for p in pos)
            res.gaps.append(Gap(jaw, (round(seg["s0"], 2), round(seg["s1"], 2)), seg["crown"], seg["cervical"], fdis,
                                root_gap_mm=seg.get("root"), contact_gap_mm=seg.get("contact")))
            fdi_at[len(res.gaps) - 1] = (seg, pos)
    _neighbours(res, assign, positions)

    # 6. candidate sites inside gaps
    for gi, (seg, pos) in fdi_at.items():
        gap = res.gaps[gi]
        if not pos:
            continue
        mu = np.array([TOOTH_WIDTH_MM[jaw][positions[p] % 10] for p in pos])
        share = seg["crown"] * mu / mu.sum()
        if len(pos) == 1 and seg.get("contact") is not None:
            share = np.minimum(share, seg["contact"])  # single tooth: never more than contact to contact
        start = seg["s0"]
        for p, w in zip(pos, share):
            fdi = positions[p]
            sc = start + 0.5 * w
            start += w
            site = _make_site(labels, geometry, frame, image, jaw, fdi, sc, float(w),
                              _site_neighbours(fdi, gap))
            res.candidates.append(CandidateSite(fdi, jaw, False, "", "bounded", site, gap.positions))

    # free-end sites behind the last tooth on each side
    present = {t.fdi for t in res.teeth}
    for side, q in enumerate(QUADRANTS[jaw]):
        side_teeth = sorted((t for t in res.teeth if t.fdi // 10 == q), key=lambda t: t.fdi)
        last = side_teeth[-1] if side_teeth else None
        if last is None:
            continue  # whole quadrant missing: not proposed automatically
        d_last = last.fdi % 10
        if d_last >= 7:
            continue
        # distal direction along the arch: patient right = decreasing s
        sgn = -1.0 if side == 0 else 1.0
        edge = last.s_range_mm[0] if side == 0 else last.s_range_mm[1]
        edge_crest = float(crest[frame.bins(edge)])
        dist = 0.0
        missing = tuple(q * 10 + d for d in range(d_last + 1, 8) if q * 10 + d not in present)
        for d in range(d_last + 1, 8):
            fdi = q * 10 + d
            w = TOOTH_WIDTH_MM[jaw][d]
            sc = edge + sgn * (dist + 0.5 * w)
            dist += w
            site = _make_site(labels, geometry, frame, image, jaw, fdi, sc, w,
                              {"mesial": q * 10 + d - 1 if d - 1 == d_last else None, "distal": None})
            if site is None:
                res.candidates.append(CandidateSite(fdi, jaw, False, "no jaw bone found behind the last tooth",
                                                    "free-end", None, missing))
                break
            step = float(np.dot(np.asarray(site.crest_lps) - _point_at(curve, edge), occlusal)) - edge_crest
            if abs(step) > FREE_END_MAX_CREST_STEP_MM:
                break  # ramus / tuberosity: the ridge ends here
            site.findings.append(Finding("INFO", "FREE_END", "Free-end site: no distal neighbouring tooth."))
            res.candidates.append(CandidateSite(fdi, jaw, False, "", "free-end", site, missing))
        if missing:
            res.gaps.append(Gap(jaw, tuple(sorted((round(edge, 2), round(edge + sgn * dist, 2)))), 0.0, 0.0,
                                missing, mesial_fdi=last.fdi, distal_fdi=None, kind="free-end"))
    res.candidates.sort(key=lambda c: c.fdi)
    return res


def _min_distance(a: np.ndarray, b: np.ndarray) -> float | None:
    if len(a) == 0 or len(b) == 0:
        return None
    from scipy.spatial import cKDTree

    d, _ = cKDTree(a).query(b)
    return float(d.min())


def _profile(bins: np.ndarray, nbins: int) -> np.ndarray:
    p = np.bincount(bins, minlength=nbins).astype(np.float64)
    return np.convolve(p, np.ones(3) / 3.0, mode="same")


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Inclusive (start, end) index pairs of True runs, left to right."""
    m = np.concatenate([[False], mask, [False]])
    d = np.diff(m.astype(np.int8))
    return list(zip(np.nonzero(d == 1)[0].tolist(), (np.nonzero(d == -1)[0] - 1).tolist()))


def _segments(cerv: np.ndarray, crown: np.ndarray, frame: _Frame) -> list[dict]:
    """Ordered (patient right -> left) tooth runs and gaps along the arch."""
    pos = cerv[cerv > 0]
    if pos.size == 0:
        return []
    hi = CORE_FRACTION * float(np.percentile(pos, 90))
    cores = [[a, b, float(cerv[a:b + 1].max())] for a, b in _runs(cerv >= hi)]
    merged = [cores[0]]
    for c in cores[1:]:
        a = merged[-1]
        dip = float(cerv[a[1]:c[0] + 1].min())
        if dip > DIP_FRACTION * min(a[2], c[2]):
            a[1], a[2] = c[1], max(a[2], c[2])
        else:
            merged.append(c)
    # crown extent of the whole arch (outer edges of the first/last tooth)
    tooth_any = (crown > 0) | (cerv > 0)
    segs: list[dict] = []
    first = merged[0][0]
    while first > 0 and tooth_any[first - 1]:
        first -= 1
    left_edge = frame.s_of_bin(first)
    for n, core in enumerate(merged):
        if n + 1 < len(merged):
            nxt = merged[n + 1]
            a, b = core[1], nxt[0]
            between = cerv[a:b + 1]
            m = between.min()
            idx = np.nonzero(between <= m + 1e-9)[0]
            cut_bin = a + 0.5 * (idx[0] + idx[-1]) + 0.5  # centre of the dip (bin centre)
            cerv_gap = float(np.count_nonzero(between <= 0.5)) * BIN_MM
            # crown-level free run inside the dip region (widest run of zeros between the cores)
            zr = [(x, y) for x, y in _runs(crown[a:b + 1] <= 0.5)]
            crown_gap, za, zb = 0.0, None, None
            for x, y in zr:
                if (y - x + 1) * BIN_MM > crown_gap:
                    crown_gap, za, zb = (y - x + 1) * BIN_MM, a + x, a + y + 1
            if crown_gap >= GAP_MIN_MM:
                g0, g1 = frame.s_of_bin(za), frame.s_of_bin(zb)
                segs.append({"kind": "tooth", "s0": float(left_edge), "s1": float(g0)})
                segs.append({"kind": "gap", "s0": float(g0), "s1": float(g1), "crown": float(g1 - g0),
                             "cervical": cerv_gap})
                left_edge = g1
            else:
                cut = frame.s_of_bin(cut_bin)
                segs.append({"kind": "tooth", "s0": float(left_edge), "s1": float(cut)})
                left_edge = cut
        else:
            last = core[1]
            while last + 1 < len(tooth_any) and tooth_any[last + 1]:
                last += 1
            segs.append({"kind": "tooth", "s0": float(left_edge), "s1": float(frame.s_of_bin(last + 1))})
    for s in segs:
        s["w"] = s["s1"] - s["s0"]
    return segs


def _split_point(cerv, frame: _Frame, sa, sb, frac) -> float:
    """Deepest dip of the crest profile within the middle of [sa, sb], near sa + frac*(sb-sa)."""
    target = sa + frac * (sb - sa)
    lo, hi = frame.bins(target - 0.25 * (sb - sa)), frame.bins(target + 0.25 * (sb - sa))
    seg = cerv[lo:hi + 1]
    if seg.size == 0:
        return float(target)
    m = seg.min()
    idx = np.nonzero(seg <= m + 1e-9)[0]
    # among equal minima, the one nearest the expected boundary (then the first)
    best = min(idx, key=lambda i: (abs(frame.s_of_bin(lo + i + 0.5) - target), i))
    return float(frame.s_of_bin(lo + best + 0.5))


def _positions(jaw: Jaw) -> list[int]:
    qr, ql = QUADRANTS[jaw]
    return [qr * 10 + d for d in range(8, 0, -1)] + [ql * 10 + d for d in range(1, 9)]


def _apex_s(curve: ArchCurve) -> float:
    """Arc length of the most anterior arch point (smallest LPS y), on a 5-point smoothed curve."""
    y = np.convolve(curve.points[:, 1], np.ones(5) / 5.0, mode="same")
    y[:2] = np.inf
    y[-2:] = np.inf
    return float(int(np.argmin(y)) * curve.step_mm)


def _number(segs: list[dict], jaw: Jaw, s_apex: float):
    """Dynamic programming: assign FDI positions (indices 0..15) to the segment sequence.

    Returns ([(segment, (position indices...)), ...], total cost).
    """
    mu = np.array([TOOTH_WIDTH_MM[jaw][f % 10] for f in _positions(jaw)], dtype=np.float64)
    NP, MID = 16, 8
    S = len(segs)
    INF = float("inf")
    best = [[INF] * (NP + 1) for _ in range(S + 1)]
    back: list[list[tuple | None]] = [[None] * (NP + 1) for _ in range(S + 1)]
    for p in range(NP + 1):
        best[0][p] = 0.0  # distal positions before the first segment are free

    def midline(p, a, b, s_at_a, s_end, seg_len, mu_pos):
        """Cost for the 11|21 boundary (index MID) if this step places it."""
        if p <= MID <= a:
            return ((s_at_a - s_apex) / SD_MIDLINE_MM) ** 2
        if a < MID < b:  # a gap straddles the midline
            frac = mu_pos[: MID - a].sum() / max(mu_pos.sum(), 1e-9)
            return ((s_at_a + frac * seg_len - s_apex) / SD_MIDLINE_MM) ** 2
        return 0.0

    for i in range(S):
        seg = segs[i]
        for p in range(NP + 1):
            c0 = best[i][p]
            if c0 == INF:
                continue

            def relax(j, q, cost, how):
                if cost < best[j][q] - 1e-12:
                    best[j][q] = cost
                    back[j][q] = how

            if seg["kind"] == "gap":
                for n in range(0, MAX_GAP_POSITIONS + 1):
                    if p + n > NP:
                        break
                    sd = SD_GAP_MM[0] + SD_GAP_MM[1] * n
                    c = ((seg["crown"] - mu[p:p + n].sum()) / sd) ** 2
                    c += midline(p, p, p + n, seg["s0"], seg["s1"], seg["crown"], mu[p:p + n])
                    relax(i + 1, p + n, c0 + c, (i, p, tuple(range(p, p + n)), 1))
                continue
            for a in range(p, NP):
                skip = SKIP_COST * (a - p) if i > 0 else 0.0
                # one tooth
                c = ((seg["w"] - mu[a]) / SD_TOOTH_MM) ** 2 + skip + midline(p, a, a + 1, seg["s0"], seg["s1"], seg["w"], mu[a:a + 1])
                relax(i + 1, a + 1, c0 + c, (i, p, (a,), 1))
                # one run = two teeth
                if a + 2 <= NP and not (a < MID < a + 2):
                    c = ((seg["w"] - mu[a] - mu[a + 1]) / (SD_TOOTH_MM * math.sqrt(2))) ** 2 + SPLIT_COST + skip
                    c += midline(p, a, a + 2, seg["s0"], seg["s1"], seg["w"], mu[a:a + 2])
                    relax(i + 1, a + 2, c0 + c, (i, p, (a, a + 1), 1))
                # two runs = one tooth
                if i + 1 < S and segs[i + 1]["kind"] == "tooth":
                    w2 = segs[i + 1]["s1"] - seg["s0"]
                    c = ((w2 - mu[a]) / SD_TOOTH_MM) ** 2 + MERGE_COST + skip
                    c += midline(p, a, a + 1, seg["s0"], segs[i + 1]["s1"], w2, mu[a:a + 1])
                    relax(i + 2, a + 1, c0 + c, (i, p, (a,), 2))
    # end: midline never placed -> it lies after the last segment
    end_s = segs[-1]["s1"]
    final = []
    for p in range(NP + 1):
        c = best[S][p]
        if c < INF and p <= MID:
            c += ((max(0.0, end_s - s_apex)) / SD_MIDLINE_MM) ** 2 if p < MID else 0.0
        final.append(c)
    q = int(np.argmin(final))
    total = float(final[q])
    out = []
    j = S
    while j > 0:
        i, p, pos, nseg = back[j][q]
        if nseg == 2:
            m = dict(segs[i])
            m["s1"] = segs[i + 1]["s1"]
            m["w"] = m["s1"] - m["s0"]
            m["merged"] = True
            out.append((m, pos))
        else:
            out.append((segs[i], pos))
        j, q = i, p
    out.reverse()
    return out, total


def _neighbours(res: JawResult, assign, positions):
    """Neighbouring present teeth of every bounded gap (right/left along the arch)."""
    seq = []  # right to left: FDI of a tooth, or the Gap object
    gi = 0
    for seg, pos in assign:
        if seg["kind"] == "tooth":
            seq.extend(positions[p] for p in pos)
        else:
            seq.append(res.gaps[gi])
            gi += 1
    for n, item in enumerate(seq):
        if isinstance(item, Gap):
            item.right_fdi = next((x for x in reversed(seq[:n]) if isinstance(x, int)), None)
            item.left_fdi = next((x for x in seq[n + 1:] if isinstance(x, int)), None)
            on_right = (item.positions[0] if item.positions else (item.right_fdi or 0)) // 10 in (1, 4)
            item.mesial_fdi, item.distal_fdi = ((item.left_fdi, item.right_fdi) if on_right
                                                else (item.right_fdi, item.left_fdi))


def _site_neighbours(fdi: int, gap: Gap) -> dict:
    """Present teeth touching this missing position (None where the neighbour is missing too)."""
    i = gap.positions.index(fdi)
    right = gap.right_fdi if i == 0 else None
    left = gap.left_fdi if i == len(gap.positions) - 1 else None
    if fdi // 10 in (1, 4):  # patient right: mesial is toward the left
        return {"mesial": left, "distal": right}
    return {"mesial": right, "distal": left}


# --------------------------------------------------------------------------- one site


def _point_at(curve: ArchCurve, s: float) -> np.ndarray:
    """Arch point at arc length s; beyond the ends, extended along the end tangent."""
    P = curve.points
    L = (len(P) - 1) * curve.step_mm
    if s < 0:
        t = P[1] - P[0]
        return P[0] + (s / np.linalg.norm(t)) * t
    if s > L:
        t = P[-1] - P[-2]
        return P[-1] + ((s - L) / np.linalg.norm(t)) * t
    f = s / curve.step_mm
    i = min(int(f), len(P) - 2)
    return P[i] + (f - i) * (P[i + 1] - P[i])


def _tangent_at(curve: ArchCurve, s: float) -> np.ndarray:
    T = curve.tangents()
    i = int(np.clip(round(s / curve.step_mm), 0, len(T) - 1))
    return T[i]


def _unit(v):
    v = np.asarray(v, dtype=np.float64)
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


class _Sampler:
    def __init__(self, labels, geometry, image=None):
        self.labels, self.geometry, self.image = labels, geometry, image
        self.shape = np.array(labels.shape[::-1])  # (i, j, k) extents

    def at(self, pts, arr=None):
        arr = self.labels if arr is None else arr
        ijk = np.round(self.geometry.lps_to_ijk(np.atleast_2d(pts))).astype(int)
        inside = np.all((ijk >= 0) & (ijk < self.shape), axis=1)
        out = np.zeros(len(ijk), dtype=arr.dtype)
        v = ijk[inside]
        out[inside] = arr[v[:, 2], v[:, 1], v[:, 0]]
        return out, inside


def _make_site(labels, geometry, frame: _Frame, image, jaw, fdi, s_centre, space_mm, neighbours) -> ToothSite | None:
    curve, occ = frame.curve, frame.occlusal
    bone = BONE_LABEL[jaw]
    smp = _Sampler(labels, geometry, image)
    base = _point_at(curve, s_centre)
    tang = _unit(_tangent_at(curve, s_centre))
    buccal = _unit(np.cross(occ, tang))
    buccal = _unit(buccal - occ * np.dot(buccal, occ))
    centroid = curve.points.mean(axis=0)
    if np.dot(buccal[:2], (base - centroid)[:2]) < 0:
        buccal = -buccal
    apical = -occ
    crest_h = float(frame.crest[frame.bins(s_centre)])

    # Cross-section through the site: bucco-lingual offset x height (occlusal -> apical), 0.25 mm grid.
    offs = np.arange(-12.0, 12.0 + 1e-9, LINE_STEP_MM)
    hts = np.arange(crest_h + 12.0, crest_h - 35.0, -LINE_STEP_MM)
    grid = base[None, None, :] + hts[:, None, None] * occ[None, None, :] + offs[None, :, None] * buccal[None, None, :]
    v, _ = smp.at(grid.reshape(-1, 3))
    B = (v == bone).reshape(len(hts), len(offs))
    # close marrow spaces / segmentation holes up to ~1 mm so the ridge is one piece
    from scipy import ndimage

    B = ndimage.binary_fill_holes(ndimage.binary_closing(B, np.ones((5, 5), bool), border_value=0) | B)
    need = int(round(1.0 / LINE_STEP_MM))
    centre_col = int(np.argmin(np.abs(offs)))
    crest_row, run = None, None
    for r in range(len(hts)):
        runs = [(x, y) for x, y in _runs(B[r]) if y - x + 1 >= need and abs(0.5 * (x + y) - centre_col) * LINE_STEP_MM <= 8.0]
        if runs:
            crest_row = r
            run = min(runs, key=lambda xy: (abs(0.5 * (xy[0] + xy[1]) - centre_col), xy[0]))
            break
    if crest_row is None:
        return None
    # Follow the ridge apically: at each depth, the bone run overlapping the one above.
    ridge = {0: run}
    prev = run
    for r in range(crest_row + 1, min(len(hts), crest_row + int(round(12.0 / LINE_STEP_MM)) + 1)):
        over = [(x, y) for x, y in _runs(B[r]) if x <= prev[1] and y >= prev[0]]
        if not over:
            break
        prev = max(over, key=lambda xy: (min(xy[1], prev[1]) - max(xy[0], prev[0]), -xy[0]))
        ridge[r - crest_row] = prev
    step_rows = int(round(1.0 / LINE_STEP_MM))
    depth_c = [(k * LINE_STEP_MM, 0.5 * (x + y + 1) * LINE_STEP_MM + offs[0]) for k, (x, y) in sorted(ridge.items())
               if k % step_rows == 0 and k > 0]
    findings = []
    axis = apical
    if len(depth_c) >= 4:
        dd = np.array([d for d, _ in depth_c])
        cc = np.array([c for _, c in depth_c])
        slope, icpt = np.polyfit(dd, cc, 1)
        slope = float(np.clip(slope, -math.tan(math.radians(25.0)), math.tan(math.radians(25.0))))
        axis = _unit(apical + slope * buccal)
        centre_off = float(icpt)
    else:
        x, y = ridge[max(ridge)]
        centre_off = 0.5 * (x + y + 1) * LINE_STEP_MM + offs[0]
        findings.append(Finding("WARNING", "SHORT_RIDGE", "Less than 4 mm of continuous ridge found below the crest."))
    # crest: first bone along the column through the ridge centre
    col = int(np.clip(round((centre_off - offs[0]) / LINE_STEP_MM), 0, len(offs) - 1))
    col_bone = np.nonzero(B[:, col])[0]
    col_bone = col_bone[col_bone >= crest_row]
    top = int(col_bone[0]) if col_bone.size else crest_row
    crest = base + hts[top] * occ + offs[col] * buccal
    apical = axis

    def ridge_width(depth_mm):
        k = int(round(depth_mm / LINE_STEP_MM)) + (top - crest_row)
        if k not in ridge:
            return 0.0
        x, y = ridge[k]
        return (y - x + 1) * LINE_STEP_MM

    widths = {f"crest-{d:g}mm": ridge_width(d) for d in (2.0, 4.0, 6.0)}
    # Usable bone height along the axis: to the mandibular canal (any canal voxel within
    # CANAL_RADIUS_MM of the axis, measured to the canal edge) or to the end of the bone,
    # bridging marrow spaces / segmentation holes up to 2 mm.
    ts = np.arange(0.0, 45.0, LINE_STEP_MM)
    line = crest[None, :] + ts[:, None] * apical[None, :]
    v, inside = smp.at(line)
    canal_depth = None
    if jaw == "lower":
        e1 = _unit(np.cross(apical, buccal))
        e2 = _unit(np.cross(apical, e1))
        ring = [(r * math.cos(a), r * math.sin(a)) for r in (0.0, 1.0, 2.0) for a in
                (np.arange(0.0, 2 * math.pi, math.pi / 4) if r > 0 else [0.0])]
        for k in range(len(ts)):
            disc = np.array([line[k] + x * e1 + y * e2 for x, y in ring])
            cv, _ = smp.at(disc)
            if np.any(cv == LABEL_CANAL):
                canal_depth = float(ts[k])
                break
    bone_end = float(ts[-1])
    gap_allow = int(round(2.0 / LINE_STEP_MM))
    for k in range(len(ts)):
        if not inside[k]:
            bone_end = float(ts[k])
            break
        if v[k] != bone and v[k] != LABEL_CANAL and not np.any(v[k + 1:k + 1 + gap_allow] == bone):
            bone_end = float(ts[k])
            break
    if canal_depth is not None and canal_depth <= bone_end + 3.0:  # the canal sits in an unlabelled halo
        height, limit = canal_depth, "mandibular canal"
    else:
        height = bone_end
        limit = ("inferior border" if jaw == "lower" else ("sinus floor" if fdi % 10 >= 4 else "nasal floor"))
        k_end = int(round(bone_end / LINE_STEP_MM))
        if inside[k_end:].any() and np.any(v[k_end:k_end + int(round(10.0 / LINE_STEP_MM))] == bone):
            limit = "unlabelled region inside the bone"
            findings.append(Finding("WARNING", "BONE_HOLE",
                                    f"The bone label stops {bone_end:.1f} mm below the crest and resumes deeper: possible "
                                    + ("canal or mental foramen" if jaw == "lower" else "sinus recess")
                                    + " not segmented. Bone height is counted only to that point."))
    if jaw == "lower" and limit != "mandibular canal" and fdi % 10 >= 4:
        findings.append(Finding("WARNING", "CANAL_NOT_ON_AXIS",
                                "The mandibular canal was not found within 2 mm of the site axis: check its course on "
                                "the cross-section."))
    density = None
    if image is not None:
        dts = np.arange(1.0, min(9.0, max(height, 1.5)), LINE_STEP_MM)
        pts = crest[None, :] + dts[:, None] * apical[None, :]
        vals, ins = smp.at(pts, image)
        lab, _ = smp.at(pts)
        sel = ins & (lab == bone)
        density = float(np.mean(vals[sel].astype(np.float64))) if sel.any() else None
    if space_mm < MIN_IMPLANT_DIAMETER_MM + 3.0:
        findings.append(Finding("WARNING", "NARROW_GAP", f"Space {space_mm:.1f} mm is under "
                                f"{MIN_IMPLANT_DIAMETER_MM + 3.0:.1f} mm (narrowest implant + 1.5 mm to each root)."))
    return ToothSite(
        fdi=int(fdi), jaw=jaw, crest_lps=tuple(float(x) for x in crest), axis_lps=tuple(float(x) for x in apical),
        buccal_lps=tuple(float(x) for x in buccal), gap_mesiodistal_mm=float(space_mm), bone_width_mm=widths,
        bone_height_mm=height, limit_structure=limit, density_relative=density,
        neighbours={k: neighbours.get(k) for k in ("mesial", "distal")}, findings=findings)


# --------------------------------------------------------------------------- selection


def _select(dent: Dentition) -> None:
    present = set(dent.present_fdis())
    for jr in dent.jaws.values():
        by_span: dict[tuple, list[CandidateSite]] = {}
        for c in jr.candidates:
            by_span.setdefault(c.span, []).append(c)
        for c in jr.candidates:
            d = c.fdi % 10
            opposing = _opposing(c.fdi)
            if c.site is None:
                c.selected, c.reason = False, c.reason or "no crest found"
                continue
            if d == 8:
                c.selected, c.reason = False, "third molar: not replaced automatically"
                continue
            if c.site.gap_mesiodistal_mm < MIN_IMPLANT_DIAMETER_MM + 3.0:
                c.selected = False
                c.reason = (f"space {c.site.gap_mesiodistal_mm:.1f} mm is too narrow "
                            f"(needs {MIN_IMPLANT_DIAMETER_MM + 3.0:.1f} mm)")
                continue
            if c.kind == "free-end":
                if d <= 6:
                    c.selected, c.reason = True, "free-end site behind the last tooth"
                elif opposing in present:
                    c.selected, c.reason = True, f"free-end second molar, opposing {opposing} present"
                else:
                    c.selected, c.reason = False, f"free-end second molar without opposing tooth {opposing}"
                continue
            span = [x for x in c.span if x % 10 != 8]
            if len(span) >= 3 and c.fdi not in (span[0], span[-1]):
                c.selected = False
                c.reason = f"pontic in a bridge on implants {span[0]} and {span[-1]}"
                continue
            nb = c.site.neighbours
            between = " and ".join(str(x) for x in (nb.get("mesial"), nb.get("distal")) if x)
            c.selected, c.reason = True, (f"missing tooth between {between}" if between else "missing tooth")
        # free-end beyond a deselected position is never selected
        for q in QUADRANTS[jr.jaw]:
            fe = sorted((c for c in jr.candidates if c.kind == "free-end" and c.fdi // 10 == q), key=lambda c: c.fdi)
            stop = False
            for c in fe:
                if stop and c.selected:
                    c.selected, c.reason = False, "behind an unselected free-end site"
                stop = stop or not c.selected


def _opposing(fdi: int) -> int:
    return {1: 4, 2: 3, 3: 2, 4: 1}[fdi // 10] * 10 + fdi % 10


# --------------------------------------------------------------------------- dentist's confirmation


class SiteSelection:
    """The dentist's confirm/deselect step, without any UI (the widget in ui/site_picker.py wraps it).

    Starts from the automatic selection. toggle()/set() change one candidate; every
    change is kept in `changes` (FDI, selected, automatic reason) so the run report can
    say what the clinician overrode. confirm() freezes the choice and returns the
    ToothSites for the placement engine.
    """

    def __init__(self, dentition: Dentition):
        self.dentition = dentition
        self._cands = {c.fdi: c for c in dentition.candidates if c.site is not None}
        self._selected = {f for f, c in self._cands.items() if c.selected}
        self.changes: list[tuple[int, bool, str]] = []
        self.confirmed = False

    def candidates(self) -> list[CandidateSite]:
        return [self._cands[f] for f in sorted(self._cands)]

    def is_candidate(self, fdi: int) -> bool:
        return int(fdi) in self._cands

    def is_selected(self, fdi: int) -> bool:
        return int(fdi) in self._selected

    def selected_fdis(self) -> list[int]:
        return sorted(self._selected)

    def set(self, fdi: int, selected: bool) -> None:
        fdi = int(fdi)
        if fdi not in self._cands:
            raise ValueError(f"Tooth {fdi} is not a detected site.")
        if self.confirmed:
            raise RuntimeError("Sites are already confirmed; reset() first.")
        if (fdi in self._selected) == bool(selected):
            return
        (self._selected.add if selected else self._selected.discard)(fdi)
        self.changes.append((fdi, bool(selected), self._cands[fdi].reason))

    def toggle(self, fdi: int) -> bool:
        self.set(fdi, not self.is_selected(fdi))
        return self.is_selected(fdi)

    def warnings(self) -> list[str]:
        """Plain-language cautions for the current choice (shown before confirming)."""
        out = []
        for f in self.selected_fdis():
            c = self._cands[f]
            if not c.selected:
                out.append(f"{f}: added by the clinician; automatic reason for leaving it out: {c.reason}.")
        sel = self.selected_fdis()
        for a, b in zip(sel, sel[1:]):
            if a // 10 == b // 10 and b - a == 1:
                pa, pb = np.asarray(self._cands[a].site.crest_lps), np.asarray(self._cands[b].site.crest_lps)
                if np.linalg.norm(pa - pb) < 7.0:
                    out.append(f"{a} and {b}: crest points {np.linalg.norm(pa - pb):.1f} mm apart; two implants "
                               "need their diameters plus 3 mm between them.")
        return out

    def confirm(self) -> list[ToothSite]:
        self.confirmed = True
        return self.dentition.sites(self.selected_fdis())

    def reset(self) -> None:
        self.__init__(self.dentition)

    def summary(self) -> str:
        sel = self.selected_fdis()
        text = f"Sites {' '.join(map(str, sel))}" if sel else "No implant sites selected"
        if self.changes:
            text += " (changed by the clinician: " + ", ".join(
                f"{f} {'added' if s else 'removed'}" for f, s, _ in self.changes) + ")"
        return text


# --------------------------------------------------------------------------- validation helper


def simulate_extraction(labels: np.ndarray, geometry: VolumeGeometry, dentition: Dentition, fdis) -> np.ndarray:
    """Copy of `labels` with the given teeth removed as a healed extraction site would look.

    For validation on fully dentate public scans: tooth voxels below the bone crest
    (and the unlabelled ligament space next to them) become jaw bone, those above it
    become background.
    """
    from scipy import ndimage

    out = np.array(labels, copy=True)
    for jaw in sorted(dentition.jaws):
        want = [f for f in fdis if f // 10 in QUADRANTS[jaw]]
        if not want:
            continue
        kji, fdi, rel = dentition.tooth_coordinates(labels, geometry, jaw)
        sel = np.isin(fdi, want)
        below = sel & (rel < 0.0)
        out[tuple(kji[below].T)] = BONE_LABEL[jaw]
        out[tuple(kji[sel & ~below].T)] = 0
        socket = np.zeros(out.shape, bool)
        socket[tuple(kji[below].T)] = True
        ring = ndimage.binary_dilation(socket, iterations=2) & (out == 0)
        # only below the crest: keep ring voxels whose height is below the lowest removed crown voxel
        if ring.any() and below.any():
            ring_kji = np.argwhere(ring)
            fr = dentition.jaws[jaw].frame
            s, h, _ = _arch_coords(fr.curve, fr.occlusal, geometry.ijk_to_lps(ring_kji[:, ::-1].astype(np.float64)))
            ok = h - fr.crest[fr.bins(s)] < 0.0
            out[tuple(ring_kji[ok].T)] = BONE_LABEL[jaw]
    return out
