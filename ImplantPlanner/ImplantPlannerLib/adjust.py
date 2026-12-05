"""Manual adjustment of a planned implant, re-measured with the same rules as the
automatic plan (placement.evaluate on the same distance maps).

The move is in the implant's own frame:
  mesial_mm  along the arch, + toward the midline (mesial)
  buccal_mm  + toward the cheek / lip
  depth_mm   + deeper (apical), along the implant axis
  tilt_md_deg / tilt_bl_deg  rotate about the platform centre; + moves the apex mesially / buccally
Deterministic: pure geometry, float64.
"""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np

from .models import Finding, ImplantSpec, PlannedImplant, ToothSite


def implant_from_dict(d: dict) -> PlannedImplant:
    """Inverse of placement.implant_to_dict (a saved manual change read back from case.json)."""
    return PlannedImplant(
        site_fdi=int(d["site_fdi"]), spec=ImplantSpec(**d["spec"]),
        platform_lps=tuple(float(x) for x in d["platform_lps"]), apex_lps=tuple(float(x) for x in d["apex_lps"]),
        status=d.get("status", "planned"), clearances_mm={k: float(v) for k, v in d.get("clearances_mm", {}).items()},
        findings=[Finding(**f) for f in d.get("findings", [])], reason=d.get("reason", ""))


def implant_frame(imp: PlannedImplant, site: ToothSite) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(axis apical, buccal, mesial) unit vectors for an implant at a site."""
    from .placement import _perp_frame, _unit

    axis = _unit(np.subtract(imp.apex_lps, imp.platform_lps))
    buccal, md = _perp_frame(axis, _unit(site.buccal_lps))
    # Mesial points to the midline: patient's left (+x in LPS) for quadrants 1 and 4.
    toward_left = site.fdi // 10 in (1, 4)
    if (md[0] > 0) != toward_left:
        md = -md
    return axis, buccal, md


def moved(imp: PlannedImplant, site: ToothSite, move, spec: ImplantSpec | None = None) -> tuple[np.ndarray, np.ndarray, ImplantSpec]:
    """New (platform, axis, spec) after one Adjustment."""
    axis, buccal, mesial = implant_frame(imp, site)
    platform = (np.asarray(imp.platform_lps, dtype=np.float64)
                + move.mesial_mm * mesial + move.buccal_mm * buccal + move.depth_mm * axis)
    a = axis
    for deg, toward in ((move.tilt_md_deg, mesial), (move.tilt_bl_deg, buccal)):
        if deg:
            t = math.radians(deg)
            a = math.cos(t) * a + math.sin(t) * toward
            a = a / np.linalg.norm(a)
    return platform, a, spec or imp.spec


def remeasure(site: ToothSite, spec: ImplantSpec, platform: np.ndarray, axis: np.ndarray, labels, geometry,
              others: list[PlannedImplant], margins: dict | None = None, fields=None) -> tuple[dict, list[str]]:
    """Clearances for any implant position, and the names of the margins it breaks."""
    from . import placement as P

    margins = margins or P.load_margins()
    fields = fields or P.build_fields(labels, geometry, site)
    cand = P.Candidate(-1, np.asarray(platform, dtype=np.float64), np.asarray(axis, dtype=np.float64), 0.0, 0.0)
    cl = P.evaluate(spec, cand, fields, margins, others)
    limits = P._limits(margins)
    failing = sorted(k for k in cl if cl[k] < limits[k])
    return {k: round(v, 3) for k, v in sorted(cl.items())}, failing


def adjust_implant(imp: PlannedImplant, site: ToothSite, move, labels, geometry, others: list[PlannedImplant],
                   library: list[ImplantSpec] | None = None, margins: dict | None = None, fields=None) -> PlannedImplant:
    from . import placement as P

    spec = imp.spec
    if getattr(move, "spec_reference", ""):
        library = library or P.load_library()
        match = [s for s in library if s.reference == move.spec_reference]
        if not match:
            raise ValueError(f"Implant {move.spec_reference} is not in the Neodent GM Helix library")
        spec = match[0]
    platform, axis, spec = moved(imp, site, move, spec)
    apex = platform + spec.length_mm * axis
    cl, failing = remeasure(site, spec, platform, axis, labels, geometry, others, margins, fields)
    limits = P._limits(margins or P.load_margins())
    findings = [f for f in imp.findings if f.code not in ("MANUAL", "MARGIN_BROKEN", "TIGHT_MARGIN")]
    findings.append(Finding("INFO", "MANUAL", "Position adjusted by the clinician."))
    if failing:
        findings.append(Finding("ERROR", "MARGIN_BROKEN", "Below the approved minimum: "
                                + ", ".join(f"{k} {cl[k]:.2f} mm < {limits[k]:.1f} mm" for k in failing)))
    for k in sorted(cl):
        if k not in failing and cl[k] - limits[k] < 0.5:
            findings.append(Finding("WARNING", "TIGHT_MARGIN", f"{k}: {cl[k]:.2f} mm, within 0.5 mm of the {limits[k]:.1f} mm limit."))
    status = "needs-review" if failing else "planned"
    reason = (f"Neodent GM Helix {spec.diameter_mm:g} x {spec.length_mm:g} mm, adjusted by the clinician from the "
              "automatic plan" + (f"; breaks: {', '.join(failing)}" if failing else "; every margin kept") + ".")
    return replace(imp, spec=spec, platform_lps=tuple(float(x) for x in platform), apex_lps=tuple(float(x) for x in apex),
                   status=status, clearances_mm=cl, findings=findings, reason=reason)
