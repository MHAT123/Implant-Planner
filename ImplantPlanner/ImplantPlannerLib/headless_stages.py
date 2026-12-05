"""The later stages of the one-click run (see headless.STAGES), in order:

1. align_scans    intraoral scans -> CBCT (jaw found from the file name, or by trying both)
2. find_sites     automatic missing-tooth detection (site_detection module, when installed)
                  plus manual sites given as FDI:x,y,z (LPS mm, any point over the gap);
                  a manual site replaces a detected one with the same FDI number
3. plan_implants  Neodent GM Helix placement with the approved margins
4. design_guides  one tooth-supported guide per jaw that has implants and an aligned scan

Each returns a JSON-serialisable dict. {"skipped": reason} means the stage had nothing
to do; "attention" lists what the clinician must look at.
"""
from __future__ import annotations

import importlib
import json
from pathlib import Path

from .report import dumps

SITE_DETECTOR = (".site_detection", "detect_sites")  # fn(labels, geometry, image=None) -> list[ToothSite]


def parse_site(text: str) -> tuple[int, tuple[float, float, float]]:
    try:
        fdi, xyz = text.split(":")
        x, y, z = (float(v) for v in xyz.split(","))
        fdi_i = int(fdi)
    except ValueError:
        raise ValueError(f"Site '{text}' is not in the form FDI:x,y,z (for example 36:113,72.5,43.5)") from None
    if fdi_i // 10 not in (1, 2, 3, 4) or fdi_i % 10 not in range(1, 9):
        raise ValueError(f"Site '{text}': {fdi_i} is not an adult FDI tooth number (11-48)")
    return fdi_i, (x, y, z)


def jaw_of(fdi: int) -> str:
    return "lower" if fdi // 10 in (3, 4) else "upper"


# ------------------------------------------------------------------ 1. scan alignment

def align_scans(ctx: dict) -> dict:
    from .casefiles import guess_jaw
    from .registration import merge_stls, register_stl_to_cbct, save_transformed_stl

    inputs = ctx["inputs"]
    log = ctx.get("log", print)
    todo: list[tuple[str, str]] = []  # (path, jaw or "")
    if inputs.upper_stl:
        todo.append((inputs.upper_stl, "upper"))
    if inputs.lower_stl:
        todo.append((inputs.lower_stl, "lower"))
    for p in inputs.scans:
        todo.append((p, guess_jaw(p)))
    if not todo:
        return {"skipped": "no intraoral scan given (the guide needs one)"}

    labels, geom = ctx["labels"], ctx["geometry"]
    out = Path(ctx["output_folder"]) / "registration"
    out.mkdir(exist_ok=True)
    per_jaw: dict[str, list[tuple[str, str]]] = {}  # jaw -> [(scan name, aligned path)]
    rows, attention = [], []
    stems: set[str] = set()
    for path, jaw in todo:
        name = Path(path).name
        tries = [jaw] if jaw else ["lower", "upper"]
        results = {}
        for j in tries:
            log(f"  aligning {name} to the {j} jaw...")
            results[j] = register_stl_to_cbct(path, labels, geom, j)
        accepted = [j for j in tries if results[j].ok]
        if len(accepted) == 1:
            j = accepted[0]
        elif len(accepted) > 1:
            j = ""
            attention.append(f"{name} fits both jaws equally; rename it with 'upper' or 'lower' in the name")
        else:
            j = tries[0] if len(tries) == 1 else min(tries, key=lambda t: results[t].rms_mm)
        res = results[j] if j else None
        # One report per scan; several (partial) scans per jaw are allowed.
        stem = _safe_stem(Path(path).stem, stems)
        if res is not None:
            (out / f"{stem}_alignment.json").write_text(dumps(res.report.to_dict()), encoding="utf-8")
            (out / f"{stem}_alignment.txt").write_text(res.report.to_text() + "\n", encoding="utf-8")
        row = {"scan": name, "jaw": j or "unknown", "jaw_from": "file name" if jaw else "best fit",
               "accepted": bool(res is not None and res.ok)}
        if res is not None:
            row.update(rms_mm=round(float(res.rms_mm), 3) if res.rms_mm == res.rms_mm and res.rms_mm != float("inf") else None,
                       coverage=round(float(res.coverage), 3), overlap=round(float(res.overlap), 3),
                       extent=res.report.facts.get("scan_extent", ""),
                       region=res.report.facts.get("region", ""),
                       findings=[f.message for f in res.report.findings if f.level.value != "INFO"])
        if res is not None and res.ok:
            dst = out / f"{stem}_aligned_LPS.stl"
            save_transformed_stl(path, dst, res.matrix)
            per_jaw.setdefault(j, []).append((name, str(dst)))
        elif res is not None:
            attention.append(f"{name} could not be aligned to the {j} jaw: "
                             + "; ".join(f.message for f in res.report.findings if f.level.value == "ERROR"))
        rows.append(row)

    # One scan surface per jaw for the guide: the aligned scans of that jaw, merged
    # (sorted by file name so the result does not depend on the order they were given).
    aligned: dict[str, str] = {}
    for j, items in sorted(per_jaw.items()):
        items.sort(key=lambda t: t[0])
        dst = out / f"{j}_scan_aligned_LPS.stl"
        merge_stls([p for _, p in items], dst)
        aligned[j] = str(dst)
        if len(items) > 1:
            log(f"  merged {len(items)} {j} scans: {', '.join(n for n, _ in items)}")
    ctx["aligned_scans"] = aligned
    ctx["aligned_scan_parts"] = {j: [n for n, _ in items] for j, items in sorted(per_jaw.items())}
    msg = ", ".join(f"{r['scan']} -> {r.get('region') or r['jaw'] + ' jaw'} ({r['rms_mm']} mm)" for r in rows if r["accepted"])
    return {"scans": rows, "aligned": {k: Path(v).name for k, v in sorted(aligned.items())},
            "attention": attention, "message": msg and f"aligned {msg}"}


def _safe_stem(stem: str, used: set[str]) -> str:
    base = "".join(c if c.isalnum() or c in "-_" else "_" for c in stem) or "scan"
    name, k = base, 2
    while name in used:
        name, k = f"{base}_{k}", k + 1
    used.add(name)
    return name


# ------------------------------------------------------------------ 2. implant sites

def load_site_detector():
    """The automatic site detector, or None while that module is not installed."""
    mod_name, fn_name = SITE_DETECTOR
    try:
        mod = importlib.import_module(mod_name, package=__package__)
    except ImportError:
        return None
    return getattr(mod, fn_name, None)


def _load_dentition_detector():
    try:
        mod = importlib.import_module(SITE_DETECTOR[0], package=__package__)
    except ImportError:
        return None
    return getattr(mod, "detect_dentition", None)


def find_sites(ctx: dict) -> dict:
    from . import placement as P

    inputs = ctx["inputs"]
    labels, geom = ctx["labels"], ctx["geometry"]
    sites: dict[int, object] = {}
    source: dict[int, str] = {}
    detector = load_site_detector() if inputs.auto_sites else None
    detector_state = "off" if not inputs.auto_sites else ("installed" if detector else "not installed")
    attention = []
    selected = getattr(inputs, "selected_sites", None)
    candidates = []
    if detector is not None:
        import SimpleITK as sitk

        image = sitk.GetArrayFromImage(ctx["image"]) if ctx.get("image") is not None else None
        full = _load_dentition_detector()
        if full is not None:
            # Every tooth and candidate, so the dentist can confirm or change the choice.
            dent = full(labels, geom, image)
            ctx["dentition"] = dent
            found = dent.sites(selected)
            out = Path(ctx["output_folder"]) / "sites"
            out.mkdir(exist_ok=True)
            (out / "dentition.json").write_text(dent.to_json() + "\n", encoding="utf-8")
            (out / "sites_report.txt").write_text(dent.report() + "\n", encoding="utf-8")
            candidates = [{"fdi": c.fdi, "proposed": bool(c.selected), "chosen": c.fdi in {x.fdi for x in found},
                           "reason": c.reason} for c in dent.candidates]
        else:
            if selected is not None:
                raise ValueError("Choosing sites needs the full site-detection module")
            found = detector(labels, geom, image)
        for s in found:
            sites[int(s.fdi)] = s
            source[int(s.fdi)] = "detected" if selected is None else "detected, confirmed"
    for text in sorted(getattr(inputs, "sites", []) or []):
        fdi, pt = parse_site(text)
        sites[fdi] = P.site_from_point(labels, geom, jaw_of(fdi), fdi, pt)
        source[fdi] = "manual"
    ordered = [sites[k] for k in sorted(sites)]
    ctx["sites"] = ordered
    if not ordered:
        if detector is None:
            why = ("no implant sites given. Add --site FDI:x,y,z for each gap"
                   + (" (automatic site detection is not installed yet)" if inputs.auto_sites else ""))
        else:
            why = "no missing teeth that can take an implant were found"
        return {"skipped": why, "detector": detector_state, "candidates": candidates}
    rows = []
    for s in ordered:
        rows.append({"fdi": s.fdi, "jaw": s.jaw, "source": source[s.fdi],
                     "crest_lps": [round(float(v), 2) for v in s.crest_lps],
                     "gap_mm": round(float(s.gap_mesiodistal_mm), 2),
                     "findings": [f.message for f in s.findings]})
        if s.gap_mesiodistal_mm and s.gap_mesiodistal_mm < 5.5:
            attention.append(f"site {s.fdi}: gap only {s.gap_mesiodistal_mm:.1f} mm; is the tooth really missing?")
    return {"sites": rows, "detector": detector_state, "candidates": candidates, "attention": attention,
            "message": "sites " + ", ".join(f"{r['fdi']} ({r['source']})" for r in rows)}


# ------------------------------------------------------------------ 3. implant planning

def plan_implants(ctx: dict) -> dict:
    from . import placement as P
    from .implant_library import implant_mesh, place_mesh, write_stl

    sites = ctx.get("sites")
    if sites is None:  # called on its own (older callers): manual sites only
        find_sites(ctx)
        sites = ctx.get("sites", [])
    if not sites:
        return {"skipped": "no implant sites"}
    labels, geom = ctx["labels"], ctx["geometry"]
    out = Path(ctx["output_folder"]) / "plan"
    out.mkdir(exist_ok=True)
    plans = P.plan_all(sites, labels, geom)
    ctx["plans"] = plans
    by_fdi = {s.fdi: s for s in sites}
    for jaw in ("upper", "lower"):
        jp = [p for p in plans if by_fdi[p.site_fdi].jaw == jaw]
        if jp:
            P.save_plan(out / f"plan_{jaw}.json", jp, jaw)
    for p in plans:
        if p.status != "not-possible":
            v, f = implant_mesh(p.spec)
            write_stl(out / f"implant_{p.site_fdi}.stl", place_mesh(v, p.platform_lps, p.apex_lps), f, f"implant {p.site_fdi}")
    report = P.safety_report(plans)
    (out / "safety_report.txt").write_text(report + "\n", encoding="utf-8")
    attention = [f"site {p.site_fdi}: {p.status}" + (f" ({p.reason})" if p.status == "not-possible" else "")
                 for p in plans if p.status != "planned"]
    msg = ", ".join(f"{p.site_fdi}: {p.spec.diameter_mm:g} x {p.spec.length_mm:g} mm" for p in plans if p.status != "not-possible")
    return {"implants": [json.loads(json.dumps(P.implant_to_dict(p), default=str)) for p in plans],
            "attention": attention, "message": msg}


# ------------------------------------------------------------------ 4. surgical guide

def cbct_guide_surface(labels, geometry, jaw: str, plans, out: Path):
    """Build the CBCT tooth/gum surface a CBCT-only guide sits on. Returns (stl path, GuideSettings)."""
    from . import cbct_guide as CG
    from . import guide as G

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    surface = out / "cbct_crown_surface.stl"
    platforms = [p.platform_lps for p in plans if p.status != "not-possible" and jaw_of(p.site_fdi) == jaw]
    CG.write_crown_surface(labels, geometry, jaw, surface, platforms)
    settings = G.GuideSettings.from_table(G.load_sleeve_table(), intaglio_offset_mm=CG.guide_offset_mm(geometry))
    return str(surface), settings


def design_guides(ctx: dict) -> dict:
    from . import cbct_guide as CG
    from . import guide as G

    inputs = ctx["inputs"]
    if not getattr(inputs, "design_guide", True):
        return {"skipped": "turned off"}
    plans = ctx.get("plans") or []
    plan_dir = Path(ctx["output_folder"]) / "plan"
    jaws = sorted({jaw_of(p.site_fdi) for p in plans if p.status != "not-possible"})
    if not jaws:
        return {"skipped": "no implant to guide"}
    aligned = ctx.get("aligned_scans", {})
    guides, attention = {}, []
    cbct_ok = getattr(inputs, "cbct_guide", False)
    for jaw in jaws:
        out = Path(ctx["output_folder"]) / "guide" / jaw
        cbct_only = jaw not in aligned
        if cbct_only and not cbct_ok:
            attention.append(f"no aligned {jaw} scan, so no {jaw} guide (add the {jaw} intraoral scan STL, "
                             "or allow a CBCT-only guide, lower precision)")
            continue
        settings = None
        if cbct_only:
            surface, settings = cbct_guide_surface(ctx["labels"], ctx["geometry"], jaw, plans, out)
            aligned = dict(aligned, **{jaw: surface})
            attention.append(f"{jaw} guide is CBCT-only (no {jaw} scan): LOWER PRECISION, check the fit before surgery")
        plan_path = plan_dir / f"plan_{jaw}.json"
        # A partial scan may not reach every implant: a sleeve needs scan surface on the
        # site and around it. Sites outside the scan get no sleeve and are named.
        plan_path, outside = _plan_within_scan(G, aligned[jaw], plan_path, out)
        for fdi, why in outside:
            attention.append(f"site {fdi} is outside the {jaw} scan ({why}), so the guide has no sleeve for it; "
                             f"add a scan that covers {fdi} and the teeth beside it")
        if plan_path is None:
            continue
        ctx.get("log", print)(f"  designing the {jaw} guide...")
        rep = G.run(aligned[jaw], plan_path, out, settings)
        if cbct_only:
            rep = CG.mark_report(out, rep, ctx["geometry"])
        guides[jaw] = {
            "ok_to_print": rep["ok_to_print"],
            "cbct_only": cbct_only,
            "stl": f"guide/{jaw}/{CG.STL_NAME if cbct_only else 'surgical_guide.stl'}",
            "sleeves": [{k: s[k] for k in ("site_fdi", "sleeve", "reference", "offset", "inner_mm", "verified") if k in s}
                        for s in rep["sleeves"]],
            "findings": [f"[{f['level']}] {f['message']}" for f in rep["findings"] if f["level"] != "INFO"],
            "sites_outside_scan": [fdi for fdi, _ in outside],
            "scans": list(ctx.get("aligned_scan_parts", {}).get(jaw, [])),
        }
        if not rep["ok_to_print"]:
            attention.append(f"{jaw} guide: DO NOT PRINT, see guide/{jaw}/guide_report.txt")
    if not guides:
        return {"skipped": "; ".join(attention) or "no guide designed", "attention": attention}
    return {"guides": guides, "attention": attention,
            "message": ", ".join(f"{j} guide{' (CBCT-only, lower precision)' if g.get('cbct_only') else ''} "
                                 f"{'OK to print' if g['ok_to_print'] else 'NOT OK'}" for j, g in guides.items())}


# Limits for "the scan covers this implant site" (partial scans).
SITE_MAX_GAP_MM = 3.0  # scan surface (gum over the site) this close to the implant axis: covered
SITE_MAX_HOLE_MM = 8.0  # or a hole in the scan over the site no wider than about one tooth...
SITE_MAX_OPEN_ARC_DEG = 200.0  # ...with scan on opposite sides (no scan-free arc over 200 degrees within 12 mm)


def _plan_within_scan(G, scan_path: str, plan_path: Path, out: Path):
    """Return (plan file for the guide, [(fdi, reason), ...] for sites outside the scan).

    The plan file is the original when every site is covered, a reduced copy in the guide
    folder when some are not, or None when none are.
    """
    import numpy as np

    from .registration import site_scan_support
    from .stl_check import read_stl

    plan = G.load_plan(plan_path)
    tris = read_stl(scan_path)
    keep, outside = [], []
    for p in sorted(plan.implants, key=lambda q: q.site_fdi):
        if p.status == "not-possible":
            keep.append(p)
            continue
        axis = np.asarray(p.platform_lps, dtype=float) - np.asarray(p.apex_lps, dtype=float)
        sup = site_scan_support(tris, p.platform_lps, axis)
        # Covered when the scan has gum over the site, or surrounds it (a scan hole over
        # the site is fine: the guide fills holes from their rim).
        if sup["nearest_scan_mm"] <= SITE_MAX_GAP_MM or (
            sup["nearest_scan_mm"] <= SITE_MAX_HOLE_MM and sup["open_arc_deg"] <= SITE_MAX_OPEN_ARC_DEG
        ):
            keep.append(p)
        elif sup["nearest_scan_mm"] > SITE_MAX_HOLE_MM:
            outside.append((p.site_fdi, f"nearest scan surface {sup['nearest_scan_mm']:.0f} mm away"))
        else:
            outside.append((p.site_fdi, "the scan ends beside it, with no scan on the far side"))
    if not outside:
        return plan_path, []
    if not any(p.status != "not-possible" for p in keep):
        return None, outside
    out.mkdir(parents=True, exist_ok=True)
    reduced = out / "plan_sites_in_scan.json"
    plan.implants = keep
    G.save_plan(reduced, plan)
    return reduced, outside


def scan_rows_for_ui(align_result: dict) -> list[tuple[str, str, str]]:
    """One (key, status, text) row per scan for the workspace's import_checks hook.

    key is "<jaw>:<file name>", status is safe / caution / violation, text is short,
    e.g. "lower left (Q3), partial, aligned 0.16 mm".
    """
    rows = []
    for r in align_result.get("scans", []):
        key = f"{r.get('jaw', 'unknown')}:{r['scan']}"
        if r.get("accepted"):
            warn = [f for f in r.get("findings", [])]
            extent = ", partial" if r.get("extent") == "partial" and "Q" not in r.get("region", "") else ""
            text = f"{r.get('region') or r['jaw']}{extent}, aligned {r.get('rms_mm')} mm"
            rows.append((key, "caution" if warn else "safe", text))
        else:
            why = (r.get("findings") or ["not aligned"])[0]
            rows.append((key, "violation", f"not aligned: {why}"))
    return rows
