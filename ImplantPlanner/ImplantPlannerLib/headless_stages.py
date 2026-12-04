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
    from .registration import register_stl_to_cbct, save_transformed_stl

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
    aligned: dict[str, str] = {}
    rows, attention = [], []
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
        if res is not None:
            (out / f"{j}_scan_alignment.json").write_text(dumps(res.report.to_dict()), encoding="utf-8")
            (out / f"{j}_scan_alignment.txt").write_text(res.report.to_text() + "\n", encoding="utf-8")
        row = {"scan": name, "jaw": j or "unknown", "jaw_from": "file name" if jaw else "best fit",
               "accepted": bool(res is not None and res.ok)}
        if res is not None:
            row.update(rms_mm=round(float(res.rms_mm), 3) if res.rms_mm == res.rms_mm and res.rms_mm != float("inf") else None,
                       coverage=round(float(res.coverage), 3), overlap=round(float(res.overlap), 3),
                       findings=[f.message for f in res.report.findings if f.level.value != "INFO"])
        if res is not None and res.ok:
            if j in aligned:
                attention.append(f"two scans for the {j} jaw; using {Path(aligned[j]).name}")
                row["accepted"] = False
            else:
                dst = out / f"{j}_scan_aligned_LPS.stl"
                save_transformed_stl(path, dst, res.matrix)
                aligned[j] = str(dst)
        elif res is not None:
            attention.append(f"{name} could not be aligned to the {j} jaw: "
                             + "; ".join(f.message for f in res.report.findings if f.level.value == "ERROR"))
        rows.append(row)
    ctx["aligned_scans"] = aligned
    msg = ", ".join(f"{r['scan']} -> {r['jaw']} jaw ({r['rms_mm']} mm)" for r in rows if r["accepted"])
    return {"scans": rows, "aligned": {k: Path(v).name for k, v in sorted(aligned.items())},
            "attention": attention, "message": msg and f"aligned {msg}"}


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

def design_guides(ctx: dict) -> dict:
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
    for jaw in jaws:
        if jaw not in aligned:
            attention.append(f"no aligned {jaw} scan, so no {jaw} guide (add the {jaw} intraoral scan STL)")
            continue
        out = Path(ctx["output_folder"]) / "guide" / jaw
        ctx.get("log", print)(f"  designing the {jaw} guide...")
        rep = G.run(aligned[jaw], plan_dir / f"plan_{jaw}.json", out)
        guides[jaw] = {
            "ok_to_print": rep["ok_to_print"],
            "stl": f"guide/{jaw}/surgical_guide.stl",
            "sleeves": [{k: s[k] for k in ("site_fdi", "sleeve", "reference", "offset", "inner_mm", "verified") if k in s}
                        for s in rep["sleeves"]],
            "findings": [f"[{f['level']}] {f['message']}" for f in rep["findings"] if f["level"] != "INFO"],
        }
        if not rep["ok_to_print"]:
            attention.append(f"{jaw} guide: DO NOT PRINT, see guide/{jaw}/guide_report.txt")
    if not guides:
        return {"skipped": "; ".join(attention) or "no guide designed", "attention": attention}
    return {"guides": guides, "attention": attention,
            "message": ", ".join(f"{j} guide {'OK to print' if g['ok_to_print'] else 'NOT OK'}" for j, g in guides.items())}
