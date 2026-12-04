"""Adapters that run the later stages from the headless pipeline (see headless.STAGES).

Implant planning needs implant sites. Until automatic missing-tooth detection lands,
sites are given on the command line as FDI:x,y,z (LPS mm, any point over the gap).
"""
from __future__ import annotations

import json
from pathlib import Path


def parse_site(text: str) -> tuple[int, tuple[float, float, float]]:
    fdi, xyz = text.split(":")
    x, y, z = (float(v) for v in xyz.split(","))
    return int(fdi), (x, y, z)


def plan_implants(ctx: dict) -> dict:
    from . import placement as P
    from .implant_library import implant_mesh, place_mesh, write_stl

    sites_arg = list(getattr(ctx["inputs"], "sites", []) or [])
    if not sites_arg:
        return {"skipped": "no implant sites given (--site FDI:x,y,z)"}
    labels, geom = ctx["labels"], ctx["geometry"]
    out = Path(ctx["output_folder"]) / "plan"
    out.mkdir(exist_ok=True)
    sites = []
    for text in sorted(sites_arg):
        fdi, pt = parse_site(text)
        jaw = "lower" if fdi // 10 in (3, 4) else "upper"
        sites.append(P.site_from_point(labels, geom, jaw, fdi, pt))
    plans = P.plan_all(sites, labels, geom)
    for jaw in ("upper", "lower"):
        jp = [p for p, s in zip(plans, sorted(sites, key=lambda s: s.fdi)) if s.jaw == jaw]
        if jp:
            P.save_plan(out / f"plan_{jaw}.json", jp, jaw)
    for p in plans:
        if p.status != "not-possible":
            v, f = implant_mesh(p.spec)
            write_stl(out / f"implant_{p.site_fdi}.stl", place_mesh(v, p.platform_lps, p.apex_lps), f, f"implant {p.site_fdi}")
    report = P.safety_report(plans)
    (out / "safety_report.txt").write_text(report + "\n", encoding="utf-8")
    return {"implants": [json.loads(json.dumps(P.implant_to_dict(p), default=str)) for p in plans]}
