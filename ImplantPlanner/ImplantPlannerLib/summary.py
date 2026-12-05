"""One plain-language report per case: REPORT.html (open in any browser, prints on A4)
and summary.txt. Built only from run_report.json, so it holds no timestamps and two
runs on the same input give identical files.
"""

from __future__ import annotations

import html
from pathlib import Path

STAGE_TITLES = [
    ("scan_alignment", "Scan alignment"),
    ("implant_sites", "Implant sites"),
    ("implant_planning", "Implant plan"),
    ("surgical_guide", "Surgical guide"),
]


def _limits() -> dict[str, float]:
    try:
        from .placement import _limits as lim, load_margins

        return lim(load_margins())
    except Exception:
        return {}


def _stage(report: dict, key: str) -> tuple[str, dict, str]:
    """(state, result, text) with state in ok / skipped / failed / attention / missing."""
    st = report.get("stages", {}).get(key)
    if st is None:
        return "missing", {}, "not run"
    if st.get("status") == "failed":
        return "failed", {}, st.get("detail", "failed")
    if st.get("status") == "not installed":
        return "skipped", {}, "module not installed"
    r = st.get("result", {}) or {}
    if "skipped" in r:
        return "skipped", r, r["skipped"]
    if r.get("attention"):
        return "attention", r, "; ".join(r["attention"])
    return "ok", r, r.get("message", "done")


def verdict(report: dict) -> dict:
    if report.get("stopped"):
        return {"state": "stopped", "headline": f"Stopped: {report['stopped']}"}
    if not report.get("all_checks_passed", False):
        errs = [f["message"] for c in report.get("checks", []) for f in c.get("findings", []) if f["level"] == "ERROR"]
        return {"state": "stopped", "headline": "Stopped: " + (errs[0] if errs else "an input did not pass its check.")}
    _, plan, _ = _stage(report, "implant_planning")
    _, guide, _ = _stage(report, "surgical_guide")
    implants = plan.get("implants", [])
    n_ok = sum(1 for i in implants if i["status"] != "not-possible")
    guides = guide.get("guides", {})
    guide_state, _, guide_why = _stage(report, "surgical_guide")
    planned_jaws = sorted({"lower" if i["site_fdi"] // 10 in (3, 4) else "upper"
                           for i in implants if i["status"] != "not-possible"})
    no_guide = [j for j in planned_jaws if j not in guides]
    problems = [k for k, _ in STAGE_TITLES if _stage(report, k)[0] in ("failed", "attention")]
    seg_warn = any(f["level"] == "WARNING" for c in report.get("checks", []) for f in c.get("findings", []))
    parts = []
    if implants:
        parts.append(f"{n_ok} of {len(implants)} implant{'s' if len(implants) != 1 else ''} planned")
    else:
        parts.append("segmentation done, no implants planned")
    if guides:
        parts.append(", ".join(f"{j} guide{' CBCT-only (LOWER PRECISION)' if g.get('cbct_only') else ''} "
                               f"{'OK to print' if g['ok_to_print'] else 'NOT OK to print'}"
                               for j, g in sorted(guides.items())))
    for j in no_guide:
        if guide_why == "turned off":
            parts.append(f"no {j} guide (guide turned off)")
        elif "outside" in guide_why or "does not reach" in guide_why:
            parts.append(f"no {j} guide (the {j} scan does not cover the implants)")
        else:
            parts.append(f"NO {j.upper()} GUIDE: no {j} intraoral scan (add one, or allow a CBCT-only guide)")
    cbct_only = any(g.get("cbct_only") for g in guides.values())
    state = "review" if (problems or seg_warn or not implants or n_ok < len(implants) or no_guide or cbct_only) else "ready"
    if not implants:
        sites_state, _, why = _stage(report, "implant_sites")
        if sites_state == "skipped":
            parts[-1] += f" ({why})"
    lead = "Ready for your review" if state == "ready" else "Done, with points to check"
    return {"state": state, "headline": f"{lead}: {'; '.join(parts)}."}


def _fmt_mm(v) -> str:
    return "n/a" if v is None else f"{v:.1f} mm"


def build_text(report: dict) -> str:
    v = verdict(report)
    lim = _limits()
    lines = ["IMPLANT PLANNER - CASE SUMMARY (automatic; clinician review required; not a medical device)", "",
             v["headline"], ""]
    lines.append("Input checks")
    for c in report.get("checks", []):
        lines.append(f"  [{'OK  ' if c['ok'] else 'FAIL'}] {c['subject']}")
        for f in c["findings"]:
            if f["level"] != "INFO":
                lines.append(f"         {f['level']}: {f['message']}")
    lines.append("")
    for key, title in STAGE_TITLES:
        state, _, text = _stage(report, key)
        lines.append(f"{title}: {state.upper()} - {text}")
    _, plan, _ = _stage(report, "implant_planning")
    if plan.get("implants"):
        lines += ["", "Implants (Neodent GM Helix)"]
        for i in plan["implants"]:
            s = i["spec"]
            lines.append(f"  Site {i['site_fdi']}: {i['status'].upper()}  {s['diameter_mm']:g} x {s['length_mm']:g} mm"
                         f"  ref {s['reference'] or 'unverified'}")
            for k, val in sorted(i.get("clearances_mm", {}).items()):
                m = lim.get(k)
                flag = "" if m is None else ("  OK" if val >= m else "  BELOW MINIMUM")
                lines.append(f"      {k}: {val:.2f} mm" + (f" (min {m:.1f})" if m is not None else "") + flag)
    _, guide, _ = _stage(report, "surgical_guide")
    for jaw, g in sorted(guide.get("guides", {}).items()):
        lines += ["", f"{jaw.capitalize()} guide: {'OK TO PRINT' if g['ok_to_print'] else 'DO NOT PRINT'}  ({g['stl']})"]
        if g.get("cbct_only"):
            from .cbct_guide import BANNER

            lines.append(f"  {BANNER}")
        for s in g["sleeves"]:
            lines.append(f"  Site {s['site_fdi']}: {s['sleeve']} sleeve {s['reference']}, {s['offset']}"
                         + ("" if s.get("verified", True) else "  [sleeve size not verified: measure before printing]"))
        for f in g["findings"]:
            lines.append(f"  {f}")
    lines += ["", "Files"] + [f"  {k}  sha256 {h[:16]}" for k, h in sorted(report.get("outputs_sha256", {}).items())]
    return "\n".join(lines) + "\n"


_CSS = """
body{font:14px/1.45 -apple-system,Segoe UI,Roboto,sans-serif;color:#1d2330;max-width:900px;margin:24px auto;padding:0 16px}
h1{font-size:20px;margin:0 0 4px} h2{font-size:15px;margin:22px 0 6px;border-bottom:1px solid #dde2ea;padding-bottom:4px}
.banner{padding:12px 14px;border-radius:8px;font-weight:600;margin:12px 0}
.ready{background:#e6f4ea;color:#14532d}.review{background:#fff4e0;color:#7a4b00}.stopped{background:#fde8e8;color:#7f1d1d}
table{border-collapse:collapse;width:100%} td,th{border-bottom:1px solid #eef1f5;padding:5px 6px;text-align:left;vertical-align:top}
th{font-weight:600;color:#556} .ok{color:#15803d}.bad{color:#b91c1c;font-weight:600}.warn{color:#a16207}
.muted{color:#667085;font-size:12px} code{font-size:12px}
@media print{body{margin:0}.banner{border:1px solid #999}}
"""

_STATE = {"ok": ("Done", "ok"), "skipped": ("Skipped", "muted"), "failed": ("Failed", "bad"),
          "attention": ("Check", "warn"), "missing": ("Not run", "muted")}


def build_html(report: dict) -> str:
    e = html.escape
    v = verdict(report)
    lim = _limits()
    o = [f"<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'><title>Implant plan</title><style>{_CSS}</style></head><body>",
         "<h1>Implant plan</h1><div class='muted'>Automatic plan. Every result must be reviewed by the clinician. "
         "Not a medical device.</div>", f"<div class='banner {v['state']}'>{e(v['headline'])}</div>"]
    o.append("<h2>Steps</h2><table><tr><th>Step</th><th>Result</th><th>Details</th></tr>")
    checks_ok = all(c["ok"] for c in report.get("checks", []))
    o.append(f"<tr><td>Input checks</td><td class='{'ok' if checks_ok else 'bad'}'>{'Passed' if checks_ok else 'Failed'}</td><td>"
             + "<br>".join(e(f"{c['subject']}: {f['message']}") for c in report.get("checks", [])
                           for f in c["findings"] if f["level"] != "INFO") + "</td></tr>")
    for key, title in STAGE_TITLES:
        state, _, text = _stage(report, key)
        word, cls = _STATE[state]
        o.append(f"<tr><td>{title}</td><td class='{cls}'>{word}</td><td>{e(text)}</td></tr>")
    o.append("</table>")

    _, plan, _ = _stage(report, "implant_planning")
    if plan.get("implants"):
        keys = sorted({k for i in plan["implants"] for k in i.get("clearances_mm", {})})
        o.append("<h2>Implants (Neodent GM Helix)</h2><table><tr><th>Site</th><th>Implant</th><th>Status</th>"
                 + "".join(f"<th>{e(k)}<br><span class='muted'>min {lim[k]:.1f} mm</span></th>" if k in lim else f"<th>{e(k)}</th>" for k in keys)
                 + "</tr>")
        for i in plan["implants"]:
            s = i["spec"]
            cls = {"planned": "ok", "needs-review": "warn"}.get(i["status"], "bad")
            cells = []
            for k in keys:
                val = i.get("clearances_mm", {}).get(k)
                bad = val is not None and k in lim and val < lim[k]
                cells.append(f"<td class='{'bad' if bad else ''}'>{_fmt_mm(val)}</td>")
            o.append(f"<tr><td><b>{i['site_fdi']}</b></td><td>{s['diameter_mm']:g} x {s['length_mm']:g} mm<br>"
                     f"<span class='muted'>ref {e(s['reference'] or 'unverified')}</span></td>"
                     f"<td class='{cls}'>{e(i['status'])}</td>{''.join(cells)}</tr>")
            notes = [f["message"] for f in i.get("findings", []) if f["level"] != "INFO"]
            o.append(f"<tr><td></td><td colspan='{len(keys) + 2}' class='muted'>{e(i.get('reason', ''))}"
                     + "".join(f"<br>{e(n)}" for n in notes) + "</td></tr>")
        o.append("</table>")

    _, guide, _ = _stage(report, "surgical_guide")
    for jaw, g in sorted(guide.get("guides", {}).items()):
        o.append(f"<h2>{jaw.capitalize()} surgical guide: <span class='{'ok' if g['ok_to_print'] else 'bad'}'>"
                 f"{'OK to print' if g['ok_to_print'] else 'DO NOT PRINT'}</span></h2>")
        if g.get("cbct_only"):
            from .cbct_guide import BANNER

            o.append(f"<div class='banner review'>{e(BANNER)}</div>")
        o.append(f"<div>File: <code>{e(g['stl'])}</code></div><ul>")
        for s in g["sleeves"]:
            o.append(f"<li>Site {s['site_fdi']}: {e(s['sleeve'])} sleeve {e(s['reference'])}, {e(s['offset'])}"
                     + ("" if s.get("verified", True) else " <span class='warn'>(sleeve size not verified: measure it)</span>") + "</li>")
        o.append("</ul>" + "".join(f"<div class='warn'>{e(f)}</div>" for f in g["findings"]))

    o.append("<h2>Next steps</h2><ol>")
    o.append("<li>Check the segmentation, especially that both mandibular canals are traced end to end.</li>")
    if plan.get("implants"):
        o.append("<li>Review every implant on the cross-sections (clinical workspace, step 3) and adjust if needed.</li>")
    if guide.get("guides"):
        o.append("<li>Check that the guide seats on the printed model before surgery; verify the sleeves.</li>")
    o.append("</ol>")
    o.append("<h2>Files</h2><table><tr><th>File</th><th>SHA-256</th></tr>"
             + "".join(f"<tr><td><code>{e(k)}</code></td><td class='muted'><code>{h[:16]}</code></td></tr>"
                       for k, h in sorted(report.get("outputs_sha256", {}).items()))
             + "</table>")
    o.append(f"<p class='muted'>ImplantPlanner {e(str(report.get('app_version', '')))}. Same input, same plan: "
             "every step is deterministic. Full detail in run_report.json.</p></body></html>")
    return "\n".join(o) + "\n"


def write_summary(report: dict, out: Path) -> list[Path]:
    paths = [Path(out) / "REPORT.html", Path(out) / "summary.txt"]
    paths[0].write_text(build_html(report), encoding="utf-8")
    paths[1].write_text(build_text(report), encoding="utf-8")
    return paths
