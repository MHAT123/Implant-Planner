#!/usr/bin/env python3
"""Plan a case in one go: checks, segmentation, scan alignment, implant sites, implant
plan, surgical guide and a plain-language report (REPORT.html).

Simplest use: give the case folder (the CBCT DICOM files in any sub-folder, plus optional
intraoral scan STLs and an X-ray). Results go to "<case folder> plan" next to it.

  python tools/run_pipeline.py "D:\\Scans\\Patient 12"

Everything else is optional:
  python tools/run_pipeline.py CASE --site 36:113,72.5,43.5 -o out
  python tools/run_pipeline.py --cbct scan.nii.gz --labels seg.nii.gz --lower-stl lower.stl -o out

The AI model is found (or downloaded once) automatically; a scan segmented before is
reused from the cache (~/.implant-planner/cache), so re-runs take seconds.
Exit code 0 when every check passed, 1 otherwise.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ImplantPlanner"))

from ImplantPlannerLib.headless import HeadlessInputs, run  # noqa: E402


def _progress_printer(stream=None):
    stream = stream or sys.stdout  # looked up at call time (tests swap sys.stdout)
    marks = {"done": "OK", "skipped": "--", "warning": "!!", "failed": "XX"}

    def show(ev: dict) -> None:
        if ev["state"] == "running":
            return
        msg = f"  {ev['message']}" if ev["message"] and ev["state"] != "done" else ""
        stream.write(f"[{int(ev['fraction'] * 100):3d}%] {marks.get(ev['state'], '  ')} {ev['title']}{msg}\n")
        stream.flush()

    return show


def build_inputs(a) -> tuple[HeadlessInputs | None, list[str]]:
    from ImplantPlannerLib.ai_model import download_model, find_model
    from ImplantPlannerLib.casefiles import default_output_for, discover, planner_home

    notes: list[str] = []
    cbct, labels, scans, xray = a.cbct, a.labels, list(a.scan), a.xray
    if a.case:
        found = discover(a.case)
        notes += found.notes
        cbct = cbct or found.cbct
        labels = labels or found.labels
        xray = xray or found.xray
        explicit = {a.upper_stl, a.lower_stl, *scans}
        scans += [s for s in found.scans if s not in explicit]
    if not cbct:
        return None, notes + ["No CBCT given. Drop the case folder (with the DICOM files) or use --cbct."]
    output = a.output or str(default_output_for(a.case or cbct))

    model = ""
    if not labels:
        model = find_model(a.nnunet_model)
        if not model and not a.no_download:
            try:
                model = download_model(print)
            except Exception as exc:  # explained in the run report as "no model"
                notes.append(str(exc))
    cache = "" if a.no_cache else str(Path(a.cache_dir) if a.cache_dir else planner_home() / "cache")
    return HeadlessInputs(
        cbct=cbct, output_folder=output, labels=labels, nnunet_model=model, device=a.device,
        upper_stl=a.upper_stl, lower_stl=a.lower_stl, scans=scans, xray=xray,
        export_stl=not a.no_stl, sites=a.site, auto_sites=not a.no_auto_sites,
        design_guide=not a.no_guide, cbct_guide=a.cbct_guide, cache_dir=cache,
        selected_sites=None if a.only_sites is None else [int(x) for x in a.only_sites.replace(" ", "").split(",") if x],
    ), notes


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("case", nargs="?", default="", help="case folder (CBCT + optional STL scans and X-ray), or a CBCT file")
    ap.add_argument("--cbct", default="", help="DICOM folder or NIfTI/NRRD/GIPL/MHA volume (instead of a case folder)")
    ap.add_argument("-o", "--output", default="", help='output folder (default: "<case> plan" next to the case)')
    ap.add_argument("--labels", default="", help="existing label map (1-5) on the CBCT grid; skips the AI")
    ap.add_argument("--nnunet-model", default="", help="DentalSegmentator model folder (default: found or downloaded)")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"],
                    help="AI device (auto = NVIDIA GPU if present, else CPU; use cpu for bit-identical results across computers)")
    ap.add_argument("--upper-stl", default="", help="upper intraoral scan")
    ap.add_argument("--lower-stl", default="", help="lower intraoral scan")
    ap.add_argument("--scan", action="append", default=[], help="intraoral scan, jaw found automatically (repeatable)")
    ap.add_argument("--xray", default="")
    ap.add_argument("--site", action="append", default=[], metavar="FDI:x,y,z",
                    help="implant site (LPS mm point over the gap); repeat for several. Adds to / replaces detected sites")
    ap.add_argument("--no-auto-sites", action="store_true", help="use only --site points")
    ap.add_argument("--only-sites", default=None, metavar="36,46",
                    help="plan exactly these detected sites (your confirmed choice) instead of the automatic selection")
    ap.add_argument("--no-guide", action="store_true", help="skip the surgical guide")
    ap.add_argument("--cbct-guide", action="store_true",
                    help="no intraoral scan for a jaw: design its guide on the CBCT tooth surface (LOWER PRECISION)")
    ap.add_argument("--no-stl", action="store_true", help="skip STL export of the anatomy (faster)")
    ap.add_argument("--no-cache", action="store_true", help="always run the AI, never reuse an earlier segmentation")
    ap.add_argument("--cache-dir", default="", help="segmentation cache folder (default ~/.implant-planner/cache)")
    ap.add_argument("--no-download", action="store_true", help="never download the AI model")
    ap.add_argument("-q", "--quiet", action="store_true", help="only print progress lines")
    a = ap.parse_args(argv)
    if a.case and a.cbct:
        ap.error("give either a case folder or --cbct, not both")

    inputs, notes = build_inputs(a)
    for n in notes:
        print(f"Note: {n}")
    if inputs is None:
        return 1
    log = (lambda _t: None) if a.quiet else print
    print(f"Output folder: {inputs.output_folder}")
    res = run(inputs, log=log, progress=_progress_printer())
    if a.quiet:
        from ImplantPlannerLib.headless import report_verdict
        import json

        rep = json.loads((Path(inputs.output_folder) / "run_report.json").read_text(encoding="utf-8"))
        print(report_verdict(rep)["headline"])
    return 0 if res.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
