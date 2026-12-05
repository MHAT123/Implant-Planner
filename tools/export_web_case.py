#!/usr/bin/env python3
"""Make a case file for the browser planner from a one-click run.

  python tools/export_web_case.py "D:\\Scans\\Patient 12 plan"

writes "lower.ipcase" / "upper.ipcase" (one per jaw with implants) into that plan folder.
Open it in the browser planner (web/index.html, or python tools/web_planner.py) with
"Open case file", or drag it onto the page. Nothing is uploaded anywhere.

The CBCT is found from the case folder next to the plan folder ("Patient 12" for
"Patient 12 plan"); give --cbct when it lives somewhere else. Options:
  --jaw lower|upper     only this jaw
  --name "J. Smith"     name shown in the browser's case list (default: the case folder's name)
  -o FILE               output file (one jaw only)
  --verify FILE         also write test vectors for web/tests/check_case.js
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ImplantPlanner"))


def find_cbct(plan_folder: Path) -> str:
    from ImplantPlannerLib.casefiles import discover

    name = plan_folder.name
    if name.endswith(" plan"):
        base = plan_folder.with_name(name[: -len(" plan")])
        if base.is_dir():
            found = discover(base)
            if found.cbct:
                return found.cbct
        for suf in (".nii.gz", ".nii", ".nrrd", ".mha", ".mhd", ".gipl", ".gipl.gz"):
            cand = plan_folder.with_name(name[: -len(" plan")] + suf)
            if cand.exists():
                return str(cand)
    rep = plan_folder / "run_report.json"
    if rep.exists():
        cb = json.loads(rep.read_text(encoding="utf-8")).get("inputs", {}).get("cbct", "")
        if cb and Path(cb).exists():
            return cb
    return ""


def export(plan_folder, cbct="", labels="", jaws=None, name="", out=None, verify=None, log=print) -> list[Path]:
    import SimpleITK as sitk

    from ImplantPlannerLib.headless import read_cbct
    from ImplantPlannerLib.webcase import build_case, write_package

    pf = Path(plan_folder)
    cbct = cbct or find_cbct(pf)
    if not cbct:
        raise SystemExit("Could not find the CBCT for this plan folder. Give it with --cbct.")
    img, rep = read_cbct(cbct)
    if img is None:
        raise SystemExit("Could not read the CBCT:\n" + rep.to_text())
    lab_path = Path(labels) if labels else pf / "segmentation.nrrd"
    if not lab_path.exists():
        raise SystemExit(f"No segmentation at {lab_path}. Run the planner first (tools/run_pipeline.py).")
    lab = sitk.GetArrayFromImage(sitk.ReadImage(str(lab_path)))
    if jaws is None:
        jaws = [j for j in ("lower", "upper") if (pf / "plan" / f"plan_{j}.json").exists()] or ["lower"]
    base = name or (pf.name[:-5] if pf.name.endswith(" plan") else pf.name)
    written = []
    for jaw in jaws:
        log(f"{jaw} jaw:")
        ver = {} if verify else None
        header, blobs = build_case(img, lab, pf, jaw, name=f"{base} ({jaw})", source=f"Planner run in {pf.name}",
                                   verify=ver, log=lambda t: log("  " + t))
        dest = Path(out) if out and len(jaws) == 1 else pf / f"{jaw}.ipcase"
        size = write_package(dest, header, blobs)
        log(f"  wrote {dest} ({size / 1e6:.1f} MB)")
        if verify:
            Path(verify).write_text(json.dumps(ver))
        written.append(dest)
    return written


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("plan_folder", help="output folder of tools/run_pipeline.py")
    ap.add_argument("--cbct", default="", help="the CBCT the planner ran on (DICOM folder or volume file)")
    ap.add_argument("--labels", default="", help="label map (default: segmentation.nrrd in the plan folder)")
    ap.add_argument("--jaw", choices=["lower", "upper"], default=None)
    ap.add_argument("--name", default="")
    ap.add_argument("-o", "--output", default=None)
    ap.add_argument("--verify", default=None)
    a = ap.parse_args(argv)
    export(a.plan_folder, a.cbct, a.labels, [a.jaw] if a.jaw else None, a.name, a.output, a.verify)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
