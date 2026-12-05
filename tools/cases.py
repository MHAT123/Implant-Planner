#!/usr/bin/env python3
"""The case library from the command line (same library as the clinical workspace).

    python tools/cases.py list
    python tools/cases.py new "D:\\Scans\\Patient 12" [more files...]   copy into a new case (no run)
    python tools/cases.py export IP-0007 "E:\\To the lab"             plan, report, implants, guide + .zip

Export loads the case's plan again (the segmentation is reused) with the dentist's manual
changes, exactly as the workspace would, then writes the same files as its Export button.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "ImplantPlanner"))


def main(argv=None) -> int:
    from ImplantPlannerLib.caselib import CaseLibrary

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--library", default="", help="case library folder (default: the workspace's)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list", help="every saved case")
    n = sub.add_parser("new", help="new case from folders/files")
    n.add_argument("paths", nargs="+")
    e = sub.add_parser("export", help="export a case")
    e.add_argument("case_id")
    e.add_argument("dest")
    e.add_argument("--no-guide", action="store_true")
    e.add_argument("--no-models", action="store_true")
    e.add_argument("--no-zip", action="store_true")
    a = ap.parse_args(argv)
    lib = CaseLibrary(a.library or None)

    if a.cmd == "list":
        cases = lib.list_cases()
        print(f"{len(cases)} case(s) in {lib.root}")
        for c in cases:
            sites = " ".join(map(str, c.sites)) or "-"
            extra = "  (adjusted)" if c.adjusted else ""
            print(f"  {c.case_id:<9} {c.patient or '-':<22} CBCT {c.scan_date or '-':<10}  sites {sites:<14} "
                  f"{c.stage}{extra}  ·  {c.modified}")
        return 0
    if a.cmd == "new":
        case = lib.create()
        for note in lib.import_paths(case, a.paths):
            print(f"  {note}")
        print(f"{case.case_id} saved in {lib.case_dir(case)}")
        return 0 if case.inputs.get("cbct") else 1

    from ImplantPlannerLib.ui.providers import WorkspaceBackend
    import run_pipeline

    case = lib.load(a.case_id)
    left_on = case.stage
    backend = WorkspaceBackend()
    verdict = backend.run_case(case, progress=run_pipeline._progress_printer(), log=print)
    if left_on in ("adjust", "guide") and case.stage == "review":
        case.stage = left_on
    lib.save(case)
    plan = backend.current_plan(case)
    if not plan:
        print(verdict.get("headline", "No plan to export."))
        return 1
    result = backend.export_case(case, plan, a.dest, guide=not a.no_guide, models=not a.no_models,
                                 make_zip=not a.no_zip)
    print(result["message"])
    print(f"Exported to {result['folder']}" + (f" and {result['zip']}" if result.get("zip") else ""))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
