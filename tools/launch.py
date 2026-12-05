#!/usr/bin/env python3
"""Double-click launcher: pick (or drop) a case folder or files, watch the progress, and the
report opens in the browser at the end. Installed on the Desktop by install.py.

    python tools/launch.py                       (asks for the folder)
    python tools/launch.py "D:\\Scans\\P12"        (or drag a folder, a .zip or files onto the launcher)
    python tools/launch.py --in-place "D:\\P12"    (old behaviour: results in "<folder> plan", no library)

By default the drop becomes a new case in the case library on this computer (the files are
copied in), so it also appears in the clinical workspace's case list in Slicer, where it can
be reviewed, adjusted and exported. Options other than --device mean --in-place.
"""
from __future__ import annotations

import sys
import webbrowser
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "ImplantPlanner"))


def pick_folder() -> str:
    try:
        import tkinter as tk
        from tkinter import filedialog

        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        path = filedialog.askdirectory(title="Choose the case folder (CBCT DICOM, scans, X-ray)")
        root.destroy()
        return path or ""
    except Exception:
        return input("Case folder (drag it here and press Enter): ").strip().strip('"').strip("'")


def run_in_library(paths: list[str], device: str = "auto", library=None, backend=None) -> tuple[int, Path | None]:
    """New library case from the dropped paths, run the automatic plan in it. (exit code, report)."""
    from ImplantPlannerLib.caselib import CaseLibrary
    from ImplantPlannerLib.ui.providers import WorkspaceBackend
    import run_pipeline

    lib = library or CaseLibrary()
    case = lib.create()
    print(f"New case {case.case_id} in {lib.root}")
    for note in lib.import_paths(case, paths):
        print(f"  {note}")
    if not case.inputs.get("cbct"):
        print("No CBCT found: drop the folder with the DICOM files, the scanner's .zip, or a volume file.")
        lib.save(case)
        return 1, None
    if device != "auto":
        case.inputs["device"] = device
    backend = backend or WorkspaceBackend()
    try:
        verdict = backend.run_case(case, progress=run_pipeline._progress_printer(), log=print)
    except Exception as exc:  # explained in plain words, the case stays in the library
        from ImplantPlannerLib.friendly import explain

        print(explain(exc))
        lib.save(case)
        return 1, None
    case.stage = "review" if case.sites else "import"
    lib.save(case)
    print(f"\n{verdict.get('headline', '')}\nCase {case.case_id} is saved: open it in Slicer "
          "(Implant Planner > Open clinical workspace) to review, adjust and export.")
    report = Path(verdict["report"]) if verdict.get("report") else None
    return (0 if verdict.get("ok") else 1), report


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    in_place = "--in-place" in argv
    argv = [a for a in argv if a != "--in-place"]
    device = "auto"
    if "--device" in argv:
        i = argv.index("--device")
        device = argv[i + 1] if i + 1 < len(argv) else "auto"
        argv = argv[:i] + argv[i + 2:]
    paths = [a for a in argv if not a.startswith("-")]
    options = [a for a in argv if a.startswith("-")]
    if not paths:
        folder = pick_folder()
        if not folder:
            print("No folder chosen.")
            return 1
        paths = [folder]
    print("Implant Planner: automatic plan. Not a medical device; review every result.\n")
    if in_place or options:
        import run_pipeline

        args = argv if any(not a.startswith("-") for a in argv) else paths[:1] + argv
        if device != "auto":
            args += ["--device", device]
        code = run_pipeline.main(args)
        from ImplantPlannerLib.casefiles import default_output_for

        out = Path(args[args.index("-o") + 1]) if "-o" in args else default_output_for(paths[0])
        report = out / "REPORT.html"
    else:
        code, report = run_in_library(paths, device)
    if report and report.exists():
        print(f"\nOpening {report}")
        webbrowser.open(report.resolve().as_uri())
    return code


if __name__ == "__main__":
    rc = main()
    if sys.stdin and sys.stdin.isatty():
        try:
            input("\nPress Enter to close.")
        except EOFError:
            pass
    raise SystemExit(rc)
