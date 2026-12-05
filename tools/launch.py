#!/usr/bin/env python3
"""Double-click launcher: pick (or drop) a case folder, watch the progress, and the
report opens in the browser at the end. Installed on the Desktop by install.py.

    python tools/launch.py                 (asks for the folder)
    python tools/launch.py "D:\\Scans\\P12"  (or drag the folder onto the launcher)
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


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0].startswith("-"):
        folder = pick_folder()
        if not folder:
            print("No folder chosen.")
            return 1
        argv = [folder] + argv
    import run_pipeline

    print("Implant Planner: automatic plan. Not a medical device; review every result.\n")
    code = run_pipeline.main(argv)
    from ImplantPlannerLib.casefiles import default_output_for

    out = None
    if "-o" in argv:
        out = Path(argv[argv.index("-o") + 1])
    elif not argv[0].startswith("-"):
        out = default_output_for(argv[0])
    report = out / "REPORT.html" if out else None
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
