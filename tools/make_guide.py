#!/usr/bin/env python3
"""Design the surgical guide for a plan saved by the browser planner (Export > Adjusted plan).

  python tools/make_guide.py "Patient 12 plan/registration/lower_scan_aligned_LPS.stl" "Patient 12 2026-12-05 plan_lower.json" out

SCAN is the intraoral scan aligned to the CBCT (the one-click run writes it under
registration/). Writes surgical_guide.stl and guide_report.txt to OUT. Exit code 0 only
when the guide is OK to print.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ImplantPlanner"))

from ImplantPlannerLib.guide import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
