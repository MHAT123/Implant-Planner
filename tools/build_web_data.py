#!/usr/bin/env python3
"""Write web/data/defaults.json: the planner's implant library, safety margins and rules,
for cases the browser opens straight from a scan. tests/test_webcase.py checks it is current.

  python tools/build_web_data.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ImplantPlanner"))


def defaults() -> dict:
    from ImplantPlannerLib import implant_library as IL
    from ImplantPlannerLib import placement as P

    margins = P.load_margins()
    return {
        "library": [{"ref": s.reference, "d": s.diameter_mm, "L": s.length_mm, "ad": s.apex_diameter_mm, "pd": s.platform_diameter_mm}
                    for s in IL.load_library()],
        "system": "Neodent GM Helix",
        "margins": margins,
        "limits": P._limits(margins),
        "max_diameter_by_tooth": {str(k): v for k, v in sorted(P.MAX_DIAMETER_BY_TOOTH.items())},
        "lower_incisor_max_diameter": P.LOWER_INCISOR_MAX_DIAMETER,
        "cyl_fraction": IL.CYLINDRICAL_FRACTION,
        "sample_step": P.SAMPLE_STEP_MM,
        "crest_skip": P.CREST_BONE_SKIP_MM,
        "thread_depth": IL.THREAD_DEPTH_MM,
        "thread_pitch": IL.THREAD_PITCH_MM,
    }


def main() -> int:
    out = ROOT / "web" / "data" / "defaults.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(defaults(), indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
