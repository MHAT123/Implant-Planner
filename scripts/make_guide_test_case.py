"""Build a missing-tooth test case from the public Mesh_Labeler maxillary scan.

Removes the crowns of FDI 16 and 24 (Universal 3 and 12) from the scan, then writes
a guide plan with one implant under each removed crown. Deterministic.

    python scripts/make_guide_test_case.py Example_02.stl face_labels.npy out_dir
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ImplantPlanner"))
from ImplantPlannerLib.guide import GuidePlan, save_plan, write_binary_stl  # noqa: E402
from ImplantPlannerLib.models import ImplantSpec, PlannedImplant  # noqa: E402
from ImplantPlannerLib.stl_check import read_stl  # noqa: E402

UNIVERSAL_TO_FDI = {n: (10 + 9 - n if n <= 8 else 20 + n - 8) for n in range(1, 17)}


def main(scan, labels, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    tris = read_stl(scan)
    lab = np.load(labels)
    assert len(lab) == len(tris), "labels do not match the scan"
    implants = []
    remove = np.zeros(len(tris), bool)
    for uni, dia, length in ((3, 4.0, 10.0), (12, 3.5, 10.0)):
        m = lab == uni
        remove |= m
        crown = tris[m].reshape(-1, 3)
        c = crown.mean(axis=0)
        cervical = np.percentile(crown[:, 2], 95)  # upper jaw: occlusal is -z, gum side is +z
        plat = np.array([c[0], c[1], cervical + 1.0])
        apex = plat + np.array([0.0, 0.0, length])
        spec = ImplantSpec("Neodent GM Helix", "", dia, length, dia - 1.0, dia)
        implants.append(PlannedImplant(UNIVERSAL_TO_FDI[uni], spec, tuple(plat), tuple(apex), "planned"))
    kept = tris[~remove]
    v = kept.reshape(-1, 3)
    f = np.arange(len(v)).reshape(-1, 3)
    write_binary_stl(out / "scan_missing_16_24.stl", v, f, header="Mesh_Labeler Example_02, crowns 16+24 removed")
    save_plan(out / "plan.json", GuidePlan(jaw="upper", implants=implants,
                                           sleeve_overrides={"24": {"sleeve": "narrow"}}))
    print("wrote", out)


if __name__ == "__main__":
    main(*sys.argv[1:4])
