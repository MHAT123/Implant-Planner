"""Tap positions for web/tests/e2e.js: 8 arch points and the right canal, from a label map.

  python web/tests/make_taps.py LABELS.nii.gz ARCH.json CANAL.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "ImplantPlanner"))
from ImplantPlannerLib.arch import detect_arch  # noqa: E402
from ImplantPlannerLib.models import VolumeGeometry  # noqa: E402

lab_img = sitk.ReadImage(sys.argv[1])
lab = sitk.GetArrayFromImage(lab_img)
geom = VolumeGeometry.from_sitk(lab_img)
curve, _ = detect_arch(lab, geom, "lower")
idx = np.linspace(0, len(curve.points) - 1, 8).round().astype(int)
Path(sys.argv[2]).write_text(json.dumps(curve.points[idx].tolist()))
lps = geom.ijk_to_lps(np.argwhere(lab == 5)[:, ::-1])
right = lps[lps[:, 0] < np.median(lps[:, 0])]
pts = []
for y in np.linspace(right[:, 1].min() + 2, right[:, 1].max() - 2, 7):
    m = np.abs(right[:, 1] - y) < 1.0
    if m.sum() > 10:
        pts.append(right[m].mean(0).tolist())
Path(sys.argv[3]).write_text(json.dumps({"right": pts}))
