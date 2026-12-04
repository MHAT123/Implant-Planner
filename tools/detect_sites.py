"""Detect missing-tooth implant sites from a DentalSegmentator label map.

Writes to out_dir:
  dentition.json      every tooth (FDI), gap and candidate site, machine-readable
  sites_report.txt    the same in plain words
  sites_overview.png  (needs matplotlib) axial view of the teeth coloured by tooth with FDI numbers,
                      proposed sites (green, selected) and other candidates (orange)

--extract 36,46 first removes those teeth as a healed extraction would look
(validation on fully dentate public scans; see site_detection.simulate_extraction).

Usage: python tools/detect_sites.py labels.nii.gz out_dir [--cbct cbct.nii.gz] [--extract 36,46]
"""
import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ImplantPlanner"))
from ImplantPlannerLib import site_detection as SD  # noqa: E402
from ImplantPlannerLib.models import VolumeGeometry  # noqa: E402


def overview(path, labels, geom, dent):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    inst = dent.instance_map(labels, geom)
    fig, axs = plt.subplots(1, 2, figsize=(14, 7))
    cmap = plt.get_cmap("tab10")
    for ax, jaw in zip(axs, ("upper", "lower")):
        ax.set_title(f"{jaw} jaw (axial, anterior at the top, patient's right on the left)")
        jr = dent.jaws.get(jaw)
        if jr is None or not jr.teeth:
            ax.text(0.5, 0.5, "no teeth found", ha="center", transform=ax.transAxes)
            ax.axis("off")
            continue
        bone = SD._voxels_lps(labels == SD.BONE_LABEL[jaw], geom)
        if len(bone) and jr.frame is not None:
            s, h, d = SD._arch_coords(jr.frame.curve, jr.frame.occlusal, bone)
            near = (d < 8) & (np.abs(h - jr.frame.crest[jr.frame.bins(s)]) < 2.0)
            b = bone[near][:: max(1, near.sum() // 20000)]
            ax.scatter(b[:, 0], b[:, 1], s=1, c="#d9cbb8")
        for n, t in enumerate(sorted(jr.teeth, key=lambda t: t.s_range_mm[0])):
            kji = np.argwhere(inst == t.fdi)
            p = geom.ijk_to_lps(kji[:: max(1, len(kji) // 4000), ::-1].astype(float))
            ax.scatter(p[:, 0], p[:, 1], s=1, color=cmap(n % 10))
            ax.text(t.centre_lps[0], t.centre_lps[1], str(t.fdi), ha="center", va="center", fontsize=10, weight="bold")
        for c in jr.candidates:
            if c.site is None:
                continue
            x, y = c.site.crest_lps[0], c.site.crest_lps[1]
            ax.plot(x, y, "o", ms=16, mfc="none", mec="#1a9850" if c.selected else "#f46d43", mew=2.5)
            ax.text(x, y, str(c.fdi), ha="center", va="center", fontsize=9, color="#1a9850" if c.selected else "#f46d43",
                    weight="bold")
        pts = jr.frame.curve.points
        ax.plot(pts[:, 0], pts[:, 1], "-", color="0.6", lw=0.8)
        ax.set_aspect("equal")
        # LPS: x to patient left -> left of screen is patient right (x small); anterior (-y) at the top
        ax.invert_yaxis()
        ax.set_xlabel("x (mm, LPS)")
    fig.suptitle("Automatic site detection: green = proposed implant site, orange = candidate not proposed")
    fig.tight_layout()
    fig.savefig(path, dpi=110)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("labels")
    ap.add_argument("out_dir")
    ap.add_argument("--cbct", default="")
    ap.add_argument("--extract", default="", help="comma-separated FDI numbers to remove first (validation)")
    a = ap.parse_args(argv)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    img = sitk.ReadImage(a.labels)
    labels = sitk.GetArrayFromImage(img).astype(np.uint8)
    geom = VolumeGeometry.from_sitk(img)
    image = sitk.GetArrayFromImage(sitk.ReadImage(a.cbct)) if a.cbct else None
    note = ""
    if a.extract:
        fdis = [int(x) for x in a.extract.split(",") if x.strip()]
        labels = SD.simulate_extraction(labels, geom, SD.detect_dentition(labels, geom), fdis)
        note = f"Simulated extraction of {', '.join(map(str, fdis))} before detection.\n\n"
    dent = SD.detect_dentition(labels, geom, image)
    (out / "dentition.json").write_text(dent.to_json() + "\n", encoding="utf-8")
    (out / "sites_report.txt").write_text(note + dent.report() + "\n", encoding="utf-8")
    try:
        overview(out / "sites_overview.png", labels, geom, dent)
    except ImportError:
        print("matplotlib is not installed: sites_overview.png skipped (pip install matplotlib)")
    print(note + dent.report())
    print("dentition.json sha256", hashlib.sha256((out / "dentition.json").read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
