"""Test the placement engine on a public CBCT with DentalSegmentator labels.

The public scans are fully dentate, so a tooth is removed ("simulated healed extraction"):
lower-teeth voxels in a 5 mm cylinder at the chosen site are relabelled as mandible below
the neighbouring crest and background above it. Then the engine plans that site and the
report checks each margin independently on the voxel grid.

Usage: python tools/plan_public_case.py image.nii.gz labels.nii.gz out_dir
"""
import hashlib, json, sys
from pathlib import Path

import numpy as np
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ImplantPlanner"))
from ImplantPlannerLib.models import VolumeGeometry  # noqa: E402
from ImplantPlannerLib import placement as P  # noqa: E402
from ImplantPlannerLib.implant_library import implant_mesh, place_mesh, write_stl  # noqa: E402


def molar_point(labels, geom, side):
    pts = geom.ijk_to_lps(np.argwhere(labels == P.LABEL_LOWER_TEETH)[::7, ::-1])
    mid = np.median(pts[:, 0])
    pts = pts[(pts[:, 0] > mid + 10) if side == "left" else (pts[:, 0] < mid - 10)]
    ymax = np.percentile(pts[:, 1], 99.5)
    band = pts[np.abs(pts[:, 1] - (ymax - 16.0)) < 2.0]
    return np.array([np.median(band[:, 0]), ymax - 16.0, np.median(band[:, 2])])


def extract_tooth(labels, geom, point, radius=5.0):
    lab = labels.copy()
    zz, yy, xx = np.indices(lab.shape, sparse=True)
    ijk = geom.lps_to_ijk(point)
    sp = geom.spacing
    r2 = ((xx - ijk[0]) * sp[0]) ** 2 + ((yy - ijk[1]) * sp[1]) ** 2
    cyl = (r2 <= radius ** 2)
    ring = (r2 <= (radius + 4) ** 2) & ~cyl
    bone_ring = (lab == P.LABEL_MANDIBLE) & ring
    crest_k = int(np.percentile(np.nonzero(bone_ring)[0], 98))  # neighbouring crest height (index)
    from scipy import ndimage
    tooth = (lab == P.LABEL_LOWER_TEETH) & cyl
    # The periodontal ligament space around the root is unlabelled; a healed socket is bone there too.
    tooth = tooth | (ndimage.binary_dilation(tooth, iterations=2) & (lab == 0) & cyl)
    below = np.broadcast_to(zz <= crest_k, lab.shape)
    lab[tooth & below] = P.LABEL_MANDIBLE
    lab[tooth & ~below] = 0
    return lab


def main(img_path, lab_path, out):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    lab_img = sitk.ReadImage(str(lab_path))
    labels = sitk.GetArrayFromImage(lab_img).astype(np.uint8)
    geom = VolumeGeometry.from_sitk(lab_img)
    results = {}
    for side, fdi in (("left", 36), ("right", 46)):
        pt = molar_point(labels, geom, side)
        lab = extract_tooth(labels, geom, pt)
        site = P.site_from_point(lab, geom, "lower", fdi, pt)
        runs = [P.plan_site(site, lab, geom) for _ in range(2)]
        same = json.dumps(P.implant_to_dict(runs[0]), sort_keys=True) == json.dumps(P.implant_to_dict(runs[1]), sort_keys=True)
        plan = runs[0]
        results[fdi] = (plan, same, site)
        if plan.status != "not-possible":
            v, f = implant_mesh(plan.spec)
            write_stl(out / f"implant_{fdi}.stl", place_mesh(v, plan.platform_lps, plan.apex_lps), f, f"implant {fdi}")
    plans = [results[k][0] for k in sorted(results)]
    P.save_plan(out / "plan.json", plans, "lower")
    rep = P.safety_report(plans)
    rep += "\nSites (simulated extractions): " + "; ".join(
        f"{k}: gap {results[k][2].gap_mesiodistal_mm:.1f} mm, deterministic rerun identical={results[k][1]}" for k in sorted(results))
    (out / "safety_report.txt").write_text(rep + "\n")
    print(rep)
    print("plan.json sha256", hashlib.sha256((out / "plan.json").read_bytes()).hexdigest())




def snapshot(img_path, lab_path, plan_json, png):
    """Coronal (bucco-lingual) cross-section through each planned implant."""
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    img = sitk.ReadImage(str(img_path)); arr = sitk.GetArrayFromImage(img).astype(np.float32)
    lab = sitk.GetArrayFromImage(sitk.ReadImage(str(lab_path)))
    geom = VolumeGeometry.from_sitk(img)
    imps = json.loads(Path(plan_json).read_text())["implants"]
    fig, axs = plt.subplots(1, len(imps), figsize=(5 * len(imps), 5))
    for ax, im in zip(np.atleast_1d(axs), imps):
        p, a = np.array(im["platform_lps"]), np.array(im["apex_lps"])
        j = int(round(geom.lps_to_ijk(p)[1]))
        sl, ls = arr[:, j, :], lab[:, j, :]
        ax.imshow(sl, cmap="gray", origin="lower", vmin=np.percentile(sl, 1), vmax=np.percentile(sl, 99.7))
        ax.contour(ls == 5, [0.5], colors="yellow", linewidths=1)
        ax.contour(ls == 4, [0.5], colors="cyan", linewidths=0.6)
        ip, ia = geom.lps_to_ijk(p), geom.lps_to_ijk(a)
        r = im["spec"]["diameter_mm"] / 2 / geom.spacing[0]
        for s in (-1, 1):
            ax.plot([ip[0] + s * r, ia[0] + s * r * 0.6], [ip[2], ia[2]], "r-", lw=1.5)
        ax.set_xlim(ip[0] - 40, ip[0] + 40); ax.set_ylim(ia[2] - 40, ip[2] + 30)
        ax.set_title(f"{im['site_fdi']}: GM Helix {im['spec']['diameter_mm']:g}x{im['spec']['length_mm']:g}  canal {im['clearances_mm']['mandibular canal']:.1f} mm", fontsize=9)
        ax.axis("off")
    fig.tight_layout(); fig.savefig(png, dpi=110)


if __name__ == "__main__":
    main(*sys.argv[1:4])
    snapshot(sys.argv[1], sys.argv[2], Path(sys.argv[3]) / "plan.json", Path(sys.argv[3]) / "cross_sections.png")
