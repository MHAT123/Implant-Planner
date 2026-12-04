#!/usr/bin/env python3
"""Build a complete one-click test case from the public PreDentalSurgery CBCT.

The public scan is fully dentate and has no intraoral scan, so this script:
  1. removes lower teeth 36 and 46 from the DentalSegmentator labels (simulated healed
     extractions, site_detection.simulate_extraction: whole teeth, crest healed to bone),
  2. makes a stand-in lower intraoral scan from the remaining crowns and crest surface,
     then moves it by a known rigid transform (so the alignment step has real work to do).

Usage: python tools/make_demo_case.py pre_cbct.nii.gz pre_labels.nii.gz case_folder
Writes case_folder/{cbct.nii.gz, segmentation_labels.nii.gz, lower_scan.stl, truth.json}.
"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import SimpleITK as sitk
from scipy import ndimage
from skimage import measure

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ImplantPlanner"))
sys.path.insert(0, str(ROOT / "tools"))
from ImplantPlannerLib.guide import write_binary_stl  # noqa: E402
from ImplantPlannerLib.models import VolumeGeometry  # noqa: E402
from ImplantPlannerLib.registration import rigid_matrix, rotation_about, transform_points  # noqa: E402


def scan_surface(lab: np.ndarray, geom: VolumeGeometry, gaps_lps=(), depth_vox: int = 22,
                 drop_lowest_pct: float = 30.0) -> tuple[np.ndarray, np.ndarray]:
    """Occlusal-facing surface of lower crowns plus the upper crest, in LPS mm. Over each
    healed gap the surface reaches down to the crest, as the gum does on a real scan."""
    teeth = lab == 4
    near = ndimage.binary_dilation(teeth.max(0), iterations=12)[None]
    zs = np.nonzero(teeth.any(axis=(1, 2)))[0]
    top = int(zs.max())
    m = ndimage.binary_closing(teeth | (lab == 2), iterations=1) & near
    keep = np.zeros(lab.shape, bool)
    keep[top - depth_vox:] = True  # crowns and upper crest (22 voxels: about 11 mm at 0.5 mm)
    yy, xx = np.indices(lab.shape[1:])
    for g in gaps_lps:  # 8 mm around each gap: down to 17 mm below the crown tops
        i, j, _ = geom.lps_to_ijk(g)
        disk = (xx - i) ** 2 + (yy - j) ** 2 <= (8.0 / geom.spacing[0]) ** 2
        keep[top - 34:top - 22] |= disk[None]
    m &= keep
    f = ndimage.gaussian_filter(m.astype(np.float32), 0.7)
    v, faces, _, _ = measure.marching_cubes(f, 0.5)
    lps = geom.ijk_to_lps(v[:, ::-1])
    tri = lps[faces]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    nz = n[:, 2] / (np.linalg.norm(n, axis=1) + 1e-9)
    c = tri.mean(1)
    keep = (c[:, 2] >= np.percentile(c[:, 2], drop_lowest_pct)) & (nz > -0.2)
    ff = faces[keep]
    u, inv = np.unique(ff, return_inverse=True)
    return lps[u], inv.reshape(-1, 3)


def main(cbct, labels, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    lab_img = sitk.ReadImage(str(labels))
    lab = sitk.GetArrayFromImage(lab_img).astype(np.uint8)
    geom = VolumeGeometry.from_sitk(lab_img)
    from ImplantPlannerLib import site_detection as SD

    lab = SD.simulate_extraction(lab, geom, SD.detect_dentition(lab, geom), [36, 46])
    # Reference site points (over each gap), for manual-site runs and tests.
    truth = {"sites": {str(s.fdi): [round(float(x), 2) for x in s.crest_lps] for s in SD.detect_sites(lab, geom)}}
    new = sitk.GetImageFromArray(lab)
    new.CopyInformation(lab_img)
    sitk.WriteImage(new, str(out / "segmentation_labels.nii.gz"), True)
    if str(cbct).lower().endswith(".nii.gz"):
        shutil.copyfile(cbct, out / "cbct.nii.gz")
    else:  # e.g. the .gipl.gz Slicer sample: convert, so the file name matches its format
        sitk.WriteImage(sitk.ReadImage(str(cbct)), str(out / "cbct.nii.gz"), True)

    verts, faces = scan_surface(lab, geom, [tuple(v) for v in truth['sites'].values()])
    centre = verts.mean(0)
    r = rotation_about(2, 12.0) @ rotation_about(0, -6.0)
    m = rigid_matrix(r, centre - r @ centre + np.array([4.0, -3.0, 2.5]))
    moved = transform_points(m, verts)
    write_binary_stl(out / "lower_scan.stl", moved, faces, header="stand-in lower scan (moved)")
    truth["scan_to_cbct"] = np.linalg.inv(m).round(6).tolist()
    (out / "truth.json").write_text(json.dumps(truth, indent=2))
    print(f"Case written to {out}: {len(faces)} scan triangles, sites {truth['sites']}")


if __name__ == "__main__":
    main(*sys.argv[1:4])
