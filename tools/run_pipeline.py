#!/usr/bin/env python3
"""Run the implant planner without the Slicer UI.

Examples:
  python tools/run_pipeline.py --cbct scan_dicom_folder --labels seg.nii.gz -o out
  python tools/run_pipeline.py --cbct scan.nii.gz --nnunet-model weights/Dataset111_453CT -o out
Exit code 0 when every check passed, 1 otherwise.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ImplantPlanner"))

from ImplantPlannerLib.headless import HeadlessInputs, run  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cbct", required=True, help="DICOM folder or NIfTI/NRRD/GIPL/MHA volume")
    ap.add_argument("-o", "--output", required=True, help="output folder")
    ap.add_argument("--labels", default="", help="precomputed label map (1-5) on the CBCT grid")
    ap.add_argument("--nnunet-model", default="", help="DentalSegmentator nnU-Net model folder")
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda", "mps"])
    ap.add_argument("--upper-stl", default="")
    ap.add_argument("--lower-stl", default="")
    ap.add_argument("--xray", default="")
    ap.add_argument("--site", action="append", default=[], metavar="FDI:x,y,z",
                    help="implant site (LPS mm point over the gap); repeat for several")
    ap.add_argument("--no-stl", action="store_true", help="skip STL export (faster)")
    a = ap.parse_args(argv)
    res = run(HeadlessInputs(
        cbct=a.cbct, output_folder=a.output, labels=a.labels, nnunet_model=a.nnunet_model,
        device=a.device, upper_stl=a.upper_stl, lower_stl=a.lower_stl, xray=a.xray,
        export_stl=not a.no_stl, sites=a.site,
    ))
    return 0 if res.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
