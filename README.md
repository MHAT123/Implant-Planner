# Implant Planner

A personal CBCT viewer and implant planner built on [3D Slicer](https://www.slicer.org).
Not a medical device and not CE-marked: every result must be reviewed by the clinician,
and surgical plans should be cross-checked in cleared planning software.

## What stage 1 does

Press **Run** and the module:

1. **Checks every input on its own**, before Slicer touches it:
   - CBCT: one patient, consistent orientation, even slice spacing with no missing slices,
     no sheared stack, plausible voxel size, header agrees with slice positions.
   - Intraoral scans (STL): readable, no invalid coordinates, in millimetres (not cm or m).
   - X-ray: whether its pixel size is known. PNG/JPEG X-rays are never measured until calibrated.
   Any error stops the run. Nothing is loaded from unsafe input.
2. **Loads** the CBCT, scans and X-ray, then **cross-checks** Slicer's loaded voxel size and
   dimensions against the independent DICOM check.
3. **Segments** maxilla, mandible, upper and lower teeth and the mandibular canal with
   [DentalSegmentator](https://github.com/gaudot/SlicerDentalSegmentator), with fixed settings
   (single fold, no test-time augmentation, fixed step size).
4. **Checks the segmentation**: mandible and maxilla present, both canals found as two
   separate pieces. A missing, merged or broken canal is flagged for manual review.
5. **Exports** each structure as an STL in `output/models/` (DICOM patient coordinates, so it
   lines up with the CBCT elsewhere), plus `run_report.txt` and `run_report.json` with every
   finding and a SHA-256 fingerprint of each input and output file.

Approved safety margins for the later planning stages are in
[`ImplantPlanner/Resources/safety_margins.json`](ImplantPlanner/Resources/safety_margins.json).

## Viewer (module "Implant Planner Viewer")

Open **Modules > Dental > Implant Planner Viewer**, pick the CBCT and (optionally) the
DentalSegmentator segmentation, choose the jaw and press **Detect arch**. Then:

- **MPR**: axial, coronal and sagittal views with the segmentation outlines.
- **Panoramic**: a curved reformat along the detected arch (slab thickness and mean/MIP
  adjustable), with the mandibular canal drawn on top in yellow. Patient's right is on the
  left of the screen, as on an OPG. Distances are true mm vertically and along the arch at
  the arch line.
- **Cross-sections**: a slider moves along the arch; the cross-section view is the real CBCT
  re-sliced perpendicular to the arch (lingual on the left, buccal on the right), so the
  canal outline and every measurement there are native and in true mm.
- **Measure**: Distance and Angle tools, plus **Nearest canal distance** from the last
  placed point.

How the arch is found (deterministic, no AI): it uses the teeth labels of the chosen jaw
(or the jaw bone if the arch has no teeth, or, with no segmentation, the densest 0.2% of
the scan). From a point inside the U it takes the median distance to that tissue every
2 degrees, smooths it with fixed windows and trims the ends to the last tooth.
Code: `ImplantPlannerLib/arch.py`, `reformat.py`, `measure.py`.

## Install (Windows, macOS or Linux)

1. Install **3D Slicer 5.8 or newer** from <https://download.slicer.org>.
2. In Slicer, open **View > Extensions Manager**, install **DentalSegmentator**
   (it brings **NNUNet** with it), and restart Slicer.
3. Download this repository (green **Code** button > **Download ZIP**) and unzip it.
4. In Slicer, open **Edit > Application Settings > Modules**, add the unzipped
   `ImplantPlanner` folder under **Additional module paths**, and restart Slicer.
5. Open the module from **Modules > Dental > Implant Planner**.

The first run downloads the AI model weights (internet needed once). Without an NVIDIA GPU
the segmentation runs on the CPU and can take up to an hour; Apple Silicon Macs can try `mps`.

## Tests

The input and segmentation checks run without Slicer:

```
pip install -r requirements-dev.txt
python -m pytest -q tests
```

They run on Windows, macOS and Linux in GitHub Actions on every push. The viewer tests use
synthetic phantoms with a known arch and canal; four more run on the public 3D Slicer
"PreDentalSurgery" CBCT with its DentalSegmentator labels when
`IMPLANT_TEST_DATA` points at a folder holding `pre_cbct.nii.gz` and `pre_labels.nii.gz`
(they are skipped otherwise).

## Roadmap

1. Importer, checks, automatic segmentation and free STL export (this stage)
2. Panoramic view and intraoral scan to CBCT alignment
3. Missing-tooth sites and bone measurements
4. Rule-based implant planning with the Neodent GM Helix library, safety checks and PDF report

See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for the licences of the components used.

## Intraoral scan to CBCT alignment and 2D X-rays (stage 2 part)

**Scan alignment** (`ImplantPlannerLib/registration.py`, Slicer glue in `registration_slicer.py`):
the STL is aligned to the exposed tooth surface of the CBCT segmentation (tooth voxel faces
touching background; roots in bone are ignored). A fixed list of 28 starting poses (principal
axes, 4 sign choices, plus or minus 20 degrees about each axis) is refined with trimmed ICP, so
the same files always give the same transform. The result is **refused** (ERROR, no aligned STL
written) when the fit error is above 0.5 mm RMS, under 25 % of the scan matches, the scan covers
under 50 % of the CBCT crown surface, or two different poses fit almost equally well. Outputs go
to `output/registration/`: the report (JSON and text, with the 4x4 matrix) and, if accepted, the
scan moved into CBCT LPS coordinates.

Tested on the 3D Slicer "PreDentalSurgery" sample CBCT (0.5 mm) with its DentalSegmentator labels:
a simulated scan (smooth surface of the segmented crowns, plus a fake gum strip, 0.05 mm noise,
moved by a known transform including 180 degree flips) is recovered with every point within
0.04 mm of its true position, both jaws. An upper scan against the lower jaw is refused.
**Limits:** no real paired intraoral scan + CBCT was available (public dental datasets are not
reachable from the build machine), so real-scan accuracy is untested. A half-arch (quadrant)
scan is currently refused as "low coverage" rather than aligned. Heavy metal artefacts will
degrade the CBCT tooth surface.

**2D X-rays** (`ImplantPlannerLib/xray_import.py`, display in `xray_display.py`): DICOM and
PNG/JPEG/TIFF periapicals and panoramics are loaded as greyscale (MONOCHROME1 inverted). The
pixel size comes from DICOM `PixelSpacing`, or `ImagerPixelSpacing` corrected by the stated
magnification; otherwise measuring is disabled until you calibrate by marking two points of a
known length (for example a known implant). Calibration is refused for points under 20 px apart
or an implausible pixel size; panoramics warn that magnification varies across the image. The
X-ray is shown in its own view beside the CBCT's three slice views. Tested on synthetic DICOM
and image files and on public computed-radiography images shipped with pydicom; the Slicer
display has not been run yet.
