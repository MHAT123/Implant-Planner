# Implant Planner

A personal CBCT viewer and implant planner built on [3D Slicer](https://www.slicer.org).
Not a medical device and not CE-marked: every result must be reviewed by the clinician,
and surgical plans should be cross-checked in cleared planning software.

## Quick start: one click from scan to guide

1. Install once: download this repository, then run `python install.py` (Windows, macOS or Linux,
   Python 3.10+). It sets up the planner and the AI, downloads the model, puts an
   **Implant Planner** launcher on the Desktop and, if 3D Slicer is installed, adds the module to it.
2. Put the case in one folder: the CBCT DICOM files (any sub-folder), and optionally the intraoral
   scans (STL; "upper"/"lower" in the file name helps, otherwise the jaw is found by fitting) and an X-ray.
3. Double-click **Implant Planner** and choose the folder (on Windows you can drop the folder onto it).
   Or in Slicer: **Modules > Dental > Implant Planner > Open clinical workspace**, drop the case folder
   onto the case list and press **Run automatic plan**. Every case is saved and can be reopened, adjusted
   and exported later (see [Cases](#cases-import-saved-library-export)).

You get, in the case's `plan` folder in the case library (`<case folder> plan` next to the case with
`tools/run_pipeline.py` or `--in-place`): the input checks, the segmentation and 3D models,
the scan aligned to the CBCT, the implant sites, the Neodent GM Helix plan with every margin, a
surgical guide per jaw (when a scan of that jaw is given), and **REPORT.html**, a one-page summary
that says in plain words what is ready and what to check. Command line, same result:

```
python tools/run_pipeline.py "D:\Scans\Patient 12"
```

- **Re-runs are fast**: the AI segmentation (minutes on a GPU, up to an hour on CPU) is cached by the
  fingerprints of the scan, the model and the settings, so a re-run of the same scan takes about 40 s.
  A changed scan or model is always segmented again; `--no-cache` forces it.
- **Implant sites**: missing teeth are found automatically and the proposed sites are planned. To
  change the choice, press **Choose sites** in the workspace (tooth chart, tap to add or remove, then
  Confirm; the plan is made again in seconds) or use `--only-sites 36,46`. A site can also be typed as
  `--site FDI:x,y,z` (DICOM mm, any point over the gap) or with **Add at crosshair**; it replaces a
  detected site with the same number.
- **CBCT only (no intraoral scan)**: the plan and report are made as usual, and the report's top line
  says **NO LOWER GUIDE** (or upper) so a missing guide is never silent. Tick **CBCT-only guide when a
  jaw has no scan** in the workspace, or pass `--cbct-guide`, to build the guide on the CBCT tooth
  surface instead. It is **lower precision**: the fit depends on the voxel size and metal artefacts,
  and the gum over the gap is assumed (bone + 4 mm), not seen. The STL is named
  `surgical_guide_CBCT-only_LOWER-PRECISION.stl`, and the guide report and REPORT.html carry a
  LOWER PRECISION banner. Check its fit on a printed model or in the mouth before surgery.
- **Progress and stopping**: each step is shown as it runs; Stop ends the run cleanly and the report
  says what was finished. Problems are explained in plain words; technical detail goes to
  `run_debug.log`.
- **Deterministic**: the same input gives byte-identical output folders (tested). `--device cpu`
  gives the same AI result on every computer; a GPU (the default when present) is faster.

## Cases: import, saved library, export

Every case is saved on this computer, in one folder per case (default `~/.implant-planner/cases`;
**Change folder** on the case list moves new cases to, say, a backed-up practice drive). Nothing is
uploaded anywhere. In the clinical workspace:

- **New case**: drop the CBCT folder or the scanner's `.zip` onto the case list, with any STL scans
  (full arch or quadrant/sextant parts) and an X-ray, or use **Choose folder** / **Choose files**.
  Everything is sorted out automatically and *copied* into the case, so the case still opens after
  the CD or USB stick is gone. A DICOM series spread over several folders is gathered back into one;
  loose DICOM files, NIfTI/NRRD volumes and an existing segmentation are understood too. The patient's
  initials, practice ID and scan date are read from the DICOM header (rename the case any time).
- **Add to a case**: drop more files onto an open case (a second partial scan, an X-ray), or use
  **Add files**; **Remove** takes one out. A new CBCT clears the sites and changes made on the old one.
- **Reopen**: double-click a case in the list. It opens on the step where you left it; a planned case
  loads its plan again in seconds (the segmentation is reused) with **your manual implant changes put
  back** and re-measured. **Reset to automatic** drops a change.
- **Export** (Guide step): one folder named after the case, plus a `.zip` of it to send to the lab:
  `REPORT.html` (+ PDF in Slicer), `plan/` (plan JSON, one STL per implant, safety report),
  `guide/<jaw>/surgical_guide.stl`, `models/` and `scans/` (anatomy and aligned scans), and
  `MANIFEST.txt` with the SHA-256 of every file. Everything is the plan *as shown*, manual changes
  included; all STL files are in the CBCT's DICOM coordinates. Same plan, byte-identical export.

The Desktop launcher puts a dropped folder into the same library and runs the automatic plan, so the
case is waiting in the case list when Slicer opens (`--in-place` keeps the old `<folder> plan` output).
From the command line: `python tools/cases.py list`, `python tools/cases.py new <folder or files>`,
`python tools/cases.py export IP-0007 <destination>`.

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

## Surgical guide (tooth-supported)

`ImplantPlanner/ImplantPlannerLib/guide.py` designs a tooth-supported guide from an intraoral
scan (STL, in the same LPS mm frame as the CBCT) and a guide plan JSON:

```
cd ImplantPlanner
python -m ImplantPlannerLib.guide scan.stl plan.json out/
```

It writes `out/surgical_guide.stl` (closed, consistently wound binary STL) and
`out/guide_report.txt` / `.json` (sleeves, H9/H11 offset per implant, checks, findings,
SHA-256 of inputs and output). The plan JSON format is documented on `GuidePlan` in
`guide.py`; implants use `PlannedImplant` from `models.py`.

How it works: undercuts are blocked out along the path of insertion, the guide is a shell
`intaglio_offset_mm` (0.10) to `+ shell_thickness_mm` (2.5) away from the teeth, covering the
top `cover_depth_mm` (5) of the crowns, with a sleeve housing and bore per implant and
inspection windows over cusp tips. All settings are in
[`Resources/guide_sleeves.json`](ImplantPlanner/Resources/guide_sleeves.json).

Sleeves: Neodent GM NGS narrow (125.135), regular (125.136) and wide (125.137), 4 mm high,
H9 or H11 (sleeve top 9 or 11 mm above the implant platform). The lowest offset whose sleeve
clears the teeth and gum is chosen. The regular sleeve's body
diameter (5.1 mm) comes from the Neodent GM guided manual (the older US manual says 5.0 mm,
the shop page an impossible 6.9 mm), so check the fit on the first printed guide.

Test on the public scan: `python scripts/make_guide_test_case.py Example_02.stl face_labels.npy case/`
(scan from github.com/Tai-Hsien/Mesh_Labeler), then `IMPLANT_GUIDE_CASE=case python -m pytest tests/test_guide.py`.

## Missing-tooth sites (automatic)

`ImplantPlannerLib/site_detection.py` finds the implant sites by itself from the stage 1
segmentation; nobody types tooth numbers or clicks points.

```python
from ImplantPlannerLib.site_detection import detect_dentition, detect_sites, SiteSelection
sites = detect_sites(labels, geometry, image)        # list[ToothSite] for placement.plan_all
dent = detect_dentition(labels, geometry, image)     # every tooth, gap and candidate, with reasons
sel = SiteSelection(dent); sel.toggle(35); sites = sel.confirm()   # the dentist's override
```

For each jaw it:

1. fits a smooth arch through the teeth (polar 4th-degree polynomial, so it bridges gaps);
2. finds the bone crest along the arch and splits the teeth into individual teeth where
   the tooth profile at crest level (1.5 mm below to 1 mm above the crest) dips between
   neighbours (interdental bone);
3. numbers them FDI by matching tooth widths, gaps and the midline to the 16 positions
   of the jaw (dynamic programming, fixed costs, no randomness);
4. measures each gap (length along the arch at crown level, crown-to-crown and root-to-root
   3D distance) and puts a site at each missing position, plus free-end sites behind
   the last tooth;
5. builds a `ToothSite` per site: crest point, ridge-following implant axis (from the
   bone cross-section, tilt up to 25 degrees), buccal direction, bone width 2/4/6 mm
   below the crest, usable height to the canal or bone edge, relative density.

Selection rules (each overridable): no third molars; no gap under 6.5 mm (narrowest
GM Helix 3.5 mm + 1.5 mm to each root); spans of three or more get implants at both
ends and pontics between; free-end first molars yes, free-end second molars only
against an opposing second molar.

In the workspace, `ui/site_picker.py` shows the tooth chart and the candidate list; tap a
tooth or a row to switch a site on or off, then **Confirm sites**.

Run it on a label map: `python tools/detect_sites.py labels.nii.gz out/ [--cbct cbct.nii.gz]`
(writes `dentition.json`, `sites_report.txt` and `sites_overview.png`). `--extract 36,46`
removes those teeth first as a healed extraction, for validation on fully dentate scans.

What is tested: synthetic arches (both jaws, single gaps, a three-tooth span, free-end,
narrow incisor gap, edentulous jaw) and, on the public PreDentalSurgery scan, the full
lower arch (31-37, 41-47) and seven simulated-extraction cases, where every remaining tooth
keeps its number and the removed teeth are found. The upper molar boundaries of that scan
could not be checked against a ground truth (an impacted third molar overlaps them).
Real partially edentulous scans have not been tested yet.

## Roadmap

1. Importer, checks, automatic segmentation and free STL export (this stage)
2. Panoramic view and intraoral scan to CBCT alignment
3. Missing-tooth sites and bone measurements
4. Rule-based implant planning with the Neodent GM Helix library, safety checks and PDF report

See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for the licences of the components used.

## Intraoral scan to CBCT alignment and 2D X-rays (stage 2 part)

**Scan alignment** (`ImplantPlannerLib/registration.py`, Slicer glue in `registration_slicer.py`):
the STL is aligned to the exposed tooth surface of the CBCT segmentation (tooth voxel faces
touching background; roots in bone are ignored). **Full-arch and partial scans** (half arch,
quadrant, sextant, a few teeth) are both accepted, and several scans per jaw can be given: each
is aligned on its own and the aligned scans of a jaw are merged for the guide.

The search runs in fixed stages, each with a fixed list of starting poses refined by trimmed ICP,
so the same files always give the same transform:
1. whole arch: principal axes of scan and dentition, 4 sign choices, plus or minus 20 degrees;
2. if that does not give a good full-arch fit: the scan's biting direction (its mean surface
   normal) matched to the CBCT's (superior for lower teeth, inferior for upper), 12 turns about
   it, at anchor points every 8 mm along the CBCT teeth (then with the normals reversed, if needed);
3. if still no good fit: local principal axes at anchor points every 5 mm.

The result is **refused** (ERROR, no aligned STL written) when the fit error is above 0.5 mm
RMS (0.4 mm for a partial scan), under 25 % of the scan matches the teeth, two clearly different
positions fit almost equally well, or: for a full-arch scan, it covers under 50 % of the CBCT
crown surface; for a partial scan, where it sits it covers under 65 % of the CBCT tooth surface,
or it matches under 150 mm2 of tooth (about two teeth). The report names the region covered,
for example "lower left (Q3)". Outputs go to `output/registration/`: one report per scan (JSON
and text, with the 4x4 matrix), each accepted scan in CBCT LPS coordinates, and
`<jaw>_scan_aligned_LPS.stl`, the merged scan the guide uses.

**Guide with partial scans:** an implant gets a sleeve only when the scan reaches its site:
scan surface (gum) within 3 mm of the implant axis, or scan on opposite sides of it (no
scan-free arc over 200 degrees within 12 mm, nearest scan within 8 mm). Otherwise the run
names the site and asks for a scan that covers it and the teeth beside it.

Tested on the 3D Slicer "PreDentalSurgery" sample CBCT (0.5 mm) with its DentalSegmentator labels:
- simulated full-arch scans (smooth crown surface, fake gum strip, 0.05 mm noise, known transform
  including 180 degree flips): every point within 0.04 mm of its true position, both jaws;
- 10 partial cuts of those scans (right/left half, anterior sextant, posterior 30 % and 20 %,
  both jaws): all aligned, every point within 0.08 mm; one-tooth slivers are refused or aligned
  correctly, never silently wrong;
- wrong jaw (full or half arch): refused in all 4 tests;
- one-click run with the demo case's lower scan cut into two quadrant files: both aligned as
  partial (Q3 and Q4), merged, and the guide gets sleeves for 36 and 46; with only the Q3 file,
  the guide gets the 36 sleeve and names 46 as outside the scan.

**Limits:** no real paired intraoral scan and CBCT was available, so real-scan accuracy is
untested. A partial scan takes about 25 s to align (a full arch about 10 s). Heavy metal
artefacts will degrade the CBCT tooth surface.

**2D X-rays** (`ImplantPlannerLib/xray_import.py`, display in `xray_display.py`): DICOM and
PNG/JPEG/TIFF periapicals and panoramics are loaded as greyscale (MONOCHROME1 inverted). The
pixel size comes from DICOM `PixelSpacing`, or `ImagerPixelSpacing` corrected by the stated
magnification; otherwise measuring is disabled until you calibrate by marking two points of a
known length (for example a known implant). Calibration is refused for points under 20 px apart
or an implausible pixel size; panoramics warn that magnification varies across the image. The
X-ray is shown in its own view beside the CBCT's three slice views. Tested on synthetic DICOM
and image files and on public computed-radiography images shipped with pydicom; the Slicer
display has not been run yet.
