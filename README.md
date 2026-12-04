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

They run on Windows, macOS and Linux in GitHub Actions on every push.

## Roadmap

1. Importer, checks, automatic segmentation and free STL export (this stage)
2. Panoramic view and intraoral scan to CBCT alignment
3. Missing-tooth sites and bone measurements
4. Rule-based implant planning with the Neodent GM Helix library, safety checks and PDF report

See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for the licences of the components used.
