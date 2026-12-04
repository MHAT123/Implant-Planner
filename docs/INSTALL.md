# Installing and checking the Implant Planner on your computer

**Fastest:** install Python 3.10+ (<https://www.python.org/downloads/>, on Windows tick
"Add python.exe to PATH"), download this repository, open a terminal in it and run

```
python install.py
```

It installs everything (planner, AI runtime with the NVIDIA build when a GPU is present, the AI
model), adds an **Implant Planner** launcher to the Desktop, sets up 3D Slicer if it is installed,
and finishes with a self-check. Run it again at any time; finished steps are skipped. Options:
`--no-ai`, `--cpu`, `--no-slicer`, `--slicer PATH`. The manual steps below do the same by hand.

Two ways to use it. Most people only need part A.

## A. The planner inside 3D Slicer (point and click)

1. Install **3D Slicer 5.8 or newer** from <https://download.slicer.org> (Windows: run the installer;
   macOS: drag Slicer into Applications, then right-click > Open the first time).
2. Start Slicer, open **View > Extensions Manager**, search for **DentalSegmentator**, click
   **Install** (it also installs NNUNet), then **Restart**.
3. Download the planner: on GitHub, green **Code** button > **Download ZIP**, and unzip it somewhere
   permanent (for example `Documents\ImplantPlanner`).
4. In Slicer, **Edit > Application Settings > Modules > Additional module paths > Add**, pick the
   unzipped `ImplantPlanner` folder (the one with `ImplantPlanner.py` in it), click **OK** and restart.
5. Open **Modules > Dental > Implant Planner**, choose the CBCT DICOM folder and an output folder,
   and press **Run**.

The first run downloads the AI weights once (about 230 MB). With an NVIDIA graphics card the
segmentation takes about a minute; on CPU only it takes 15 to 60 minutes.

## B. The command-line runner (batch runs, checking results, no Slicer window)

You need Python 3.10 or newer (<https://www.python.org/downloads/>; on Windows tick
"Add python.exe to PATH").

```
cd path\to\implant-planner
python -m venv .venv
.venv\Scripts\activate            (macOS/Linux: source .venv/bin/activate)
pip install -r requirements-dev.txt
```

Check that everything works (takes under a minute; downloads a 60 MB public CBCT once):

```
python tools/fetch_datasets.py slicer-cbct-dental-surgery
python -m pytest -q tests
```

All tests should pass. Then, on your own scan:

```
python tools/run_pipeline.py --cbct "D:\Scans\Patient1\DICOM" --labels seg.nii.gz -o out
```

To let the runner segment the scan itself, install the AI runtime and weights once:

```
pip install torch nnunetv2
curl -L -o weights.zip https://github.com/gaudot/SlicerDentalSegmentator/releases/download/v1.0.0-alpha/Dataset111_453CT_v100.zip
(unzip weights.zip into a folder called model)
python tools/run_pipeline.py --cbct "D:\Scans\Patient1\DICOM" --nnunet-model model -o out
```

To plan implants automatically, add one `--site` per gap: the FDI tooth number and any point over
the gap in DICOM patient millimetres (Slicer shows RAS; flip the sign of the first two numbers):

```
python tools/run_pipeline.py --cbct scan --labels seg.nii.gz -o out --site 36:113,72.5,43.5 --site 46:68.5,70.5,43.5
```

This writes `out/plan/` with the Neodent GM Helix plan (`plan_lower.json`, ready for the surgical guide
step), one STL per implant and `safety_report.txt` with every margin.

Add `--device cuda` with an NVIDIA card (`--device mps` on Apple Silicon).

### Checking it is deterministic

```
python tools/evaluate.py determinism -- --cbct "D:\Scans\Patient1\DICOM" --nnunet-model model
```

runs the whole pipeline twice and prints `"identical": true` when every output file (segmentation,
STL models, report) matches byte for byte. A GPU can introduce tiny differences between runs; use the
CPU when you need a bit-for-bit repeatable result.

### Checking accuracy against expert annotations

Public CBCTs with expert canal annotations (ToothFairy2) need a free registration. See
[DATASETS.md](DATASETS.md), then:

```
python tools/fetch_datasets.py toothfairy2           (prints the download steps)
python tools/evaluate.py dataset data/toothfairy2/cases.json --max-cases 10 --json results.json -- --nnunet-model model
```

This gives Dice, HD95 and average surface distance (mm) per structure and per case.

## Output folder

- `segmentation.nrrd`: label map on the CBCT grid (1 maxilla, 2 mandible, 3 upper teeth, 4 lower teeth, 5 canal)
- `models/*.stl`: one model per structure, in DICOM patient millimetres, opens in any STL viewer or CAD
- `run_report.txt` / `run_report.json`: every check and finding, with SHA-256 fingerprints

Not a medical device. Review every result and cross-check surgical plans in cleared planning software.
