# Browser planner

The planner in a web browser: open a case, adjust implants, keep your work between visits and
export the plan. Patient data stays on the computer: scans are read inside the browser and cases
are kept in the browser's own storage (IndexedDB) on that computer.

## Start it

    python tools/web_planner.py

opens http://127.0.0.1:8765. Served this way, a scan you drop on the page can also be **planned
automatically on this computer** (segmentation, sites, implants, guide; the same one-click run as
`tools/run_pipeline.py`, so the AI model must be installed with `python install.py`). The server
listens on 127.0.0.1 only. The page also works from any static web server, without automatic planning.

## What you can open

| You drop | What happens | What is measured as you adjust |
|---|---|---|
| `.ipcase` from the desktop planner (`python tools/export_web_case.py "<case> plan"`, or automatic planning above) | Opens with the automatic plan, segmentation surfaces, aligned intraoral scan and guide | Canal, roots, bone wall, bone below apex, implant to implant: the planner's own distance maps, sampled exactly as the planner does (equal to the planner's engine to 1e-13 mm on 320 test values, never larger) |
| A CBCT: DICOM folder (uncompressed), `.nii`, `.nii.gz`, `.nrrd` | You choose the jaw, tap the arch line on the axial view, trace the canal on the panoramic, add implants by tooth number | The traced canal (taken as 2.5 mm wide) and implant to implant. Bone and roots are not segmented in the browser, and the page says so for every implant |
| `.stl` intraoral scans | Stored with the case; shown as an outline on the cross-section and axial views and in 3D once aligned | |

Readers: DICOM (explicit and implicit VR little endian, deflated, big endian; single- and multi-frame;
compressed transfer syntaxes are refused with a message), NIfTI-1 (sform/qform), NRRD (raw/gzip, attached
data). On the test scans they read voxel-identical to SimpleITK (`web/tests/readers.test.mjs`).

## Saved between visits

Every change (implant positions, sizes, added or removed implants, arch, canal tracing, notes, contrast)
is saved as you make it. The page asks the browser to keep the storage persistent. Clearing the
browser's site data deletes the cases, so use **Back up** (one `.ipcase` with the scan and every
adjustment) for anything you need to keep or move to another computer.

## Export

* **Adjusted plan** (`plan_<jaw>.json`): the desktop planner's guide-plan format. Make the guide with
  `python tools/make_guide.py "<case> plan/registration/<scan>_aligned_LPS.stl" plan_lower.json out`.
* **Implants as STL**: every implant in the scan's coordinates (LPS mm), same mesh as the desktop planner.
* **Printable report** (HTML): implants, clearances, a cross-section of each implant, positions.
* **Backup** (`.ipcase`).

## Tests

    python -m pytest tests/test_webcase.py
    node web/tests/readers.test.mjs REF.json FILES...          # REF from web/tests/reference.py
    python tools/web_planner.py --no-browser --sample CASE.ipcase &
    python web/tests/make_taps.py LABELS.nii.gz /tmp/arch.json /tmp/canal.json
    ARCH_FROM=/tmp/arch.json CANAL_FROM=/tmp/canal.json node web/tests/e2e.js http://127.0.0.1:8765/ VERIFY.json CBCT.nii.gz

`VERIFY.json` comes from `tools/export_web_case.py ... --verify VERIFY.json`. With the server started with
`IMPLANT_PLANNER_WEB_ASSUME_AI=1` and `AUTO_FILES=cbct,labels,stl`, e2e.js also runs automatic planning
through the local server (the label map stands in for the AI).
