# Clinical workspace: design

One panel that walks a case through the clinician's day:

**Cases → Import → Plan review → Adjust → Guide**

Open it with **Open clinical workspace** at the top of the Implant Planner module. Slicer's
generic chrome (toolbars, menu, status bar, Python console, data probe, logo, module help) is
hidden and a dental view layout is shown: panoramic across the top, cross-section, axial and 3D
below. **Exit** in the header puts every piece of Slicer back exactly as it was.

## Cases

The first step is the **case library**: a drop zone for a new case (CBCT folder, scanner `.zip`,
STL scans, X-ray; **Choose folder** is the one primary action), a search box (reference, initials
or patient ID), the saved cases with their scan date, sites and plan status, and below them **Open**,
**Rename**, **Show files** and **Delete** for the selected case. The last line says where the cases
are stored on this computer, with **Change folder**. Every change (inputs, sites, step, manual
implant changes, export) is saved at once; there is no Save button. Dropping files onto any other
step adds them to the open case. See `ImplantPlannerLib/caselib.py`.

## Visual rules

- **Dark operatory palette.** Cool graphite surfaces (`#0F1113` to `#252A2F`), no gradients, no
  glow, no shadows, no emoji. Colour is reserved for meaning.
- **One accent** (`#5AA9C8`, muted surgical blue) for the current step and the one primary
  action on each screen.
- **Status is never colour alone.** Every clearance has a colour, a shape and a word:

  | Status | Colour | Shape | Word | Rule |
  |---|---|---|---|---|
  | Clear | `#3DBE8B` | circle | Clear | at least minimum + 1.0 mm |
  | Close | `#E3A53C` | triangle | Close | minimum to minimum + 1.0 mm |
  | Too close | `#E5484D` | square | Too close | below the minimum |
  | Not measured | `#6E7781` | ring | Not measured | no value |

  Minimums come from `Resources/safety_margins.json` (canal 2.0, root 1.5, between implants
  3.0, buccal and lingual bone 1.0 mm). Values are rounded to 0.1 mm *before* classifying, so
  the colour always agrees with the number on screen.
- **Anatomy colours** match stage 1's segmentation, except the mandibular canal, which is
  yellow `#F2C14E` (the convention in most planners) so it never reads as a red warning.
- **Dental conventions.** FDI numbering throughout. The tooth chart is drawn as you face the
  patient (quadrants 1 and 4 on the screen's left, marked R). Movements are named mesial,
  distal, buccal, lingual, depth and tilt, not x/y/z. Implants read `Ø4.3 × 10 mm`.
- **Measurements** always carry the unit and one decimal.
- **Export is blocked** while any site is "Too close", and needs the sign-off box
  "I have checked every site on the cross-sections". The export itself also refuses to design a
  guide while any site is below a minimum.

## For the other modules: hooks

The workspace never imports the planning code and never invents numbers. Modules register
providers in `ImplantPlannerLib/ui/hooks.py`; a missing provider shows a plain "not installed
yet" state. See the table at the top of that file. In short:

```python
from ImplantPlannerLib.ui.hooks import HOOKS
HOOKS.provide("plan", lambda case: planner.plan(case))            # list[PlannedImplant]
HOOKS.provide("implant_library", lambda: NEODENT_GM_HELIX)         # list[ImplantSpec]
HOOKS.provide("adjust", lambda case, fdi, move: planner.adjust(case, fdi, move))
HOOKS.provide("guide_export", lambda case, plan, out: guide.export(case, plan, out))
HOOKS.provide("focus_site", lambda case, fdi: viewer.focus(fdi))    # moves PAN / X views
HOOKS.panel("adjust", lambda parent: MyAdjustWidget(parent))        # replace a whole step
HOOKS.on("site-selected", lambda fdi: ...)
```

Clearance keys in `PlannedImplant.clearances_mm` that the UI understands:
`"mandibular canal"`, `"adjacent root"`, `"adjacent implant"`, `"buccal bone"`, `"lingual bone"`.

## Screenshots: what is real

The case list is drawn from a throw-away case library holding the demo cases; the storage folder
shown on it is the default location on Windows.

`tools/render_ui_screenshots.py` runs the **real workspace widget code** offscreen through
PySide6 (a small shim stands in for Slicer's `qt` module). It was **not** rendered inside
Slicer. The right-hand views are a stand-in for the Slicer layout: static images rendered by
`tools/viewport_images/render_viewports.py` from the real Slicer sample dental CBCT and its
DentalSegmentator labels. The plan values (sites 25, 36, 46 and their clearances) are **demo
data**, except the 5.9 mm canal distance at 36, which was measured on that scan for the drawn
implant. That patient has all teeth, so the implant at 36 is drawn over an existing molar; the
views do not follow the selected site.
