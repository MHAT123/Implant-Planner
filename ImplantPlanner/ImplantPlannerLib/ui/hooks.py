"""Plug-in points between the clinical workspace and the planning modules.

The workspace owns the screens; the other modules own the work. A module
registers what it provides here and never imports the UI. Pure Python, so it
is testable without Slicer and deterministic: providers run in registration
order, events fire in subscription order, and registering the same name twice
is an error instead of a silent override.

Example (from the placement module)::

    from ImplantPlannerLib.ui.hooks import HOOKS
    HOOKS.provide("plan", lambda case: planner.plan(case))   # -> list[PlannedImplant]
    HOOKS.provide("implant_library", lambda: NEODENT_GM_HELIX)  # -> list[ImplantSpec]
    HOOKS.provide("adjust", lambda case, fdi, move: planner.adjust(case, fdi, move))

Provider names the workspace calls (all optional; a missing one shows a clear
"not available yet" state instead of a fake result):

=================  ===========================================  =========================
name               called as                                    returns
=================  ===========================================  =========================
run_case           fn(case, progress=cb, cancel=cb)             dict(state, headline, report, ok)
import_checks      fn(case)                                     list[(input, status, text)]
sites              fn(case)                                     list[ToothSite]
dentition          fn(case)                                     site_detection.Dentition or None
plan               fn(case)                                     list[PlannedImplant]
implant_library    fn()                                         list[ImplantSpec]
adjust             fn(case, fdi, Adjustment)                    PlannedImplant
guide_export       fn(case, plan, out_dir)                      list[str] or dict(files, ok, message)
report_export      fn(case, plan, out_dir)                      str (pdf or html path)
viewer_layout      fn(layout_manager)                           None (installs views)
focus_site         fn(case, fdi)                                None (moves the views)
has_result         fn(case)                                     bool (a run is loaded for it)
current_plan       fn(case)                                     list[PlannedImplant] with manual changes
export_case        fn(case, plan, dest, guide=, report=,        dict(folder, zip, files, ok, message)
                   models=, make_zip=)
=================  ===========================================  =========================

Step panels: ``HOOKS.panel("adjust", factory)`` replaces the built-in panel
for a step with the module's own widget (factory(parent) -> QWidget).

Events the workspace emits: ``case-opened``, ``step-changed``,
``site-selected``, ``plan-changed``, ``guide-exported``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

STEPS = ("cases", "import", "review", "adjust", "guide")
STEP_TITLES = {
    "cases": "Cases",
    "import": "Import",
    "review": "Plan review",
    "adjust": "Adjust",
    "guide": "Guide",
}
PROVIDERS = (
    "run_case", "import_checks", "sites", "dentition", "plan", "implant_library", "adjust",
    "guide_export", "report_export", "viewer_layout", "focus_site", "has_result", "current_plan", "export_case",
)
EVENTS = ("case-opened", "step-changed", "site-selected", "plan-changed", "guide-exported")


@dataclass(frozen=True)
class Adjustment:
    """One nudge from the Adjust panel, in the implant's own frame.

    mesial/buccal/depth in mm (depth positive = deeper, apical);
    tilt_md/tilt_bl in degrees about the platform centre.
    """

    mesial_mm: float = 0.0
    buccal_mm: float = 0.0
    depth_mm: float = 0.0
    tilt_md_deg: float = 0.0
    tilt_bl_deg: float = 0.0
    spec_reference: str = ""  # swap to this implant (library reference), "" = keep


class NotProvided(LookupError):
    pass


class Hooks:
    def __init__(self):
        self._providers: dict[str, Callable] = {}
        self._panels: dict[str, Callable] = {}
        self._listeners: dict[str, list[Callable]] = {e: [] for e in EVENTS}

    # providers ---------------------------------------------------------
    def provide(self, name: str, fn: Callable) -> None:
        if name not in PROVIDERS:
            raise ValueError(f"Unknown provider {name!r}. Known: {', '.join(PROVIDERS)}")
        if name in self._providers:
            raise ValueError(f"Provider {name!r} is already registered")
        self._providers[name] = fn

    def has(self, name: str) -> bool:
        return name in self._providers

    def call(self, name: str, *args, **kwargs) -> Any:
        if name not in self._providers:
            raise NotProvided(name)
        return self._providers[name](*args, **kwargs)

    # step panels ---------------------------------------------------------
    def panel(self, step: str, factory: Callable) -> None:
        if step not in STEPS:
            raise ValueError(f"Unknown step {step!r}. Known: {', '.join(STEPS)}")
        if step in self._panels:
            raise ValueError(f"A panel for {step!r} is already registered")
        self._panels[step] = factory

    def panel_for(self, step: str):
        return self._panels.get(step)

    # events ----------------------------------------------------------------
    def on(self, event: str, fn: Callable) -> None:
        if event not in EVENTS:
            raise ValueError(f"Unknown event {event!r}. Known: {', '.join(EVENTS)}")
        self._listeners[event].append(fn)

    def emit(self, event: str, payload: Any = None) -> None:
        if event not in EVENTS:
            raise ValueError(f"Unknown event {event!r}")
        for fn in list(self._listeners[event]):
            fn(payload)

    def reset(self) -> None:
        """For tests and module reload."""
        self.__init__()


HOOKS = Hooks()
