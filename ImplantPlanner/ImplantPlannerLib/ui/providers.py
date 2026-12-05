"""Connects the clinical workspace to the real planning modules.

``install()`` registers every workspace provider (see hooks.py) backed by the one-click
pipeline (headless.run): the same code, settings and outputs as the command line, so
the Run button and ``tools/run_pipeline.py`` give the same plan for the same case.

Nothing here imports Slicer or Qt; the Slicer-only parts (loading results into the
scene, moving the views) live in scene.py and are used only when Slicer is running.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Callable

from .hooks import HOOKS, Hooks

# Pipeline step -> row of the Import panel's "automatic steps" list.
PANEL_STEP = {"check": "check", "segment": "segment", "export": "segment", "align": "register",
              "sites": "plan", "plan": "plan", "guide": "guide", "report": "guide"}
# Pipeline progress state -> status colour of the workspace.
PANEL_STATUS = {"done": "safe", "warning": "caution", "failed": "violation", "skipped": "unmeasured"}


def _in_slicer() -> bool:
    return "slicer" in sys.modules and hasattr(sys.modules["slicer"], "app")


class WorkspaceBackend:
    """Holds the latest run per case and answers the workspace's provider calls."""

    def __init__(self, runner: Callable | None = None, model_finder: Callable | None = None,
                 cache_dir: str | None = None, auto_download: bool = True):
        from ..headless import run

        self.runner = runner or run
        self.model_finder = model_finder
        self.cache_dir = cache_dir
        self.auto_download = auto_download
        self.runs: dict[str, object] = {}  # case_id -> HeadlessResult
        self.verdicts: dict[str, dict] = {}
        self.current: dict[str, list] = {}  # case_id -> plan as shown (with manual changes)
        self.active_case: str | None = None
        self._fields: dict[tuple, object] = {}

    # ------------------------------------------------------------- inputs
    def inputs_for(self, case, log: Callable[[str], None] = print):
        from ..ai_model import download_model, find_model
        from ..casefiles import default_output_for, discover, guess_jaw, planner_home
        from ..friendly import PlannerError
        from ..headless import HeadlessInputs

        inp = dict(case.inputs)
        scans = list(inp.get("scans", []))
        if inp.get("folder"):
            found = discover(inp["folder"])
            for n in found.notes:
                log(f"Note: {n}")
            inp.setdefault("cbct", found.cbct)
            inp.setdefault("labels", found.labels)
            inp.setdefault("xray", found.xray)
            for s in found.scans:
                jaw = guess_jaw(s)
                if jaw and not inp.get(jaw):
                    inp[jaw] = s
                elif s not in scans and s not in (inp.get("upper"), inp.get("lower")):
                    scans.append(s)
        if not inp.get("cbct"):
            raise PlannerError("Choose the CBCT first: the DICOM folder, or a case folder that holds it.")
        model = ""
        if not inp.get("labels"):
            model = (self.model_finder or find_model)()
            if not model and self.auto_download:
                model = download_model(log)
        output = inp.get("output") or str(default_output_for(inp.get("folder") or inp["cbct"]))
        cache = self.cache_dir if self.cache_dir is not None else str(planner_home() / "cache")
        return HeadlessInputs(
            cbct=inp["cbct"], output_folder=output, labels=inp.get("labels", ""), nnunet_model=model,
            device=inp.get("device", "auto"), upper_stl=inp.get("upper", ""), lower_stl=inp.get("lower", ""),
            scans=scans, xray=inp.get("xray", ""), sites=list(inp.get("sites", [])), cache_dir=cache,
            selected_sites=inp.get("selected_sites"), cbct_guide=bool(inp.get("cbct_guide", False)),
        )

    # ------------------------------------------------------------- the run
    def run_case(self, case, progress: Callable[[dict], None] | None = None,
                 cancel: Callable[[], bool] | None = None, log: Callable[[str], None] | None = None) -> dict:
        from ..headless import report_verdict
        from . import theme as T

        log = log or (lambda _t: None)
        inputs = self.inputs_for(case, log)
        case.inputs["output"] = inputs.output_folder
        res = self.runner(inputs, log=log, progress=progress, cancel=cancel)
        self.runs[case.case_id] = res
        self.current[case.case_id] = list(res.plans)
        self._fields = {k: v for k, v in self._fields.items() if k[0] != case.case_id}
        kept = self.apply_saved_adjustments(case, log)
        out = Path(inputs.output_folder)
        report = json.loads((out / "run_report.json").read_text(encoding="utf-8"))
        verdict = report_verdict(report)
        verdict.update(report=str(out / "REPORT.html"), output=str(out), ok=res.ok, kept_adjustments=kept)
        self.verdicts[case.case_id] = verdict

        # case summary for the header and the case list
        cbct = next((c for c in report["checks"] if c["subject"].startswith("CBCT")), None)
        if cbct:
            f = cbct["facts"]
            sp = f.get("spacing_mm") or f.get("voxel_size_mm")
            size = f.get("size_xyz") or f.get("dimensions")
            if sp and size:
                case.scan = f"CBCT {min(sp):.2g} mm, {' x '.join(str(int(s)) for s in size)}"
        dent = getattr(res, "dentition", None)
        if dent is not None:
            case.missing_teeth = tuple(sorted(f for f, st in dent.chart_states().items() if st != "present"))
        else:
            case.missing_teeth = tuple(sorted(s.fdi for s in res.sites))
        case.sites = tuple(p.site_fdi for p in res.plans if p.status != "not-possible")
        margins = T.load_margins()
        statuses = [T.worst(c.status for c in T.clearances_for(p.clearances_mm, margins) if c.value_mm is not None)
                    for p in res.plans if p.clearances_mm]
        case.status = T.worst(statuses) if statuses else "unmeasured"
        case.stage = "review" if res.plans else "import"
        if _in_slicer() and res.labels is not None:
            try:
                from .scene import show_results

                show_results(res, inputs)
            except Exception as exc:  # display only; the run itself is complete
                log(f"(Could not show the result in the 3D views: {exc})")
        return verdict

    def apply_saved_adjustments(self, case, log: Callable[[str], None] = lambda _t: None) -> list[int]:
        """Put the dentist's saved manual changes (case.adjusted) back on the fresh automatic plan.

        Each adjusted implant keeps its saved position and size and is measured again on this
        run's segmentation with the same rules, so its clearances are always current. A site
        that is no longer planned (other sites chosen) drops its change, and says so."""
        from ..adjust import adjust_implant, implant_from_dict
        from .. import placement as P
        from .hooks import Adjustment

        saved = dict(getattr(case, "adjusted", {}) or {})
        res = self.runs.get(case.case_id)
        if not saved or res is None:
            return []
        plan = list(self.current.get(case.case_id) or res.plans)
        by_fdi = {p.site_fdi: p for p in plan}
        sites = {s.fdi: s for s in res.sites}
        kept, dropped = [], []
        for key in sorted(saved, key=int):
            fdi = int(key)
            if fdi not in by_fdi or fdi not in sites or by_fdi[fdi].status == "not-possible":
                dropped.append(fdi)
                continue
            by_fdi[fdi] = implant_from_dict(saved[key])
            kept.append(fdi)
        # Measure each kept implant against the final positions of all the others.
        for fdi in kept:
            others = [p for f, p in sorted(by_fdi.items()) if f != fdi and p.status != "not-possible"]
            fkey = (case.case_id, fdi)
            if fkey not in self._fields:
                self._fields[fkey] = P.build_fields(res.labels, res.geometry, sites[fdi])
            by_fdi[fdi] = adjust_implant(by_fdi[fdi], sites[fdi], Adjustment(), res.labels, res.geometry, others,
                                         fields=self._fields[fkey])
        self.current[case.case_id] = [by_fdi[p.site_fdi] for p in plan]
        for fdi in dropped:
            case.adjusted.pop(str(fdi), None)
            log(f"Your manual change at site {fdi} was not kept: that site is not in the plan any more.")
        if kept:
            log("Your manual changes were kept at site " + ", ".join(map(str, kept))
                + ". Use Reset to automatic to drop one.")
        return kept

    def has_result(self, case) -> bool:
        return getattr(case, "case_id", None) in self.runs

    def current_plan(self, case):
        """The plan as the dentist left it: automatic, with manual changes."""
        if case.case_id not in self.runs:
            return []
        return list(self.current.get(case.case_id) or self.runs[case.case_id].plans)

    def _result(self, case):
        res = self.runs.get(getattr(case, "case_id", None))
        if res is None:
            from ..friendly import PlannerError

            raise PlannerError("Run the automatic plan first.")
        return res

    # ------------------------------------------------------------- providers
    def import_checks(self, case) -> list[tuple[str, str, str]]:
        """Fast checks of each chosen input, shown on the Import step before the run."""
        from ..friendly import explain

        rows = []
        for key in ("cbct", "upper", "lower", "xray"):
            path = case.inputs.get(key)
            if not path:
                continue
            try:
                if key == "cbct":
                    from ..headless import is_volume_file

                    if is_volume_file(path):
                        rep = None
                    else:
                        from ..dicom_check import check_cbct_folder

                        rep = check_cbct_folder(path)
                elif key == "xray":
                    from ..xray_check import check_xray

                    rep = check_xray(path)
                else:
                    from ..stl_check import check_stl

                    rep = check_stl(path, label=f"{key.capitalize()} scan")
            except Exception as exc:
                rows.append((key, "violation", explain(exc, "checking this file")))
                continue
            if rep is None:
                rows.append((key, "safe", f"{Path(path).name} (volume file)"))
                continue
            errors = [f.message for f in rep.findings if f.level.value == "ERROR"]
            warns = [f.message for f in rep.findings if f.level.value == "WARNING"]
            status = "violation" if errors else ("caution" if warns else "safe")
            rows.append((key, status, (errors or warns or [Path(path).name + ": passed"])[0]))
        return rows

    def sites(self, case):
        return list(self._result(case).sites)

    def dentition(self, case):
        res = self.runs.get(getattr(case, "case_id", None))
        return getattr(res, "dentition", None)

    def plan(self, case):
        return list(self._result(case).plans) if case.case_id in self.runs else []

    def implant_library(self):
        from ..implant_library import load_library

        return load_library()

    def adjust(self, case, fdi, move):
        from ..adjust import adjust_implant
        from .. import placement as P

        res = self._result(case)
        plan = self.current.get(case.case_id) or res.plans
        imp = next(p for p in plan if p.site_fdi == fdi)
        site = next(s for s in res.sites if s.fdi == fdi)
        key = (case.case_id, fdi)
        if key not in self._fields:
            self._fields[key] = P.build_fields(res.labels, res.geometry, site)
        others = [p for p in plan if p.site_fdi != fdi and p.status != "not-possible"]
        return adjust_implant(imp, site, move, res.labels, res.geometry, others, fields=self._fields[key])

    def guide_export(self, case, plan, out_dir) -> dict:
        from .. import guide as G
        from .. import placement as P
        from ..friendly import PlannerError
        from .. import cbct_guide as CG
        from ..headless_stages import _plan_within_scan, cbct_guide_surface, jaw_of

        res = self._result(case)
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        files, lines, all_ok = [], [], True
        jaws = sorted({jaw_of(p.site_fdi) for p in plan if p.status != "not-possible"})
        if not jaws:
            raise PlannerError("There is no implant to guide.")
        cbct_ok = bool(case.inputs.get("cbct_guide", False))
        for jaw in jaws:
            cbct_only = jaw not in res.aligned_scans
            if cbct_only and not cbct_ok:
                lines.append(f"No {jaw} guide: add the {jaw} intraoral scan (STL) and run again, "
                             "or tick 'CBCT-only guide' (lower precision).")
                all_ok = False
                continue
            jaw_plan = [p for p in plan if jaw_of(p.site_fdi) == jaw]
            plan_path = out / f"plan_{jaw}.json"
            P.save_plan(plan_path, jaw_plan, jaw)
            files.append(str(plan_path))
            scan, settings = res.aligned_scans.get(jaw), None
            if cbct_only:
                scan, settings = cbct_guide_surface(res.labels, res.geometry, jaw, jaw_plan, out / jaw)
            # Same rule as the automatic run: a partial scan gets sleeves only where it reaches.
            guide_plan, outside = _plan_within_scan(G, scan, plan_path, out / jaw)
            for fdi, why in outside:
                lines.append(f"Site {fdi} is outside the {jaw} scan ({why}): no sleeve for it.")
                all_ok = False
            if guide_plan is None:
                lines.append(f"No {jaw} guide: the scan does not reach any planned implant.")
                continue
            rep = G.run(scan, guide_plan, out / jaw, settings)
            stl = "surgical_guide.stl"
            if cbct_only:
                rep = CG.mark_report(out / jaw, rep, res.geometry)
                stl = CG.STL_NAME
            files += [str(out / jaw / stl), str(out / jaw / "guide_report.txt")]
            ok = rep["ok_to_print"]
            all_ok &= ok
            kind = " (CBCT-only, LOWER PRECISION: check the fit)" if cbct_only else ""
            lines.append(f"{jaw.capitalize()} guide{kind}: {'OK to print' if ok else 'DO NOT PRINT, see guide_report.txt'}.")
        report = self.report_export(case, plan, out)
        files.append(report)
        return {"files": files, "ok": all_ok, "message": " ".join(lines)}

    def report_export(self, case, plan, out_dir) -> str:
        """REPORT.html for the plan as it is now (with any manual changes); a PDF too when Qt can print."""
        from ..placement import implant_to_dict
        from ..summary import build_html

        verdict = self.verdicts.get(case.case_id)
        if not verdict:
            self._result(case)
        report = json.loads((Path(verdict["output"]) / "run_report.json").read_text(encoding="utf-8"))
        stage = report.setdefault("stages", {}).setdefault("implant_planning", {"status": "ok", "result": {}})
        stage.setdefault("result", {})["implants"] = [json.loads(json.dumps(implant_to_dict(p), default=str)) for p in plan]
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        html_path = out / "REPORT.html"
        html_path.write_text(build_html(report), encoding="utf-8")
        pdf = _html_to_pdf(html_path)
        return str(pdf or html_path)

    def export_case(self, case, plan, dest, guide: bool = True, report: bool = True, models: bool = True,
                    make_zip: bool = True) -> dict:
        """Everything for the case as it is now (manual changes included) in one folder, plus a .zip.

        <dest>/<IP-0007 J.D.>/
            REPORT.html (+ .pdf)    one-page summary of the plan as shown
            plan/                   plan_<jaw>.json, implant_<fdi>.stl, safety_report.txt
            guide/<jaw>/            surgical_guide.stl (ready to print), guide_report.txt
            models/, scans/         jaw, teeth and canal STL; intraoral scans aligned to the CBCT
            MANIFEST.txt            every file with its SHA-256
        All STL files are in the CBCT's DICOM patient coordinates (LPS mm), so they line up in
        any other software. Same plan, same files (the .zip too)."""
        import shutil

        from .. import guide as G
        from .. import placement as P
        from ..caselib import deterministic_zip, export_name
        from ..friendly import PlannerError
        from ..headless import sha256_file
        from ..headless_stages import _plan_within_scan, jaw_of
        from ..implant_library import implant_mesh, place_mesh, write_stl
        from . import theme as T

        res = self._result(case)
        live = [p for p in plan if p.status != "not-possible"]
        if not live:
            raise PlannerError("There is no planned implant to export.")
        out = Path(dest) / export_name(case)
        if out.exists():
            if not (out / "MANIFEST.txt").exists():
                raise PlannerError(f"{out} already exists and was not made by the planner; choose another folder.")
            shutil.rmtree(out)
        out.mkdir(parents=True)
        lines, ok = [], True

        plan_dir = out / "plan"
        plan_dir.mkdir()
        jaws = sorted({jaw_of(p.site_fdi) for p in live})
        for jaw in jaws:
            P.save_plan(plan_dir / f"plan_{jaw}.json", [p for p in plan if jaw_of(p.site_fdi) == jaw], jaw)
        for p in live:
            v, f = implant_mesh(p.spec)
            write_stl(plan_dir / f"implant_{p.site_fdi}.stl", place_mesh(v, p.platform_lps, p.apex_lps), f,
                      f"implant {p.site_fdi}")
        (plan_dir / "safety_report.txt").write_text(P.safety_report(plan) + "\n", encoding="utf-8")

        if guide:
            from .. import cbct_guide as CG
            from ..headless_stages import cbct_guide_surface

            margins = T.load_margins()
            worst = T.worst([T.worst(c.status for c in T.clearances_for(p.clearances_mm, margins) if c.value_mm is not None)
                             for p in live if p.clearances_mm] or ["unmeasured"])
            if worst == "violation":
                lines.append("No guide: a site is below a minimum clearance. Adjust it first.")
                ok = False
            cbct_ok = bool(case.inputs.get("cbct_guide", False))
            for jaw in jaws if worst != "violation" else []:
                cbct_only = jaw not in res.aligned_scans
                if cbct_only and not cbct_ok:
                    lines.append(f"No {jaw} guide: add the {jaw} intraoral scan (STL) and run again, "
                                 "or tick 'CBCT-only guide' (lower precision).")
                    ok = False
                    continue
                gdir = out / "guide" / jaw
                jaw_plan = [p for p in plan if jaw_of(p.site_fdi) == jaw]
                scan, settings = res.aligned_scans.get(jaw), None
                if cbct_only:
                    scan, settings = cbct_guide_surface(res.labels, res.geometry, jaw, jaw_plan, gdir)
                guide_plan, outside = _plan_within_scan(G, scan, plan_dir / f"plan_{jaw}.json", gdir)
                for fdi, why in outside:
                    lines.append(f"Site {fdi} is outside the {jaw} scan ({why}): no sleeve for it.")
                    ok = False
                if guide_plan is None:
                    lines.append(f"No {jaw} guide: the scan does not reach any planned implant.")
                    continue
                rep = G.run(scan, guide_plan, gdir, settings)
                if cbct_only:
                    rep = CG.mark_report(gdir, rep, res.geometry)
                ok &= bool(rep["ok_to_print"])
                kind = " (CBCT-only, LOWER PRECISION: check the fit)" if cbct_only else ""
                lines.append(f"{jaw.capitalize()} guide{kind}: "
                             + ("OK to print." if rep["ok_to_print"] else "DO NOT PRINT, see guide_report.txt."))

        if report:
            self.report_export(case, plan, out)
        if models:
            run_out = Path(self.verdicts[case.case_id]["output"])
            if (run_out / "models").is_dir():
                shutil.copytree(run_out / "models", out / "models")
            for jaw, path in sorted(res.aligned_scans.items()):
                (out / "scans").mkdir(exist_ok=True)
                shutil.copy2(path, out / "scans" / f"{jaw}_scan_aligned_LPS.stl")

        files = sorted((p for p in out.rglob("*") if p.is_file()), key=lambda p: p.relative_to(out).as_posix())
        manifest = [f"Implant Planner export: {case.case_id}" + (f"  ({case.patient})" if case.patient else ""),
                    "Not a medical device: every result must be reviewed by the clinician.",
                    "All STL files are in the CBCT's DICOM patient coordinates (LPS, mm).",
                    "Sites: " + ", ".join(f"{p.site_fdi} {p.spec.system} {p.spec.diameter_mm:g} x {p.spec.length_mm:g} mm"
                                          + (" (adjusted)" if any(f.code == "MANUAL" for f in p.findings) else "")
                                          for p in live),
                    *lines, "", "SHA-256  file"]
        manifest += [f"{sha256_file(p)}  {p.relative_to(out).as_posix()}" for p in files]
        (out / "MANIFEST.txt").write_text("\n".join(manifest) + "\n", encoding="utf-8")
        result = {"folder": str(out), "files": [str(p) for p in files] + [str(out / "MANIFEST.txt")],
                  "ok": ok, "message": " ".join(lines)}
        if make_zip:
            result["zip"] = str(deterministic_zip(out, out.parent / f"{out.name}.zip"))
        return result

    def focus_site(self, case, fdi):
        if not _in_slicer():
            return
        res = self.runs.get(case.case_id)
        imp = next((p for p in (res.plans if res else []) if p.site_fdi == fdi), None)
        if imp is not None:
            from .scene import focus_point

            focus_point(imp.platform_lps)


def _html_to_pdf(html_path: Path) -> Path | None:
    """Print the report to PDF with Qt when it is available (inside Slicer); else None."""
    try:
        import qt

        doc = qt.QTextDocument()
        doc.setHtml(html_path.read_text(encoding="utf-8"))
        printer = qt.QPrinter(qt.QPrinter.HighResolution)
        printer.setOutputFormat(qt.QPrinter.PdfFormat)
        pdf = html_path.with_suffix(".pdf")
        printer.setOutputFileName(str(pdf))
        doc.print_(printer) if hasattr(doc, "print_") else doc.print(printer)
        return pdf if pdf.exists() else None
    except Exception:
        return None


def install(hooks: Hooks = HOOKS, backend: WorkspaceBackend | None = None) -> WorkspaceBackend:
    """Register the providers (once). Returns the backend."""
    backend = backend or WorkspaceBackend()
    table = {
        "run_case": backend.run_case,
        "import_checks": backend.import_checks,
        "sites": backend.sites,
        "dentition": backend.dentition,
        "plan": backend.plan,
        "implant_library": backend.implant_library,
        "adjust": backend.adjust,
        "guide_export": backend.guide_export,
        "report_export": backend.report_export,
        "focus_site": backend.focus_site,
        "has_result": backend.has_result,
        "current_plan": backend.current_plan,
        "export_case": backend.export_case,
    }
    for name, fn in table.items():
        if not hooks.has(name):
            hooks.provide(name, fn)

    def opened(case):
        backend.active_case = getattr(case, "case_id", None)

    def changed(plan):
        if backend.active_case is not None:
            backend.current[backend.active_case] = list(plan)

    hooks.on("case-opened", opened)
    hooks.on("plan-changed", changed)
    return backend

