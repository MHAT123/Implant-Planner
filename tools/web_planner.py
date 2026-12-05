#!/usr/bin/env python3
"""The browser planner, served from this computer, with automatic planning.

  python tools/web_planner.py            then open http://127.0.0.1:8765 (opens by itself)

The page (web/) keeps its cases in the browser's storage on this computer. Because this
server runs the desktop planner, a scan dropped on the page can also be planned
automatically: the files are copied to ~/.implant-planner/web-runs/<run>/case, the
one-click pipeline runs on them (tools/run_pipeline.py), and the result comes back to the
page as a case file. Only 127.0.0.1 is served: nothing is reachable from other computers,
and nothing is sent anywhere.

Options: --port 8765, --no-browser, --sample FILE (case file offered as "Open the sample case").
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import threading
import time
import uuid
import webbrowser
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "web"
sys.path.insert(0, str(ROOT / "ImplantPlanner"))
sys.path.insert(0, str(ROOT / "tools"))

RUNS: dict[str, dict] = {}
LOCK = threading.Lock()
SAMPLE: Path | None = None


def runs_dir() -> Path:
    from ImplantPlannerLib.casefiles import planner_home

    d = planner_home() / "web-runs"
    d.mkdir(parents=True, exist_ok=True)
    return d


def ai_available() -> bool:
    if os.environ.get("IMPLANT_PLANNER_WEB_ASSUME_AI"):  # tests: label maps among the dropped files stand in for the AI
        return True
    try:
        from ImplantPlannerLib.ai_model import find_model, nnunet_installed

        return bool(find_model("")) and nnunet_installed()
    except Exception:
        return False


def safe_rel(path: str) -> Path | None:
    parts = [p for p in Path(path.replace("\\", "/")).parts if p not in ("", ".", "/")]
    if not parts or any(p == ".." or ":" in p for p in parts):
        return None
    return Path(*parts)


def plan_run(run_id: str) -> None:
    """Run the one-click pipeline on the uploaded files, then make the browser case files."""
    from ImplantPlannerLib.ai_model import find_model
    from ImplantPlannerLib.casefiles import discover, planner_home
    from ImplantPlannerLib.headless import HeadlessInputs, run

    import export_web_case

    r = RUNS[run_id]
    case, out = Path(r["folder"]) / "case", Path(r["folder"]) / "case plan"

    def progress(ev):
        with LOCK:
            r["fraction"] = 0.9 * ev["fraction"]
            if ev["state"] == "running":
                r["step"] = ev["title"]
            r["log"].append(f"{ev['state']}: {ev['title']} {ev.get('message') or ''}".strip())

    try:
        found = discover(case)
        if not found.cbct:
            raise RuntimeError("No CBCT among the files. " + " ".join(found.notes))
        model = "" if found.labels else find_model("")
        if not found.labels and not model:
            raise RuntimeError("The AI model is not installed on this computer. Run: python install.py")
        inputs = HeadlessInputs(cbct=found.cbct, output_folder=str(out), labels=found.labels or "", nnunet_model=model,
                                device="auto", scans=list(found.scans), xray=found.xray or "", export_stl=False,
                                cache_dir=str(planner_home() / "cache"))
        res = run(inputs, log=lambda t: None, progress=progress)
        if res.stopped:
            raise RuntimeError(res.stopped)
        with LOCK:
            r["step"] = "Packing the case for the browser"
            r["fraction"] = 0.92
        name = r.get("name") or "Case"
        written = export_web_case.export(out, cbct=found.cbct, name=name, log=lambda t: r["log"].append(t))
        with LOCK:
            r["cases"] = [p.name for p in written]
            r["paths"] = {p.name: str(p) for p in written}
            r["state"], r["fraction"], r["step"] = "done", 1.0, "Done"
    except Exception as exc:  # shown on the page as it is
        with LOCK:
            r["state"], r["message"] = "failed", str(exc)


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *a, **kw):
        super().__init__(*a, directory=str(WEB), **kw)

    def log_message(self, fmt, *args):  # quiet
        pass

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def _json(self, obj, code=200):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _err(self, code, text):
        body = text.encode()
        self.send_response(code)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _file(self, path: Path, ctype="application/octet-stream"):
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(path.stat().st_size))
        self.end_headers()
        if self.command != "HEAD":
            with open(path, "rb") as f:
                shutil.copyfileobj(f, self.wfile)

    def _local_only(self) -> bool:
        host = (self.headers.get("Host") or "").split(":")[0]
        if host not in ("127.0.0.1", "localhost"):  # no DNS rebinding
            self._err(403, "forbidden")
            return False
        return True

    def do_HEAD(self):
        self.do_GET()

    def do_GET(self):
        if not self._local_only():
            return
        p = urlparse(self.path).path
        if p == "/api/info":
            return self._json({"planner": True, "ai": ai_available(), "version": "0.1.0"})
        if p == "/sample/sample.ipcase":
            return self._file(SAMPLE) if SAMPLE and SAMPLE.exists() else self._err(404, "no sample")
        if p.startswith("/api/runs/"):
            parts = p.split("/")[3:]
            r = RUNS.get(parts[0]) if parts else None
            if not r:
                return self._err(404, "unknown run")
            if len(parts) == 1:
                with LOCK:
                    return self._json({k: r[k] for k in ("state", "step", "fraction", "message", "cases")})
            name = unquote(parts[1])
            path = r.get("paths", {}).get(name)
            return self._file(Path(path)) if path else self._err(404, "no such file")
        return super().do_GET()

    def do_POST(self):
        if not self._local_only():
            return
        p = urlparse(self.path).path
        if p == "/api/runs":
            rid = time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
            folder = runs_dir() / rid
            (folder / "case").mkdir(parents=True)
            RUNS[rid] = {"folder": str(folder), "state": "receiving", "step": "", "fraction": 0.0, "message": "", "cases": [], "log": [], "name": ""}
            return self._json({"id": rid})
        if p.startswith("/api/runs/") and p.endswith("/start"):
            rid = p.split("/")[3]
            r = RUNS.get(rid)
            if not r or r["state"] != "receiving":
                return self._err(409, "run not waiting")
            r["state"] = "running"
            threading.Thread(target=plan_run, args=(rid,), daemon=True).start()
            return self._json({"ok": True})
        return self._err(404, "not found")

    def do_PUT(self):
        if not self._local_only():
            return
        p = urlparse(self.path).path
        parts = p.split("/")
        if len(parts) >= 6 and parts[1:3] == ["api", "runs"] and parts[4] == "files":
            r = RUNS.get(parts[3])
            relp = safe_rel(unquote("/".join(parts[5:])))
            if not r or r["state"] != "receiving" or relp is None:
                return self._err(400, "bad upload")
            dest = Path(r["folder"]) / "case" / relp
            dest.parent.mkdir(parents=True, exist_ok=True)
            n = int(self.headers.get("Content-Length") or 0)
            with open(dest, "wb") as f:
                left = n
                while left > 0:
                    chunk = self.rfile.read(min(left, 1 << 20))
                    if not chunk:
                        break
                    f.write(chunk)
                    left -= len(chunk)
            if not r["name"]:
                r["name"] = relp.parts[0] if len(relp.parts) > 1 else relp.stem.replace(".nii", "")
            return self._json({"ok": True})
        return self._err(404, "not found")


def main(argv=None) -> int:
    global SAMPLE
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--sample", default="", help="case file to offer as the sample case")
    a = ap.parse_args(argv)
    cand = [Path(a.sample)] if a.sample else [WEB / "sample" / "sample.ipcase"]
    SAMPLE = next((c for c in cand if c.exists()), None)
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), Handler)
    url = f"http://127.0.0.1:{a.port}/"
    print(f"Implant planner in the browser: {url}  (Ctrl+C to stop)")
    print("Automatic planning: " + ("ready" if ai_available() else "AI model not installed (python install.py); planning by hand works"))
    if not a.no_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
