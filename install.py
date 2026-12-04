#!/usr/bin/env python3
"""One-step setup of the Implant Planner on this computer (Windows, macOS, Linux).

    python install.py            everything: command-line planner + AI + Desktop launcher (+ Slicer if found)
    python install.py --no-ai    without the AI (only cases that already have a segmentation)
    python install.py --no-slicer / --slicer "C:\\path\\to\\Slicer.exe"

What it does, in order (safe to run again; finished steps are skipped):
 1. a private Python environment in ~/.implant-planner/venv with the planner's packages;
 2. the AI runtime (PyTorch, with the NVIDIA build when an NVIDIA GPU is found, and nnU-Net);
 3. the DentalSegmentator model (about 230 MB, checked against a fixed SHA-256);
 4. an "Implant Planner" launcher on the Desktop: double-click it (or drop a case folder on
    it on Windows), and REPORT.html opens when the plan is done;
 5. if 3D Slicer is installed: adds the module and installs the AI into Slicer too;
 6. a self-check on a built-in synthetic jaw.
Needs Python 3.10 or newer and internet for the downloads. Uses only the standard library.
"""
from __future__ import annotations

import argparse
import glob
import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent
HOME = Path(os.environ.get("IMPLANT_PLANNER_HOME", Path.home() / ".implant-planner"))
WIN = os.name == "nt"
MAC = sys.platform == "darwin"


def say(msg: str) -> None:
    print(msg, flush=True)


def step(n: int, total: int, msg: str) -> None:
    say(f"\n[{n}/{total}] {msg}")


def run(cmd: list[str], **kw) -> None:
    subprocess.run([str(c) for c in cmd], check=True, **kw)


def venv_python(venv: Path) -> Path:
    return venv / ("Scripts/python.exe" if WIN else "bin/python")


def has_nvidia_gpu() -> bool:
    exe = shutil.which("nvidia-smi")
    if not exe:
        return False
    try:
        return subprocess.run([exe, "-L"], capture_output=True, text=True, timeout=20).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def find_slicer() -> str:
    pats = []
    if WIN:
        for base in (os.environ.get("LOCALAPPDATA", ""), os.environ.get("ProgramFiles", r"C:\Program Files")):
            pats.append(os.path.join(base, "slicer.org", "Slicer*", "Slicer.exe"))
            pats.append(os.path.join(base, "Slicer*", "Slicer.exe"))
    elif MAC:
        pats += ["/Applications/Slicer*.app/Contents/MacOS/Slicer", str(Path.home() / "Applications/Slicer*.app/Contents/MacOS/Slicer")]
    else:
        pats += [str(Path.home() / "Slicer*/Slicer"), "/opt/Slicer*/Slicer", "/usr/local/Slicer*/Slicer"]
    found = sorted({p for pat in pats for p in glob.glob(pat)})
    if found:
        return found[-1]  # highest version name
    return shutil.which("Slicer") or ""


def desktop() -> Path:
    d = Path.home() / "Desktop"
    if WIN:
        one = Path(os.environ.get("OneDrive", "")) / "Desktop"
        if one.parent != Path("") and one.is_dir():
            d = one
    d.mkdir(parents=True, exist_ok=True)
    return d


def make_launcher(py: Path) -> Path:
    launch = REPO / "tools" / "launch.py"
    d = desktop()
    if WIN:
        path = d / "Implant Planner.bat"
        path.write_text(f'@echo off\r\ntitle Implant Planner\r\n"{py}" "{launch}" %*\r\npause\r\n', encoding="utf-8")
    elif MAC:
        path = d / "Implant Planner.command"
        path.write_text(f'#!/bin/bash\n"{py}" "{launch}" "$@"\n', encoding="utf-8")
        path.chmod(0o755)
    else:
        path = d / "implant-planner.sh"
        path.write_text(f'#!/bin/sh\nexec "{py}" "{launch}" "$@"\n', encoding="utf-8")
        path.chmod(0o755)
        entry = d / "Implant Planner.desktop"
        entry.write_text("[Desktop Entry]\nType=Application\nName=Implant Planner\n"
                         f'Exec="{path}" %f\nTerminal=true\n', encoding="utf-8")
        entry.chmod(0o755)
    return path


def self_check(py: Path) -> bool:
    code = (
        "import sys, tempfile, pathlib; sys.path[:0] = [r'%s', r'%s', r'%s'];"
        "from phantom import write_phantom; import run_pipeline;"
        "d = pathlib.Path(tempfile.mkdtemp()); p = write_phantom(d / 'case');"
        "rc = run_pipeline.main(['--cbct', str(p['cbct']), '--labels', str(p['labels']), '--no-cache', '-q', '-o', str(d / 'out')]);"
        "ok = rc == 0 and (d / 'out' / 'REPORT.html').exists(); print('SELF-CHECK', 'OK' if ok else 'FAILED'); sys.exit(0 if ok else 1)"
    ) % (REPO / "tests", REPO / "tools", REPO / "ImplantPlanner")
    return subprocess.run([str(py), "-c", code]).returncode == 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-ai", action="store_true", help="skip PyTorch, nnU-Net and the model")
    ap.add_argument("--cpu", action="store_true", help="install the CPU build of PyTorch even with an NVIDIA GPU")
    ap.add_argument("--no-slicer", action="store_true", help="do not set up 3D Slicer")
    ap.add_argument("--slicer", default="", help="path to the Slicer executable (found automatically otherwise)")
    ap.add_argument("--no-launcher", action="store_true", help="do not put a launcher on the Desktop")
    ap.add_argument("--venv", default=str(HOME / "venv"), help="where to create the Python environment")
    a = ap.parse_args(argv)

    if sys.version_info < (3, 10):
        say("Python 3.10 or newer is needed. Install it from https://www.python.org/downloads/ "
            "(Windows: tick 'Add python.exe to PATH') and run this again.")
        return 1
    total = 6
    venv = Path(a.venv)
    try:
        step(1, total, f"Python environment in {venv}")
        py = venv_python(venv)
        if not py.exists():
            run([sys.executable, "-m", "venv", venv])
        run([py, "-m", "pip", "install", "-q", "--upgrade", "pip"])
        run([py, "-m", "pip", "install", "-q", "-r", REPO / "requirements.txt"])
        say("  packages installed")

        step(2, total, "AI runtime (PyTorch + nnU-Net)")
        if a.no_ai:
            say("  skipped (--no-ai)")
        else:
            torch_ok = subprocess.run([str(py), "-c", "import torch"], capture_output=True).returncode == 0
            if not torch_ok:
                if has_nvidia_gpu() and not a.cpu and not MAC:
                    say("  NVIDIA GPU found: installing the CUDA build of PyTorch (about 2.5 GB)")
                    run([py, "-m", "pip", "install", "-q", "torch", "--index-url", "https://download.pytorch.org/whl/cu124"])
                elif not MAC and not a.cpu:
                    say("  no NVIDIA GPU: installing the CPU build of PyTorch")
                    run([py, "-m", "pip", "install", "-q", "torch", "--index-url", "https://download.pytorch.org/whl/cpu"])
                else:
                    run([py, "-m", "pip", "install", "-q", "torch"])
            run([py, "-m", "pip", "install", "-q", "nnunetv2"])
            say("  AI runtime installed")

        step(3, total, "AI model (DentalSegmentator)")
        if a.no_ai:
            say("  skipped (--no-ai)")
        else:
            run([py, "-c", f"import sys; sys.path.insert(0, r'{REPO / 'ImplantPlanner'}');"
                           "from ImplantPlannerLib.ai_model import download_model; download_model()"])

        step(4, total, "Desktop launcher")
        if a.no_launcher:
            say("  skipped")
        else:
            say(f"  {make_launcher(py)}")

        step(5, total, "3D Slicer")
        slicer = "" if a.no_slicer else (a.slicer or find_slicer())
        if not slicer:
            say("  Slicer not found (optional). Install 3D Slicer 5.8+ from https://download.slicer.org and run "
                "'python install.py' again to add the clinical workspace.")
        else:
            say(f"  setting up {slicer} (this can take several minutes)")
            args = [slicer, "--no-splash", "--no-main-window", "--python-script", REPO / "tools" / "slicer_setup.py"]
            if a.no_ai:
                args.append("--no-ai")
            r = subprocess.run([str(x) for x in args])
            if r.returncode == 0:
                say("  Slicer ready: open Modules > Dental > Implant Planner, then 'Open clinical workspace'.")
            else:
                say(f"  Slicer setup did not finish; details in {HOME / 'slicer_setup.log'}. The command-line "
                    "planner works without it.")

        step(6, total, "Self-check")
        if not self_check(py):
            say("  The self-check failed. Please send the text above with the question.")
            return 1
    except subprocess.CalledProcessError as exc:
        say(f"\nA step failed: {' '.join(str(c) for c in exc.cmd)}\nCheck the internet connection and run "
            "'python install.py' again (finished steps are skipped).")
        return 1
    say("\nDone. Double-click 'Implant Planner' on the Desktop and choose a case folder"
        + (" (or drop the folder onto it)." if WIN else "."))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
