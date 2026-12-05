"""Set up 3D Slicer for the Implant Planner. Run by install.py as:

    Slicer --no-splash --no-main-window --python-script tools/slicer_setup.py

1. Adds the ImplantPlanner module folder to Slicer's additional module paths (the same
   settings key Slicer's own Extension Wizard uses).
2. Installs the AI runtime into Slicer's Python (PyTorch through the PyTorch extension
   when it is installed, else pip; then nnU-Net) and the mesh libraries.
3. Downloads the AI model once into ~/.implant-planner/models (shared with the
   command-line planner).
Writes ~/.implant-planner/slicer_setup.log and exits with 0 on success.
"""
import os
import sys
import traceback
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
MODULE_DIR = REPO / "ImplantPlanner"
LOG = Path(os.environ.get("IMPLANT_PLANNER_HOME", Path.home() / ".implant-planner")) / "slicer_setup.log"


def log(msg):
    print(msg)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(msg + "\n")


def add_module_path(slicer):
    settings = slicer.app.revisionUserSettings()
    raw = settings.value("Modules/AdditionalPaths") or []
    if isinstance(raw, str):
        raw = [raw]
    paths = [str(Path(p)) for p in raw]
    target = str(MODULE_DIR)
    if any(os.path.normcase(os.path.abspath(p)) == os.path.normcase(target) for p in paths):
        log(f"Module path already set: {target}")
        return
    paths.append(target)
    settings.setValue("Modules/AdditionalPaths", paths)
    settings.sync()
    log(f"Added module path: {target}")


def have(mod):
    import importlib.util

    return importlib.util.find_spec(mod) is not None


def install_python_packages(slicer):
    if not have("torch"):
        try:
            import PyTorchUtils  # from the "PyTorch" Slicer extension: picks the right CUDA build

            log("Installing PyTorch with the PyTorch extension...")
            PyTorchUtils.PyTorchUtilsLogic().installTorch(askConfirmation=False)
        except ImportError:
            log("Installing PyTorch with pip...")
            slicer.util.pip_install("torch")
    for mod, pkg in (("nnunetv2", "nnunetv2"), ("skimage", "scikit-image"), ("trimesh", "trimesh"),
                     ("pydicom", "pydicom")):
        if not have(mod):
            log(f"Installing {pkg}...")
            slicer.util.pip_install(pkg)
    log("Python packages ready.")


def main():
    import slicer

    LOG.write_text("", encoding="utf-8") if LOG.exists() else None
    ok = True
    try:
        add_module_path(slicer)
    except Exception:
        ok = False
        log("Could not add the module path:\n" + traceback.format_exc())
    if "--no-ai" not in sys.argv:
        try:
            install_python_packages(slicer)
            sys.path.insert(0, str(MODULE_DIR))
            from ImplantPlannerLib.ai_model import download_model

            download_model(log)
        except Exception:
            ok = False
            log("Could not install the AI part:\n" + traceback.format_exc())
    log("SLICER SETUP " + ("OK" if ok else "FAILED"))
    slicer.app.exit(0 if ok else 1)


main()
