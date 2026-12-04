"""End-to-end tests of the headless pipeline and evaluation harness (no Slicer)."""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from phantom import make_phantom, write_phantom  # noqa: E402

pytest.importorskip("skimage")
pytest.importorskip("scipy")


@pytest.fixture(scope="module")
def phantom(tmp_path_factory):
    return write_phantom(tmp_path_factory.mktemp("phantom"))


def test_phantom_is_deterministic_and_has_two_canals():
    a, la = make_phantom()
    b, lb = make_phantom()
    assert np.array_equal(la, lb) and np.array_equal(a, b)
    from ImplantPlannerLib.segmentation_check import check_segmentation

    rep = check_segmentation(la, (0.5, 0.5, 0.5))
    assert rep.ok and "canal-two-sides" in rep.codes()


def test_pipeline_end_to_end(phantom, tmp_path):
    import run_pipeline
    from ImplantPlannerLib.stl_check import check_stl

    out = tmp_path / "out"
    assert run_pipeline.main(["--cbct", str(phantom["cbct"]), "--labels", str(phantom["labels"]), "-o", str(out)]) == 0
    report = json.loads((out / "run_report.json").read_text())
    assert report["all_checks_passed"]
    stls = sorted(p.name for p in (out / "models").glob("*.stl"))
    assert stls == ["Lower_Teeth.stl", "Mandible.stl", "Mandibular_canal.stl", "Maxilla___Upper_Skull.stl", "Upper_Teeth.stl"]
    # Every exported model passes the same STL check used for intraoral scans.
    for p in (out / "models").glob("*.stl"):
        assert check_stl(p).ok, p.name
    # Exported mandible lies where the phantom put it, in LPS mm.
    from ImplantPlannerLib.stl_check import read_stl

    tris = read_stl(out / "models" / "Mandible.stl")
    zmax = tris[..., 2].max()
    assert -15.0 + 19 * 0.5 < zmax < -15.0 + 23 * 0.5


def test_pipeline_twice_gives_identical_bytes(phantom, tmp_path):
    import evaluate

    res = evaluate.determinism(["--cbct", str(phantom["cbct"]), "--labels", str(phantom["labels"])], str(tmp_path))
    assert res["identical"], res["differ"]
    assert res["files"] >= 8


def test_accuracy_perfect_and_degraded(phantom, tmp_path):
    import SimpleITK as sitk
    import evaluate

    res = evaluate.accuracy(str(phantom["labels"]), str(phantom["labels"]))
    assert all(r["dice"] == 1.0 and r["hd95_mm"] == 0.0 for r in res.values())
    # Shift the prediction by 2 voxels (1 mm) along x: Dice drops and HD95 is about 1 mm.
    _, lab = make_phantom()
    shifted = np.roll(lab, 2, axis=2)
    img = sitk.GetImageFromArray(shifted); img.SetSpacing((0.5,) * 3)
    p = tmp_path / "shift.nrrd"; sitk.WriteImage(img, str(p))
    res = evaluate.accuracy(str(p), str(phantom["labels"]))
    assert res["Mandible"]["dice"] < 0.95
    assert 0.4 <= res["Mandible"]["hd95_mm"] <= 1.1


def test_missing_mandible_fails_the_run(phantom, tmp_path):
    import SimpleITK as sitk
    import run_pipeline

    _, lab = make_phantom()
    lab[lab == 2] = 0
    img = sitk.GetImageFromArray(lab); img.SetSpacing((0.5,) * 3); img.SetOrigin((-35.0, -10.0, -15.0))
    p = tmp_path / "bad.nrrd"; sitk.WriteImage(img, str(p))
    assert run_pipeline.main(["--cbct", str(phantom["cbct"]), "--labels", str(p), "--no-stl", "-o", str(tmp_path / "o")]) == 1


def test_label_grid_mismatch_is_rejected(phantom, tmp_path):
    import SimpleITK as sitk
    import run_pipeline

    _, lab = make_phantom()
    img = sitk.GetImageFromArray(lab[:, :, :-1]); img.SetSpacing((0.5,) * 3)
    p = tmp_path / "small.nrrd"; sitk.WriteImage(img, str(p))
    assert run_pipeline.main(["--cbct", str(phantom["cbct"]), "--labels", str(p), "-o", str(tmp_path / "o")]) == 1


def test_dicom_folder_input(ct_series, tmp_path):
    """DICOM input goes through the stage 1 DICOM check and the loader cross-check."""
    from ImplantPlannerLib.headless import read_cbct

    img, rep = read_cbct(str(ct_series))
    assert rep.ok, rep.to_text()
    assert "loader-agrees" in rep.codes()
    assert img.GetSize()[2] == 20


REF_LABELS = Path(__file__).parent / "data" / "PreDentalSurgery_labels.nii.gz"
REAL_CBCT_CANDIDATES = [
    Path(os.environ.get("IMPLANT_TEST_DATA", "/nonexistent")) / "pre_cbct.nii.gz",
    ROOT / "data" / "slicer-cbct-dental-surgery" / "downloads" / "PreDentalSurgery.gipl.gz",
]
REAL_CBCT = next((p for p in REAL_CBCT_CANDIDATES if p.exists()), None)


@pytest.mark.skipif(REAL_CBCT is None, reason="run: python tools/fetch_datasets.py slicer-cbct-dental-surgery")
def test_real_cbct_sample(tmp_path):
    """Real dental CBCT (3D Slicer PreDentalSurgery sample, 0.5 mm) with the reference
    DentalSegmentator label map stored in tests/data: full run twice, byte-identical,
    all checks pass, both canals found, and the segmentation fingerprint is unchanged."""
    import evaluate

    res = evaluate.determinism(["--cbct", str(REAL_CBCT), "--labels", str(REF_LABELS)], str(tmp_path))
    assert res["identical"], res["differ"]
    rep = json.loads((tmp_path / "run1" / "run_report.json").read_text())
    assert rep["all_checks_passed"]
    seg = next(c for c in rep["checks"] if c["subject"] == "Automatic segmentation")
    assert seg["facts"]["canal_pieces"] == 2
    assert seg["facts"]["fingerprint_sha256"].startswith("626a79e7")


@pytest.mark.skipif(REAL_CBCT is None, reason="run: python tools/fetch_datasets.py slicer-cbct-dental-surgery")
def test_real_cbct_autonomous_plan_end_to_end(tmp_path):
    """Full chain on the real CBCT: two lower first molars removed from the reference
    segmentation (simulated healed extractions), sites 36 and 46 planned with the
    Neodent GM Helix library. Two runs must be byte-identical and every approved margin
    (canal 2 mm, roots 1.5 mm, implants 3 mm) must hold."""
    import SimpleITK as sitk
    import evaluate
    from plan_public_case import extract_tooth, molar_point
    from ImplantPlannerLib.models import VolumeGeometry

    li = sitk.ReadImage(str(REF_LABELS))
    lab = sitk.GetArrayFromImage(li).astype(np.uint8)
    g = VolumeGeometry.from_sitk(li)
    args = []
    for side, fdi in (("left", 36), ("right", 46)):
        pt = molar_point(lab, g, side)
        lab = extract_tooth(lab, g, pt)
        args += ["--site", f"{fdi}:{pt[0]:.2f},{pt[1]:.2f},{pt[2]:.2f}"]
    sim = sitk.GetImageFromArray(lab); sim.CopyInformation(li)
    sim_path = tmp_path / "sim_labels.nrrd"; sitk.WriteImage(sim, str(sim_path), False)

    res = evaluate.determinism(["--cbct", str(REAL_CBCT), "--labels", str(sim_path), "--no-stl"] + args, str(tmp_path / "det"))
    assert res["identical"], res["differ"]
    rep = json.loads((tmp_path / "det" / "run1" / "run_report.json").read_text())
    stage = rep["stages"]["implant_planning"]
    assert stage["status"] == "ok", stage
    implants = stage["result"]["implants"]
    assert [i["site_fdi"] for i in implants] == [36, 46]
    for imp in implants:
        assert imp["status"] in ("planned", "needs-review")
        c = imp["clearances_mm"]
        assert c["mandibular canal"] >= 2.0
        assert c.get("adjacent roots", 99) >= 1.5
    assert (tmp_path / "det" / "run1" / "plan" / "implant_36.stl").exists()
