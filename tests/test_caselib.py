"""The case library: import of every kind of drop, saving and reopening, export packaging.
Pure Python (no Qt, no Slicer)."""
import json
import shutil
import zipfile
from pathlib import Path

import pytest

from conftest import arch_mesh, make_ct_series, write_stl
from ImplantPlannerLib import caselib as C


@pytest.fixture
def lib(tmp_path):
    return C.CaseLibrary(tmp_path / "cases")


def _set_patient(folder: Path, name="DOE^JANE", pid="P-1042", date="20261127"):
    import pydicom

    for f in sorted(folder.glob("*.dcm")):
        ds = pydicom.dcmread(str(f))
        ds.PatientName, ds.PatientID, ds.StudyDate = name, pid, date
        ds.save_as(str(f))


def test_new_case_ids_and_reload(lib):
    a = lib.create()
    b = lib.create("A.B.")
    assert (a.case_id, b.case_id) == ("IP-0001", "IP-0002")
    assert json.loads((lib.root / "IP-0002" / "case.json").read_text())["format"] == C.FORMAT
    again = lib.load("IP-0002")
    assert again.patient == "A.B." and again.inputs["output"] == str(lib.root / "IP-0002" / "plan")
    assert [c.case_id for c in lib.list_cases()] == ["IP-0002", "IP-0001"]  # newest first


def test_scanner_folder_with_series_split_over_folders(lib, tmp_path):
    """A CD export: one series spread over two folders, scans and an X-ray beside it."""
    drop = tmp_path / "Patient 12"
    make_ct_series(drop / "DICOM" / "A", n=20)
    _set_patient(drop / "DICOM" / "A")
    # move the last 8 slices into a second folder of the same series
    (drop / "DICOM" / "B").mkdir()
    for f in sorted((drop / "DICOM" / "A").glob("*.dcm"))[12:]:
        shutil.move(str(f), drop / "DICOM" / "B" / f.name)
    write_stl(drop / "Upper jaw.stl", arch_mesh())
    write_stl(drop / "lower_q4.stl", arch_mesh(1.01))
    write_stl(drop / "scan3.stl", arch_mesh(1.02))
    (drop / "opg.png").write_bytes(b"\x89PNG\r\n\x1a\n" + b"\0" * 32)
    case = lib.create()
    notes = lib.import_paths(case, [str(drop)])
    cbct = Path(case.inputs["cbct"])
    assert cbct == lib.root / case.case_id / "inputs" / "cbct" and len(list(cbct.iterdir())) == 20
    assert any("8 more slices" in n for n in notes), notes
    assert case.inputs["upper"].endswith("Upper jaw.stl") and case.inputs["lower"].endswith("lower_q4.stl")
    assert [Path(s).name for s in case.inputs["scans"]] == ["scan3.stl"]
    assert case.inputs["xray"].endswith("opg.png")
    assert case.patient == "J.D.  ·  ID P-1042" and case.scan_date == "2026-11-27"
    # paths are stored relative, so the library can be moved or backed up as one folder
    raw = json.loads((lib.root / case.case_id / "case.json").read_text())
    assert raw["inputs"]["cbct"] == "inputs/cbct" and raw["inputs"]["scans"] == ["inputs/scans/scan3.stl"]
    moved = tmp_path / "moved"
    shutil.move(str(lib.root), moved)
    back = C.CaseLibrary(moved).load(case.case_id)
    assert back.inputs["cbct"] == str(moved / case.case_id / "inputs" / "cbct")
    # the original drop can go away: the case keeps its own copies
    shutil.rmtree(drop)
    assert Path(back.inputs["upper"]).is_file()
    from ImplantPlannerLib.dicom_check import check_cbct_folder

    assert check_cbct_folder(back.inputs["cbct"]).ok


def test_zip_and_loose_files(lib, tmp_path):
    src = tmp_path / "src"
    make_ct_series(src / "series", n=12)
    z = tmp_path / "export.zip"
    with zipfile.ZipFile(z, "w") as zf:
        for f in sorted((src / "series").iterdir()):
            zf.write(f, f"CD/IMAGES/{f.name}")
    stl = write_stl(tmp_path / "unterkiefer.stl", arch_mesh())
    case = lib.create()
    notes = lib.import_paths(case, [str(stl), str(z)])
    assert len(list(Path(case.inputs["cbct"]).iterdir())) == 12
    assert case.inputs["lower"].endswith("unterkiefer.stl")
    assert case.patient == "export"  # no name in the DICOM: the .zip's name
    assert not any(p.name.startswith(".import-") for p in (lib.root / case.case_id).iterdir())
    # the same scan dropped again is not added twice; a second lower scan goes beside it
    assert "already in this case" in " ".join(lib.import_paths(case, [str(stl)]))
    lib.import_paths(case, [str(write_stl(tmp_path / "lower_sextant.stl", arch_mesh(0.5)))])
    assert [Path(s).name for s in case.inputs["scans"]] == ["lower_sextant.stl"]
    assert any("Unpacked export.zip" in n for n in notes)


def test_loose_dicom_files_make_a_series(lib, tmp_path):
    series = make_ct_series(tmp_path / "s", n=15)
    case = lib.create()
    lib.import_paths(case, [str(p) for p in sorted(series.iterdir())])
    assert len(list(Path(case.inputs["cbct"]).iterdir())) == 15


def test_zip_slip_is_refused(lib, tmp_path):
    z = tmp_path / "evil.zip"
    with zipfile.ZipFile(z, "w") as zf:
        zf.writestr("../../outside.txt", "x")
    case = lib.create()
    notes = lib.import_paths(case, [str(z)])
    assert any("unsafe path" in n for n in notes) and not (tmp_path / "outside.txt").exists()


def test_unknown_files_are_named_and_volume_with_labels(lib, tmp_path):
    (tmp_path / "scan.ply").write_text("ply")
    vol = tmp_path / "cbct.nii.gz"
    vol.write_bytes(b"x")
    lab = tmp_path / "cbct_labels.nii.gz"
    lab.write_bytes(b"y")
    case = lib.create()
    notes = lib.import_paths(case, [str(tmp_path / "scan.ply"), str(vol), str(lab)])
    assert any("Ignored scan.ply" in n for n in notes)
    assert Path(case.inputs["cbct"]) == lib.root / case.case_id / "inputs" / "cbct" / "cbct.nii.gz"
    assert case.inputs["labels"].endswith("cbct_labels.nii.gz")


def test_new_cbct_clears_what_belonged_to_the_old_one(lib, tmp_path):
    case = lib.create()
    lib.import_paths(case, [str(make_ct_series(tmp_path / "a", n=12))])
    case.inputs["sites"] = ["36:1,2,3"]
    case.adjusted = {"36": {"site_fdi": 36}}
    case.stage = "review"
    lib.save(case)
    notes = lib.import_paths(case, [str(make_ct_series(tmp_path / "b", n=14))])
    assert len(list(Path(case.inputs["cbct"]).iterdir())) == 14
    assert "sites" not in case.inputs and case.adjusted == {} and case.stage == "import"
    assert any("replaced" in n for n in notes)


def test_rename_remove_delete(lib, tmp_path):
    case = lib.create()
    lib.import_paths(case, [str(write_stl(tmp_path / "upper.stl", arch_mesh()))])
    lib.rename(case, "  M.K.  ")
    assert lib.load(case.case_id).patient == "M.K."
    lib.remove_input(case, "upper")
    assert "upper" not in lib.load(case.case_id).inputs and not list((lib.root / case.case_id / "inputs" / "scans").iterdir())
    lib.delete(case)
    assert not (lib.root / case.case_id).exists() and lib.list_cases() == []
    with pytest.raises(ValueError):
        lib.delete("IP-9999")


def test_damaged_case_file_does_not_hide_the_others(lib):
    good = lib.create()
    bad = lib.create()
    (lib.root / bad.case_id / "case.json").write_text("{not json")
    assert [c.case_id for c in lib.list_cases()] == [good.case_id]
    assert lib.next_id() == "IP-0003"


def test_deterministic_zip(tmp_path):
    f = tmp_path / "IP-0001 J.D"
    (f / "plan").mkdir(parents=True)
    (f / "plan" / "a.json").write_text("{}")
    (f / "REPORT.html").write_text("<p>x</p>")
    z1 = C.deterministic_zip(f, tmp_path / "one.zip").read_bytes()
    (f / "REPORT.html").touch()
    z2 = C.deterministic_zip(f, tmp_path / "two.zip").read_bytes()
    assert z1 == z2
    assert zipfile.ZipFile(tmp_path / "one.zip").namelist() == ["IP-0001 J.D/REPORT.html", "IP-0001 J.D/plan/a.json"]


@pytest.mark.parametrize("name,expected", [("DOE^JANE", "J.D."), ("van der Berg^Anna Maria", "A.M.V."),
                                           ("", ""), ("SMITH", "S.")])
def test_initials(name, expected):
    assert C.initials(name) == expected


def test_export_name_is_safe():
    case = C.CaseSummary("IP-0003", patient="J.D.  ·  ID 12/4")
    assert C.export_name(case) == "IP-0003 J.D. ID 124"
    assert C.export_name(C.CaseSummary("IP-0004", patient="J.D.")) == "IP-0004 J.D"  # no trailing dot (Windows)


def test_launcher_puts_a_drop_into_the_library(lib, tmp_path, capsys):
    """Double-click launcher: the dropped folder becomes a saved case (the run is stubbed here;
    the real run is covered by the workspace tests)."""
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
    import launch

    drop = tmp_path / "P12"
    make_ct_series(drop / "ct", n=12)

    class Backend:
        def run_case(self, case, progress=None, log=print):
            assert Path(case.inputs["cbct"]).parent == lib.root / case.case_id / "inputs"
            case.sites = (36,)
            return {"headline": "Ready for your review.", "ok": True, "report": ""}

    code, _ = launch.run_in_library([str(drop)], library=lib, backend=Backend())
    assert code == 0
    saved = lib.list_cases()
    assert len(saved) == 1 and saved[0].sites == (36,) and saved[0].stage == "review"
    assert "open it in Slicer" in capsys.readouterr().out
    import cases as cases_cli

    assert cases_cli.main(["--library", str(lib.root), "list"]) == 0
    assert "IP-0001" in capsys.readouterr().out
