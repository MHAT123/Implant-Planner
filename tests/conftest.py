import struct
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ImplantPlanner"))


def make_ct_series(folder: Path, n=20, spacing=0.3, pixel=0.3, rows=64, cols=64,
                   skip=None, patient_ids=None, shift_slice=None, orientation=None,
                   header_spacing=None):
    """Write a synthetic CT series with known geometry."""
    from pydicom.dataset import FileDataset, FileMetaDataset
    from pydicom.uid import ExplicitVRLittleEndian, generate_uid, CTImageStorage

    folder.mkdir(parents=True, exist_ok=True)
    series_uid = generate_uid(prefix="1.2.826.0.1.3680043.8.498.1.")
    study_uid = generate_uid(prefix="1.2.826.0.1.3680043.8.498.2.")
    ori = orientation or [1, 0, 0, 0, 1, 0]
    written = 0
    for i in range(n):
        if skip and i in skip:
            continue
        meta = FileMetaDataset()
        meta.MediaStorageSOPClassUID = CTImageStorage
        meta.MediaStorageSOPInstanceUID = generate_uid(prefix="1.2.826.0.1.3680043.8.498.3.")
        meta.TransferSyntaxUID = ExplicitVRLittleEndian
        ds = FileDataset(str(folder / f"s{i:03d}.dcm"), {}, file_meta=meta, preamble=b"\0" * 128)
        ds.SOPClassUID = CTImageStorage
        ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
        ds.SeriesInstanceUID = series_uid
        ds.StudyInstanceUID = study_uid
        ds.Modality = "CT"
        ds.PatientID = (patient_ids[i] if patient_ids else "ANON")
        ds.InstanceNumber = i + 1
        x = 0.0
        if shift_slice is not None and i == shift_slice:
            x = 1.0
        ds.ImagePositionPatient = [x, 0.0, i * spacing]
        ds.ImageOrientationPatient = ori
        ds.PixelSpacing = [pixel, pixel]
        if header_spacing is not None:
            ds.SpacingBetweenSlices = header_spacing
        ds.Rows, ds.Columns = rows, cols
        ds.SamplesPerPixel = 1
        ds.PhotometricInterpretation = "MONOCHROME2"
        ds.BitsAllocated = 16
        ds.BitsStored = 16
        ds.HighBit = 15
        ds.PixelRepresentation = 1
        ds.RescaleIntercept = 0
        ds.RescaleSlope = 1
        ds.PixelData = (np.full((rows, cols), i, dtype=np.int16)).tobytes()
        ds.save_as(str(folder / f"s{i:03d}.dcm"), enforce_file_format=True)
        written += 1
    return folder


def write_stl(path: Path, tris: np.ndarray, binary=True):
    tris = np.asarray(tris, dtype=np.float32)
    if binary:
        with open(path, "wb") as f:
            f.write(b"\0" * 80)
            f.write(struct.pack("<I", len(tris)))
            for t in tris:
                f.write(struct.pack("<3f", 0, 0, 0))
                f.write(t.astype("<f4").tobytes())
                f.write(b"\0\0")
    else:
        lines = ["solid t"]
        for t in tris:
            lines += ["facet normal 0 0 0", "outer loop"]
            lines += [f"vertex {v[0]} {v[1]} {v[2]}" for v in t]
            lines += ["endloop", "endfacet"]
        lines.append("endsolid t")
        path.write_text("\n".join(lines))
    return path


def arch_mesh(scale=1.0):
    """A small open strip shaped roughly like an arch, 60 mm wide at scale 1."""
    tris = []
    xs = np.linspace(-30, 30, 13)
    for a, b in zip(xs[:-1], xs[1:]):
        ya, yb = 0.01 * a * a, 0.01 * b * b
        p = [[a, ya, 0], [b, yb, 0], [b, yb, 10], [a, ya, 10]]
        tris.append([p[0], p[1], p[2]])
        tris.append([p[0], p[2], p[3]])
    return np.array(tris) * scale


@pytest.fixture
def ct_series(tmp_path):
    return make_ct_series(tmp_path / "ct")


@pytest.fixture(autouse=True)
def private_case_library(tmp_path_factory, monkeypatch):
    """Tests never touch the real case library or settings in the user's home folder."""
    root = tmp_path_factory.mktemp("library")
    monkeypatch.setenv("IMPLANT_PLANNER_CASES", str(root / "cases"))
    from ImplantPlannerLib import caselib

    monkeypatch.setattr(caselib, "settings_path", lambda: root / "settings.json")
    return root / "cases"
