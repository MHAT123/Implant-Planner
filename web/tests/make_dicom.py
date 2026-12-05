"""Write a volume as a DICOM CT series (one file per slice), for the browser reader tests.

  python web/tests/make_dicom.py VOLUME OUT_DIR [--implicit] [--tilt]
"""
import argparse
from pathlib import Path

import numpy as np
import pydicom
import SimpleITK as sitk
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, ImplicitVRLittleEndian, generate_uid

ap = argparse.ArgumentParser()
ap.add_argument("volume"); ap.add_argument("out"); ap.add_argument("--implicit", action="store_true"); ap.add_argument("--unsigned", action="store_true")
a = ap.parse_args()
img = sitk.ReadImage(a.volume)
arr = sitk.GetArrayFromImage(img)
sp, org, d = img.GetSpacing(), np.array(img.GetOrigin()), np.array(img.GetDirection()).reshape(3, 3)
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
series, study = "1.2.826.0.1.3680043.8.498.1", "1.2.826.0.1.3680043.8.498.2"
for k in range(arr.shape[0]):
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.2"
    meta.MediaStorageSOPInstanceUID = f"1.2.826.0.1.3680043.8.498.3.{k + 1}"
    meta.TransferSyntaxUID = ImplicitVRLittleEndian if a.implicit else ExplicitVRLittleEndian
    ds = FileDataset(None, {}, file_meta=meta, preamble=b"\0" * 128)
    ds.SOPClassUID = meta.MediaStorageSOPClassUID; ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
    ds.Modality = "CT"; ds.PatientName = "Test^Patient"; ds.StudyDate = "20261205"
    ds.SeriesInstanceUID = series; ds.StudyInstanceUID = study; ds.InstanceNumber = arr.shape[0] - k  # reversed on purpose
    ds.ImagePositionPatient = [float(x) for x in org + d @ (np.array([0, 0, k]) * sp)]
    ds.ImageOrientationPatient = [float(x) for x in list(d[:, 0]) + list(d[:, 1])]
    ds.PixelSpacing = [sp[1], sp[0]]; ds.SliceThickness = sp[2]
    ds.Rows, ds.Columns = arr.shape[1], arr.shape[2]
    ds.SamplesPerPixel = 1; ds.PhotometricInterpretation = "MONOCHROME2"
    ds.BitsAllocated = 16; ds.BitsStored = 16; ds.HighBit = 15
    if a.unsigned:
        ds.PixelRepresentation = 0; ds.RescaleIntercept = -1024; ds.RescaleSlope = 1
        ds.PixelData = (arr[k].astype(np.int32) + 1024).clip(0, 65535).astype(np.uint16).tobytes()
    else:
        ds.PixelRepresentation = 1; ds.RescaleIntercept = 0; ds.RescaleSlope = 1
        ds.PixelData = arr[k].astype(np.int16).tobytes()
    ds.save_as(out / f"IMG{k:04d}", enforce_file_format=True, little_endian=True, implicit_vr=a.implicit) if False else pydicom.dcmwrite(out / f"IMG{k:04d}", ds, enforce_file_format=True)
print("wrote", arr.shape[0], "files")
