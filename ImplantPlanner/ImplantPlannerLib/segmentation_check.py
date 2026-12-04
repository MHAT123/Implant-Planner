"""Sanity checks on the AI segmentation, so a bad trace is flagged instead of trusted.

Works on plain numpy label arrays so it can be tested outside Slicer.
"""

from __future__ import annotations

import hashlib

import numpy as np

from .report import CheckReport

# DentalSegmentator output labels.
LABELS = {
    1: "Maxilla & Upper Skull",
    2: "Mandible",
    3: "Upper Teeth",
    4: "Lower Teeth",
    5: "Mandibular canal",
}
CANAL_LABEL = 5
# A canal piece smaller than this is noise, not a canal (mm^3).
MIN_CANAL_PIECE_MM3 = 20.0


def check_segmentation(labels: np.ndarray, voxel_mm: tuple[float, float, float]) -> CheckReport:
    """labels: integer array, 0 = background, 1-5 as in LABELS."""
    report = CheckReport(subject="Automatic segmentation")
    voxel_volume = float(np.prod(voxel_mm))
    volumes = {}
    for value, name in LABELS.items():
        count = int(np.count_nonzero(labels == value))
        volumes[name] = round(count * voxel_volume, 1)
        if count == 0 and value != 3 and value != 4:
            report.error("missing-" + str(value), f"{name} was not found in the scan.")
        elif count == 0:
            report.info("missing-" + str(value), f"No {name.lower()} found (fully edentulous arch?).")
    report.facts["volumes_mm3"] = volumes

    canal = labels == CANAL_LABEL
    if canal.any():
        pieces = _component_sizes(canal)
        min_voxels = MIN_CANAL_PIECE_MM3 / voxel_volume
        big = [p for p in pieces if p >= min_voxels]
        report.facts["canal_pieces"] = len(big)
        if not big:
            report.warn(
                "canal-fragments",
                "Only tiny fragments of the mandibular canal were found. Trace the canal manually "
                "before planning in the lower jaw.",
            )
        elif len(big) == 2:
            report.info("canal-two-sides", "Mandibular canal traced on both sides.")
        elif len(big) == 1:
            report.warn(
                "canal-one-piece",
                "Only one canal piece found. Either one side is missing or both sides touch; "
                "check both canals before planning in the lower jaw.",
            )
        else:
            report.warn(
                "canal-broken",
                f"The canal trace is broken into {len(big)} pieces. Check it carefully before "
                "planning in the lower jaw.",
            )

    report.facts["fingerprint_sha256"] = label_fingerprint(labels)
    return report


def label_fingerprint(labels: np.ndarray) -> str:
    """Hash of the label array: two runs that agree voxel-for-voxel give the same value."""
    arr = np.ascontiguousarray(labels.astype(np.uint8))
    h = hashlib.sha256()
    h.update(str(arr.shape).encode())
    h.update(arr.tobytes())
    return h.hexdigest()


def _component_sizes(mask: np.ndarray) -> list[int]:
    """Sizes of 26-connected components, largest first."""
    import SimpleITK as sitk

    img = sitk.GetImageFromArray(mask.astype(np.uint8))
    cc = sitk.ConnectedComponent(img, True)
    stats = sitk.LabelShapeStatisticsImageFilter()
    stats.Execute(cc)
    return sorted((int(stats.GetNumberOfPixels(l)) for l in stats.GetLabels()), reverse=True)
