"""Shared data formats used by every stage.

Conventions (all stages must follow them):

* All positions are in **patient LPS millimetres** (DICOM convention: x to the
  patient's Left, y to Posterior, z to Superior). Never voxel indices across
  module boundaries.
* Volumes and label maps are numpy arrays indexed **[k, j, i] = [z, y, x]**
  (SimpleITK / slicer.util.arrayFromVolume order), paired with a VolumeGeometry.
* Label values follow segmentation_check.LABELS: 1 maxilla, 2 mandible,
  3 upper teeth, 4 lower teeth, 5 mandibular canal.
* Tooth positions use **FDI numbering** (11-18, 21-28, 31-38, 41-48).
* Determinism: no randomness, no time-dependent behaviour, float64 maths,
  explicit tie-breaks (sort by a stable key) wherever an order could vary.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np

Jaw = Literal["upper", "lower"]


@dataclass(frozen=True)
class VolumeGeometry:
    """Maps voxel index (i, j, k) = (x, y, z) to LPS mm: p = origin + direction @ (spacing * ijk)."""

    origin: tuple[float, float, float]
    spacing: tuple[float, float, float]  # (x, y, z) in mm
    direction: tuple[float, ...] = (1, 0, 0, 0, 1, 0, 0, 0, 1)  # row-major 3x3, columns = axes

    @property
    def matrix(self) -> np.ndarray:
        return np.asarray(self.direction, dtype=np.float64).reshape(3, 3) * np.asarray(self.spacing, dtype=np.float64)

    def ijk_to_lps(self, ijk) -> np.ndarray:
        ijk = np.asarray(ijk, dtype=np.float64)
        return ijk @ self.matrix.T + np.asarray(self.origin, dtype=np.float64)

    def lps_to_ijk(self, lps) -> np.ndarray:
        lps = np.asarray(lps, dtype=np.float64)
        return (lps - np.asarray(self.origin, dtype=np.float64)) @ np.linalg.inv(self.matrix).T

    @classmethod
    def from_sitk(cls, image) -> "VolumeGeometry":
        return cls(tuple(image.GetOrigin()), tuple(image.GetSpacing()), tuple(image.GetDirection()))

    @classmethod
    def from_slicer_volume(cls, volume_node) -> "VolumeGeometry":
        """Slicer stores RAS; convert to LPS (flip x and y)."""
        import vtk

        m = vtk.vtkMatrix4x4()
        volume_node.GetIJKToRASDirectionMatrix(m)
        d = np.array([[m.GetElement(r, c) for c in range(3)] for r in range(3)])
        flip = np.diag([-1.0, -1.0, 1.0])
        d = flip @ d
        o = flip @ np.array(volume_node.GetOrigin())
        return cls(tuple(o.tolist()), tuple(volume_node.GetSpacing()), tuple(d.ravel().tolist()))


@dataclass(frozen=True)
class ArchCurve:
    """Dental arch centre line for one jaw, in LPS mm.

    points: (N, 3), ordered from the patient's RIGHT end to the LEFT end,
    resampled at a fixed arc-length step (step_mm).
    plane_normal: unit vector of the occlusal plane, pointing occlusal->apical for
    the lower jaw is NOT assumed; it always points SUPERIOR-ish (+z component).
    """

    jaw: Jaw
    points: np.ndarray
    step_mm: float
    plane_normal: tuple[float, float, float] = (0.0, 0.0, 1.0)

    @property
    def length_mm(self) -> float:
        return float(np.sum(np.linalg.norm(np.diff(self.points, axis=0), axis=1)))

    def tangents(self) -> np.ndarray:
        t = np.gradient(self.points, axis=0)
        return t / np.linalg.norm(t, axis=1, keepdims=True)


@dataclass
class Finding:
    level: Literal["INFO", "WARNING", "ERROR"]
    code: str
    message: str


@dataclass
class ToothSite:
    """A missing-tooth position that could take an implant (stage 3 output)."""

    fdi: int
    jaw: Jaw
    crest_lps: tuple[float, float, float]  # top of the alveolar ridge at the site centre
    axis_lps: tuple[float, float, float]  # unit vector along the ridge, pointing apically (into bone)
    buccal_lps: tuple[float, float, float]  # unit vector pointing buccally (toward cheek/lip)
    gap_mesiodistal_mm: float  # space between neighbouring teeth (crown level)
    bone_width_mm: dict[str, float] = field(default_factory=dict)  # depth label ("crest+2mm"...) -> width
    bone_height_mm: float = 0.0  # usable height along axis to the canal / sinus floor / cortex
    limit_structure: str = ""  # "mandibular canal", "sinus floor", "nasal floor", "inferior border"
    density_relative: float | None = None  # mean grey value in the bone core (CBCT, not true HU)
    neighbours: dict[str, int | None] = field(default_factory=dict)  # {"mesial": fdi, "distal": fdi}
    findings: list[Finding] = field(default_factory=list)


@dataclass(frozen=True)
class ImplantSpec:
    """One implant from the library."""

    system: str  # e.g. "Neodent GM Helix"
    reference: str  # manufacturer article number, "" if not verified
    diameter_mm: float  # nominal (platform/body) diameter
    length_mm: float  # nominal length, platform to apex
    apex_diameter_mm: float  # for the tapered body
    platform_diameter_mm: float


@dataclass
class PlannedImplant:
    """Stage 4 output for one site."""

    site_fdi: int
    spec: ImplantSpec
    platform_lps: tuple[float, float, float]
    apex_lps: tuple[float, float, float]
    status: Literal["planned", "needs-review", "not-possible"]
    clearances_mm: dict[str, float] = field(default_factory=dict)  # "mandibular canal": 2.4, ...
    findings: list[Finding] = field(default_factory=list)
    reason: str = ""  # why this size/position, in plain words
