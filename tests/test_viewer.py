"""Tests for the viewer maths: arch detection, panoramic and cross-section reformat, measurements.

Synthetic phantoms always run. The real-CBCT tests run when the public Slicer
sample scan and its DentalSegmentator labels are available (set
IMPLANT_TEST_DATA to the folder holding pre_cbct.nii.gz and pre_labels.nii.gz).
"""

import hashlib
import os
from pathlib import Path

import numpy as np
import pytest

from ImplantPlannerLib import arch, measure, reformat
from ImplantPlannerLib.models import ArchCurve, VolumeGeometry

SP = 0.5
SHAPE = (80, 160, 160)  # k, j, i
GEOM = VolumeGeometry(origin=(-40.0, -40.0, 0.0), spacing=(SP, SP, SP))
# True arch: circular U around (0, CY), radius R, from PHI0 to PHI1 degrees
# (0 = patient right, 90 = anterior, 180 = patient left), ridge 7 mm wide.
CY, R, PHI0, PHI1, Z_TEETH, Z_CANAL = -2.0, 22.0, -15.0, 195.0, 22.0, 12.0


def _polar(x, y):
    phi = np.degrees(np.arctan2(-(y - CY), -x))
    phi = np.where(phi < -90, phi + 360, phi)
    return np.hypot(x, y - CY), phi


def true_arch(n=2000):
    phi = np.radians(np.linspace(PHI0, PHI1, n))
    return np.stack([-R * np.cos(phi), CY - R * np.sin(phi), np.full(n, Z_TEETH)], axis=1)


def phantom():
    kk, jj, ii = np.indices(SHAPE)
    lps = GEOM.ijk_to_lps(np.stack([ii, jj, kk], -1).reshape(-1, 3).astype(float)).reshape(*SHAPE, 3)
    x, y, z = lps[..., 0], lps[..., 1], lps[..., 2]
    r, phi = _polar(x, y)
    on_arch = (np.abs(r - R) <= 3.5) & (phi >= PHI0) & (phi <= PHI1)
    labels = np.zeros(SHAPE, np.uint8)
    vol = np.full(SHAPE, 100.0)
    bone = on_arch & (z >= 5) & (z < 18)
    teeth = on_arch & (z >= 18) & (z <= 26)
    canal = on_arch & ((phi <= 60) | (phi >= 120)) & (np.abs(r - R) <= 1.2) & (np.abs(z - Z_CANAL) <= 1.2)
    labels[bone] = 2
    labels[teeth] = 4
    labels[canal] = 5
    vol[bone] = 1000.0
    vol[teeth] = 2500.0
    vol[canal] = 300.0
    return vol, labels


@pytest.fixture(scope="module")
def ph():
    return phantom()


def test_trilinear_is_exact_on_linear_field():
    kk, jj, ii = np.indices((10, 11, 12)).astype(float)
    g = VolumeGeometry(origin=(5.0, -3.0, 2.0), spacing=(0.3, 0.4, 0.5))
    vol = 2 * ii + 3 * jj - kk
    pts = g.ijk_to_lps(np.array([[1.25, 2.5, 3.75], [0, 0, 0], [11, 10, 9], [5.5, 5.5, 5.5]]))
    got = reformat.sample(vol, g, pts)
    want = np.array([2 * 1.25 + 3 * 2.5 - 3.75, 0, 22 + 30 - 9, 11 + 16.5 - 5.5])
    assert np.allclose(got, want)
    assert reformat.sample(vol, g, g.ijk_to_lps(np.array([[-2.0, 0, 0]])), fill=-7)[0] == -7


def test_arch_follows_true_curve(ph):
    vol, labels = ph
    curve, facts = arch.detect_arch(labels, GEOM, "lower", volume=vol)
    assert facts["source"] == "teeth segmentation"
    truth = true_arch()
    d = np.min(np.linalg.norm(curve.points[:, None, :2] - truth[None, :, :2], axis=2), axis=1)
    assert np.median(d) < 0.5 and np.percentile(d, 95) < 1.0, d.max()
    assert abs(np.median(curve.points[:, 2]) - Z_TEETH) < 1.0
    # ordered patient right (-x) to left (+x), fixed step
    assert curve.points[0, 0] < curve.points[-1, 0]
    steps = np.linalg.norm(np.diff(curve.points, axis=0), axis=1)
    assert np.allclose(steps, curve.step_mm, atol=0.02)  # chord of a 0.5 mm arc step
    assert curve.plane_normal[2] > 0.99


def test_arch_intensity_fallback_without_segmentation(ph):
    vol, _ = ph
    curve, facts = arch.detect_arch(None, GEOM, "lower", volume=vol)
    assert facts["source"].startswith("intensity")
    truth = true_arch()
    d = np.min(np.linalg.norm(curve.points[:, None, :2] - truth[None, :, :2], axis=2), axis=1)
    assert np.percentile(d, 95) < 1.0


def test_buccal_points_outward(ph):
    vol, labels = ph
    curve, _ = arch.detect_arch(labels, GEOM, "lower", volume=vol)
    _, b, up = reformat.arch_frames(curve)
    mid = len(curve.points) // 2
    assert b[mid, 1] < -0.95  # anterior: buccal = -y (toward the lips)
    q = len(curve.points) // 5
    assert b[q, 0] < -0.5 and b[-q, 0] > 0.5  # sides: toward the cheeks


def test_panoramic_shows_canal_at_true_height(ph):
    vol, labels = ph
    curve, _ = arch.detect_arch(labels, GEOM, "lower", volume=vol)
    pano = reformat.panoramic(vol, GEOM, curve, above_mm=10, below_mm=15, pixel_mm=0.25, slab_mm=4)
    canal = reformat.canal_projection(labels, GEOM, curve, pano, slab_mm=4)
    rows = np.where(canal.any(axis=1))[0]
    heights = pano.lps[rows, pano.lps.shape[1] // 4, 2]
    assert abs(np.median(heights) - Z_CANAL) < 0.6
    # canal on both sides, none in the incisor region
    cols = np.where(canal.any(axis=0))[0]
    mid = pano.image.shape[1] // 2
    assert (cols < mid).any() and (cols > mid).any()
    assert not canal[:, mid - 10 : mid + 10].any()
    # teeth brighter than bone in the pano
    r_teeth = int(round((10 - (Z_TEETH - curve.points[0, 2])) / 0.25))
    assert pano.image[r_teeth, mid] > 2000


def test_cross_section_centred_and_measures_true_mm(ph):
    vol, labels = ph
    curve, _ = arch.detect_arch(labels, GEOM, "lower", volume=vol)
    cs = reformat.cross_section(labels.astype(float), GEOM, curve, curve.length_mm / 2,
                                width_mm=20, above_mm=10, below_mm=20, pixel_mm=0.1, order=0)
    teeth_cols = np.where((cs.image == 4).any(axis=0))[0]
    width_mm = (teeth_cols.max() - teeth_cols.min() + 1) * cs.pixel_mm
    assert 6.0 <= width_mm <= 8.0  # phantom ridge is 7 mm wide
    centre_col = (teeth_cols.max() + teeth_cols.min()) / 2
    assert abs(centre_col - (cs.image.shape[1] - 1) / 2) * cs.pixel_mm < 0.6
    # pixel->LPS mapping gives true distances
    a, b = cs.pixel_to_lps(0, 0), cs.pixel_to_lps(100, 0)
    assert abs(measure.distance_mm(a, b) - 10.0) < 1e-9


def test_measurements():
    assert measure.distance_mm((0, 0, 0), (3, 4, 0)) == 5.0
    assert abs(measure.angle_deg((1, 0, 0), (0, 0, 0), (0, 1, 0)) - 90) < 1e-9
    labels = np.zeros((20, 20, 20), np.uint8)
    labels[10, 10, 15] = 5
    g = VolumeGeometry(origin=(0, 0, 0), spacing=(0.5, 0.5, 0.5))
    d, p = measure.nearest_label_distance((7.5, 5.0, 2.0), labels, g)
    assert abs(d - 3.0) < 1e-9 and np.allclose(p, (7.5, 5.0, 5.0))
    assert measure.nearest_label_distance((0, 0, 0), np.zeros_like(labels), g)[0] == float("inf")
    vol = np.full((20, 20, 20), 7.0)
    assert measure.mean_density(vol, g, (5, 5, 5), 1.5) == 7.0
    s, v = measure.line_profile(vol, g, (1, 1, 1), (1, 1, 3), step_mm=0.5)
    assert len(s) == 5 and np.all(v == 7.0)


def _digest(*arrays):
    h = hashlib.sha256()
    for a in arrays:
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


def test_deterministic(ph):
    vol, labels = ph
    out = []
    for _ in range(2):
        c, _ = arch.detect_arch(labels, GEOM, "lower", volume=vol)
        p = reformat.panoramic(vol, GEOM, c, pixel_mm=0.5)
        x = reformat.cross_section(vol, GEOM, c, 20.0)
        out.append(_digest(c.points, p.image, x.image))
    assert out[0] == out[1]


# ---------------------------------------------------------------- real CBCT
DATA = Path(os.environ.get("IMPLANT_TEST_DATA", "/mnt/project-files/implant-planner/test-data"))
needs_data = pytest.mark.skipif(
    not (DATA / "pre_cbct.nii.gz").exists() or not (DATA / "pre_labels.nii.gz").exists(),
    reason="public Slicer sample CBCT not available",
)


@pytest.fixture(scope="module")
def real():
    sitk = pytest.importorskip("SimpleITK")
    img = sitk.ReadImage(str(DATA / "pre_cbct.nii.gz"))
    vol = sitk.GetArrayFromImage(img).astype(np.float64)
    labels = sitk.GetArrayFromImage(sitk.ReadImage(str(DATA / "pre_labels.nii.gz")))
    return vol, labels, VolumeGeometry.from_sitk(img)


@needs_data
@pytest.mark.parametrize("jaw,teeth", [("lower", 4), ("upper", 3)])
def test_real_arch_runs_through_teeth(real, jaw, teeth):
    vol, labels, g = real
    curve, facts = arch.detect_arch(labels, g, jaw, volume=vol)
    assert 70 < curve.length_mm < 140, facts
    pts = measure.label_points(labels, g, teeth)
    pts = pts[:: max(1, len(pts) // 20000)]
    d = np.array([np.min(np.linalg.norm(pts - p, axis=1)) for p in curve.points[::4]])
    assert np.median(d) < 1.0 and np.percentile(d, 90) < 3.0, (np.median(d), np.percentile(d, 90))


@needs_data
def test_real_arch_from_intensity_alone(real):
    vol, labels, g = real
    seg_curve, _ = arch.detect_arch(labels, g, "lower", volume=vol)
    thr_curve, facts = arch.detect_arch(None, g, "lower", volume=vol)
    d = np.array([np.min(np.linalg.norm(seg_curve.points[:, :2] - p[:2], axis=1)) for p in thr_curve.points])
    assert np.median(d) < 3.0, facts


@needs_data
def test_real_canal_overlay_and_cross_section(real):
    vol, labels, g = real
    curve, _ = arch.detect_arch(labels, g, "lower", volume=vol)
    pano = reformat.panoramic(vol, g, curve, pixel_mm=0.5)
    canal = reformat.canal_projection(labels, g, curve, pano)
    cols = np.where(canal.any(axis=0))[0]
    mid = pano.image.shape[1] // 2
    assert (cols < mid).sum() > 20 and (cols > mid).sum() > 20  # both canals visible
    # canal lies below the teeth in the panoramic
    tooth = reformat.canal_projection(labels, g, curve, pano, label_value=4)
    assert np.median(np.where(canal)[0]) > np.median(np.where(tooth)[0])
    # a cross-section through the right premolar/molar region cuts the canal inside the mandible
    hit = 0
    for a in np.arange(5.0, 30.0, 2.5):
        cs = reformat.cross_section(labels.astype(float), g, curve, float(a), order=0)
        if (cs.image == 5).any():
            hit += 1
            rows, cols_ = np.where(cs.image == 5)
            assert (cs.image[:, :] == 2).any()
    assert hit >= 3


@needs_data
def test_real_deterministic(real):
    vol, labels, g = real
    digests = []
    for _ in range(2):
        c, _ = arch.detect_arch(labels, g, "lower", volume=vol)
        p = reformat.panoramic(vol, g, c, pixel_mm=0.5)
        digests.append(_digest(c.points, p.image))
    assert digests[0] == digests[1]
