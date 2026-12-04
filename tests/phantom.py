"""Synthetic jaw phantom with known ground truth (labels 1-5), for headless tests.

Fully deterministic: no random numbers. Geometry, in a 0.5 mm grid:
maxilla slab on top, U-shaped mandible below, tooth cylinders on each arch,
and two mandibular canals (tubes) inside the mandible, one per side.
"""
from __future__ import annotations

import numpy as np

SHAPE_ZYX = (60, 120, 140)
SPACING = 0.5


def make_phantom():
    z, y, x = np.indices(SHAPE_ZYX, dtype=np.float64)
    labels = np.zeros(SHAPE_ZYX, np.uint8)
    cx = SHAPE_ZYX[2] / 2
    # U-shaped arch: y = y0 + k * (x - cx)^2, thickness 14 voxels
    arch_y = 20 + 0.012 * (x - cx) ** 2
    on_arch = (np.abs(y - arch_y) < 7) & (np.abs(x - cx) < 60)
    labels[on_arch & (z < 22)] = 2  # mandible
    labels[on_arch & (z >= 40)] = 1  # maxilla
    for tx in range(-50, 51, 20):  # teeth: cylinders on the arch
        ty = 20 + 0.012 * tx ** 2
        cyl = (x - cx - tx) ** 2 + (y - ty) ** 2 < 16
        labels[cyl & (z >= 22) & (z < 29)] = 4
        labels[cyl & (z >= 33) & (z < 40)] = 3
    for side in (-1, 1):  # canals: tubes at z=10 inside each half of the mandible
        half = (side * (x - cx) > 8) & (np.abs(x - cx) < 56)
        tube = ((y - arch_y) ** 2 + (z - 10) ** 2 < 5) & half
        labels[tube] = 5
    intensity = {0: 0, 1: 1200, 2: 1300, 3: 2500, 4: 2500, 5: 300}
    image = np.zeros(SHAPE_ZYX, np.int16)
    for v, hu in intensity.items():
        image[labels == v] = hu
    return image, labels


def write_phantom(folder):
    import SimpleITK as sitk
    from pathlib import Path

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    image, labels = make_phantom()
    paths = {}
    for name, arr in (("cbct", image), ("labels", labels)):
        img = sitk.GetImageFromArray(arr)
        img.SetSpacing((SPACING,) * 3)
        img.SetOrigin((-35.0, -10.0, -15.0))
        p = folder / f"phantom_{name}.nrrd"
        sitk.WriteImage(img, str(p), False)
        paths[name] = p
    return paths
