"""Check an intraoral scan (STL) before it is used."""

from __future__ import annotations

import hashlib
import os
import struct
from pathlib import Path

import numpy as np

from .report import CheckReport

# A dental arch is roughly 40-80 mm across. Far smaller usually means the file
# is in centimetres or metres; far larger means it is not a dental scan.
MIN_ARCH_MM = 10.0
MAX_ARCH_MM = 150.0


def read_stl(path: str | os.PathLike) -> np.ndarray:
    """Return triangles as an (n, 3, 3) float64 array. Reads binary and ASCII STL."""
    data = Path(path).read_bytes()
    if len(data) >= 84:
        (count,) = struct.unpack_from("<I", data, 80)
        if 84 + 50 * count == len(data):
            rec = np.dtype(
                [("normal", "<f4", (3,)), ("v", "<f4", (3, 3)), ("attr", "<u2")]
            )
            arr = np.frombuffer(data, dtype=rec, count=count, offset=84)
            return arr["v"].astype(np.float64)
    text = data.decode("ascii", errors="strict")
    verts = [
        [float(x) for x in line.split()[1:4]]
        for line in text.splitlines()
        if line.strip().startswith("vertex")
    ]
    if len(verts) % 3:
        raise ValueError("ASCII STL has an incomplete triangle.")
    return np.array(verts, dtype=np.float64).reshape(-1, 3, 3)


def check_stl(path: str | os.PathLike, label: str = "Intraoral scan (STL)") -> CheckReport:
    report = CheckReport(subject=label)
    path = Path(path)
    if not path.is_file():
        report.error("file-missing", f"File not found: {path}")
        return report
    try:
        tris = read_stl(path)
    except (ValueError, UnicodeDecodeError) as exc:
        report.error("unreadable", f"Not a readable STL file ({exc}).")
        return report

    if len(tris) == 0:
        report.error("empty", "The STL file has no triangles.")
        return report
    if not np.all(np.isfinite(tris)):
        report.error("invalid-coordinates", "The STL contains invalid (NaN or infinite) coordinates.")
        return report

    pts = tris.reshape(-1, 3)
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    size = hi - lo
    largest = float(size.max())
    if largest < MIN_ARCH_MM:
        report.error(
            "units",
            f"The scan is only {largest:.2f} units across. It is probably in centimetres or metres, "
            "not millimetres; re-export it in millimetres.",
        )
    elif largest > MAX_ARCH_MM:
        report.warn("too-large", f"The scan is {largest:.0f} mm across, larger than a dental arch.")

    area = 0.5 * np.linalg.norm(np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]), axis=1)
    degenerate = int(np.sum(area < 1e-9))
    if degenerate:
        report.info("degenerate", f"{degenerate} zero-area triangles (harmless, ignored).")

    open_edges = _count_open_edges(tris)
    if open_edges:
        report.info(
            "open-surface",
            "The scan is an open surface, as intraoral scans normally are.",
        )

    report.facts.update(
        {
            "triangles": int(len(tris)),
            "bounding_box_mm": [round(float(v), 3) for v in size],
            "open_edges": open_edges,
            "fingerprint_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
    )
    if report.ok:
        report.info(
            "mesh-ok",
            f"{len(tris):,} triangles, {size[0]:.1f} x {size[1]:.1f} x {size[2]:.1f} mm.",
        )
    return report


def _count_open_edges(tris: np.ndarray) -> int:
    """Edges used by only one triangle (vertices matched to 1 micrometre)."""
    v = np.round(tris.reshape(-1, 3) * 1000).astype(np.int64)
    _, idx = np.unique(v, axis=0, return_inverse=True)
    idx = idx.reshape(-1, 3)
    edges = np.concatenate([idx[:, [0, 1]], idx[:, [1, 2]], idx[:, [2, 0]]])
    edges.sort(axis=1)
    _, counts = np.unique(edges, axis=0, return_counts=True)
    return int(np.sum(counts == 1))
