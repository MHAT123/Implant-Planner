#!/usr/bin/env python3
"""Determinism and accuracy harness.

  accuracy:     python tools/evaluate.py accuracy --pred seg.nrrd --ref ref.nii.gz [--json out.json]
  determinism:  python tools/evaluate.py determinism -- <run_pipeline.py arguments without -o>
                runs the pipeline twice into fresh folders and compares every output byte for byte.
  dataset:      python tools/evaluate.py dataset data/<id>/cases.json --nnunet-model M [--max-cases N]
                runs the pipeline on every case with a reference and writes a metrics table.
Exit code 0 = pass.
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ImplantPlanner"))
sys.path.insert(0, str(ROOT / "tools"))

from ImplantPlannerLib.headless import sha256_file  # noqa: E402
from ImplantPlannerLib.report import dumps  # noqa: E402


def _read(path):
    import SimpleITK as sitk

    img = sitk.ReadImage(str(path))
    return sitk.GetArrayFromImage(img), img.GetSpacing()


def accuracy(pred: str, ref: str, label_map: dict[int, int] | None = None) -> dict:
    from ImplantPlannerLib.metrics import compare
    import numpy as np

    p, sp = _read(pred)
    r, _ = _read(ref)
    if label_map:
        lut = np.zeros(int(r.max()) + 1, dtype=np.uint8)
        for k, v in label_map.items():
            if int(k) < len(lut):
                lut[int(k)] = int(v)
        r = lut[r]
    labels = sorted({int(v) for v in np.unique(r)} - {0}) or None
    return compare(p.astype(np.uint8), r.astype(np.uint8), sp, labels)


def tree_hashes(folder: Path) -> dict[str, str]:
    return {p.relative_to(folder).as_posix(): sha256_file(p) for p in sorted(folder.rglob("*")) if p.is_file()}


def determinism(run_args: list[str], keep: str | None = None) -> dict:
    import run_pipeline

    base = Path(keep) if keep else Path(tempfile.mkdtemp(prefix="ip-det-"))
    hashes, codes = [], []
    for name in ("run1", "run2"):
        out = base / name
        # --no-cache: the second run must really recompute, not reuse the first run's segmentation.
        codes.append(run_pipeline.main(run_args + ["--no-cache", "-q", "-o", str(out)]))
        hashes.append(tree_hashes(out))
    differ = sorted(k for k in set(hashes[0]) | set(hashes[1]) if hashes[0].get(k) != hashes[1].get(k))
    return {"identical": not differ and bool(hashes[0]), "files": len(hashes[0]), "differ": differ,
            "exit_codes": codes, "folder": str(base)}


def dataset(cases_json: str, run_args: list[str], max_cases: int | None, out_dir: str) -> dict:
    import run_pipeline

    cases_path = Path(cases_json)
    cases = json.loads(cases_path.read_text())
    root = cases_path.parent
    rows = {}
    for case in [c for c in cases if c.get("labels")][: max_cases or None]:
        out = Path(out_dir) / case["case"]
        code = run_pipeline.main(["--cbct", str(root / case["image"]), "--no-stl", "--no-cache", "-o", str(out)] + run_args)
        seg = out / "segmentation.nrrd"
        rows[case["case"]] = {"exit": code, "metrics": accuracy(str(seg), str(root / case["labels"]),
                                                               case.get("label_map")) if seg.exists() else None}
    return rows


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a1 = sub.add_parser("accuracy"); a1.add_argument("--pred", required=True); a1.add_argument("--ref", required=True)
    a1.add_argument("--min-dice", type=float, default=0.0); a1.add_argument("--json")
    a2 = sub.add_parser("determinism"); a2.add_argument("--keep"); a2.add_argument("--json")
    a3 = sub.add_parser("dataset"); a3.add_argument("cases"); a3.add_argument("--max-cases", type=int)
    a3.add_argument("--out", default="eval-runs"); a3.add_argument("--json")
    rest: list[str] = []
    if "--" in argv:
        i = argv.index("--"); argv, rest = argv[:i], argv[i + 1:]
    a = ap.parse_args(argv)
    if a.cmd == "accuracy":
        res = accuracy(a.pred, a.ref)
        ok = all(r["dice"] is None or r["dice"] >= a.min_dice for r in res.values())
    elif a.cmd == "determinism":
        res = determinism(rest, a.keep)
        ok = res["identical"]
    else:
        res = dataset(a.cases, rest, a.max_cases, a.out)
        ok = all(r["exit"] == 0 for r in res.values())
    text = dumps(res)
    print(text)
    if a.json:
        Path(a.json).write_text(text + "\n")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
