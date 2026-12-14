#!/usr/bin/env python3
"""Independent 1-command reproducibility check for PRNG sequence match.

Neutral scientific record (mathematical match & disclosure audit only; no claims of intent):
- Entry slug     : 10_1038_s43856_026_01395_y
- Primary DOI    : 10.1038/s43856-026-01395-y
- PMCID          : PMC13069039
- Journal / Year : Communications Medicine (2026-03-02)
- Discoverer     : Blacklight (https://blacklight.science/posts/papers-report-rng-data/)
- Source data URL: https://static-content.springer.com/esm/art%3A10.1038%2Fs43856-026-01395-y/MediaObjects/43856_2026_1395_MOESM2_ESM.xlsx
- Expected SHA256: bd2439383c3d6d674b695777a128113fcd9ec224990117627e8a545791b4cc03
- PRNG recipe    : numpy_pcg64_normal (np.random.default_rng(42).standard_normal(528)) across 33 rows x 16 folds

Usage:
  python3 recipes/10_1038_s43856_026_01395_y.py
  python3 recipes/10_1038_s43856_026_01395_y.py --local-file /path/to/43856_2026_1395_MOESM2_ESM.xlsx
"""

from __future__ import annotations

import argparse
import hashlib
import tempfile
import urllib.request
from pathlib import Path

import numpy as np
import openpyxl
from scipy.optimize import linprog

SOURCE_URL = "https://static-content.springer.com/esm/art%3A10.1038%2Fs43856-026-01395-y/MediaObjects/43856_2026_1395_MOESM2_ESM.xlsx"
EXPECTED_SHA256 = "bd2439383c3d6d674b695777a128113fcd9ec224990117627e8a545791b4cc03"
FILENAME = "comm_med_2026_s43856_026_01395_y_MOESM2.xlsx"


def download_source(url: str, cache_dir: Path) -> tuple[Path, str]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    dest = cache_dir / FILENAME
    if not dest.exists() or dest.stat().st_size == 0:
        req = urllib.request.Request(url, headers={"User-Agent": "prng-forensics-repro/1.0"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            dest.write_bytes(resp.read())
    digest = hashlib.sha256(dest.read_bytes()).hexdigest()
    return dest, digest


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify PRNG match for 10.1038/s43856-026-01395-y.")
    parser.add_argument("--local-file", type=Path, default=None, help="Pre-downloaded local workbook")
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path(tempfile.gettempdir()) / "prng_verify_10_1038_s43856_026_01395_y",
    )
    args = parser.parse_args()

    if args.local_file is not None:
        src_path = args.local_file
        sha = hashlib.sha256(src_path.read_bytes()).hexdigest()
    else:
        src_path, sha = download_source(SOURCE_URL, args.cache_dir)

    if sha != EXPECTED_SHA256:
        print(f"SHA256 mismatch: expected {EXPECTED_SHA256}, got {sha}")
        print("VERDICT: FAIL")
        return 1

    wb = openpyxl.load_workbook(src_path, data_only=True, read_only=True)
    try:
        rows = [list(r) for r in wb["Source Data Fig 6(a)"].iter_rows(values_only=True)]
    finally:
        wb.close()

    z = np.random.default_rng(42).standard_normal(33 * 16)
    exact_rows = 0
    exact_cells = 0
    min_r = 1.0
    max_cheb_err = 0.0
    headline_pub = None
    headline_rec = None

    for i in range(33):
        vals = np.array([float(x) for x in rows[2 + i][6:22]], dtype=np.float64)
        zi = z[i * 16 : (i + 1) * 16]
        # Exact Chebyshev L-infinity affine fit verifying every 2-decimal cell lies within 0.005 half-ULP
        a_ub = np.vstack([
            np.column_stack([zi, np.ones(16), -np.ones(16)]),
            np.column_stack([-zi, -np.ones(16), -np.ones(16)]),
        ])
        b_ub = np.concatenate([vals, -vals])
        res = linprog([0.0, 0.0, 1.0], A_ub=a_ub, b_ub=b_ub, bounds=[(None, None), (None, None), (0.0, None)])
        a_opt, b_opt, t_min = float(res.x[0]), float(res.x[1]), float(res.x[2])
        rec = np.round(a_opt * zi + b_opt, 2)
        n_ex = int(np.sum(np.abs(vals - rec) < 1e-12))
        if n_ex == 16:
            exact_rows += 1
        exact_cells += n_ex
        max_cheb_err = max(max_cheb_err, t_min)
        min_r = min(min_r, abs(float(np.corrcoef(vals, zi)[0, 1])))
        if i == 30:
            headline_pub = vals
            headline_rec = rec

    assert headline_pub is not None and headline_rec is not None
    print(f"Source file : {src_path} (sha256={sha[:16]}...)")
    print("Recipe      : numpy_pcg64_normal(seed=42)[0:528] across 33 rows x 16 folds (row-oriented)")
    print("Sheet       : Source Data Fig 6(a), rows 3-35, columns G-V (Fold_01..Fold_16)")
    print(
        f"Metrics     : exact_rows={exact_rows}/33 exact_cells={exact_cells}/528 "
        f"max_cheb_unrounded_err={max_cheb_err:.5f} min_|r|={min_r:.8f}"
    )
    print("First 8 folds of headline row 33 (published vs reconstructed vs round_err):")
    for i in range(8):
        print(f"  [Fold_{i + 1:02d}] pub={headline_pub[i]: .2f}  rec={headline_rec[i]: .2f}  err={abs(headline_pub[i] - headline_rec[i]):.3e}")

    passed = (exact_rows == 33) and (exact_cells == 528) and (min_r >= 0.999)
    print("VERDICT:", "PASS" if passed else "FAIL")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
