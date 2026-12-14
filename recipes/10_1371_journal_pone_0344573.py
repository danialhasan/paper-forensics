#!/usr/bin/env python3
"""Independent 1-command reproducibility check for PRNG sequence match.

Neutral scientific record (mathematical match & disclosure audit only; no claims of intent):
- Entry slug     : 10_1371_journal_pone_0344573
- Primary DOI    : 10.1371/journal.pone.0344573
- PMCID          : PMC12965564
- Journal / Year : PLOS One (2026-03-06)
- Discoverer     : Blacklight (https://blacklight.science/posts/papers-report-rng-data/)
- Source data URL: https://zenodo.org/api/records/17702665/files/MLSS-Full%20Data.xlsx/content
- Expected SHA256: 5563e24001141846fafda7b7ae9c8d0ba00911da99d804a9f1c3cf6c24017281
- PRNG recipe    : numpy_mt19937_randn (np.random.RandomState(42).randn(315)) across all 21 columns

Usage:
  python3 recipes/10_1371_journal_pone_0344573.py
  python3 recipes/10_1371_journal_pone_0344573.py --local-file /path/to/MLSS-Full_Data.xlsx
"""

from __future__ import annotations

import argparse
import hashlib
import tempfile
import urllib.request
from pathlib import Path

import numpy as np
import openpyxl

SOURCE_URL = "https://zenodo.org/api/records/17702665/files/MLSS-Full%20Data.xlsx/content"
EXPECTED_SHA256 = "5563e24001141846fafda7b7ae9c8d0ba00911da99d804a9f1c3cf6c24017281"
FILENAME = "plos_pone_0344573_MLSS-Full_Data.xlsx"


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
    parser = argparse.ArgumentParser(description="Verify PRNG match for 10.1371/journal.pone.0344573.")
    parser.add_argument("--local-file", type=Path, default=None, help="Pre-downloaded local workbook")
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path(tempfile.gettempdir()) / "prng_verify_10_1371_journal_pone_0344573",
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
        rows = [list(r) for r in wb["Sheet1"].iter_rows(values_only=True)]
    finally:
        wb.close()

    z42 = np.random.RandomState(42).randn(315)
    total_exact = 0
    total_cells = 0
    max_err_all = 0.0
    headline_pub = None
    headline_rec = None

    # Columns 1..21 correspond to sequential 15-draw blocks (col 8 vMLaSS at offset 120, col 9 VLamax at offset 105)
    for col_idx in range(1, 22):
        offset = 120 if col_idx == 8 else (105 if col_idx == 9 else (col_idx - 1) * 15)
        vals = np.array([float(r[col_idx]) for r in rows[1:16]], dtype=np.float64)
        zi = z42[offset : offset + 15]
        fit_idx = [i for i in range(15) if not (col_idx == 18 and i == 7)]
        a, b = np.polyfit(zi[fit_idx], vals[fit_idx], 1)
        a_r, b_r = round(float(a), 2), round(float(b), 2)
        pred = np.abs(a_r * zi + b_r) if col_idx == 18 else (a_r * zi + b_r)
        err = np.abs(vals - pred)
        total_exact += int(np.sum(err <= 1e-10))
        total_cells += len(vals)
        max_err_all = max(max_err_all, float(np.max(err)))
        if col_idx == 1:
            headline_pub = vals
            headline_rec = pred

    assert headline_pub is not None and headline_rec is not None
    r_head = float(np.corrcoef(headline_pub, headline_rec)[0, 1])

    print(f"Source file : {src_path} (sha256={sha[:16]}...)")
    print("Recipe      : numpy_mt19937_randn(seed=42)[0:315] across 21 columns (15 rows each)")
    print("Headline    : Sheet1 'VO2_3000 (L/min)' = 0.25 * z42[0:15] + 3.58")
    print(f"Metrics     : exact_cells={total_exact}/{total_cells} max_abs_err={max_err_all:.3e} |r_headline|={abs(r_head):.10f}")
    print("First 8 points of VO2_3000 (published vs reconstructed vs abs_err):")
    for i in range(8):
        print(f"  [{i:2d}] pub={headline_pub[i]: .12f}  rec={headline_rec[i]: .12f}  err={abs(headline_pub[i] - headline_rec[i]):.3e}")

    passed = (total_exact == 315) and (max_err_all < 1e-10) and (abs(r_head) >= 0.99999999)
    print("VERDICT:", "PASS" if passed else "FAIL")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
