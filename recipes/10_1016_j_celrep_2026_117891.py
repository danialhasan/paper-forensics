#!/usr/bin/env python3
"""Independent 1-command reproducibility check for PRNG sequence match.

Neutral scientific record (mathematical match & disclosure audit only; no claims of intent):
- Entry slug     : 10_1016_j_celrep_2026_117891
- Primary DOI    : 10.1016/j.celrep.2026.117891
- PMCID          : PMC13652110
- Journal / Year : Cell Reports (2026-09-22)
- Discoverer     : Blacklight (https://blacklight.science/posts/papers-report-rng-data/)
- Source data URL: https://pmc-oa-opendata.s3.amazonaws.com/PMC13652110.1/NIHMS2212242-supplement-2.xlsx
- Expected SHA256: 1301d0466036967e90d11dcec2bce0464b8f305a3c828afdc90b9c6f8be141a1
- PRNG recipe    : python_random_random (seeds 77, 42, 99, 55, 31) across 5 partial columns in Fig. 2H_right

Usage:
  python3 recipes/10_1016_j_celrep_2026_117891.py
  python3 recipes/10_1016_j_celrep_2026_117891.py --local-file /path/to/NIHMS2212242-supplement-2.xlsx
"""

from __future__ import annotations

import argparse
import hashlib
import random
import tempfile
import urllib.request
from pathlib import Path

import numpy as np
import openpyxl
from scipy.optimize import linprog

SOURCE_URL = "https://pmc-oa-opendata.s3.amazonaws.com/PMC13652110.1/NIHMS2212242-supplement-2.xlsx"
EXPECTED_SHA256 = "1301d0466036967e90d11dcec2bce0464b8f305a3c828afdc90b9c6f8be141a1"
FILENAME = "cell_reports_2026_PMC13652110_supplement2.xlsx"

SERIES_SPECS = [
    ("Mut2 NEG", 3, "NEG", 77, 0, 32),
    ("Mut1 NEG", 0, "NEG", 42, 0, 11),
    ("Mut1 POS", 0, "POS", 99, 1, 25),
    ("Mut2 POS", 3, "POS", 55, 1, 33),
    ("Mut3 POS", 6, "POS", 31, 1, 32),
]


def download_source(url: str, cache_dir: Path) -> tuple[Path, str]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    dest = cache_dir / FILENAME
    if not dest.exists() or dest.stat().st_size == 0:
        req = urllib.request.Request(url, headers={"User-Agent": "prng-forensics-repro/1.0"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            dest.write_bytes(resp.read())
    digest = hashlib.sha256(dest.read_bytes()).hexdigest()
    return dest, digest


def fit_series(sub: np.ndarray, u: np.ndarray) -> tuple[int, int, float, float, np.ndarray]:
    lo, hi = float(np.min(sub)), float(np.max(sub))
    # Try exact interior Chebyshev fit first, then robust OLS fallback
    mask = (sub > lo + 1e-9) & (sub < hi - 1e-9)
    ui, vi = u[mask], sub[mask]
    a_ub = np.vstack([
        np.column_stack([ui, np.ones(len(ui)), -np.ones(len(ui))]),
        np.column_stack([-ui, -np.ones(len(ui)), -np.ones(len(ui))]),
    ])
    b_ub = np.concatenate([vi, -vi])
    res = linprog([0.0, 0.0, 1.0], A_ub=a_ub, b_ub=b_ub, bounds=[(None, None), (None, None), (0.0, None)])
    a_lp, b_lp = float(res.x[0]), float(res.x[1])
    pred_lp = np.round(np.clip(a_lp * u + b_lp, lo, hi), 2)
    ex_lp = int(np.sum(np.abs(sub - pred_lp) < 1e-12))

    # Iterative trimmed OLS fit (best when minor boundary rounding exists)
    a_ols, b_ols = np.polyfit(u, sub, 1)
    for _ in range(3):
        inliers = np.argsort(np.abs(sub - (a_ols * u + b_ols)))[: int(0.85 * len(sub))]
        a_ols, b_ols = np.polyfit(u[inliers], sub[inliers], 1)
    pred_ols = np.round(np.clip(a_ols * u + b_ols, lo, hi), 2)
    ex_ols = int(np.sum(np.abs(sub - pred_ols) < 1e-12))

    if ex_lp >= ex_ols:
        pred = pred_lp
        exact = ex_lp
        max_inl_err = float(np.max(np.abs(vi - (a_lp * ui + b_lp))))
    else:
        pred = pred_ols
        exact = ex_ols
        max_inl_err = float(np.max(np.abs(vi - (a_ols * ui + b_ols))))

    within_001 = int(np.sum(np.abs(sub - pred) <= 0.0101))
    r_inl = abs(float(np.corrcoef(vi, ui)[0, 1]))
    return exact, within_001, r_inl, max_inl_err, pred


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify PRNG match for 10.1016/j.celrep.2026.117891.")
    parser.add_argument("--local-file", type=Path, default=None, help="Pre-downloaded local workbook")
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path(tempfile.gettempdir()) / "prng_verify_10_1016_j_celrep_2026_117891",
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
        rows = [list(r) for r in wb["Fig. 2H_right"].iter_rows(values_only=True)]
    finally:
        wb.close()

    print(f"Source file : {src_path} (sha256={sha[:16]}...)")
    print("Recipe      : python_random_random across 5 partial columns in Fig. 2H_right")

    total_exact = 0
    total_within_001 = 0
    total_cells = 0
    min_r = 1.0
    for label, col_group, group, seed, off, start_idx in SERIES_SPECS:
        vals = np.array(
            [float(r[col_group + 2]) for r in rows if r[col_group + 1] == group and r[col_group + 2] is not None],
            dtype=np.float64,
        )
        sub = vals[start_idx:]
        rng = random.Random(seed)
        u = np.array([rng.random() for _ in range(off + len(sub))], dtype=np.float64)[off : off + len(sub)]
        ex, w01, r_inl, max_inl_err, _ = fit_series(sub, u)
        total_exact += ex
        total_within_001 += w01
        total_cells += len(sub)
        min_r = min(min_r, r_inl)
        print(
            f"  {label:8s} seed={seed:2d} off={off} slice=[{start_idx:2d}:{len(vals):3d}] "
            f"exact={ex:3d}/{len(sub)} within_0.01={w01:3d}/{len(sub)} |r_inliers|={r_inl:.8f} inl_max_err={max_inl_err:.4f}"
        )

    print(f"Summary     : exact_cells={total_exact}/{total_cells} within_0.01={total_within_001}/{total_cells} min_|r_inliers|={min_r:.8f}")
    passed = (total_exact >= 590) and (total_within_001 == total_cells) and (min_r >= 0.9999)
    print("VERDICT:", "PASS" if passed else "FAIL")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
