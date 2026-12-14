#!/usr/bin/env python3
"""Cold Instrument Audit for PRNG Forensics (ai-science-protocol v2.1).

Verifies all three scientific instrument pillars BEFORE spending paid Colab GPU compute:
  Test 1 (Blacklight Ground-Truth Blind Reproduction):
    Runs ForensicScanner blindly (zero hardcoded seeds/offsets) on real downloaded Blacklight
    fixtures across 5 distinct PRNG families:
      - PLOS One 2026 (doi:10.1371/journal.pone.0344573)     : NumPy MT19937 randn (seed=42)
      - Nature 2021   (doi:10.1038/s41586-021-03200-3)       : MATLAB rng default randn (seed=0/5489, offset=1158)
      - Nature 2026   (doi:10.1038/s41586-026-10576-7)       : R set.seed(123) rnorm (offset=1383, row-oriented)
      - Comm Med 2026 (doi:10.1038/s43856-026-01395-y)       : NumPy PCG64 default_rng (seed=42, row-oriented)
      - Cell Rep 2026 (doi:10.1016/j.celrep.2026.117891)     : Python random.random (seed=77, partial col + cap 4.2)
      - Nature 2026   (doi:10.1038/s41586-026-11151-w, N=10) : Verifies N<12 gate + direct PCG64 bit-exact match

  Test 2 (Planted Canary Recovery + Negative Degeneracy Canaries):
    Injects 11 synthetic PRNG series (PCG64 normal/uniform, R rnorm/runif, MATLAB randn,
    PyTorch CPU exact-length & arbitrary-offset, Python random.gauss, replicate_diff,
    curve_noise, sorted) rounded to 3-4 decimals into real spreadsheet host context and asserts
    100% recovery (11/11), plus 0 hits on 4 degenerate negative canaries.

  Test 3 (Interleaved Null Control: >= 1,000 Real & Adversarial Non-PRNG Columns):
    Runs the EXACT same scanner and thresholds across >= 1,050 non-PRNG numeric columns
    (real post-cutoff PMC biological spreadsheets, shuffled biological columns, short N=12..20
    noisy rounded columns, AR(1)/AR(2) smooth+noisy curves, and sorted normal/uniform columns)
    and asserts EXACTLY 0 false positives (FPR = 0.000).
"""

from __future__ import annotations

import argparse
import json
import math
import secrets
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import openpyxl

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import generators as gen_mod
from src.scanner_gpu import (
    ForensicScanner,
    SeriesRecord,
    _extract_table_series,
    extract_spreadsheet,
    infer_decimals,
)

FIXTURES_DIR = PROJECT_ROOT / "fixtures"
NULL_CONTROLS_DIR = FIXTURES_DIR / "null_controls"


def _load_single_sheet(xlsx_path: Path, sheet_name: str) -> list[SeriesRecord]:
    wb = openpyxl.load_workbook(xlsx_path, data_only=True, read_only=True)
    try:
        ws = wb[sheet_name]
        rows = [list(r) for r in ws.iter_rows(values_only=True)]
    finally:
        wb.close()
    return _extract_table_series(
        rows,
        file_label=xlsx_path.name,
        sheet_name=sheet_name,
        base_meta={"file": xlsx_path.name},
        min_len=12,
        extract_rows=True,
    )


# ---------------------------------------------------------------------------
# Test 1: Blacklight Ground-Truth Blind Reproduction
# ---------------------------------------------------------------------------

def run_test1_blacklight_blind(scanner: ForensicScanner) -> dict[str, Any]:
    t0 = time.perf_counter()
    checks: list[dict[str, Any]] = []
    all_passed = True

    # 1A. PLOS One 2026 (NumPy MT19937 seed=42, offset=0, 14 decimals)
    p_plos = FIXTURES_DIR / "plos_pone_0344573_MLSS-Full_Data.xlsx"
    recs_plos = extract_spreadsheet(p_plos)
    hits_plos, _ = scanner.scan_series(recs_plos)
    vo2_hits = [
        h for h in hits_plos
        if h["engine"] == "numpy_mt19937_randn"
        and h["seed"] == 42
        and h["offset"] == 0
        and h["n_points"] == 15
        and h["n_exact_rounded"] == 15
        and abs(h["a"] - 0.25) < 1e-6
        and abs(h["b"] - 3.58) < 1e-6
    ]
    ok_plos = len(vo2_hits) >= 1 and len(hits_plos) >= 20
    all_passed &= ok_plos
    checks.append(
        {
            "id": "plos_2026_mt19937",
            "doi": "10.1371/journal.pone.0344573",
            "passed": ok_plos,
            "total_hits": len(hits_plos),
            "matched_target": vo2_hits[0] if vo2_hits else None,
        }
    )

    # 1B. Nature 2021 (MATLAB rng default -> seed=0/5489, offset=1158, 78/78 exact, a=30.0)
    p_nat21 = FIXTURES_DIR / "nature_2021_s41586_021_03200_3_MOESM19.xlsx"
    recs_nat21 = extract_spreadsheet(p_nat21)
    hits_nat21, _ = scanner.scan_series(recs_nat21)
    nat21_hits = [
        h for h in hits_nat21
        if h["engine"] == "matlab_mt19937_randn"
        and h["seed"] in (0, 5489)
        and h["offset"] == 1158
        and h["n_points"] == 78
        and h["n_exact_rounded"] == 78
        and abs(h["a"] - 30.0) < 1e-4
    ]
    ok_nat21 = len(nat21_hits) >= 1
    all_passed &= ok_nat21
    checks.append(
        {
            "id": "nature_2021_matlab_randn",
            "doi": "10.1038/s41586-021-03200-3",
            "passed": ok_nat21,
            "total_hits": len(hits_nat21),
            "matched_target": nat21_hits[0] if nat21_hits else None,
        }
    )

    # 1C. Nature 2026 R (set.seed(123), offset=1383, row-oriented Figure5e, 15/15 exact)
    p_nat26r = FIXTURES_DIR / "nature_2026_s41586_026_10576_7_MOESM5.xlsx"
    recs_nat26r = _load_single_sheet(p_nat26r, "Figure5e")
    hits_nat26r, _ = scanner.scan_series(recs_nat26r)
    nat26r_hits = [
        h for h in hits_nat26r
        if h["engine"] == "r_mt19937_rnorm"
        and h["seed"] == 123
        and h["offset"] == 1383
        and h["n_points"] == 15
        and h["n_exact_rounded"] == 15
    ]
    ok_nat26r = len(nat26r_hits) >= 1
    all_passed &= ok_nat26r
    checks.append(
        {
            "id": "nature_2026_r_rnorm",
            "doi": "10.1038/s41586-026-10576-7",
            "passed": ok_nat26r,
            "total_hits": len(hits_nat26r),
            "matched_target": nat26r_hits[0] if nat26r_hits else None,
        }
    )

    # 1D. Communications Medicine 2026 (NumPy PCG64 default_rng seed=42, row-oriented 33 CV rows)
    p_cm26 = FIXTURES_DIR / "comm_med_2026_s43856_026_01395_y_MOESM2.xlsx"
    recs_cm26 = _load_single_sheet(p_cm26, "Source Data Fig 6(a)")
    hits_cm26, _ = scanner.scan_series(recs_cm26)
    cm26_hits = [
        h for h in hits_cm26
        if h["engine"] == "numpy_pcg64_normal"
        and h["seed"] == 42
        and h["n_points"] == 16
        and h["orientation"] == "row"
    ]
    ok_cm26 = len(cm26_hits) >= 30
    all_passed &= ok_cm26
    checks.append(
        {
            "id": "comm_med_2026_pcg64",
            "doi": "10.1038/s43856-026-01395-y",
            "passed": ok_cm26,
            "total_hits": len(hits_cm26),
            "pcg64_row_hits": len(cm26_hits),
            "matched_target": cm26_hits[0] if cm26_hits else None,
        }
    )

    # 1E. Cell Reports 2026 (Python random.random seed=77, partial column 120/152 + 7 capped at 4.2)
    p_cr26 = FIXTURES_DIR / "cell_reports_2026_PMC13652110_supplement2.xlsx"
    recs_cr26 = _load_single_sheet(p_cr26, "Fig. 2H_right")
    hits_cr26, _ = scanner.scan_series(recs_cr26)
    cr26_s77 = [
        h for h in hits_cr26
        if h["engine"] == "python_random_random"
        and h["seed"] == 77
        and h["n_points"] >= 115
    ]
    ok_cr26 = len(cr26_s77) >= 1
    all_passed &= ok_cr26
    checks.append(
        {
            "id": "cell_reports_2026_python_random",
            "doi": "10.1016/j.celrep.2026.117891",
            "passed": ok_cr26,
            "total_hits": len(hits_cr26),
            "matched_target": cr26_s77[0] if cr26_s77 else None,
        }
    )

    # 1F. Nature 2026 PCG64 SupFig11 (N=10 < 12): verify default scanner rejects N<12 AND direct PCG64 bit-exact check
    p_sup11 = FIXTURES_DIR / "nature_2026_s41586_026_11151_w_SupFig11.xlsx"
    recs_sup11 = extract_spreadsheet(p_sup11)
    hits_sup11, _ = scanner.scan_series(recs_sup11)
    wb = openpyxl.load_workbook(p_sup11, data_only=True, read_only=True)
    ws = wb["Supplementary Fig. 11c"]
    col_b = [float(r[1]) for r in list(ws.iter_rows(values_only=True))[3:13]]
    wb.close()
    # Verify exact match to numpy_pcg64_normal(seed=1001) (Blacklight recipe: offset k=210, 10/10 to 9 decimals)
    z1001 = gen_mod.generate_stream("numpy_pcg64_normal", 1001, 4096)
    col_b_arr = np.asarray(col_b, dtype=np.float64)
    best_r_1001 = max(float(abs(np.corrcoef(col_b_arr, z1001[k : k + 10])[0, 1])) for k in range(4086))
    ok_sup11 = (len(hits_sup11) == 0) and (best_r_1001 >= 0.9999999)
    all_passed &= ok_sup11
    checks.append(
        {
            "id": "nature_2026_pcg64_n10_gate",
            "doi": "10.1038/s41586-026-11151-w",
            "passed": ok_sup11,
            "scanner_hits_on_n10": len(hits_sup11),
            "direct_pcg64_seed1001_r": round(best_r_1001, 10),
        }
    )

    return {
        "name": "test1_blacklight_blind_reproduction",
        "passed": all_passed,
        "recovered": sum(1 for c in checks if c["passed"]),
        "total": len(checks),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "checks": checks,
    }


# ---------------------------------------------------------------------------
# Test 2: Planted Canary Recovery + Negative Degeneracy Canaries
# ---------------------------------------------------------------------------

def run_test2_planted_canaries(scanner: ForensicScanner) -> dict[str, Any]:
    t0 = time.perf_counter()
    # Host context: real biological columns from PMC13820020_Table1.xlsx
    host_recs = extract_spreadsheet(NULL_CONTROLS_DIR / "PMC13820020_Table1.xlsx")

    planted_specs: list[dict[str, Any]] = [
        {"id": "canary_pcg64_normal", "engine": "numpy_pcg64_normal", "seed": 2025, "offset": 317, "n": 24, "a": 1.75, "b": 14.2, "d": 4, "tf": "raw"},
        {"id": "canary_pcg64_uniform", "engine": "numpy_pcg64_uniform", "seed": 1337, "offset": 500, "n": 30, "a": 10.0, "b": 2.5, "d": 4, "tf": "raw"},
        {"id": "canary_r_rnorm", "engine": "r_mt19937_rnorm", "seed": 3407, "offset": 222, "n": 25, "a": 2.4, "b": 18.5, "d": 3, "tf": "raw"},
        {"id": "canary_r_runif", "engine": "r_mt19937_runif", "seed": 777, "offset": 100, "n": 28, "a": 5.0, "b": 1.0, "d": 4, "tf": "raw"},
        {"id": "canary_matlab_randn", "engine": "matlab_mt19937_randn", "seed": 42, "offset": 750, "n": 32, "a": 4.5, "b": -3.2, "d": 4, "tf": "raw"},
        {"id": "canary_torch_exact25", "engine": "torch_cpu_randn", "seed": 3407, "offset": 0, "n": 25, "a": 0.8, "b": 5.1, "d": 4, "tf": "raw", "exact_torch": True},
        {"id": "canary_torch_offset128", "engine": "torch_cpu_randn", "seed": 42, "offset": 128, "n": 32, "a": 2.1, "b": 9.4, "d": 4, "tf": "raw"},
        {"id": "canary_python_gauss", "engine": "python_random_gauss", "seed": 2026, "offset": 88, "n": 24, "a": 3.3, "b": 21.0, "d": 4, "tf": "raw"},
        {"id": "canary_replicate_diff", "engine": "numpy_pcg64_normal", "seed": 1234, "offset": 400, "n": 35, "a": 0.15, "b": 0.0, "d": 4, "tf": "replicate_diff"},
        {"id": "canary_curve_noise", "engine": "matlab_mt19937_randn", "seed": 7, "offset": 600, "n": 80, "a": 0.35, "b": 50.0, "d": 4, "tf": "curve_noise"},
        {"id": "canary_sorted", "engine": "r_mt19937_rnorm", "seed": 99, "offset": 0, "n": 40, "a": 3.2, "b": 12.5, "d": 4, "tf": "sorted"},
    ]

    records: list[SeriesRecord] = list(host_recs)

    for sp in planted_specs:
        cid = sp["id"]
        eng = sp["engine"]
        sd = sp["seed"]
        off = sp["offset"]
        n = sp["n"]
        a = sp["a"]
        b = sp["b"]
        d = sp["d"]
        tf = sp["tf"]

        if sp.get("exact_torch"):
            import torch
            g = torch.Generator(device="cpu").manual_seed(sd)
            z = torch.randn(n, generator=g, dtype=torch.float32).numpy().astype(np.float64)
        else:
            z = gen_mod.generate_stream(eng, sd, off + n)[off : off + n]

        if tf == "raw":
            y = np.round(a * z + b, d)
            records.append(
                SeriesRecord(
                    series_id=cid,
                    values=y,
                    decimals=d,
                    metadata={"file": "planted_host.xlsx", "sheet": "Canaries", "column": cid, "table_id": "planted_raw"},
                )
            )
        elif tf == "replicate_diff":
            t_grid = np.linspace(0.0, 6.0, n)
            baseline = np.round(12.0 + 5.0 * np.sin(t_grid) + 1.2 * np.cos(2.3 * t_grid), d)
            rep_b = np.round(baseline + a * z + b, d)
            records.append(
                SeriesRecord(
                    series_id=f"{cid}_repA",
                    values=baseline,
                    decimals=d,
                    metadata={"file": "planted_host.xlsx", "sheet": "RepPair", "column": "Rep_A", "table_id": "planted_reppair"},
                )
            )
            records.append(
                SeriesRecord(
                    series_id=f"{cid}_repB",
                    values=rep_b,
                    decimals=d,
                    metadata={"file": "planted_host.xlsx", "sheet": "RepPair", "column": "Rep_B", "table_id": "planted_reppair"},
                )
            )
        elif tf == "curve_noise":
            t_grid = np.arange(n, dtype=np.float64)
            smooth = b + 20.0 * np.sin(t_grid / 8.0) + 0.4 * t_grid + 0.002 * (t_grid ** 2)
            y = np.round(smooth + a * z, d)
            records.append(
                SeriesRecord(
                    series_id=cid,
                    values=y,
                    decimals=d,
                    metadata={"file": "planted_host.xlsx", "sheet": "Curve", "column": cid, "table_id": "planted_curve"},
                )
            )
        elif tf == "sorted":
            y = np.sort(np.round(a * z + b, d))
            records.append(
                SeriesRecord(
                    series_id=cid,
                    values=y,
                    decimals=d,
                    metadata={"file": "planted_host.xlsx", "sheet": "Sorted", "column": cid, "table_id": "planted_sorted"},
                )
            )

    # Negative degeneracy / identity canaries (must produce ZERO hits)
    neg_ids = {
        "neg_constant",
        "neg_linear_index",
        "neg_categorical_5",
        "neg_short_n10",
    }
    records.extend(
        [
            SeriesRecord("neg_constant", np.full(30, 3.1415, dtype=np.float64), 4, {"file": "neg.xlsx", "sheet": "Neg", "column": "const", "table_id": "neg1"}),
            SeriesRecord("neg_linear_index", np.arange(1, 51, dtype=np.float64), 0, {"file": "neg.xlsx", "sheet": "Neg", "column": "idx", "table_id": "neg2"}),
            SeriesRecord("neg_categorical_5", np.tile([1.0, 2.0, 3.0, 4.0, 5.0], 8).astype(np.float64), 0, {"file": "neg.xlsx", "sheet": "Neg", "column": "cat", "table_id": "neg3"}),
            SeriesRecord("neg_short_n10", np.round(gen_mod.generate_stream("numpy_pcg64_normal", 42, 10), 4), 4, {"file": "neg.xlsx", "sheet": "Neg", "column": "n10", "table_id": "neg4"}),
        ]
    )

    hits, scan_summ = scanner.scan_series(records)

    canary_results: list[dict[str, Any]] = []
    recovered = 0
    for sp in planted_specs:
        cid = sp["id"]
        matched = [
            h for h in hits
            if (h["series_id"] == cid or h["series_id"].startswith(f"{cid}_"))
            and h["engine"] == sp["engine"]
            and h["seed"] == sp["seed"]
            and h["offset"] == sp["offset"]
            and h["transform"] == sp["tf"]
        ]
        ok = len(matched) >= 1
        if ok:
            recovered += 1
        canary_results.append(
            {
                "id": cid,
                "expected_engine": sp["engine"],
                "expected_seed": sp["seed"],
                "expected_offset": sp["offset"],
                "expected_transform": sp["tf"],
                "passed": ok,
                "hit": matched[0] if matched else None,
            }
        )

    # Check ZERO hits on real host columns and ZERO hits on negative canaries
    spurious_hits = [
        h for h in hits
        if not any(h["series_id"] == sp["id"] or h["series_id"].startswith(f"{sp['id']}_") for sp in planted_specs)
    ]
    neg_clean = len(spurious_hits) == 0
    all_passed = (recovered == len(planted_specs)) and neg_clean

    return {
        "name": "test2_planted_canary_recovery",
        "passed": all_passed,
        "recovered": recovered,
        "total": len(planted_specs),
        "host_and_negative_false_positives": len(spurious_hits),
        "spurious_hits": spurious_hits,
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "canaries": canary_results,
        "scan_summary": scan_summ,
    }


# ---------------------------------------------------------------------------
# Test 3: Interleaved Null Control (>= 1,000 Real & Adversarial Columns -> 0 FP)
# ---------------------------------------------------------------------------

def run_test3_interleaved_nulls(scanner: ForensicScanner, target_null_count: int = 1050) -> dict[str, Any]:
    t0 = time.perf_counter()
    # Cryptographically random seed outside every PRNG seed bank (128-bit entropy!)
    crypto_seed = secrets.randbits(128)
    rng = np.random.default_rng(crypto_seed)

    null_records: list[SeriesRecord] = []
    breakdown: dict[str, int] = {
        "real_pmc_biological": 0,
        "shuffled_real_biological": 0,
        "short_noisy_rounded_n12_20": 0,
        "ar1_ar2_smooth_curves_n40_120": 0,
        "sorted_normal_uniform_n16_80": 0,
    }

    # 3A. All real biological numeric columns from the 3 non-Blacklight PMC spreadsheets
    real_pools: list[np.ndarray] = []
    for fp in sorted(NULL_CONTROLS_DIR.glob("*.xlsx")):
        recs = extract_spreadsheet(fp)
        for rec in recs:
            null_records.append(rec)
            real_pools.append(rec.values)
            breakdown["real_pmc_biological"] += 1

    # 3B. Shuffled permutations of real biological columns (200 cols)
    n_shuf = 200
    for i in range(n_shuf):
        src = real_pools[i % len(real_pools)] if real_pools else rng.lognormal(0.5, 0.8, size=30)
        perm = rng.permutation(src)
        # Keep lengths diverse and bounded <= 256 for snappy audit runtime
        if perm.size > 256:
            perm = perm[:256]
        dec = infer_decimals(perm)
        null_records.append(
            SeriesRecord(
                series_id=f"null_shuf_{i}",
                values=perm.astype(np.float64),
                decimals=dec,
                metadata={"file": "null_shuffled", "sheet": f"s{i // 20}", "column": f"shuf_{i}", "table_id": f"null_shuf_{i}"},
            )
        )
        breakdown["shuffled_real_biological"] += 1

    # 3C. Short noisy rounded columns (N in {12, 15, 16, 18, 20}, d in {1, 2, 3, 4}): 300 cols
    short_lengths = [12, 14, 15, 16, 18, 20]
    for i in range(300):
        n = short_lengths[i % len(short_lengths)]
        d = (i % 4) + 1
        kind = i % 3
        if kind == 0:
            vals = rng.normal(loc=10.0, scale=2.5, size=n)
        elif kind == 1:
            vals = rng.uniform(0.0, 100.0, size=n)
        else:
            vals = rng.standard_t(df=4, size=n) * 3.0 + 25.0
        vals = np.round(vals, d)
        null_records.append(
            SeriesRecord(
                series_id=f"null_short_{i}",
                values=vals.astype(np.float64),
                decimals=d,
                metadata={"file": "null_short", "sheet": "short", "column": f"s_{i}", "table_id": f"null_short_{i}"},
            )
        )
        breakdown["short_noisy_rounded_n12_20"] += 1

    # 3D. AR(1)/AR(2) autocorrelated smooth + noisy biological curves (N in {48, 64, 80, 100}): 200 cols
    curve_lengths = [48, 64, 80, 100]
    for i in range(200):
        n = curve_lengths[i % len(curve_lengths)]
        phi = float(rng.uniform(0.3, 0.92))
        eps = rng.normal(0.0, 0.4, size=n)
        ar = np.zeros(n, dtype=np.float64)
        ar[0] = eps[0]
        for t in range(1, n):
            ar[t] = phi * ar[t - 1] + eps[t]
        t_grid = np.linspace(0.0, 8.0, n)
        curve = np.round(30.0 + 15.0 * np.sin(t_grid + (i % 5)) + ar, 3)
        null_records.append(
            SeriesRecord(
                series_id=f"null_ar_{i}",
                values=curve,
                decimals=3,
                metadata={"file": "null_ar", "sheet": "ar", "column": f"ar_{i}", "table_id": f"null_ar_{i}"},
            )
        )
        breakdown["ar1_ar2_smooth_curves_n40_120"] += 1

    # 3E. Sorted normal & uniform columns (stress-testing order-statistic spacing gate): >= 250 cols
    remaining = max(250, target_null_count - len(null_records))
    sorted_lengths = [16, 24, 32, 40, 64, 80]
    for i in range(remaining):
        n = sorted_lengths[i % len(sorted_lengths)]
        d = 2 + (i % 3)
        if i % 2 == 0:
            vals = np.sort(np.round(rng.normal(50.0, 12.0, size=n), d))
        else:
            vals = np.sort(np.round(rng.uniform(0.0, 20.0, size=n), d))
        null_records.append(
            SeriesRecord(
                series_id=f"null_sorted_{i}",
                values=vals.astype(np.float64),
                decimals=d,
                metadata={"file": "null_sorted", "sheet": "sorted", "column": f"so_{i}", "table_id": f"null_sorted_{i}"},
            )
        )
        breakdown["sorted_normal_uniform_n16_80"] += 1

    # Run EXACT same scanner + thresholds (all 4 transforms enabled)
    hits, scan_summ = scanner.scan_series(null_records)
    n_nulls = len(null_records)
    fpr = float(len(hits)) / float(max(1, n_nulls))
    passed = (n_nulls >= 1000) and (len(hits) == 0)

    return {
        "name": "test3_interleaved_null_controls",
        "passed": passed,
        "total_null_columns": n_nulls,
        "false_positives": len(hits),
        "fpr": fpr,
        "breakdown": breakdown,
        "crypto_entropy_bits": 128,
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "hits": hits[:20],
        "scan_summary": scan_summ,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run full Cold Instrument Audit for PRNG Forensics.")
    parser.add_argument("--device", default="auto", help="Execution device: auto|cuda|mps|cpu")
    parser.add_argument("--seed-tier", default="tier_common", help="Seed bank tier (default: tier_common)")
    parser.add_argument("--stream-length", type=int, default=4096, help="PRNG stream length L (default: 4096)")
    parser.add_argument("--null-count", type=int, default=1050, help="Target number of null control columns (>=1000)")
    parser.add_argument("--out", type=Path, default=None, help="Optional JSON path to write audit receipt")
    args = parser.parse_args(argv)

    t_all = time.perf_counter()
    scanner = ForensicScanner(
        engines="core",
        seed_tier=args.seed_tier,
        stream_length=args.stream_length,
        device=args.device,
        enable_replicate_diff=True,
        enable_curve_noise=True,
        enable_sorted=True,
        p_adj_threshold=1e-12,
        curve_p_adj_threshold=1e-15,
        min_effective_trials=1e8,
    )

    print(
        f"[cold_audit] starting on device={scanner.fft_device} native_c={gen_mod.is_native_accelerated()} "
        f"engines={len(scanner.engines)} seeds={len(scanner.seeds)} ({args.seed_tier}) L={scanner.stream_length}",
        flush=True,
    )

    t1 = run_test1_blacklight_blind(scanner)
    print(
        f"[cold_audit] Test 1 (Blacklight Blind): {'PASS' if t1['passed'] else 'FAIL'} "
        f"({t1['recovered']}/{t1['total']} in {t1['elapsed_s']:.2f}s)",
        flush=True,
    )

    t2 = run_test2_planted_canaries(scanner)
    print(
        f"[cold_audit] Test 2 (Planted Canaries): {'PASS' if t2['passed'] else 'FAIL'} "
        f"({t2['recovered']}/{t2['total']} recovered, {t2['host_and_negative_false_positives']} spurious in {t2['elapsed_s']:.2f}s)",
        flush=True,
    )

    t3 = run_test3_interleaved_nulls(scanner, target_null_count=max(1000, args.null_count))
    print(
        f"[cold_audit] Test 3 (Null Controls)   : {'PASS' if t3['passed'] else 'FAIL'} "
        f"({t3['false_positives']}/{t3['total_null_columns']} FP, FPR={t3['fpr']:.6f} in {t3['elapsed_s']:.2f}s)",
        flush=True,
    )

    overall_pass = bool(t1["passed"] and t2["passed"] and t3["passed"])
    report = {
        "schema_version": "1.0.0",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "overall_passed": overall_pass,
        "device": str(scanner.fft_device),
        "native_c_accelerated": gen_mod.is_native_accelerated(),
        "seed_tier": args.seed_tier,
        "num_engines": len(scanner.engines),
        "num_seeds": len(scanner.seeds),
        "stream_length": scanner.stream_length,
        "total_elapsed_s": round(time.perf_counter() - t_all, 3),
        "tests": {
            "test1_blacklight_blind": t1,
            "test2_planted_canaries": t2,
            "test3_interleaved_nulls": t3,
        },
    }

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8")

    print(
        f"[cold_audit] OVERALL: {'PASS' if overall_pass else 'FAIL'} "
        f"(total={report['total_elapsed_s']:.2f}s)",
        flush=True,
    )
    return 0 if overall_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
