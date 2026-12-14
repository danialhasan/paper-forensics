#!/usr/bin/env python3
"""Independent 1-command reproducibility check for PRNG sequence match.

Neutral scientific record (mathematical match & disclosure audit only; no claims of intent):
- Entry slug     : 10_1038_s41586_026_10576_7
- Primary DOI    : 10.1038/s41586-026-10576-7
- PMCID          : PMC13293862
- Journal / Year : Nature (2026-05-27)
- Discoverer     : Blacklight (https://blacklight.science/posts/papers-report-rng-data/)
- Source data URL: https://static-content.springer.com/esm/art%3A10.1038%2Fs41586-026-10576-7/MediaObjects/41586_2026_10576_MOESM5_ESM.xlsx
- Expected SHA256: 5ae48d9d33c731d4057c1426e8ba73daa39ea05ad442e612eccbcc73fb8ef2b5
- PRNG recipe    : r_mt19937_rnorm (R set.seed(123)), offset=1383, round(7.8 + 0.75 * z, 1)

Usage:
  python3 recipes/10_1038_s41586_026_10576_7.py
  python3 recipes/10_1038_s41586_026_10576_7.py --local-file /path/to/41586_2026_10576_MOESM5_ESM.xlsx
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import tempfile
import urllib.request
from pathlib import Path

import numpy as np
import openpyxl

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import generators as gen_mod

SOURCE_URL = "https://static-content.springer.com/esm/art%3A10.1038%2Fs41586-026-10576-7/MediaObjects/41586_2026_10576_MOESM5_ESM.xlsx"
EXPECTED_SHA256 = "5ae48d9d33c731d4057c1426e8ba73daa39ea05ad442e612eccbcc73fb8ef2b5"
FILENAME = "nature_2026_s41586_026_10576_7_MOESM5.xlsx"


def download_source(url: str, cache_dir: Path) -> tuple[Path, str]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    dest = cache_dir / FILENAME
    if not dest.exists() or dest.stat().st_size == 0:
        req = urllib.request.Request(url, headers={"User-Agent": "prng-forensics-repro/1.0"})
        with urllib.request.urlopen(req, timeout=90) as resp:
            dest.write_bytes(resp.read())
    digest = hashlib.sha256(dest.read_bytes()).hexdigest()
    return dest, digest


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify PRNG match for 10.1038/s41586-026-10576-7.")
    parser.add_argument("--local-file", type=Path, default=None, help="Pre-downloaded local workbook")
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path(tempfile.gettempdir()) / "prng_verify_10_1038_s41586_026_10576_7",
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
        ws = wb["Figure5e"]
        target_row = None
        for idx, r in enumerate(ws.iter_rows(min_row=1, max_row=5, values_only=True)):
            if idx == 2:
                target_row = list(r)
                break
    finally:
        wb.close()

    if target_row is None:
        print("Failed to read Figure5e row 3")
        print("VERDICT: FAIL")
        return 1

    pub = np.array([float(x) for x in target_row[3:18]], dtype=np.float64)
    z = gen_mod.generate_stream("r_mt19937_rnorm", 123, 1400)[1383:1398]
    unrounded = 7.8 + 0.75 * z
    rec = np.round(unrounded, 1)
    round_err = np.abs(pub - rec)
    unrounded_err = np.abs(pub - unrounded)
    exact_matches = int(np.sum(round_err < 1e-12))
    r_val = float(np.corrcoef(pub, unrounded)[0, 1])

    print(f"Source file : {src_path} (sha256={sha[:16]}...)")
    print("Recipe      : r_mt19937_rnorm(seed=123)[1383:1398] (row-oriented)")
    print("Formula     : Figure5e row 3 (S. spontaneum 82-114, cols D-R) = round(7.8 + 0.75 * z, 1)")
    print(
        f"Metrics     : exact_cells={exact_matches}/{len(pub)} max_round_err={float(round_err.max()):.3e} "
        f"max_unrounded_err={float(unrounded_err.max()):.3e} |r|={abs(r_val):.8f}"
    )
    print("First 8 points (published vs reconstructed vs round_err):")
    for i in range(8):
        print(f"  [{i:2d}] pub={pub[i]: .1f}  rec={rec[i]: .1f}  err={round_err[i]:.3e}")

    passed = (exact_matches == 15) and (float(round_err.max()) < 1e-12) and (abs(r_val) >= 0.999)
    print("VERDICT:", "PASS" if passed else "FAIL")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
