#!/usr/bin/env python3
"""Independent 1-command reproducibility check for PRNG sequence match.

Neutral scientific record (mathematical match & disclosure audit only; no claims of intent):
- Entry slug     : 10_1038_s41586_021_03200_3
- Primary DOI    : 10.1038/s41586-021-03200-3
- PMCID          : N/A
- Journal / Year : Nature (2021-02-10)
- Discoverer     : Blacklight (https://blacklight.science/posts/papers-report-rng-data/)
- Source data URL: https://static-content.springer.com/esm/art%3A10.1038%2Fs41586-021-03200-3/MediaObjects/41586_2021_3200_MOESM19_ESM.xlsx
- Expected SHA256: ff8e18471343a02d3f23dff7f1588710b63ccf16b968131a5fb2317e1982ecb3
- PRNG recipe    : matlab_mt19937_randn (rng default / seed 5489), offset=1158, round(30 * z, 4)

Usage:
  python3 recipes/10_1038_s41586_021_03200_3.py
  python3 recipes/10_1038_s41586_021_03200_3.py --local-file /path/to/41586_2021_3200_MOESM19_ESM.xlsx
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

SOURCE_URL = "https://static-content.springer.com/esm/art%3A10.1038%2Fs41586-021-03200-3/MediaObjects/41586_2021_3200_MOESM19_ESM.xlsx"
EXPECTED_SHA256 = "ff8e18471343a02d3f23dff7f1588710b63ccf16b968131a5fb2317e1982ecb3"
FILENAME = "nature_2021_s41586_021_03200_3_MOESM19.xlsx"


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
    parser = argparse.ArgumentParser(description="Verify PRNG match for 10.1038/s41586-021-03200-3.")
    parser.add_argument("--local-file", type=Path, default=None, help="Pre-downloaded local workbook")
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path(tempfile.gettempdir()) / "prng_verify_10_1038_s41586_021_03200_3",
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
        rows = [list(r) for r in wb["Fig2h"].iter_rows(values_only=True)]
    finally:
        wb.close()

    pub = np.array([float(r[5]) for r in rows[2:80]], dtype=np.float64)
    z = gen_mod.generate_stream("matlab_mt19937_randn", 0, 1236)[1158:1236]
    unrounded = 30.0 * z
    rec = np.round(unrounded, 4)
    round_err = np.abs(pub - rec)
    unrounded_err = np.abs(pub - unrounded)
    exact_matches = int(np.sum(round_err < 1e-12))
    r_val = float(np.corrcoef(pub, unrounded)[0, 1])

    print(f"Source file : {src_path} (sha256={sha[:16]}...)")
    print("Recipe      : matlab_mt19937_randn(seed=5489 / rng default)[1158:1236]")
    print("Formula     : Fig2h col F ('direction angles', rows 3-80) = round(30.0 * z, 4)")
    print(
        f"Metrics     : exact_cells={exact_matches}/{len(pub)} max_round_err={float(round_err.max()):.3e} "
        f"max_unrounded_err={float(unrounded_err.max()):.3e} |r|={abs(r_val):.10f}"
    )
    print("First 8 points (published vs reconstructed vs round_err):")
    for i in range(8):
        print(f"  [{i:2d}] pub={pub[i]: .4f}  rec={rec[i]: .4f}  err={round_err[i]:.3e}")

    passed = (exact_matches == 78) and (float(round_err.max()) < 1e-12) and (abs(r_val) >= 0.999999)
    print("VERDICT:", "PASS" if passed else "FAIL")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
