#!/usr/bin/env python3
"""Independent 1-command reproducibility check for PRNG sequence match.

EXCLUDED CONTROL (audit/verified_findings.json Gate 3 ruling):
- Final Audit Verdict: excluded_synthetic_engineering_test_system
- Excluded conservatively from headline undisclosed empirical findings under
  program.md Section 2 Criterion 5 (IEEE 33-bus / 69-bus coupled
  Power-Transportation-Communication simulation test feeder with no linked
  empirical journal article). Preserved as a reproducible mathematical match
  receipt only.

Neutral scientific record (mathematical match & disclosure audit only; no claims of intent):
- Candidate slug : 10_5281_zenodo_18442132
- Primary DOI    : 10.5281/zenodo.18442132
- PMCID          : N/A
- Journal / Year : Zenodo standalone dataset (2026-01-31)
- Title          : PTC Network Dataset
- Source data URL: https://zenodo.org/api/records/18442132/files/PTC_Network_Dataset.xlsx/content
- File / Sheet   : PTC_Network_Dataset.xlsx | sheet='trans_69' | column='Length(km)' (col_b='')
- PRNG recipe    : generator=numpy_mt19937_rand, seed=2024, offset=0, transform=raw
- Affine fit     : y ~= (3) * z[0:176] + (1)  [decimals=2]
- Scanner stats  : N=176, |r|=0.99999383, exact_rounded=176/176, p_adj=1.000e-305
- Triage status  : needs_manual_fulltext_review (pre-audit) -> excluded_synthetic_engineering_test_system (Gate 3)

Usage:
  python3 recipes/10_5281_zenodo_18442132.py
  python3 recipes/10_5281_zenodo_18442132.py --local-file /path/to/downloaded_source_file
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import sys
import tempfile
import urllib.request
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

SPEC = json.loads(r"""{
  "slug": "10_5281_zenodo_18442132",
  "doi": "10.5281/zenodo.18442132",
  "pmcid": null,
  "source_data_url": "https://zenodo.org/api/records/18442132/files/PTC_Network_Dataset.xlsx/content",
  "filename": "PTC_Network_Dataset.xlsx",
  "sheet": "trans_69",
  "orientation": "column",
  "column": "Length(km)",
  "column_b": "",
  "row_start": 2,
  "subsegment": null,
  "clipped_dropped": 0,
  "exact_length_torch": false,
  "hp_filter": null,
  "sample_values": [
    2.76,
    3.1,
    1.56,
    1.13,
    1.62,
    1.32,
    3.18,
    3.04,
    2.42,
    2.34
  ],
  "generator": "numpy_mt19937_rand",
  "seed": 2024,
  "offset": 0,
  "transform": "raw",
  "a": 3.0,
  "b": 1.0,
  "decimals": 2,
  "n_points": 176
}""")


def download_source(url: str, cache_dir: Path) -> tuple[Path, str]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    fname = SPEC.get("filename") or url.split("?")[0].rstrip("/").split("/")[-1] or "source_data"
    dest = cache_dir / fname
    if not dest.exists() or dest.stat().st_size == 0:
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "prng-forensics-repro/1.0"},
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            dest.write_bytes(resp.read())
    digest = hashlib.sha256(dest.read_bytes()).hexdigest()
    return dest, digest


def extract_series_from_file(path: Path) -> np.ndarray:
    """Extract target series (column or row, with optional replicate_diff & subsegment) from primary file."""
    sheet = SPEC.get("sheet", "")
    column = SPEC.get("column", "")
    orientation = str(SPEC.get("orientation") or "column").lower()
    transform = str(SPEC.get("transform") or "raw").lower()
    sample = SPEC.get("sample_values") or []

    # Primary path: use src.scanner_gpu.extract_spreadsheet to reproduce exact row/column/block extraction
    try:
        from src.scanner_gpu import extract_spreadsheet
        recs = extract_spreadsheet(path)
        if transform == "replicate_diff" and SPEC.get("column_b"):
            rec_a = next((r for r in recs if r.metadata.get("sheet") == sheet and r.metadata.get("column") == column), None)
            rec_b = next((r for r in recs if r.metadata.get("sheet") == sheet and r.metadata.get("column") == SPEC["column_b"]), None)
            if rec_a is not None and rec_b is not None:
                m = min(rec_a.values.size, rec_b.values.size)
                return (rec_a.values[:m] - rec_b.values[:m]).astype(np.float64)
        # Match by sheet + column + orientation, or best prefix match against sample_values
        for r in recs:
            if (not sheet or r.metadata.get("sheet") == sheet) and r.metadata.get("column") == column:
                return r.values.astype(np.float64)
        if sample:
            s_arr = np.asarray(sample, dtype=np.float64)
            for r in recs:
                if r.values.size >= s_arr.size and np.allclose(r.values[: s_arr.size], s_arr, rtol=1e-6, atol=1e-6):
                    return r.values.astype(np.float64)
    except Exception:
        pass

    # Fallback direct extractor (column or row) for xlsx / csv / tsv
    ext = path.suffix.lower()
    if ext in (".xlsx", ".xlsm"):
        import openpyxl
        wb = openpyxl.load_workbook(path, data_only=True, read_only=True)
        ws = wb[sheet] if sheet and sheet in wb.sheetnames else wb.active
        rows = [list(r) for r in ws.iter_rows(values_only=True)]
        wb.close()
    else:
        raw_text = path.read_text(encoding="utf-8", errors="replace")
        delim = "\t" if ext == ".tsv" else ("," if "," in raw_text[:4096] else None)
        rows = list(csv.reader(io.StringIO(raw_text), delimiter=delim)) if delim else [ln.split() for ln in raw_text.splitlines() if ln.strip()]

    if orientation == "row":
        r_idx = int(SPEC.get("row_start") or 0)
        row = rows[r_idx] if r_idx < len(rows) else []
        vals = []
        for cell in row:
            try:
                v = float(cell)
                if math.isfinite(v):
                    vals.append(v)
            except (TypeError, ValueError):
                pass
        return np.asarray(vals, dtype=np.float64)

    col_idx = None
    start_row = 0
    if column.startswith("col_") and column[4:].isdigit():
        col_idx = int(column[4:])
    else:
        for r_i, row in enumerate(rows[:20]):
            for c_i, cell in enumerate(row):
                if cell is not None and str(cell).strip() == column.strip():
                    col_idx = c_i
                    start_row = r_i + 1
                    break
            if col_idx is not None:
                break
    if col_idx is None:
        col_idx = 0
    vals = []
    for row in rows[start_row:]:
        if col_idx < len(row) and row[col_idx] is not None:
            try:
                v = float(row[col_idx])
                if math.isfinite(v):
                    vals.append(v)
            except (TypeError, ValueError):
                pass
    return np.asarray(vals, dtype=np.float64)


def generate_stream(generator: str, seed: int, length: int, exact_length_torch: bool = False) -> np.ndarray:
    """Reproduce exact PRNG stream using src.generators (or native library fallback)."""
    if exact_length_torch and generator in ("torch_cpu_randn", "torch_cpu_randn_f64"):
        import torch
        dt = torch.float64 if generator.endswith("_f64") else torch.float32
        g = torch.Generator(device="cpu").manual_seed(seed)
        return torch.randn(length, generator=g, dtype=dt).numpy().astype(np.float64)
    try:
        from src import generators as gen_mod
        if hasattr(gen_mod, "generate_stream"):
            return np.asarray(gen_mod.generate_stream(generator, seed, length), dtype=np.float64)
    except Exception:
        pass

    if generator == "numpy_mt19937_randn":
        return np.random.RandomState(seed).randn(length)
    if generator == "numpy_mt19937_rand":
        return np.random.RandomState(seed).rand(length)
    if generator == "numpy_pcg64_normal":
        return np.random.default_rng(seed).standard_normal(length)
    if generator == "numpy_pcg64_uniform":
        return np.random.default_rng(seed).random(length)
    if generator == "python_random_gauss":
        import random
        rng = random.Random(seed)
        return np.array([rng.gauss(0.0, 1.0) for _ in range(length)], dtype=np.float64)
    if generator == "python_random_random":
        import random
        rng = random.Random(seed)
        return np.array([rng.random() for _ in range(length)], dtype=np.float64)
    if generator in ("torch_cpu_randn", "torch_cpu_rand", "torch_cpu_randn_f64"):
        import torch
        dt = torch.float64 if generator.endswith("_f64") else torch.float32
        g = torch.Generator(device="cpu").manual_seed(seed)
        t = torch.randn(length, generator=g, dtype=dt) if "randn" in generator else torch.rand(length, generator=g, dtype=dt)
        return t.numpy().astype(np.float64)
    raise RuntimeError(f"Generator {generator!r} requires src/generators.py")


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify PRNG match against primary source data.")
    parser.add_argument("--local-file", type=Path, default=None, help="Use a pre-downloaded local source file")
    parser.add_argument("--cache-dir", type=Path, default=Path(tempfile.gettempdir()) / "prng_verify_10_5281_zenodo_18442132")
    args = parser.parse_args()

    if args.local_file is not None:
        src_path = args.local_file
        sha = hashlib.sha256(src_path.read_bytes()).hexdigest()
    else:
        url = SPEC.get("source_data_url")
        if not url:
            raise RuntimeError("No source_data_url recorded; pass --local-file")
        src_path, sha = download_source(url, args.cache_dir)

    y = extract_series_from_file(src_path)
    transform = str(SPEC.get("transform") or "raw").lower()
    subseg = SPEC.get("subsegment")
    if isinstance(subseg, list) and len(subseg) == 2:
        y = y[int(subseg[0]) : int(subseg[1])]
    n = int(SPEC["n_points"])
    if len(y) > n:
        y = y[:n]

    offset = int(SPEC["offset"])
    exact_torch = bool(SPEC.get("exact_length_torch", False))
    if exact_torch and offset == 0:
        z = generate_stream(SPEC["generator"], int(SPEC["seed"]), len(y), exact_length_torch=True)
    else:
        z_full = generate_stream(SPEC["generator"], int(SPEC["seed"]), offset + len(y) + 64)
        z = z_full[offset : offset + len(y)]

    if transform == "sorted":
        y_cmp = np.sort(y)
        z_cmp = np.sort(z)
        if np.corrcoef(y_cmp, z_cmp)[0, 1] < np.corrcoef(y_cmp, z_cmp[::-1])[0, 1]:
            z_cmp = z_cmp[::-1]
    elif transform == "curve_noise":
        if SPEC.get("hp_filter") == "savgol_11_3":
            from scipy.signal import savgol_filter
            y_cmp = (y - savgol_filter(y, window_length=11, polyorder=3))[5:-5]
            z_cmp = (z - savgol_filter(z, window_length=11, polyorder=3))[5:-5]
        else:
            y_cmp = np.diff(y, n=2)
            z_cmp = np.diff(z, n=2)
    else:
        y_cmp = y
        z_cmp = z

    r_full = float(np.corrcoef(y_cmp, z_cmp)[0, 1])
    # Refit exact OLS affine parameters y_cmp ~= a * z_cmp + b (supporting up to 10% clipped boundary points)
    a_fit, b_fit = np.polyfit(z_cmp, y_cmp, 1)
    k_clip = int(SPEC.get("clipped_dropped") or 0)
    inliers = np.arange(len(y_cmp))
    if k_clip > 0 and len(y_cmp) >= 15 and k_clip <= int(0.10 * len(y_cmp)):
        for _ in range(2):
            res_tmp = np.abs(y_cmp - (a_fit * z_cmp + b_fit))
            inliers = np.sort(np.argsort(res_tmp)[: len(y_cmp) - k_clip])
            a_fit, b_fit = np.polyfit(z_cmp[inliers], y_cmp[inliers], 1)

    r = float(np.corrcoef(y_cmp[inliers], z_cmp[inliers])[0, 1])
    pred = a_fit * z_cmp + b_fit
    abs_err = np.abs(y_cmp - pred)
    inlier_err = abs_err[inliers]
    d = int(SPEC.get("decimals", 4))
    tol = 1.0 * (10.0 ** (-d))
    half_ulp = 0.5001 * (10.0 ** (-d))
    n_within_half_ulp = int(np.sum(inlier_err <= half_ulp))
    n_within_1ulp = int(np.sum(inlier_err <= tol))

    print(f"Source file : {src_path} (sha256={sha[:16]}...)")
    print(f"Recipe      : {SPEC['generator']}(seed={SPEC['seed']})[{offset}:{offset + len(y)}] transform={transform}")
    print(f"Affine fit  : y ~= {a_fit:.10g} * z + {b_fit:.10g}  (decimals={d}, clipped_dropped={k_clip})")
    print(f"Metrics     : N={len(y_cmp)} inliers={len(inliers)} |r_full|={abs(r_full):.8f} |r_inliers|={abs(r):.8f} "
          f"inlier_max_err={float(inlier_err.max()):.3e} exact_half_ulp={n_within_half_ulp}/{len(y_cmp)} within_1ulp={n_within_1ulp}/{len(y_cmp)}")
    print("First 8 points (published vs reconstructed vs abs_err):")
    for i in range(min(8, len(y_cmp))):
        print(f"  [{i:3d}] pub={y_cmp[i]: .8f}  rec={pred[i]: .8f}  err={abs_err[i]:.3e}")

    min_r = 0.98 if transform == "curve_noise" else 0.999
    passed = abs(r) >= min_r and (transform == "curve_noise" or (n_within_1ulp / max(1, len(y_cmp))) >= 0.90)
    print("VERDICT:", "PASS" if passed else "FAIL")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
