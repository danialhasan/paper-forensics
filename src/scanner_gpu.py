#!/usr/bin/env python3
"""Two-stage GPU/CPU exact forensic PRNG scanner.

Stage 1 (Batched GPU/CPU Screen):
  - Fast offset k=0 GEMM screen across all engines & seeds (including exact-length PyTorch CPU
    torch.randn(N) when N % 16 != 0).
  - Sliding-window scale- and shift-invariant normalized cross-correlation (Pearson |r|) for
    arbitrary offset k in [0, L - N] via power-of-2 PyTorch FFT (`torch.fft.rfft`/`irfft`)
    with FP64 cumulative-sum local norms (zero catastrophic cancellation).
  - Four complementary transforms:
      (a) raw            : direct 1D column / horizontal row series (N >= 12)
      (b) replicate_diff : pairwise column differences col_i - col_j (N >= 15)
      (c) curve_noise    : 2nd-difference high-frequency residuals diff(y, 2) vs diff(z, 2) (N >= 40)
      (d) sorted         : density-weighted order-statistic spacings of sort(y) vs sort(z[0:N]) (N >= 16)

Stage 2 (Exact FP64 Statistical & Rounding Verification: Zero False Positives):
  - Exact FP64 affine refit y ~= a * z[k:k+N] + b (plus robust trimmed check for up to 10% clipped
    or boundary points with comb(N, k_drop) subset-selection Bonferroni penalty).
  - Exact residual-ratio t-statistic (ss_res / ss_tot, zero cancellation near r=1.0) + exact
    log-space Student-t tail (`scipy.stats.t.logsf`) + Bartlett effective df for MA(2) diff2 +
    spacing-based df for sorted series.
  - Strict Bonferroni look-elsewhere adjustment across the FULL effective trial count:
      p_adj = N_trials_effective * p_raw < 1e-12 (or < 1e-15 for curve_noise).
  - Exact decimal precision inference and rounding consistency gate (>= 90% within <= 1.0 * 10^-d).
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import os
import re
import sys
import time
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
from scipy import stats
from scipy.signal import savgol_filter
from scipy.special import ndtri

try:
    import torch
except Exception:  # pragma: no cover
    torch = None  # type: ignore[assignment]

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import generators as gen_mod


# ---------------------------------------------------------------------------
# Fail-Closed Device Management (ai-science-protocol Pillar 1)
# ---------------------------------------------------------------------------

def _require_real_cuda() -> "torch.device":
    if torch is None:
        raise RuntimeError("PyTorch is not installed; cannot acquire CUDA device.")
    if not torch.cuda.is_available():
        raise RuntimeError(
            "Fail-closed CUDA guard triggered: --device cuda requested, "
            "but torch.cuda.is_available() is False."
        )
    return torch.device("cuda")


def resolve_device(device_spec: str = "auto") -> "torch.device":
    if torch is None:
        raise RuntimeError("PyTorch is required for scanner_gpu.py.")
    spec = (device_spec or "auto").strip().lower()
    if spec == "cuda":
        return _require_real_cuda()
    if spec == "cpu":
        return torch.device("cpu")
    if spec == "mps":
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        raise RuntimeError("Fail-closed MPS guard: --device mps requested, but MPS is unavailable.")
    if spec == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    raise ValueError(f"Unsupported --device {device_spec!r}; choose auto|cuda|mps|cpu")


# ---------------------------------------------------------------------------
# Data Structures
# ---------------------------------------------------------------------------

@dataclass
class SeriesRecord:
    series_id: str
    values: np.ndarray
    decimals: int
    metadata: dict[str, Any] = field(default_factory=dict)
    raw_strings: list[str] | None = None
    transform_hint: str | None = None


@dataclass
class Stage1Candidate:
    query_idx: int
    engine: str
    seed: int
    offset: int
    transform: str
    stage1_r: float
    exact_length_torch: bool = False
    sub_start: int = 0
    sub_len: int = 0


# ---------------------------------------------------------------------------
# Precision Inference, Degeneracy Filters & Statistical Primitives
# ---------------------------------------------------------------------------

_SCI_RE = re.compile(r"^[+-]?(?:\d+\.?\d*|\.\d+)[eE]([+-]?\d+)$")
_DEC_RE = re.compile(r"^[+-]?\d*\.(\d+)$")


def infer_decimals(values: np.ndarray, raw_strings: Sequence[str] | None = None) -> int:
    """Infer printed decimal precision d directly from raw string tokens or FP64 values."""
    counts: list[int] = []
    if raw_strings:
        for tok in raw_strings:
            s = str(tok).strip().replace("\u2212", "-")
            if not s:
                continue
            m_dec = _DEC_RE.match(s)
            if m_dec:
                counts.append(min(14, len(m_dec.group(1))))
                continue
            m_sci = _SCI_RE.match(s)
            if m_sci:
                mant = s.lower().split("e")[0]
                exp = int(m_sci.group(1))
                frac_len = len(mant.split(".")[1]) if "." in mant else 0
                counts.append(max(0, min(14, frac_len - exp)))
                continue
            try:
                float(s)
                counts.append(0)
            except ValueError:
                pass
        if counts:
            # 90th percentile ignores occasional integer-formatted zeros while preserving printed precision
            return int(round(float(np.percentile(counts, 90))))

    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return 4
    sample = arr[: min(arr.size, 256)]
    for x in sample:
        ax = abs(float(x))
        scale = max(1.0, ax)
        found = 14
        for d in range(0, 15):
            if abs(float(x) - round(float(x), d)) <= 1e-11 * scale:
                found = d
                break
        counts.append(found)
    return int(round(float(np.percentile(counts, 90))))


def count_unique_clean(values: np.ndarray) -> int:
    if values.size == 0:
        return 0
    return int(np.unique(np.round(values, 10)).size)


def is_degenerate(values: np.ndarray, *, min_len: int = 12, min_unique: int = 8, allow_monotonic: bool = False) -> bool:
    """Reject short, constant, low-cardinality, linear, or arithmetic-progression series."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1 or arr.size < min_len:
        return True
    if not np.all(np.isfinite(arr)):
        return True
    std = float(np.std(arr))
    if std < 1e-12:
        return True
    if count_unique_clean(arr) < min_unique:
        return True

    if not allow_monotonic:
        idx = np.arange(arr.size, dtype=np.float64)
        idx_c = idx - idx.mean()
        arr_c = arr - arr.mean()
        denom = float(np.linalg.norm(idx_c) * np.linalg.norm(arr_c))
        if denom > 0.0 and abs(float(np.dot(idx_c, arr_c)) / denom) >= 0.995:
            return True
    else:
        # For sorted series, reject arithmetic / evenly spaced grids
        s = np.sort(arr)
        diffs = np.diff(s)
        mean_d = float(np.mean(diffs))
        if mean_d <= 1e-12:
            return True
        if float(np.std(diffs)) / mean_d < 0.05:
            return True
    return False


def log10_pearson_p_from_ss(ss_res: float, ss_tot: float, df: float) -> float:
    """Exact two-sided log10(p_raw) for Pearson correlation using residual sum-of-squares ratio.

    Avoids catastrophic cancellation in 1 - r^2 near |r| -> 1 and never underflows to 0.0.
    """
    if df <= 0.0 or ss_tot <= 0.0:
        return 0.0
    if ss_res >= ss_tot:
        return 0.0
    # Clamp tiny numerical floor only at 1e-300 to avoid division by zero when exact bit-identical
    ratio = max(ss_res / ss_tot, 1e-300)
    r2 = max(0.0, 1.0 - ratio)
    t_stat = math.sqrt(df * r2 / ratio)
    log_p = math.log(2.0) + float(stats.t.logsf(t_stat, df))
    if not math.isfinite(log_p):
        # Asymptotic Student-t tail: log(2 * sf) ~= -df/2 * log(1 + t^2 / df)
        log_p = -0.5 * df * math.log1p((t_stat * t_stat) / df)
    return min(0.0, log_p / math.log(10.0))


def log10_to_float(log10_val: float) -> float:
    if log10_val >= 0.0:
        return 1.0
    if log10_val < -305.0:
        return 1e-305
    return float(10.0 ** log10_val)


def bartlett_factor_pair(x: np.ndarray, z: np.ndarray, max_lag: int = 10, floor: float = 1.0) -> float:
    """Conservative Bartlett variance-inflation factor 1 + 2 * sum_{h=1..K} rho_x(h) * rho_z(h)."""
    xc = x - float(np.mean(x))
    zc = z - float(np.mean(z))
    dx = float(np.dot(xc, xc))
    dz = float(np.dot(zc, zc))
    if dx <= 1e-30 or dz <= 1e-30 or x.size <= 4:
        return max(1.0, floor)
    k_max = min(max_lag, x.size // 4)
    acc = 1.0
    for h in range(1, k_max + 1):
        rx = float(np.dot(xc[:-h], xc[h:])) / dx
        rz = float(np.dot(zc[:-h], zc[h:])) / dz
        acc += 2.0 * rx * rz
    return max(1.0, floor, acc)


def bartlett_factor_diff2(d2y: np.ndarray) -> float:
    """Conservative Bartlett variance-inflation factor for correlating against MA(2) diff(z, 2).

    For white noise z, d2z = [1, -2, 1] * z has theoretical autocorrelations:
      rho_z(1) = -2/3, rho_z(2) = +1/6, rho_z(h >= 3) = 0.
    Two independent diff2 white-noise series give 1 + 2*(4/9 + 1/36) = 35/18 ~= 1.9444.
    We take max(35/18, empirical Bartlett factor) to remain strictly conservative.
    """
    baseline = 35.0 / 18.0
    x = d2y - float(np.mean(d2y))
    denom = float(np.dot(x, x))
    if denom <= 1e-30 or x.size < 6:
        return baseline
    rho1 = float(np.dot(x[:-1], x[1:])) / denom
    rho2 = float(np.dot(x[:-2], x[2:])) / denom
    emp = 1.0 + 2.0 * (rho1 * (-2.0 / 3.0) + rho2 * (1.0 / 6.0))
    return max(baseline, emp)


def spacing_weights(n: int, dist: str) -> np.ndarray:
    """Density weights f(q_i) making order-statistic spacings approximately homoscedastic Exp(1)."""
    if n <= 2:
        return np.ones(max(0, n - 1), dtype=np.float64)
    if dist == "uniform":
        return np.ones(n - 1, dtype=np.float64)
    probs = np.arange(1, n, dtype=np.float64) / float(n)
    q_mid = ndtri(probs)
    w = np.exp(-0.5 * q_mid * q_mid)
    return w.astype(np.float64)


# ---------------------------------------------------------------------------
# Blindspot Deduplication Helper
# ---------------------------------------------------------------------------

def _norm_doi(doi: str | None) -> str:
    if not doi:
        return ""
    s = str(doi).strip().lower()
    for prefix in ("https://doi.org/", "http://doi.org/", "https://dx.doi.org/", "http://dx.doi.org/", "doi:"):
        if s.startswith(prefix):
            s = s[len(prefix) :]
    return s.strip().rstrip("/")


def _norm_pmcid(pmcid: str | None) -> str:
    if not pmcid:
        return ""
    m = re.search(r"(PMC\d+)", str(pmcid), re.I)
    return m.group(1).upper() if m else ""


def load_blindspot_sets(path: Path | None) -> tuple[set[str], set[str]]:
    if path is None or not path.exists():
        return set(), set()
    data = json.loads(path.read_text(encoding="utf-8"))
    dedup = data.get("dedup_sets", {}) if isinstance(data, dict) else {}
    dois = {_norm_doi(x) for x in (dedup.get("normalized_dois") or []) if x}
    dois.update({_norm_doi(x) for x in (dedup.get("paper_dois") or []) if x})
    pmcids = {_norm_pmcid(x) for x in (dedup.get("pmcids") or []) if x}
    return dois, pmcids


# ---------------------------------------------------------------------------
# Input Extraction (JSONL / Parquet / Excel / CSV / TSV / Directory)
# ---------------------------------------------------------------------------

def _try_float(cell: Any) -> tuple[float | None, str | None]:
    if cell is None or isinstance(cell, bool):
        return None, None
    if isinstance(cell, (int, float)):
        v = float(cell)
        return (v, None) if math.isfinite(v) else (None, None)
    s = str(cell).strip().replace("\u2212", "-")
    if not s:
        return None, None
    # Strip thousands commas only if clean numeric string
    s_clean = s.replace(",", "") if re.match(r"^[+-]?\d{1,3}(,\d{3})+(\.\d+)?$", s) else s
    try:
        v = float(s_clean)
        if math.isfinite(v):
            return v, s_clean
    except ValueError:
        pass
    return None, None


_SUMMARY_HEADER_RE = re.compile(
    r"^(?:mean|average|avg|sd|s\.d\.|std|stdev|sem|s\.e\.m\.|se|median|iqr|sum|total|"
    r"min|max|range|count|n|p[\s\-_]*val(?:ue)?s?|p[\s\-_]*adj|padj|fdr|q[\s\-_]*val(?:ue)?|"
    r"t[\s\-_]*test|anova|stat(?:istic)?|z[\s\-_]*score|fold[\s\-_]*change|log2fc)\b",
    re.I,
)


def _is_summary_header(cell: Any) -> bool:
    if cell is None or isinstance(cell, (int, float, bool)):
        return False
    s = str(cell).strip()
    if not s or len(s) > 48:
        return False
    return bool(_SUMMARY_HEADER_RE.match(s))


def _extract_table_series(
    rows: list[list[Any]],
    *,
    file_label: str,
    sheet_name: str,
    base_meta: dict[str, Any],
    min_len: int = 12,
    extract_rows: bool = True,
) -> list[SeriesRecord]:
    """Extract vertical columns (contiguous blocks, adjacent-group runs, full cols) AND horizontal rows."""
    if not rows:
        return []
    n_rows = len(rows)
    n_cols = max((len(r) for r in rows), default=0)
    if n_cols == 0:
        return []

    out: list[SeriesRecord] = []
    seen_hashes: set[bytes] = set()

    # Detect summary/stat columns from top header rows (e.g., "mean", "P value (t-test)")
    summary_cols: set[int] = set()
    for c in range(n_cols):
        for r in range(min(5, n_rows)):
            cell = rows[r][c] if c < len(rows[r]) else None
            if _is_summary_header(cell):
                summary_cols.add(c)
                break

    def _register(
        vals: list[float],
        raws: list[str] | None,
        col_label: str,
        row_start: int,
        row_end: int,
        orientation: str,
        suffix: str = "",
    ) -> None:
        if len(vals) < min_len:
            return
        arr = np.asarray(vals, dtype=np.float64)
        key = arr.tobytes()
        if key in seen_hashes:
            return
        if is_degenerate(arr, min_len=min_len, min_unique=8, allow_monotonic=True):
            return
        seen_hashes.add(key)
        dec = infer_decimals(arr, raws if (raws and any(raws)) else None)
        sid = f"{file_label}::{sheet_name}::{orientation}::{col_label}{suffix}::r{row_start}-{row_end}"
        meta = dict(base_meta)
        meta.update(
            {
                "file": file_label,
                "sheet": sheet_name,
                "column": col_label,
                "row_start": row_start,
                "row_end": row_end,
                "orientation": orientation,
            }
        )
        out.append(
            SeriesRecord(
                series_id=sid,
                values=arr,
                decimals=dec,
                metadata=meta,
                raw_strings=raws if (raws and any(raws)) else None,
            )
        )

    # 1. Vertical columns: contiguous blocks + adjacent categorical group runs + full column
    for c in range(n_cols):
        full_vals: list[float] = []
        full_raws: list[str] = []
        full_first_row: int | None = None
        full_last_row = 0
        header_label = f"col_{c}"

        block_vals: list[float] = []
        block_raws: list[str] = []
        block_start = 0
        block_header = f"col_{c}"
        block_idx = 0

        # Track contiguous runs grouped by immediately-left categorical label (e.g., NEG vs POS)
        grp_vals: list[float] = []
        grp_raws: list[str] = []
        grp_label: str | None = None
        grp_start = 0
        grp_runs: list[tuple[str, int, int, list[float], list[str]]] = []

        for r in range(n_rows):
            cell = rows[r][c] if c < len(rows[r]) else None
            val, raw_s = _try_float(cell)
            left_cell = rows[r][c - 1] if (c > 0 and (c - 1) < len(rows[r])) else None
            left_is_cat = (
                left_cell is not None
                and _try_float(left_cell)[0] is None
                and 0 < len(str(left_cell).strip()) <= 32
            )
            left_str = str(left_cell).strip() if left_is_cat else None

            if val is not None:
                if not block_vals:
                    block_start = r
                block_vals.append(val)
                block_raws.append(raw_s or "")
                if full_first_row is None:
                    full_first_row = r
                full_last_row = r
                full_vals.append(val)
                full_raws.append(raw_s or "")

                if left_str is not None:
                    if grp_label is None:
                        grp_label = left_str
                        grp_start = r
                    elif left_str != grp_label:
                        if len(grp_vals) >= min_len:
                            grp_runs.append((grp_label, grp_start, r - 1, grp_vals, grp_raws))
                        grp_vals = []
                        grp_raws = []
                        grp_label = left_str
                        grp_start = r
                    grp_vals.append(val)
                    grp_raws.append(raw_s or "")
                else:
                    if grp_label is not None and len(grp_vals) >= min_len:
                        grp_runs.append((grp_label, grp_start, r - 1, grp_vals, grp_raws))
                    grp_vals = []
                    grp_raws = []
                    grp_label = None
            else:
                if len(block_vals) >= min_len:
                    _register(
                        block_vals,
                        block_raws,
                        block_header,
                        block_start,
                        r - 1,
                        "col",
                        suffix=f"_blk{block_idx}" if block_idx > 0 else "",
                    )
                    block_idx += 1
                block_vals = []
                block_raws = []
                if grp_label is not None and len(grp_vals) >= min_len:
                    grp_runs.append((grp_label, grp_start, r - 1, grp_vals, grp_raws))
                grp_vals = []
                grp_raws = []
                grp_label = None
                if cell is not None and str(cell).strip():
                    txt = str(cell).strip()[:80]
                    block_header = txt
                    if full_first_row is None:
                        header_label = txt

        if len(block_vals) >= min_len:
            _register(
                block_vals,
                block_raws,
                block_header,
                block_start,
                n_rows - 1,
                "col",
                suffix=f"_blk{block_idx}" if block_idx > 0 else "",
            )
        if grp_label is not None and len(grp_vals) >= min_len:
            grp_runs.append((grp_label, grp_start, n_rows - 1, grp_vals, grp_raws))
        if len(grp_runs) >= 2:
            for g_idx, (glab, gs, ge, gv, gr) in enumerate(grp_runs):
                _register(gv, gr, f"{header_label}[{glab}]", gs, ge, "col", suffix=f"_grp{g_idx}")
        if full_first_row is not None and len(full_vals) >= min_len:
            _register(full_vals, full_raws, header_label, full_first_row, full_last_row, "col", suffix="_full")

    # 2. Horizontal rows (excluding trailing summary/stat columns like 'mean', 'P value')
    if extract_rows and n_cols >= min_len:
        for r in range(n_rows):
            row = rows[r]
            row_label = f"row_{r}"
            for lc in range(min(3, len(row))):
                if row[lc] is not None and _try_float(row[lc])[0] is None and str(row[lc]).strip():
                    row_label = str(row[lc]).strip()[:80]

            blk_vals: list[float] = []
            blk_raws: list[str] = []
            blk_start = 0
            blk_idx = 0
            for c, cell in enumerate(row):
                val, raw_s = (None, None) if c in summary_cols else _try_float(cell)
                if val is not None:
                    if not blk_vals:
                        blk_start = c
                    blk_vals.append(val)
                    blk_raws.append(raw_s or "")
                else:
                    if len(blk_vals) >= min_len:
                        _register(
                            blk_vals,
                            blk_raws,
                            f"{row_label}[c{blk_start}:{c}]",
                            r,
                            r,
                            "row",
                            suffix=f"_rblk{blk_idx}" if blk_idx > 0 else "",
                        )
                        blk_idx += 1
                    blk_vals = []
                    blk_raws = []
            if len(blk_vals) >= min_len:
                _register(
                    blk_vals,
                    blk_raws,
                    f"{row_label}[c{blk_start}:{len(row)}]",
                    r,
                    r,
                    "row",
                    suffix=f"_rblk{blk_idx}" if blk_idx > 0 else "",
                )

    return out


def extract_spreadsheet(path: Path, base_meta: dict[str, Any] | None = None, min_len: int = 12) -> list[SeriesRecord]:
    """Extract numeric series (columns + contiguous blocks + rows) from .xlsx/.xlsm/.csv/.tsv/.txt."""
    ext = path.suffix.lower()
    meta = dict(base_meta or {})
    meta.setdefault("file", path.name)
    out: list[SeriesRecord] = []

    if ext in (".xlsx", ".xlsm"):
        import openpyxl

        wb = openpyxl.load_workbook(path, data_only=True, read_only=True)
        try:
            for sname in wb.sheetnames:
                ws = wb[sname]
                rows = [list(r) for r in ws.iter_rows(values_only=True)]
                out.extend(
                    _extract_table_series(
                        rows,
                        file_label=path.name,
                        sheet_name=sname,
                        base_meta=meta,
                        min_len=min_len,
                        extract_rows=True,
                    )
                )
        finally:
            wb.close()
        return out

    if ext in (".csv", ".tsv", ".txt"):
        raw_text = path.read_text(encoding="utf-8", errors="replace")
        if ext == ".tsv":
            delim = "\t"
        elif ext == ".csv":
            delim = ","
        else:
            sample = raw_text[:4096]
            if "\t" in sample:
                delim = "\t"
            elif "," in sample:
                delim = ","
            elif ";" in sample:
                delim = ";"
            else:
                delim = ""
        if delim:
            rows = list(csv.reader(io.StringIO(raw_text), delimiter=delim))
        else:
            rows = [ln.split() for ln in raw_text.splitlines() if ln.strip()]
        return _extract_table_series(
            rows,
            file_label=path.name,
            sheet_name=path.stem,
            base_meta=meta,
            min_len=min_len,
            extract_rows=True,
        )

    return out


def _record_from_manifest_obj(obj: dict[str, Any], idx: int) -> SeriesRecord | None:
    vals = obj.get("values")
    if vals is None:
        vals = obj.get("data")
    if vals is None:
        vals = obj.get("series")
    if vals is None or len(vals) < 12:
        return None
    try:
        arr = np.asarray(vals, dtype=np.float64)
    except (TypeError, ValueError):
        return None
    if arr.ndim != 1 or arr.size < 12 or not np.all(np.isfinite(arr)):
        return None

    raw_strings = obj.get("raw_strings") or obj.get("tokens")
    dec_val = obj.get("decimals")
    if dec_val is None:
        dec_val = obj.get("precision")
    decimals = int(dec_val) if dec_val is not None else infer_decimals(arr, raw_strings)

    sid = str(obj.get("series_id") or obj.get("id") or f"manifest_{idx}")
    meta = {
        "doi": obj.get("doi") or "",
        "pmcid": obj.get("pmcid") or "",
        "zenodo_id": obj.get("zenodo_id") or "",
        "figshare_id": obj.get("figshare_id") or "",
        "source_url": obj.get("source_url") or obj.get("source_data_url") or obj.get("download_url") or "",
        "paper_url": obj.get("paper_url") or obj.get("article_url") or "",
        "title": obj.get("title") or "",
        "journal": obj.get("journal") or "",
        "year": obj.get("year"),
        "pub_date": obj.get("pub_date") or "",
        "campaign_source": obj.get("campaign_source") or obj.get("source") or obj.get("axis") or "",
        "file": obj.get("file") or obj.get("filename") or "",
        "sheet": obj.get("sheet") or obj.get("sheet_name") or "",
        "column": obj.get("column") or obj.get("col") or obj.get("column_name") or "",
        "column_b": obj.get("column_b") or obj.get("col_b") or "",
        "col_letter": obj.get("col_letter") or "",
        "table_id": obj.get("table_id") or "",
        "row_start": obj.get("row_start", 0),
        "row_end": obj.get("row_end"),
        "orientation": obj.get("orientation") or "col",
    }
    if obj.get("geometry_kind") in ("polyline", "scatter", "glyph"):
        meta.update(obj.get("metadata") or {})
        for key in ("geometry_kind", "source_pdf_page", "drawing_id", "quantization_step_pt"):
            if key in obj:
                meta[key] = obj[key]
    return SeriesRecord(
        series_id=sid,
        values=arr,
        decimals=decimals,
        metadata=meta,
        raw_strings=raw_strings,
        transform_hint=obj.get("transform"),
    )


def load_series_from_path(
    path: Path,
    *,
    blindspot_dois: set[str] | None = None,
    blindspot_pmcids: set[str] | None = None,
) -> tuple[list[SeriesRecord], int]:
    """Load series from a JSONL/Parquet manifest, single spreadsheet, or directory."""
    b_dois = blindspot_dois or set()
    b_pmcids = blindspot_pmcids or set()
    records: list[SeriesRecord] = []
    skipped_blindspot = 0

    def _is_excluded(meta: dict[str, Any]) -> bool:
        d = _norm_doi(meta.get("doi"))
        if d and d in b_dois:
            return True
        p = _norm_pmcid(meta.get("pmcid"))
        if p and p in b_pmcids:
            return True
        return False

    if path.is_dir():
        # Prefer manifest files if present in directory
        for cname in ("manifest.jsonl", "series_manifest.jsonl", "series.jsonl", "corpus.jsonl"):
            cp = path / cname
            if cp.exists() and cp.stat().st_size > 0:
                return load_series_from_path(cp, blindspot_dois=b_dois, blindspot_pmcids=b_pmcids)
        for fp in sorted(path.rglob("*")):
            if fp.is_file() and fp.suffix.lower() in (".xlsx", ".xlsm", ".csv", ".tsv", ".jsonl"):
                sub, sk = load_series_from_path(fp, blindspot_dois=b_dois, blindspot_pmcids=b_pmcids)
                records.extend(sub)
                skipped_blindspot += sk
        return records, skipped_blindspot

    ext = path.suffix.lower()
    if ext == ".jsonl":
        with path.open("r", encoding="utf-8") as f:
            for i, line in enumerate(f):
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                rec = _record_from_manifest_obj(obj, i)
                if rec is None:
                    continue
                if _is_excluded(rec.metadata):
                    skipped_blindspot += 1
                    continue
                records.append(rec)
        return records, skipped_blindspot

    if ext == ".parquet":
        import pandas as pd

        df = pd.read_parquet(path)
        for i, row in enumerate(df.to_dict(orient="records")):
            rec = _record_from_manifest_obj(row, i)
            if rec is None:
                continue
            if _is_excluded(rec.metadata):
                skipped_blindspot += 1
                continue
            records.append(rec)
        return records, skipped_blindspot

    if ext in (".xlsx", ".xlsm", ".csv", ".tsv", ".txt"):
        return extract_spreadsheet(path), 0

    raise ValueError(f"Unsupported input path/format: {path}")


def expand_replicate_diffs(series_list: Sequence[SeriesRecord], max_pairs_per_group: int = 64) -> list[SeriesRecord]:
    """Generate pairwise column differences col_i - col_j for aligned columns of equal length (N >= 15)."""
    groups: dict[tuple[str, str, str, int], list[SeriesRecord]] = defaultdict(list)
    for rec in series_list:
        if rec.transform_hint and rec.transform_hint != "raw":
            continue
        if rec.values.size < 15:
            continue
        m = rec.metadata
        # Scope strictly to the same paper/table (never cross-pair identically named files from different papers)
        table_scope = str(
            m.get("table_id")
            or f"{m.get('doi') or ''}|{m.get('pmcid') or ''}|{m.get('source_url') or ''}|{m.get('file') or ''}"
        )
        key = (
            table_scope,
            str(m.get("sheet") or ""),
            str(m.get("orientation") or "col"),
            int(rec.values.size),
        )
        groups[key].append(rec)

    diffs: list[SeriesRecord] = []
    for _key, cols in groups.items():
        if len(cols) < 2:
            continue
        c_n = len(cols)
        pairs: list[tuple[int, int]] = []
        if c_n <= 12:
            for i in range(c_n):
                for j in range(i + 1, c_n):
                    pairs.append((i, j))
        else:
            # Adjacent pairs + pairs against first two baseline columns, capped
            pair_set: set[tuple[int, int]] = set()
            for i in range(c_n - 1):
                pair_set.add((i, i + 1))
            for base in (0, 1):
                for j in range(base + 1, min(c_n, 24)):
                    pair_set.add((base, j))
            pairs = sorted(pair_set)[:max_pairs_per_group]

        for i, j in pairs:
            r_i, r_j = cols[i], cols[j]
            if r_i.metadata.get("column") == r_j.metadata.get("column") and r_i.metadata.get("row_start") == r_j.metadata.get("row_start"):
                continue
            d_arr = r_i.values - r_j.values
            if is_degenerate(d_arr, min_len=15, min_unique=8, allow_monotonic=False):
                continue
            meta = dict(r_i.metadata)
            meta["column_b"] = str(r_j.metadata.get("column") or r_j.series_id)
            diffs.append(
                SeriesRecord(
                    series_id=f"{r_i.series_id}__minus__{r_j.metadata.get('column', j)}",
                    values=d_arr,
                    decimals=max(r_i.decimals, r_j.decimals),
                    metadata=meta,
                    transform_hint="replicate_diff",
                )
            )
    return diffs


# ---------------------------------------------------------------------------
# Stage 2: Exact FP64 Statistical & Rounding Verification
# ---------------------------------------------------------------------------

def _ols_fit_fp64(z: np.ndarray, y: np.ndarray) -> tuple[float, float, float, float, float]:
    """Exact FP64 OLS y ~= a * z + b returning (a, b, r, ss_res, ss_tot)."""
    zm = float(np.mean(z))
    ym = float(np.mean(y))
    zc = z - zm
    yc = y - ym
    zz = float(np.dot(zc, zc))
    yy = float(np.dot(yc, yc))
    if zz <= 1e-30 or yy <= 1e-30:
        return 0.0, ym, 0.0, yy, yy
    zy = float(np.dot(zc, yc))
    a = zy / zz
    b = ym - a * zm
    res = y - (a * z + b)
    ss_res = float(np.dot(res, res))
    r_mag = math.sqrt(max(0.0, 1.0 - min(1.0, ss_res / yy)))
    r = r_mag if a >= 0.0 else -r_mag
    return a, b, r, ss_res, yy


def _exact_round_counts(y: np.ndarray, y_hat: np.ndarray, decimals: int) -> tuple[int, int, float, float]:
    """Return (n_exact_half, n_within_1ulp, max_abs_err, rms_err)."""
    err = np.abs(y - y_hat)
    max_abs_err = float(np.max(err))
    rms_err = float(math.sqrt(float(np.mean(err * err))))
    scale_floor = 1e-9 * max(1.0, float(np.max(np.abs(y))))
    step = 10.0 ** (-decimals) if decimals <= 12 else 1e-12
    tol_half = max(0.5001 * step, scale_floor)
    tol_full = max(1.0001 * step, scale_floor)

    rounded_eq = np.round(y_hat, decimals) == np.round(y, decimals) if decimals <= 12 else np.zeros(y.size, dtype=bool)
    n_exact_half = int(np.sum((err <= tol_half) | rounded_eq))
    n_within_1ulp = int(np.sum((err <= tol_full) | rounded_eq))
    return n_exact_half, n_within_1ulp, max_abs_err, rms_err


def _snap_clean_affine(
    z: np.ndarray,
    y: np.ndarray,
    a: float,
    b: float,
    decimals: int,
    cur_exact: int,
    cur_1ulp: int,
    cur_max_err: float,
    cur_rms: float,
) -> tuple[float, float, int, int, float, float]:
    """Try clean decimal-rounded (a, b) (e.g., 30.0, 0.0) if it strictly improves exact rounding count."""
    best = (a, b, cur_exact, cur_1ulp, cur_max_err, cur_rms)
    step = 10.0 ** (-decimals) if decimals <= 12 else 1e-12
    for dp in (0, 1, 2, 3, 4):
        a_c = round(a, dp)
        b_c = round(b, dp)
        if abs(a_c) <= 1e-12:
            continue
        if abs(a_c - a) > max(0.05 * abs(a), 5.0 * step) or abs(b_c - b) > max(0.05 * (abs(b) + 1.0), 5.0 * step):
            continue
        ex, u1, me, rm = _exact_round_counts(y, a_c * z + b_c, decimals)
        if (ex > best[2] and u1 >= best[3] and me <= max(0.5001 * step, cur_max_err)) or (
            ex == best[2] and u1 > best[3] and me < best[4]
        ):
            best = (a_c, b_c, ex, u1, me, rm)
    return best


def _expand_subwindow_match(
    y_full: np.ndarray,
    engine: str,
    seed: int,
    sub_start: int,
    sub_len: int,
    z_offset_at_sub: int,
    decimals: int,
) -> tuple[int, int, int]:
    """Expand a matched sub-window [sub_start : sub_start+sub_len] backward/forward across y_full.

    Allows isolated capped/boundary points inside the contiguous PRNG run (stops only after 3
    consecutive non-matching points), returning (seg_start, seg_end, seg_z_offset).
    """
    n_full = int(y_full.size)
    z_start_min = z_offset_at_sub - sub_start
    # Clamp backward expansion so PRNG stream offset >= 0
    min_seg_start = max(0, sub_start - z_offset_at_sub)
    max_z_needed = z_offset_at_sub + (n_full - sub_start)
    z_stream = gen_mod.generate_stream(engine, seed, max_z_needed)

    # Fit robust affine (a, b) on the matched sub-window (trimming up to 15% capped points)
    y_sub = y_full[sub_start : sub_start + sub_len]
    z_sub = z_stream[z_offset_at_sub : z_offset_at_sub + sub_len]
    a, b, _r, _ssr, _sst = _ols_fit_fp64(z_sub, y_sub)
    if sub_len >= 16:
        k_t = max(1, int(0.15 * sub_len))
        inliers = np.argsort(np.abs(y_sub - (a * z_sub + b)))[: sub_len - k_t]
        a, b, _r, _ssr, _sst = _ols_fit_fp64(z_sub[inliers], y_sub[inliers])

    step = 10.0 ** (-decimals) if decimals <= 12 else 1e-12
    tol = max(2.5 * step, 1e-4 * float(np.std(y_sub)))

    def _matches(idx_y: int) -> bool:
        idx_z = z_offset_at_sub + (idx_y - sub_start)
        if idx_z < 0 or idx_z >= z_stream.size:
            return False
        return abs(float(y_full[idx_y]) - (a * float(z_stream[idx_z]) + b)) <= tol

    # Expand backward
    seg_start = sub_start
    misses = 0
    last_good = sub_start
    for idx in range(sub_start - 1, min_seg_start - 1, -1):
        if _matches(idx):
            last_good = idx
            misses = 0
        else:
            misses += 1
            if misses >= 3:
                break
    seg_start = last_good

    # Expand forward
    last_good_end = sub_start + sub_len
    misses = 0
    for idx in range(sub_start + sub_len, n_full):
        if _matches(idx):
            last_good_end = idx + 1
            misses = 0
        else:
            misses += 1
            if misses >= 3:
                break
    seg_end = last_good_end

    # Trim any leading/trailing non-matching points at boundaries
    while seg_start < seg_end - 12 and not _matches(seg_start):
        seg_start += 1
    while seg_end > seg_start + 12 and not _matches(seg_end - 1):
        seg_end -= 1

    seg_z_offset = z_offset_at_sub + (seg_start - sub_start)
    return seg_start, seg_end, seg_z_offset


def _verify_candidate_fp64(
    rec: SeriesRecord,
    cand: Stage1Candidate,
    *,
    n_trials_effective: float,
    p_adj_threshold: float = 1e-12,
    curve_p_adj_threshold: float = 1e-15,
) -> dict[str, Any] | None:
    """Exact FP64 verification gate; returns clean verified hit dict or None."""
    y_full = rec.values
    d = int(rec.decimals)
    tf = cand.transform
    engine = cand.engine
    seed = int(cand.seed)
    offset = int(cand.offset)
    seg_start = 0
    seg_end = int(y_full.size)
    sub_window_penalty = 0.0

    # If candidate came from a partial sub-window probe, expand to the maximal contiguous PRNG run
    if cand.sub_len > 0 and tf == "raw":
        seg_start, seg_end, offset = _expand_subwindow_match(
            y_full, engine, seed, cand.sub_start, cand.sub_len, offset, d
        )
        y = y_full[seg_start:seg_end]
        # Extra Bonferroni penalty for selecting [seg_start, seg_end] inside y_full
        sub_window_penalty = math.log10(max(1.0, float(y_full.size * (y_full.size + 1) / 2.0)))
    else:
        y = y_full

    n = int(y.size)

    # Regenerate exact FP64 PRNG slice
    if cand.exact_length_torch and offset == 0 and engine in ("torch_cpu_randn", "torch_cpu_randn_f64"):
        assert torch is not None
        dtype = torch.float64 if engine.endswith("_f64") else torch.float32
        g = torch.Generator(device="cpu").manual_seed(seed)
        z = torch.randn(n, generator=g, dtype=dtype).numpy().astype(np.float64)
    else:
        z_full = gen_mod.generate_stream(engine, seed, offset + n)
        z = z_full[offset : offset + n]

    n_unique = count_unique_clean(y)
    log10_trials = math.log10(max(1.0, float(n_trials_effective))) + sub_window_penalty

    if tf in ("raw", "replicate_diff"):
        min_n = 15 if tf == "replicate_diff" else 12
        if n < min_n or n_unique < 8:
            return None
        if is_degenerate(y, min_len=min_n, min_unique=8, allow_monotonic=False):
            return None

        a, b, r, ss_res, ss_tot = _ols_fit_fp64(z, y)
        if abs(a) <= 1e-12:
            return None
        y_hat = a * z + b
        n_exact_half, n_within_1ulp, max_abs_err, rms_err = _exact_round_counts(y, y_hat, d)
        a, b, n_exact_half, n_within_1ulp, max_abs_err, rms_err = _snap_clean_affine(
            z, y, a, b, d, n_exact_half, n_within_1ulp, max_abs_err, rms_err
        )
        log10_p_raw = log10_pearson_p_from_ss(ss_res, ss_tot, df=float(n - 2))
        log10_p_adj = log10_p_raw + log10_trials
        n_used = n
        clipped_dropped = 0

        passes_full = (
            abs(r) >= 0.999
            and log10_p_adj < math.log10(p_adj_threshold)
            and (n_within_1ulp / n) >= 0.90
        )

        # Robust trimmed fallback (up to 10% clipped/boundary/outlier points)
        if not passes_full and n >= 15:
            k_drop = max(1, int(math.floor(0.10 * n)))
            res0 = np.abs(y - (a * z + b))
            inliers = np.argsort(res0)[: n - k_drop]
            a2, b2, r2, ss_res2, ss_tot2 = _ols_fit_fp64(z[inliers], y[inliers])
            res1 = np.abs(y - (a2 * z + b2))
            inliers = np.argsort(res1)[: n - k_drop]
            a2, b2, r2, ss_res2, ss_tot2 = _ols_fit_fp64(z[inliers], y[inliers])
            n_in = int(inliers.size)
            if n_in >= 12 and abs(a2) > 1e-12 and abs(r2) >= 0.999:
                y_hat2 = a2 * z + b2
                n_ex2, n_1u2, max_err2, rms2 = _exact_round_counts(y[inliers], y_hat2[inliers], d)
                a2, b2, n_ex2, n_1u2, max_err2, rms2 = _snap_clean_affine(
                    z[inliers], y[inliers], a2, b2, d, n_ex2, n_1u2, max_err2, rms2
                )
                comb_penalty = math.log10(float(math.comb(n, k_drop)))
                log10_p_raw2 = log10_pearson_p_from_ss(ss_res2, ss_tot2, df=float(n_in - 2))
                log10_p_adj2 = log10_p_raw2 + log10_trials + comb_penalty
                if log10_p_adj2 < math.log10(p_adj_threshold) and (n_1u2 / n_in) >= 0.95 and (n_1u2 / n) >= 0.90:
                    a, b, r = a2, b2, r2
                    n_exact_half, n_within_1ulp = n_ex2, n_1u2
                    max_abs_err, rms_err = max_err2, rms2
                    log10_p_raw, log10_p_adj = log10_p_raw2, log10_p_adj2
                    n_used = n_in
                    clipped_dropped = k_drop
                    passes_full = True

        if not passes_full:
            return None

        step = 10.0 ** (-d) if d <= 12 else 1e-12
        if d >= 1 and rms_err > max(2.0 * step, 1e-6 * float(np.std(y))):
            return None

        snippet = gen_mod.reproducible_snippet(engine, seed, offset, n, a, b, d, tf)
        if cand.exact_length_torch and offset == 0 and engine.startswith("torch_cpu_randn"):
            dt_arg = ", dtype=torch.float64" if engine.endswith("_f64") else ""
            snippet = f"torch.manual_seed({seed}); z = torch.randn({n}{dt_arg}).numpy(); y = np.round({a:.10g} * z {b:+.10g}, {d})"

        extra_fields: dict[str, Any] = {
            "clipped_dropped": clipped_dropped,
            "n_inliers": n_used,
            "exact_length_torch": cand.exact_length_torch,
        }
        if cand.sub_len > 0:
            extra_fields["subsegment"] = [int(seg_start), int(seg_end)]
            extra_fields["parent_n_points"] = int(y_full.size)

        return _build_hit_record(
            rec=rec,
            engine=engine,
            seed=seed,
            offset=offset,
            transform=tf,
            a=a,
            b=b,
            decimals=d,
            n_points=n,
            n_unique=n_unique,
            n_exact_rounded=n_exact_half,
            n_within_1ulp=n_within_1ulp,
            pearson_r=r,
            max_abs_err=max_abs_err,
            rms_err=rms_err,
            log10_p_raw=log10_p_raw,
            log10_p_adj=log10_p_adj,
            n_trials=n_trials_effective * (10.0 ** sub_window_penalty),
            snippet=snippet,
            extra=extra_fields,
        )

    if tf == "curve_noise":
        if n < 40 or n_unique < 20:
            return None
        d2y = np.diff(y, 2)
        d2z = np.diff(z, 2)
        if is_degenerate(d2y, min_len=38, min_unique=15, allow_monotonic=False):
            return None

        # Evaluate BOTH diff(2) (kills linear/quadratic baselines) AND linear Savitzky-Golay(11, 3)
        # high-pass (kills cubic curvature in sharp spectra/curves), picking the cleaner fit while
        # enforcing conservative Bartlett effective df and >=95% high-frequency variance removal.
        candidates_hp: list[tuple[str, np.ndarray, np.ndarray, float]] = [
            ("diff2", d2y, d2z, bartlett_factor_diff2(d2y)),
        ]
        if n >= 40:
            # Trim 5 edge points on each side where Savitzky-Golay boundary polynomials change stencil
            hy = (y - savgol_filter(y, window_length=11, polyorder=3))[5:-5]
            hz = (z - savgol_filter(z, window_length=11, polyorder=3))[5:-5]
            if hy.size >= 30 and not is_degenerate(hy, min_len=30, min_unique=15, allow_monotonic=False):
                # Extra Bonferroni factor x2 for evaluating 2 linear high-pass filters
                bf_sg = bartlett_factor_pair(hy, hz, max_lag=10, floor=2.0)
                candidates_hp.append(("savgol_11_3", hy, hz, bf_sg))

        best_curve: tuple[float, dict[str, Any]] | None = None
        extra_filter_pen = math.log10(float(len(candidates_hp)))
        for hp_name, hy, hz, bf in candidates_hp:
            a_c, c_int, r_c, ss_res_c, ss_tot_c = _ols_fit_fp64(hz, hy)
            if abs(a_c) <= 1e-12 or abs(r_c) < 0.98:
                continue
            var_before = float(np.var(hy))
            var_after = float(np.var(hy - a_c * hz))
            if var_before <= 1e-30 or (var_after / var_before) > 0.05:
                continue
            df_eff = max(3.0, float(hy.size - 2) / bf)
            lp_raw = log10_pearson_p_from_ss(ss_res_c, ss_tot_c, df=df_eff)
            lp_adj = lp_raw + log10_trials + extra_filter_pen
            if lp_adj >= math.log10(curve_p_adj_threshold):
                continue
            res = hy - (a_c * hz + c_int)
            rec_info = {
                "hp_filter": hp_name,
                "a": a_c,
                "r": r_c,
                "max_abs_err": float(np.max(np.abs(res))),
                "rms_err": float(math.sqrt(float(np.mean(res * res)))),
                "lp_raw": lp_raw,
                "lp_adj": lp_adj,
                "df_eff": round(df_eff, 2),
                "bartlett_factor": round(bf, 4),
                "hp_var_ratio_after": round(var_after / var_before, 6),
            }
            if best_curve is None or lp_adj < best_curve[0]:
                best_curve = (lp_adj, rec_info)

        if best_curve is None:
            return None
        info = best_curve[1]
        a = info["a"]
        b_est = float(np.mean(y - a * z))
        snippet = gen_mod.reproducible_snippet(engine, seed, offset, n, a, b_est, d, tf)
        return _build_hit_record(
            rec=rec,
            engine=engine,
            seed=seed,
            offset=offset,
            transform=tf,
            a=a,
            b=b_est,
            decimals=d,
            n_points=n,
            n_unique=n_unique,
            n_exact_rounded=None,
            n_within_1ulp=None,
            pearson_r=info["r"],
            max_abs_err=info["max_abs_err"],
            rms_err=info["rms_err"],
            log10_p_raw=info["lp_raw"],
            log10_p_adj=info["lp_adj"],
            n_trials=n_trials_effective * len(candidates_hp),
            snippet=snippet,
            extra={
                "hp_filter": info["hp_filter"],
                "df_eff": info["df_eff"],
                "bartlett_factor": info["bartlett_factor"],
                "diff2_var_ratio_after": info["hp_var_ratio_after"],
            },
        )

    if tf == "sorted":
        if n < 16 or n_unique < 12 or offset != 0:
            return None
        if is_degenerate(y, min_len=16, min_unique=12, allow_monotonic=True):
            return None
        ys = np.sort(y)
        zs_asc = np.sort(z)
        zs_desc = zs_asc[::-1]
        # Try both positive scale (zs_asc) and negative scale (zs_desc)
        a_p, b_p, r_p, ss_res_p, ss_tot_p = _ols_fit_fp64(zs_asc, ys)
        a_n, b_n, r_n, ss_res_n, ss_tot_n = _ols_fit_fp64(zs_desc, ys)
        if ss_res_n < ss_res_p:
            a, b, r, zs = a_n, b_n, r_n, zs_desc
        else:
            a, b, r, zs = a_p, b_p, r_p, zs_asc
        if abs(a) <= 1e-12 or abs(r) < 0.999:
            return None

        # CRITICAL: evaluate statistical significance on density-weighted ORDER-STATISTIC SPACINGS
        # (independent normal order statistics correlate ~0.98 by chance, whereas weighted spacings
        # are asymptotically i.i.d. Exp(1) with null correlation ~0!).
        dist = gen_mod.ENGINE_DIST.get(engine, "normal")
        w = spacing_weights(n, dist)
        sp_y = w * np.diff(ys)
        sp_z = w * np.abs(np.diff(zs))
        _sa, _sb, r_sp, ss_res_sp, ss_tot_sp = _ols_fit_fp64(sp_z, sp_y)
        if r_sp < 0.995:
            return None

        log10_p_raw = log10_pearson_p_from_ss(ss_res_sp, ss_tot_sp, df=float(n - 3))
        log10_p_adj = log10_p_raw + log10_trials
        if log10_p_adj >= math.log10(p_adj_threshold):
            return None

        y_hat = a * zs + b
        n_exact_half, n_within_1ulp, max_abs_err, rms_err = _exact_round_counts(ys, y_hat, d)
        if (n_within_1ulp / n) < 0.90:
            return None
        step = 10.0 ** (-d) if d <= 12 else 1e-12
        if d >= 1 and rms_err > max(2.0 * step, 1e-6 * float(np.std(ys))):
            return None

        snippet = gen_mod.reproducible_snippet(engine, seed, 0, n, a, b, d, tf)
        return _build_hit_record(
            rec=rec,
            engine=engine,
            seed=seed,
            offset=0,
            transform=tf,
            a=a,
            b=b,
            decimals=d,
            n_points=n,
            n_unique=n_unique,
            n_exact_rounded=n_exact_half,
            n_within_1ulp=n_within_1ulp,
            pearson_r=r,
            max_abs_err=max_abs_err,
            rms_err=rms_err,
            log10_p_raw=log10_p_raw,
            log10_p_adj=log10_p_adj,
            n_trials=n_trials_effective,
            snippet=snippet,
            extra={"spacing_r": round(r_sp, 8), "exact_length_torch": cand.exact_length_torch},
        )

    return None


def _build_hit_record(
    *,
    rec: SeriesRecord,
    engine: str,
    seed: int,
    offset: int,
    transform: str,
    a: float,
    b: float,
    decimals: int,
    n_points: int,
    n_unique: int,
    n_exact_rounded: int | None,
    n_within_1ulp: int | None,
    pearson_r: float,
    max_abs_err: float,
    rms_err: float,
    log10_p_raw: float,
    log10_p_adj: float,
    n_trials: float,
    snippet: str,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    m = rec.metadata
    hit: dict[str, Any] = {
        "verified_match": True,
        "series_id": rec.series_id,
        "doi": m.get("doi") or "",
        "pmcid": m.get("pmcid") or "",
        "source_url": m.get("source_url") or "",
        "paper_url": m.get("paper_url") or "",
        "title": m.get("title") or "",
        "journal": m.get("journal") or "",
        "year": m.get("year"),
        "campaign_source": m.get("campaign_source") or "",
        "file": m.get("file") or "",
        "sheet": m.get("sheet") or "",
        "column": m.get("column") or "",
        "column_b": m.get("column_b") or "",
        "row_start": m.get("row_start", 0),
        "row_end": m.get("row_end"),
        "orientation": m.get("orientation") or "col",
        "engine": engine,
        "seed": int(seed),
        "offset": int(offset),
        "transform": transform,
        "a": float(a),
        "b": float(b),
        "decimals": int(decimals),
        "n_points": int(n_points),
        "n_unique": int(n_unique),
        "n_exact_rounded": int(n_exact_rounded) if n_exact_rounded is not None else None,
        "n_within_1ulp": int(n_within_1ulp) if n_within_1ulp is not None else None,
        "pearson_r": float(pearson_r),
        "max_abs_err": float(max_abs_err),
        "rms_err": float(rms_err),
        "p_raw": log10_to_float(log10_p_raw),
        "p_adj": log10_to_float(log10_p_adj),
        "log10_p_raw": round(float(log10_p_raw), 4),
        "log10_p_adj": round(float(log10_p_adj), 4),
        "n_trials": float(n_trials),
        "reproducible_snippet": snippet,
        "sample_values": [float(x) for x in rec.values[: min(10, rec.values.size)]],
    }
    if extra:
        hit.update(extra)
    return hit


# ---------------------------------------------------------------------------
# Stage 1: Batched GPU / CPU Forensic Scanner Engine
# ---------------------------------------------------------------------------

def _normalize_rows_np(mat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    centered = mat - np.mean(mat, axis=1, keepdims=True)
    norms = np.linalg.norm(centered, axis=1, keepdims=True)
    valid = norms[:, 0] > 1e-12
    safe = np.where(norms > 1e-12, norms, 1.0)
    return (centered / safe).astype(np.float32), valid


def _normalize_vec_np(v: np.ndarray) -> np.ndarray | None:
    c = v - float(np.mean(v))
    norm = float(np.linalg.norm(c))
    if norm <= 1e-12:
        return None
    return (c / norm).astype(np.float32)


class ForensicScanner:
    """Two-stage exact PRNG forensic scanner (CUDA GPU or CPU)."""

    def __init__(
        self,
        *,
        engines: Sequence[str] | str = "core",
        seed_tier: str = "tier_common",
        seeds: Sequence[int] | None = None,
        stream_length: int = 4096,
        device: str = "auto",
        enable_replicate_diff: bool = True,
        enable_curve_noise: bool = True,
        enable_sorted: bool = True,
        stage1_r_raw: float = 0.990,
        stage1_r_curve: float = 0.935,
        stage1_r_sorted: float = 0.940,
        p_adj_threshold: float = 1e-12,
        curve_p_adj_threshold: float = 1e-15,
        min_effective_trials: float = 1e8,
        seed_chunk_size: int | None = None,
        query_chunk_size: int | None = None,
    ) -> None:
        self.engines = gen_mod.resolve_engines(engines)
        self.seed_tier = seed_tier
        self.seeds = [int(s) for s in (seeds if seeds is not None else gen_mod.get_seed_bank(seed_tier))]
        # Enforce power-of-2 stream length >= 256 for fast cuFFT
        L = int(stream_length)
        if L < 256 or (L & (L - 1)) != 0:
            p2 = 1
            while p2 < max(256, L):
                p2 <<= 1
            L = p2
        self.stream_length = L
        self.device = resolve_device(device)
        # Note: MPS complex FFT can be unstable on macOS; use CUDA on GPU, CPU for FFT when on MPS
        self.fft_device = self.device if self.device.type == "cuda" else torch.device("cpu")
        self.enable_replicate_diff = enable_replicate_diff
        self.enable_curve_noise = enable_curve_noise
        self.enable_sorted = enable_sorted
        self.stage1_r_raw = float(stage1_r_raw)
        self.stage1_r_curve = float(stage1_r_curve)
        self.stage1_r_sorted = float(stage1_r_sorted)
        self.p_adj_threshold = float(p_adj_threshold)
        self.curve_p_adj_threshold = float(curve_p_adj_threshold)
        self.min_effective_trials = float(min_effective_trials)

        if self.fft_device.type == "cuda":
            self.seed_chunk_size = seed_chunk_size or 2048
            self.query_chunk_size = query_chunk_size or 16
        else:
            self.seed_chunk_size = seed_chunk_size or 512
            self.query_chunk_size = query_chunk_size or 8

    def _compute_win_inv_std_f32(
        self,
        cs1: "torch.Tensor",
        cs2: "torch.Tensor",
        win_len: int,
    ) -> "torch.Tensor":
        """Compute exact 1 / sqrt(sum(z^2) - sum(z)^2 / N) in FP64, cast to FP32."""
        s1 = cs1[:, win_len:] - cs1[:, :-win_len]
        s2 = cs2[:, win_len:] - cs2[:, :-win_len]
        var = s2 - (s1 * s1) / float(win_len)
        var = torch.clamp(var, min=1e-12)
        return torch.rsqrt(var).to(torch.float32)

    def _screen_fft_bucket(
        self,
        *,
        queries_hat: np.ndarray,
        query_indices: list[int],
        probe_len: int,
        z_fft: "torch.Tensor",
        cs1: "torch.Tensor",
        cs2: "torch.Tensor",
        max_valid_len: int,
        engine: str,
        transform: str,
        thresh: float,
        candidates: list[Stage1Candidate],
    ) -> None:
        """Sliding-window normalized cross-correlation via batched power-of-2 FFT."""
        assert torch is not None
        L = self.stream_length
        n_lags = max_valid_len - probe_len + 1
        if n_lags <= 0:
            return
        n_q = len(query_indices)
        n_s = len(self.seeds)

        # Compute query FFTs (zero-padded to L, conjugated for correlation)
        q_pad = torch.zeros((n_q, L), dtype=torch.float32, device=self.fft_device)
        q_pad[:, :probe_len] = torch.from_numpy(queries_hat).to(self.fft_device)
        q_fft_conj = torch.conj(torch.fft.rfft(q_pad, n=L, dim=-1))

        for s0 in range(0, n_s, self.seed_chunk_size):
            s1 = min(n_s, s0 + self.seed_chunk_size)
            zf_c = z_fft[s0:s1]
            inv_std = self._compute_win_inv_std_f32(cs1[s0:s1], cs2[s0:s1], probe_len)
            # inv_std shape: (Bs, n_lags)

            for q0 in range(0, n_q, self.query_chunk_size):
                q1 = min(n_q, q0 + self.query_chunk_size)
                qf_c = q_fft_conj[q0:q1]  # (Bq, L//2 + 1)
                # (Bq, Bs, L//2 + 1) -> irfft -> (Bq, Bs, L) -> slice valid lags
                prod = qf_c[:, None, :] * zf_c[None, :, :]
                corr_num = torch.fft.irfft(prod, n=L, dim=-1)[:, :, :n_lags]
                corr = corr_num * inv_std[None, :, :]
                abs_corr = torch.abs(corr)

                # Fast per-(query, seed) max over lags
                max_r, best_k = torch.max(abs_corr, dim=-1)  # (Bq, Bs)
                hits = torch.nonzero(max_r >= thresh, as_tuple=False)
                if hits.numel() > 0:
                    hits_cpu = hits.cpu().numpy()
                    max_r_cpu = max_r.cpu().numpy()
                    best_k_cpu = best_k.cpu().numpy()
                    for qi_loc, si_loc in hits_cpu:
                        candidates.append(
                            Stage1Candidate(
                                query_idx=query_indices[q0 + int(qi_loc)],
                                engine=engine,
                                seed=self.seeds[s0 + int(si_loc)],
                                offset=int(best_k_cpu[qi_loc, si_loc]),
                                transform=transform,
                                stage1_r=float(max_r_cpu[qi_loc, si_loc]),
                            )
                        )

    def _screen_k0_gemm(
        self,
        *,
        queries_hat: np.ndarray,
        query_indices: list[int],
        z_prefix: np.ndarray,
        engine: str,
        transform: str,
        thresh: float,
        candidates: list[Stage1Candidate],
        exact_length_torch: bool = False,
    ) -> None:
        """Ultra-fast offset k=0 GEMM screen."""
        assert torch is not None
        z_norm, z_valid = _normalize_rows_np(z_prefix)
        if not np.any(z_valid):
            return
        q_t = torch.from_numpy(queries_hat).to(self.fft_device)
        z_t = torch.from_numpy(z_norm).to(self.fft_device)
        r_mat = torch.abs(torch.matmul(q_t, z_t.T))
        hits = torch.nonzero(r_mat >= thresh, as_tuple=False)
        if hits.numel() > 0:
            hits_cpu = hits.cpu().numpy()
            r_cpu = r_mat.cpu().numpy()
            for qi_loc, si_loc in hits_cpu:
                if not z_valid[si_loc]:
                    continue
                candidates.append(
                    Stage1Candidate(
                        query_idx=query_indices[int(qi_loc)],
                        engine=engine,
                        seed=self.seeds[int(si_loc)],
                        offset=0,
                        transform=transform,
                        stage1_r=float(r_cpu[qi_loc, si_loc]),
                        exact_length_torch=exact_length_torch,
                    )
                )

    def _screen_sorted_bucket(
        self,
        *,
        ys_list: list[np.ndarray],
        query_indices: list[int],
        n_len: int,
        z_prefix_f32: "torch.Tensor",
        engine: str,
        candidates: list[Stage1Candidate],
        exact_length_torch: bool = False,
    ) -> None:
        """Density-weighted order-statistic spacing GEMM screen for sorted series."""
        assert torch is not None
        dist = gen_mod.ENGINE_DIST.get(engine, "normal")
        w = spacing_weights(n_len, dist)

        q_fwd = []
        q_rev = []
        valid_q_indices = []
        for qi, y in zip(query_indices, ys_list):
            ys = np.sort(y)
            sp = np.diff(ys)
            v_fwd = _normalize_vec_np(w * sp)
            v_rev = _normalize_vec_np(w * sp[::-1])
            if v_fwd is not None and v_rev is not None:
                q_fwd.append(v_fwd)
                q_rev.append(v_rev)
                valid_q_indices.append(qi)
        if not valid_q_indices:
            return

        q_mat = np.vstack([np.stack(q_fwd), np.stack(q_rev)])  # (2*Q, N-1)
        n_q = len(valid_q_indices)
        q_t = torch.from_numpy(q_mat).to(self.fft_device)
        w_t = torch.from_numpy(w.astype(np.float32)).to(self.fft_device)

        z_sorted = torch.sort(z_prefix_f32, dim=1).values
        sp_z = (z_sorted[:, 1:] - z_sorted[:, :-1]) * w_t[None, :]
        sp_z = sp_z - sp_z.mean(dim=1, keepdim=True)
        norms = torch.linalg.norm(sp_z, dim=1, keepdim=True)
        sp_z = sp_z / torch.clamp(norms, min=1e-12)

        r_mat = torch.matmul(q_t, sp_z.T)  # (2*Q, S)
        # Positive correlation on either forward spacings (a>0) or reversed spacings (a<0)
        r_best = torch.maximum(r_mat[:n_q], r_mat[n_q:])
        hits = torch.nonzero(r_best >= self.stage1_r_sorted, as_tuple=False)
        if hits.numel() > 0:
            hits_cpu = hits.cpu().numpy()
            r_cpu = r_best.cpu().numpy()
            for qi_loc, si_loc in hits_cpu:
                candidates.append(
                    Stage1Candidate(
                        query_idx=valid_q_indices[int(qi_loc)],
                        engine=engine,
                        seed=self.seeds[int(si_loc)],
                        offset=0,
                        transform="sorted",
                        stage1_r=float(r_cpu[qi_loc, si_loc]),
                        exact_length_torch=exact_length_torch,
                    )
                )

    def _torch_exact_length_batch(self, engine: str, n_len: int) -> np.ndarray:
        assert torch is not None
        dtype = torch.float64 if engine.endswith("_f64") else torch.float32
        out = np.empty((len(self.seeds), n_len), dtype=np.float64)
        for i, sd in enumerate(self.seeds):
            g = torch.Generator(device="cpu").manual_seed(sd)
            out[i] = torch.randn(n_len, generator=g, dtype=dtype).numpy()
        return out

    def scan_series(
        self,
        series_list: Sequence[SeriesRecord],
        *,
        expand_diffs: bool | None = None,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """Run full two-stage forensic scan over a list of SeriesRecords."""
        t0 = time.perf_counter()
        use_diffs = self.enable_replicate_diff if expand_diffs is None else expand_diffs

        all_records: list[SeriesRecord] = list(series_list)
        n_input_series = len(all_records)
        n_diff_series = 0
        if use_diffs:
            diff_recs = expand_replicate_diffs(all_records)
            n_diff_series = len(diff_recs)
            all_records.extend(diff_recs)

        L = self.stream_length
        # Bucket queries by transform & probe length
        # raw_buckets[probe_n] holds (query_idx, y_hat, transform, sub_start, sub_len)
        raw_buckets: dict[int, list[tuple[int, np.ndarray, str, int, int]]] = defaultdict(list)
        curve_buckets: dict[int, list[tuple[int, np.ndarray]]] = defaultdict(list)
        sorted_buckets: dict[int, list[tuple[int, np.ndarray]]] = defaultdict(list)

        n_eligible_raw = 0
        n_eligible_diff = 0
        n_eligible_curve = 0
        n_eligible_sorted = 0
        n_subwindow_probes = 0

        for qi, rec in enumerate(all_records):
            y = rec.values
            n = int(y.size)
            hint = rec.transform_hint

            # (a) raw or (b) replicate_diff
            if hint in (None, "raw", "replicate_diff"):
                tf = "replicate_diff" if hint == "replicate_diff" else "raw"
                min_n = 15 if tf == "replicate_diff" else 12
                if not is_degenerate(y, min_len=min_n, min_unique=8, allow_monotonic=False):
                    probe_n = n if n <= L else (L // 2)
                    y_hat = _normalize_vec_np(y[:probe_n])
                    if y_hat is not None:
                        raw_buckets[probe_n].append((qi, y_hat, tf, 0, 0))
                        if tf == "replicate_diff":
                            n_eligible_diff += 1
                        else:
                            n_eligible_raw += 1

                    # For long raw columns (N >= 64), also add up to 4 fixed-width W=32 sub-window
                    # probes (all sharing length 32 -> single batched FFT bucket!) to catch partial-column
                    # PRNG padding (e.g., 32 real rows + 120 PRNG rows as in Cell Reports 2026).
                    if tf == "raw" and n >= 64:
                        w_sub = 32
                        starts = sorted({
                            0,
                            max(0, (n - w_sub) // 3),
                            max(0, (2 * (n - w_sub)) // 3),
                            n - w_sub,
                        })
                        for st_i in starts:
                            seg = y[st_i : st_i + w_sub]
                            if not is_degenerate(seg, min_len=w_sub, min_unique=8, allow_monotonic=False):
                                s_hat = _normalize_vec_np(seg)
                                if s_hat is not None:
                                    raw_buckets[w_sub].append((qi, s_hat, "raw", st_i, w_sub))
                                    n_subwindow_probes += 1

            # (c) curve_noise (only on raw / un-hinted series with N >= 40)
            if self.enable_curve_noise and hint in (None, "raw", "curve_noise") and n >= 40:
                d2y = np.diff(y, 2)
                if not is_degenerate(d2y, min_len=38, min_unique=15, allow_monotonic=False):
                    probe_m = int(d2y.size) if d2y.size <= (L - 2) else (L // 2)
                    d2_hat = _normalize_vec_np(d2y[:probe_m])
                    if d2_hat is not None:
                        curve_buckets[probe_m].append((qi, d2_hat))
                        n_eligible_curve += 1

            # (d) sorted (only on raw / un-hinted series with 16 <= N <= L)
            if self.enable_sorted and hint in (None, "raw", "sorted") and 16 <= n <= L:
                if not is_degenerate(y, min_len=16, min_unique=12, allow_monotonic=True):
                    sorted_buckets[n].append((qi, y))
                    n_eligible_sorted += 1

        # Compute conservative full effective trial count across entire scan
        total_series_ops = max(1, n_eligible_raw + n_eligible_diff + n_eligible_curve + n_eligible_sorted + n_subwindow_probes)
        n_trials_actual = float(total_series_ops) * float(len(self.engines)) * float(len(self.seeds)) * float(L)
        n_trials_effective = max(self.min_effective_trials, n_trials_actual)

        # Stage 1: Iterate one engine bank at a time to keep GPU VRAM bounded (<1-2 GB)
        t_stage1_start = time.perf_counter()
        raw_candidates: list[Stage1Candidate] = []
        gen_time_s = 0.0

        for engine in self.engines:
            t_g0 = time.perf_counter()
            z_mat = gen_mod.generate_batch(engine, self.seeds, L)  # (S, L) FP64
            gen_time_s += time.perf_counter() - t_g0

            # Precompute FP64 cumulative sums (zero cancellation) & power-of-2 FFT on fft_device
            z_f32_t = torch.from_numpy(z_mat.astype(np.float32)).to(self.fft_device)
            z_fft = torch.fft.rfft(z_f32_t, n=L, dim=-1)

            z_f64_t = torch.from_numpy(z_mat).to(self.fft_device)
            zero_col = torch.zeros((z_mat.shape[0], 1), dtype=torch.float64, device=self.fft_device)
            cs1 = torch.cat([zero_col, torch.cumsum(z_f64_t, dim=1)], dim=1)
            cs2 = torch.cat([zero_col, torch.cumsum(z_f64_t * z_f64_t, dim=1)], dim=1)

            # 1A & 1B: raw + replicate_diff sliding-window FFT (+ exact-length PyTorch k=0 check)
            for probe_n, items in raw_buckets.items():
                by_tf: dict[str, list[tuple[int, np.ndarray, int, int]]] = defaultdict(list)
                for qi, y_hat, tf, sub_st, sub_ln in items:
                    by_tf[tf].append((qi, y_hat, sub_st, sub_ln))
                for tf, tf_items in by_tf.items():
                    q_idxs = [x[0] for x in tf_items]
                    q_mat = np.stack([x[1] for x in tf_items])
                    sub_meta = [(x[2], x[3]) for x in tf_items]
                    before_len = len(raw_candidates)
                    self._screen_fft_bucket(
                        queries_hat=q_mat,
                        query_indices=list(range(len(tf_items))),
                        probe_len=probe_n,
                        z_fft=z_fft,
                        cs1=cs1,
                        cs2=cs2,
                        max_valid_len=L,
                        engine=engine,
                        transform=tf,
                        thresh=self.stage1_r_raw,
                        candidates=raw_candidates,
                    )
                    # Map local index back to (query_idx, sub_start, sub_len)
                    for ci in range(before_len, len(raw_candidates)):
                        loc_i = raw_candidates[ci].query_idx
                        raw_candidates[ci].query_idx = q_idxs[loc_i]
                        raw_candidates[ci].sub_start, raw_candidates[ci].sub_len = sub_meta[loc_i]

                    # Special PyTorch CPU non-multiple-of-16 exact-length call check at offset=0
                    if engine in ("torch_cpu_randn", "torch_cpu_randn_f64") and (probe_n % 16 != 0) and probe_n <= 512:
                        exact_idxs = [
                            qi for qi, _yh, s_st, s_ln in tf_items
                            if s_ln == 0 and all_records[qi].values.size == probe_n
                        ]
                        if exact_idxs:
                            exact_q = np.stack([_normalize_vec_np(all_records[qi].values) for qi in exact_idxs])  # type: ignore[misc]
                            z_exact = self._torch_exact_length_batch(engine, probe_n)
                            self._screen_k0_gemm(
                                queries_hat=exact_q,
                                query_indices=exact_idxs,
                                z_prefix=z_exact,
                                engine=engine,
                                transform=tf,
                                thresh=self.stage1_r_raw,
                                candidates=raw_candidates,
                                exact_length_torch=True,
                            )

            # 1C: curve_noise sliding-window FFT on diff(Z, 2) zero-padded to power-of-2 L
            if curve_buckets:
                d2z = z_mat[:, 2:] - 2.0 * z_mat[:, 1:-1] + z_mat[:, :-2]  # (S, L-2)
                d2z_pad = np.zeros((z_mat.shape[0], L), dtype=np.float32)
                d2z_pad[:, : L - 2] = d2z.astype(np.float32)
                d2z_fft = torch.fft.rfft(torch.from_numpy(d2z_pad).to(self.fft_device), n=L, dim=-1)
                d2z_f64_t = torch.from_numpy(d2z).to(self.fft_device)
                d2_cs1 = torch.cat([zero_col, torch.cumsum(d2z_f64_t, dim=1)], dim=1)
                d2_cs2 = torch.cat([zero_col, torch.cumsum(d2z_f64_t * d2z_f64_t, dim=1)], dim=1)

                for probe_m, c_items in curve_buckets.items():
                    q_idxs = [x[0] for x in c_items]
                    q_mat = np.stack([x[1] for x in c_items])
                    self._screen_fft_bucket(
                        queries_hat=q_mat,
                        query_indices=q_idxs,
                        probe_len=probe_m,
                        z_fft=d2z_fft,
                        cs1=d2_cs1,
                        cs2=d2_cs2,
                        max_valid_len=L - 2,
                        engine=engine,
                        transform="curve_noise",
                        thresh=self.stage1_r_curve,
                        candidates=raw_candidates,
                    )
                del d2z_fft, d2z_f64_t, d2_cs1, d2_cs2

            # 1D: sorted density-weighted spacing GEMM
            if sorted_buckets:
                for n_len, s_items in sorted_buckets.items():
                    q_idxs = [x[0] for x in s_items]
                    ys_list = [x[1] for x in s_items]
                    self._screen_sorted_bucket(
                        ys_list=ys_list,
                        query_indices=q_idxs,
                        n_len=n_len,
                        z_prefix_f32=z_f32_t[:, :n_len],
                        engine=engine,
                        candidates=raw_candidates,
                        exact_length_torch=False,
                    )
                    if engine in ("torch_cpu_randn", "torch_cpu_randn_f64") and (n_len % 16 != 0) and n_len <= 512:
                        z_ex = torch.from_numpy(self._torch_exact_length_batch(engine, n_len).astype(np.float32)).to(self.fft_device)
                        self._screen_sorted_bucket(
                            ys_list=ys_list,
                            query_indices=q_idxs,
                            n_len=n_len,
                            z_prefix_f32=z_ex,
                            engine=engine,
                            candidates=raw_candidates,
                            exact_length_torch=True,
                        )

            del z_f32_t, z_fft, z_f64_t, cs1, cs2
            if self.fft_device.type == "cuda":
                torch.cuda.empty_cache()

        t_stage1_s = time.perf_counter() - t_stage1_start

        # Deduplicate Stage 1 candidates before Stage 2 FP64 verification
        dedup_cands: dict[tuple[int, str, int, int, str, bool, int], Stage1Candidate] = {}
        for c in raw_candidates:
            # Align offset relative to start of full series so multiple sub-windows collapse cleanly
            aligned_off = c.offset - c.sub_start
            k = (c.query_idx, c.engine, c.seed, aligned_off, c.transform, c.exact_length_torch, int(c.sub_len > 0))
            prev = dedup_cands.get(k)
            if prev is None or c.stage1_r > prev.stage1_r:
                dedup_cands[k] = c

        # Stage 2: Exact FP64 Statistical & Rounding Verification
        t_stage2_start = time.perf_counter()
        verified_raw: list[dict[str, Any]] = []
        for cand in sorted(dedup_cands.values(), key=lambda c: -c.stage1_r):
            hit = _verify_candidate_fp64(
                all_records[cand.query_idx],
                cand,
                n_trials_effective=n_trials_effective,
                p_adj_threshold=self.p_adj_threshold,
                curve_p_adj_threshold=self.curve_p_adj_threshold,
            )
            if hit is not None:
                verified_raw.append(hit)
        t_stage2_s = time.perf_counter() - t_stage2_start

        # Deduplicate verified hits per (series_id): keep strongest hit & list equivalent engines
        # (e.g., numpy_mt19937_rand and matlab_mt19937_rand are identical for seed > 0)
        best_by_series: dict[str, dict[str, Any]] = {}
        equiv_by_series: dict[str, list[str]] = defaultdict(list)
        tf_priority = {"raw": 0, "replicate_diff": 1, "sorted": 2, "curve_noise": 3}

        def _hit_sort_key(h: dict[str, Any]) -> tuple[int, float, float, int]:
            return (
                tf_priority.get(str(h["transform"]), 9),
                float(h["log10_p_adj"]),
                -abs(float(h["pearson_r"])),
                self.engines.index(h["engine"]) if h["engine"] in self.engines else 999,
            )

        for h in sorted(verified_raw, key=_hit_sort_key):
            sid = str(h["series_id"])
            if sid not in best_by_series:
                best_by_series[sid] = h
            else:
                prev = best_by_series[sid]
                if prev["transform"] == h["transform"] and prev["offset"] == h["offset"] and abs(prev["rms_err"] - h["rms_err"]) < 1e-12:
                    equiv_by_series[sid].append(f"{h['engine']}(seed={h['seed']})")

        verified_hits: list[dict[str, Any]] = []
        for sid, h in best_by_series.items():
            if equiv_by_series[sid]:
                h["equivalent_engines"] = sorted(set(equiv_by_series[sid]))
            verified_hits.append(h)

        verified_hits.sort(key=lambda h: (float(h["log10_p_adj"]), -abs(float(h["pearson_r"]))))

        total_s = time.perf_counter() - t0
        summary = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "device_requested": str(self.device),
            "fft_device": str(self.fft_device),
            "cuda_name": torch.cuda.get_device_name(0) if (torch is not None and self.fft_device.type == "cuda") else None,
            "native_c_accelerated": gen_mod.is_native_accelerated(),
            "seed_tier": self.seed_tier,
            "num_engines": len(self.engines),
            "engines": list(self.engines),
            "num_seeds": len(self.seeds),
            "stream_length": L,
            "input_series": n_input_series,
            "replicate_diff_series": n_diff_series,
            "eligible_series": {
                "raw": n_eligible_raw,
                "replicate_diff": n_eligible_diff,
                "curve_noise": n_eligible_curve,
                "sorted": n_eligible_sorted,
            },
            "effective_trials": n_trials_effective,
            "actual_trials": n_trials_actual,
            "stage1_candidates": len(dedup_cands),
            "verified_hits": len(verified_hits),
            "timing_s": {
                "total": round(total_s, 3),
                "generator_bank": round(gen_time_s, 3),
                "stage1_screen": round(t_stage1_s, 3),
                "stage2_verify": round(t_stage2_s, 3),
            },
        }
        return verified_hits, summary


# ---------------------------------------------------------------------------
# CLI Entrypoint (aligned with src/colab_campaign.py & src/triage.py)
# ---------------------------------------------------------------------------

def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Two-stage GPU/CPU exact forensic PRNG scanner.")
    parser.add_argument("--manifest", "--input", dest="manifest", type=Path, required=True, help="JSONL/Parquet manifest, spreadsheet, or directory")
    parser.add_argument("--out-hits", "--out", dest="out_hits", type=Path, required=True, help="Output JSONL path for verified hits")
    parser.add_argument("--summary-out", dest="summary_out", type=Path, default=None, help="Output JSON path for scan summary")
    parser.add_argument("--seed-tier", default="tier_common", help="Seed bank tier: tier_smoke|tier_common|tier_gpu_wide|tier_k0_ultra")
    parser.add_argument("--engines", default="core", help="Engine preset (core|extended|all) or comma-separated engine names")
    parser.add_argument("--stream-length", type=int, default=4096, help="PRNG stream length L (power of 2)")
    parser.add_argument("--device", default="auto", help="Execution device: auto|cuda|mps|cpu")
    parser.add_argument("--blindspots", type=Path, default=None, help="Optional blindspots.json to exclude Blacklight DOIs/PMCIDs")
    parser.add_argument("--no-replicate-diff", action="store_true", help="Disable pairwise column difference transform")
    parser.add_argument("--no-curve-noise", action="store_true", help="Disable 2nd-difference curve noise transform")
    parser.add_argument("--no-sorted", action="store_true", help="Disable sorted order-statistic spacing transform")
    parser.add_argument("--p-adj-threshold", type=float, default=1e-12, help="Bonferroni-adjusted p-value gate (default 1e-12)")
    parser.add_argument("--min-effective-trials", type=float, default=1e8, help="Minimum effective trial floor for look-elsewhere correction")
    args = parser.parse_args(argv)

    b_dois, b_pmcids = load_blindspot_sets(args.blindspots)
    records, skipped_bl = load_series_from_path(
        args.manifest,
        blindspot_dois=b_dois,
        blindspot_pmcids=b_pmcids,
    )

    scanner = ForensicScanner(
        engines=args.engines,
        seed_tier=args.seed_tier,
        stream_length=args.stream_length,
        device=args.device,
        enable_replicate_diff=not args.no_replicate_diff,
        enable_curve_noise=not args.no_curve_noise,
        enable_sorted=not args.no_sorted,
        p_adj_threshold=args.p_adj_threshold,
        min_effective_trials=args.min_effective_trials,
    )

    hits, summary = scanner.scan_series(records)
    summary["manifest"] = str(args.manifest)
    summary["skipped_blindspot_series"] = skipped_bl

    args.out_hits.parent.mkdir(parents=True, exist_ok=True)
    with args.out_hits.open("w", encoding="utf-8") as fout:
        for h in hits:
            fout.write(json.dumps(h, default=str) + "\n")

    if args.summary_out is not None:
        args.summary_out.parent.mkdir(parents=True, exist_ok=True)
        args.summary_out.write_text(json.dumps(summary, indent=2, default=str) + "\n", encoding="utf-8")

    print(
        f"[scanner_gpu] device={summary['fft_device']} engines={summary['num_engines']} "
        f"seeds={summary['num_seeds']} series={summary['input_series']} (+{summary['replicate_diff_series']} diffs) "
        f"stage1={summary['stage1_candidates']} verified_hits={summary['verified_hits']} "
        f"elapsed={summary['timing_s']['total']:.2f}s",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
