#!/usr/bin/env python3
"""Multi-source, zero-overlap scientific corpus harvester for PRNG Forensics.

Designed to run at high throughput inside a Google Colab VM (and locally for
lightweight smoke tests) to harvest numeric empirical data series from open
scientific repositories strictly outside Blacklight's 500-paper catalog:

  - pmc_recent      : AWS S3 public bucket `pmc-oa-opendata` post-cutoff
                      articles (PMCID >= 13771700, Nov 11 - Dec 14, 2026+)
  - springer_recent : Post-cutoff Nature / Nature Communications / Scientific
                      Reports / Communications Biology OA Source Data ESMs
                      (published >= 2026-11-28, via OpenAlex + static-content)
  - plos_recent     : Post-cutoff PLOS One / Biology / Comp Biol / Genetics
                      supplements (published >= 2026-11-01, via PLOS Solr API)
  - zenodo          : Zenodo REST API recent 2024-2026 datasets with .xlsx/.csv
                      files (prioritizing DOI-linked empirical datasets)
  - dataverse       : Harvard Dataverse public API empirical .xlsx/.csv/.tab
                      datasets (0/500 in Blacklight; replaces Dryad which
                      returns HTTP 401/403 on anonymous file downloads)
  - figshare        : Figshare API v2 datasets with .xlsx/.csv/.tsv/.zip files
                      (only 2/500 in Blacklight)
  - arxiv_data      : Recent arXiv source tarballs containing bundled numeric
                      .csv/.tsv/.dat tables (0/500 in Blacklight)

Outputs:
  <out>/manifest.jsonl        Streamed 1D numeric series records ready for
                              src/scanner_gpu.py and src/triage.py
  <out>/harvest_summary.json  Per-source funnel metrics and dedup counters
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import hashlib
import io
import json
import math
import os
import re
import subprocess
import sys
import tarfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

try:
    import requests as _requests
except ImportError:
    _requests = None


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BLINDSPOTS = PROJECT_ROOT / "blindspots.json"
USER_AGENT = "OpenResearch-PRNG-Forensics/0.1 (open-science reproduction)"

SUPPORTED_SOURCES = (
    "pmc_recent",
    "springer_recent",
    "plos_recent",
    "zenodo",
    "dataverse",
    "figshare",
    "arxiv_data",
)

TABULAR_EXTS = (".xlsx", ".csv", ".tsv", ".txt", ".dat")
ARCHIVE_EXTS = (".zip", ".tar.gz", ".tgz")

# Regex helpers
DOI_RE = re.compile(r"(10\.\d{4,9}/[^\s;,\"'<>]+)", re.I)
PMCID_RE = re.compile(r"PMC(\d+)", re.I)
ZENODO_RE = re.compile(r"zenodo\.(\d+)|zenodo\.org/records/(\d+)", re.I)
CELL_REF_RE = re.compile(r"^([A-Z]+)(\d+)$")
FLOAT_RE = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def log(msg: str) -> None:
    print(f"[harvester {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def normalize_doi(raw: str | None) -> str | None:
    if not raw:
        return None
    s = urllib.parse.unquote(str(raw)).strip()
    m = DOI_RE.search(s)
    if not m:
        return None
    return m.group(1).rstrip(".,;)]}").lower()


def normalize_pmcid(raw: str | None) -> str | None:
    if not raw:
        return None
    m = PMCID_RE.search(str(raw))
    return f"PMC{m.group(1)}" if m else None


def normalize_title(raw: str | None) -> str:
    if not raw:
        return ""
    text = re.sub(r"<[^>]+>", "", str(raw)).lower()
    return re.sub(r"[^a-z0-9]+", " ", text).strip()


def extract_zenodo_id(raw: str | None) -> str | None:
    if not raw:
        return None
    m = ZENODO_RE.search(str(raw))
    if not m:
        return None
    return m.group(1) or m.group(2)


# ---------------------------------------------------------------------------
# Strict Blacklight 500-Paper Deduplication Filter
# ---------------------------------------------------------------------------


class BlindspotFilter:
    """Enforces strict zero overlap with all 500 published Blacklight papers."""

    def __init__(self, blindspots_path: Path | None = None) -> None:
        self.dois: set[str] = set()
        self.pmcids: set[str] = set()
        self.zenodo_ids: set[str] = set()
        self.urls: set[str] = set()
        self.titles: set[str] = set()
        self.pmc_min_id: int = 13771700
        self.loaded_from: str | None = None

        path = blindspots_path or DEFAULT_BLINDSPOTS
        if path and path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
            dedup = data.get("dedup_sets", {})
            for d in dedup.get("normalized_dois", []):
                nd = normalize_doi(d)
                if nd:
                    self.dois.add(nd)
            for d in dedup.get("paper_dois", []):
                nd = normalize_doi(d)
                if nd:
                    self.dois.add(nd)
            for p in dedup.get("pmcids", []):
                np_ = normalize_pmcid(p)
                if np_:
                    self.pmcids.add(np_)
            for z in dedup.get("zenodo_ids", []):
                self.zenodo_ids.add(str(z).strip())
            for u in dedup.get("urls", []):
                self.urls.add(str(u).strip().lower())
            for t in dedup.get("normalized_titles", []):
                if t:
                    self.titles.add(str(t).strip().lower())
            cutoffs = data.get("verified_cutoffs", {})
            if cutoffs.get("recommended_pmc_post_cutoff_min_id"):
                self.pmc_min_id = int(cutoffs["recommended_pmc_post_cutoff_min_id"])
            self.loaded_from = str(path)

    def is_blacklight_overlap(
        self,
        *,
        doi: str | None = None,
        related_dois: list[str] | None = None,
        pmcid: str | None = None,
        zenodo_id: str | None = None,
        url: str | None = None,
        title: str | None = None,
    ) -> tuple[bool, str | None]:
        nd = normalize_doi(doi)
        if nd and nd in self.dois:
            return True, f"doi:{nd}"
        for rd in related_dois or []:
            nrd = normalize_doi(rd)
            if nrd and nrd in self.dois:
                return True, f"related_doi:{nrd}"
        np_ = normalize_pmcid(pmcid)
        if np_ and np_ in self.pmcids:
            return True, f"pmcid:{np_}"
        zid = str(zenodo_id).strip() if zenodo_id else extract_zenodo_id(url)
        if zid and zid in self.zenodo_ids:
            return True, f"zenodo:{zid}"
        if url and url.strip().lower() in self.urls:
            return True, f"url:{url.strip()}"
        nt = normalize_title(title)
        if nt and len(nt) >= 24 and nt in self.titles:
            return True, "title"
        return False, None


# ---------------------------------------------------------------------------
# Resilient HTTP Fetcher (requests -> urllib -> curl fallback on 403/TLS)
# ---------------------------------------------------------------------------


class HttpClient:
    """Thread-safe HTTP client with clean timeouts, retries, and byte caps."""

    def __init__(self, timeout: int = 25, max_bytes: int = 15 * 1024 * 1024) -> None:
        self.timeout = timeout
        self.max_bytes = max_bytes
        self._local = threading.local()

    def _session(self):
        if _requests is None:
            return None
        sess = getattr(self._local, "session", None)
        if sess is None:
            sess = _requests.Session()
            sess.headers.update({"User-Agent": USER_AGENT})
            self._local.session = sess
        return sess

    def get_bytes(
        self,
        url: str,
        *,
        accept: str | None = None,
        max_bytes: int | None = None,
        timeout: int | None = None,
        retries: int = 2,
    ) -> tuple[bytes | None, int, str | None]:
        cap = max_bytes if max_bytes is not None else self.max_bytes
        tout = timeout if timeout is not None else self.timeout
        headers = {"User-Agent": USER_AGENT}
        if accept:
            headers["Accept"] = accept

        last_err: str | None = None
        last_code = 0

        for attempt in range(retries + 1):
            sess = self._session()
            if sess is not None:
                try:
                    with sess.get(url, headers=headers, timeout=tout, stream=True, allow_redirects=True) as resp:
                        last_code = resp.status_code
                        if resp.status_code == 200:
                            cl = resp.headers.get("Content-Length")
                            if cl and cl.isdigit() and int(cl) > cap:
                                return None, 200, f"too_large:{cl}"
                            buf = bytearray()
                            for chunk in resp.iter_content(chunk_size=65536):
                                if not chunk:
                                    continue
                                buf.extend(chunk)
                                if len(buf) > cap:
                                    return None, 200, f"exceeded_max_bytes:{cap}"
                            return bytes(buf), 200, None
                        if resp.status_code in (429, 500, 502, 503, 504):
                            time.sleep(min(4.0, 0.8 * (attempt + 1)))
                            last_err = f"http_{resp.status_code}"
                            continue
                        if resp.status_code == 403:
                            last_err = "http_403"
                            break
                        return None, resp.status_code, f"http_{resp.status_code}"
                except Exception as exc:
                    last_err = str(exc)[:140]
                    time.sleep(0.5 * (attempt + 1))
                    continue
            else:
                # urllib path
                req = urllib.request.Request(url, headers=headers)
                try:
                    with urllib.request.urlopen(req, timeout=tout) as resp:
                        last_code = getattr(resp, "status", 200)
                        cl = resp.headers.get("Content-Length")
                        if cl and cl.isdigit() and int(cl) > cap:
                            return None, last_code, f"too_large:{cl}"
                        data = resp.read(cap + 1)
                        if len(data) > cap:
                            return None, last_code, f"exceeded_max_bytes:{cap}"
                        return data, last_code, None
                except urllib.error.HTTPError as exc:
                    last_code = exc.code
                    last_err = f"http_{exc.code}"
                    if exc.code in (429, 500, 502, 503, 504):
                        time.sleep(min(4.0, 0.8 * (attempt + 1)))
                        continue
                    if exc.code == 403:
                        break
                    return None, exc.code, last_err
                except Exception as exc:
                    last_err = str(exc)[:140]
                    time.sleep(0.5 * (attempt + 1))
                    continue

        # Fallback to curl if Python TLS fingerprint got HTTP 403 (e.g. Zenodo CDN)
        if last_code == 403:
            cmd = [
                "curl",
                "-g",
                "-fsSL",
                "--max-time",
                str(tout),
                "--max-filesize",
                str(cap),
                "-A",
                USER_AGENT,
            ]
            if accept:
                cmd += ["-H", f"Accept: {accept}"]
            cmd.append(url)
            try:
                proc = subprocess.run(cmd, capture_output=True, timeout=tout + 5)
                if proc.returncode == 0 and len(proc.stdout) <= cap:
                    return proc.stdout, 200, None
                return None, 403, f"curl_rc_{proc.returncode}"
            except Exception as exc:
                return None, 403, f"curl_err:{str(exc)[:80]}"

        return None, last_code, last_err

    def get_json(self, url: str, *, timeout: int | None = None) -> tuple[Any | None, int, str | None]:
        raw, code, err = self.get_bytes(url, accept="application/json", max_bytes=8 * 1024 * 1024, timeout=timeout)
        if raw is None:
            return None, code, err
        try:
            return json.loads(raw.decode("utf-8", "replace")), code, None
        except Exception as exc:
            return None, code, f"json_decode:{str(exc)[:100]}"

    def get_text(self, url: str, *, timeout: int | None = None, max_bytes: int = 8 * 1024 * 1024) -> tuple[str | None, int, str | None]:
        raw, code, err = self.get_bytes(url, max_bytes=max_bytes, timeout=timeout)
        if raw is None:
            return None, code, err
        return raw.decode("utf-8", "replace"), code, None


# ---------------------------------------------------------------------------
# Numeric Series Extraction, Precision Inference & Degeneracy Filtering
# ---------------------------------------------------------------------------


def clean_decimal_str(raw: str, val: float) -> str:
    """Strip IEEE-754 Excel XML noise like '11.859500000000001' -> '11.8595'."""
    s = raw.strip()
    if "e" in s.lower():
        return f"{val:.12g}"
    if "." in s:
        frac = s.split(".", 1)[1]
        # Excel stores binary floats with 15-17 significant digits; detect trailing 0000001 / 9999999 noise
        if len(frac) >= 10:
            r10 = f"{val:.10f}".rstrip("0").rstrip(".")
            if r10 and abs(float(r10) - val) <= 1e-11 * max(1.0, abs(val)):
                return r10
    return s


def infer_decimals(raw_strings: list[str], values: list[float]) -> int:
    """Infer printed decimal precision (robust 90th percentile across series)."""
    decs: list[int] = []
    for raw, val in zip(raw_strings, values):
        cs = clean_decimal_str(raw, val)
        if "e" in cs.lower():
            # Scientific notation: count significant digits after decimal minus exponent
            m = re.match(r"^[+-]?\d+(?:\.(\d+))?[eE]([+-]?\d+)$", cs)
            if m:
                sig_frac = len(m.group(1) or "")
                exp = int(m.group(2))
                decs.append(max(0, min(14, sig_frac - exp)))
            else:
                decs.append(6)
        elif "." in cs:
            decs.append(min(14, len(cs.split(".", 1)[1])))
        else:
            decs.append(0)
    if not decs:
        return 4
    decs.sort()
    idx = min(len(decs) - 1, int(0.9 * (len(decs) - 1)))
    return decs[idx]


def is_degenerate_series(values: list[float], min_len: int = 12, min_unique: int = 8) -> tuple[bool, str | None]:
    """Filter out constant, index/counter, and regular-grid x-axis columns while preserving sorted PRNG draws."""
    n = len(values)
    if n < min_len:
        return True, "too_short"
    uniq = set(values)
    if len(uniq) < min_unique:
        return True, "too_few_unique"

    mean_v = sum(values) / n
    var_v = sum((x - mean_v) ** 2 for x in values) / n
    if not math.isfinite(var_v) or var_v <= 1e-24:
        return True, "constant"

    diffs = [values[i + 1] - values[i] for i in range(n - 1)]
    non_zero_diffs = [d for d in diffs if abs(d) > 1e-15]
    if not non_zero_diffs:
        return True, "zero_diff"

    # Reject constant-step arithmetic progressions / evenly spaced x-axis grids (wavelength, time, index)
    mean_d = sum(diffs) / len(diffs)
    std_d = math.sqrt(sum((d - mean_d) ** 2 for d in diffs) / len(diffs))
    if abs(mean_d) > 1e-12 and (std_d / abs(mean_d)) < 0.01:
        return True, "arithmetic_grid"

    # Reject monotonic all-integer sequences (sample IDs, years, timestamps, ranks, row counters)
    all_int = all(abs(v - round(v)) <= 1e-9 for v in values)
    is_mono_inc = all(d >= -1e-12 for d in diffs)
    is_mono_dec = all(d <= 1e-12 for d in diffs)
    if all_int and (is_mono_inc or is_mono_dec):
        return True, "monotonic_integers"

    # Reject Excel serial date columns (e.g. 40000..47000 all integers or monotonic days)
    if all_int and min(values) >= 35000 and max(values) <= 50000 and (is_mono_inc or is_mono_dec):
        return True, "excel_dates"

    # Reject mostly-unique-step regular grids (e.g. 95%+ of diffs identical)
    rounded_diffs = Counter(round(d, 8) for d in diffs)
    if rounded_diffs.most_common(1)[0][1] >= 0.90 * len(diffs):
        return True, "regular_step_grid"

    return False, None


def parse_float_cell(raw: str | None) -> float | None:
    if raw is None:
        return None
    s = raw.strip()
    if not s or len(s) > 40:
        return None
    if not FLOAT_RE.match(s):
        return None
    try:
        v = float(s)
        return v if math.isfinite(v) else None
    except ValueError:
        return None


def col_letters_to_idx(letters: str) -> int:
    idx = 0
    for ch in letters:
        idx = idx * 26 + (ord(ch) - ord("A") + 1)
    return idx - 1


def idx_to_col_letters(idx: int) -> str:
    idx += 1
    out = []
    while idx > 0:
        idx, rem = divmod(idx - 1, 26)
        out.append(chr(ord("A") + rem))
    return "".join(reversed(out))


SUMMARY_LABEL_RE = re.compile(
    r"^(?:mean|avg|average|sd|std|stdev|sem|se|median|iqr|min|max|sum|total|count|n|p[\s_-]*val(?:ue)?|p\s*value.*|t[\s_-]*test|f[\s_-]*stat|anova|ci|95%\s*ci)$",
    re.I,
)


def is_summary_label(text: str) -> bool:
    s = re.sub(r"\s*\([^)]*\)\s*$", "", (text or "").strip())
    return bool(s and SUMMARY_LABEL_RE.match(s))


def extract_series_from_grid(
    grid: list[list[str]],
    *,
    sheet_name: str,
    file_hash: str,
    min_len: int = 12,
    max_series_len: int = 4096,
    max_series_out: int = 60,
) -> tuple[list[dict[str, Any]], int]:
    """Extract clean column-oriented AND row-oriented numeric 1D series from a 2D cell grid."""
    if not grid:
        return [], 0
    n_rows = len(grid)
    n_cols = max((len(r) for r in grid), default=0)
    if n_rows == 0 or n_cols == 0:
        return [], 0

    # Identify column headers (rows 0..4) and row labels (cols 0..2) that mark summary statistics
    summary_cols: set[int] = set()
    for c in range(min(n_cols, 300)):
        for r in range(min(n_rows, 5)):
            cell = grid[r][c] if c < len(grid[r]) else ""
            if is_summary_label(cell):
                summary_cols.add(c)
                break
    summary_rows: set[int] = set()
    for r in range(min(n_rows, max_series_len + 50)):
        for c in range(min(len(grid[r]), 3)):
            if is_summary_label(grid[r][c]):
                summary_rows.add(r)
                break

    series_out: list[dict[str, Any]] = []
    rejected = 0

    # --- 1. Column-oriented extraction ---
    col_table_id = f"{file_hash}:{sheet_name}:col"
    scan_cols = min(n_cols, 250)
    for c in range(scan_cols):
        if len(series_out) >= max_series_out:
            break
        # Find longest contiguous or near-contiguous numeric run in column
        header_parts: list[str] = []
        best_run: list[tuple[int, str, float]] = []
        cur_run: list[tuple[int, str, float]] = []
        gap = 0

        for r in range(min(n_rows, max_series_len + 50)):
            cell = grid[r][c] if c < len(grid[r]) else ""
            if r in summary_rows and cur_run:
                if len(cur_run) > len(best_run):
                    best_run = cur_run
                cur_run = []
                gap = 0
                continue
            val = parse_float_cell(cell)
            if val is not None:
                cur_run.append((r, cell, val))
                gap = 0
                if len(cur_run) >= max_series_len:
                    break
            else:
                if not cur_run and cell.strip() and r < 10:
                    header_parts.append(cell.strip()[:60])
                if cur_run:
                    gap += 1
                    if gap > 2:
                        if len(cur_run) > len(best_run):
                            best_run = cur_run
                        cur_run = []
                        gap = 0
        if len(cur_run) > len(best_run):
            best_run = cur_run

        if len(best_run) < min_len:
            continue

        raws = [x[1] for x in best_run]
        vals = [x[2] for x in best_run]
        degen, _ = is_degenerate_series(vals, min_len=min_len)
        if degen:
            rejected += 1
            continue

        col_label = " / ".join(header_parts[-2:]) if header_parts else f"col_{idx_to_col_letters(c)}"
        decs = infer_decimals(raws, vals)
        series_out.append(
            {
                "sheet": sheet_name,
                "orientation": "column",
                "column": col_label,
                "col_letter": idx_to_col_letters(c),
                "row_start": best_run[0][0] + 1,
                "row_end": best_run[-1][0] + 1,
                "table_id": col_table_id,
                "values": vals,
                "decimals": decs,
                "n_points": len(vals),
                "n_unique": len(set(vals)),
            }
        )

    # --- 2. Row-oriented extraction (catches horizontal replicate / fold tables) ---
    # Only scan row-oriented when there are >= min_len columns (e.g., Brix 15 reps, 16 CV folds)
    if n_cols >= min_len and len(series_out) < max_series_out:
        row_table_id = f"{file_hash}:{sheet_name}:row"
        scan_rows = min(n_rows, 150)
        row_budget = max(0, max_series_out - len(series_out))
        row_added = 0
        for r in range(scan_rows):
            if row_added >= min(row_budget, 30):
                break
            row = grid[r]
            if len(row) < min_len:
                continue
            label_parts: list[str] = []
            best_run = []
            cur_run = []
            gap = 0
            for c in range(min(len(row), max_series_len + 20)):
                if c in summary_cols and cur_run:
                    if len(cur_run) > len(best_run):
                        best_run = cur_run
                    cur_run = []
                    gap = 0
                    continue
                cell = row[c]
                val = parse_float_cell(cell)
                if val is not None:
                    cur_run.append((c, cell, val))
                    gap = 0
                    if len(cur_run) >= max_series_len:
                        break
                else:
                    if not cur_run and cell.strip() and c < 6:
                        label_parts.append(cell.strip()[:60])
                    if cur_run:
                        gap += 1
                        if gap > 1:
                            if len(cur_run) > len(best_run):
                                best_run = cur_run
                            cur_run = []
                            gap = 0
            if len(cur_run) > len(best_run):
                best_run = cur_run

            if len(best_run) < min_len:
                continue
            raws = [x[1] for x in best_run]
            vals = [x[2] for x in best_run]
            degen, _ = is_degenerate_series(vals, min_len=min_len)
            if degen:
                rejected += 1
                continue

            row_label = " / ".join(label_parts[-2:]) if label_parts else f"row_{r + 1}"
            decs = infer_decimals(raws, vals)
            series_out.append(
                {
                    "sheet": sheet_name,
                    "orientation": "row",
                    "column": f"row_{r + 1}:{row_label}",
                    "col_letter": f"{idx_to_col_letters(best_run[0][0])}-{idx_to_col_letters(best_run[-1][0])}",
                    "row_start": r + 1,
                    "row_end": r + 1,
                    "table_id": row_table_id,
                    "values": vals,
                    "decimals": decs,
                    "n_points": len(vals),
                    "n_unique": len(set(vals)),
                }
            )
            row_added += 1

    return series_out, rejected


def parse_xlsx_bytes(
    data: bytes,
    *,
    file_hash: str,
    min_len: int = 12,
    max_series_len: int = 4096,
    max_series_per_file: int = 120,
    max_sheets: int = 40,
) -> tuple[list[dict[str, Any]], int]:
    """Fast pure-stdlib OOXML (.xlsx) parser preserving raw numeric precision."""
    ns_main = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
    ns = {"m": ns_main}
    rel_attr = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"

    all_series: list[dict[str, Any]] = []
    total_rejected = 0

    try:
        with zipfile.ZipFile(io.BytesIO(data)) as zf:
            names = set(zf.namelist())
            if "xl/workbook.xml" not in names or "xl/_rels/workbook.xml.rels" not in names:
                return [], 0

            # Shared strings (optional)
            shared_strings: list[str] = []
            if "xl/sharedStrings.xml" in names:
                try:
                    ss_info = zf.getinfo("xl/sharedStrings.xml")
                    if ss_info.file_size <= 25 * 1024 * 1024:
                        ss_root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
                        t_tag = f"{{{ns_main}}}t"
                        for si in ss_root.findall("m:si", ns):
                            shared_strings.append("".join(el.text or "" for el in si.iter(t_tag)))
                except Exception:
                    shared_strings = []

            wb_root = ET.fromstring(zf.read("xl/workbook.xml"))
            rels_root = ET.fromstring(zf.read("xl/_rels/workbook.xml.rels"))
            rid_to_target = {rel.attrib.get("Id", ""): rel.attrib.get("Target", "") for rel in rels_root}

            sheets = wb_root.findall(".//m:sheet", ns)[:max_sheets]
            per_sheet_cap = max(15, max_series_per_file // max(1, min(len(sheets), 8)))

            for sh in sheets:
                if len(all_series) >= max_series_per_file:
                    break
                sname = sh.attrib.get("name", "Sheet")
                rid = sh.attrib.get(rel_attr, "")
                target = rid_to_target.get(rid, "").lstrip("/")
                if not target:
                    continue
                if not target.startswith("xl/"):
                    target = "xl/" + target
                if target not in names:
                    continue
                sinfo = zf.getinfo(target)
                if sinfo.file_size > 35 * 1024 * 1024:
                    continue

                # Stream-parse sheet XML to stay light on memory
                grid_dict: dict[int, dict[int, str]] = {}
                max_r_seen = -1
                max_c_seen = -1
                c_tag = f"{{{ns_main}}}c"
                v_tag = f"{{{ns_main}}}v"
                t_tag = f"{{{ns_main}}}t"
                row_tag = f"{{{ns_main}}}row"

                try:
                    with zf.open(target) as sf:
                        cur_row_idx = -1
                        for event, elem in ET.iterparse(sf, events=("end",)):
                            if elem.tag == row_tag:
                                elem.clear()
                                if max_r_seen >= max_series_len + 60:
                                    break
                            elif elem.tag == c_tag:
                                ref = elem.attrib.get("r", "")
                                m = CELL_REF_RE.match(ref)
                                if not m:
                                    elem.clear()
                                    continue
                                col_idx = col_letters_to_idx(m.group(1))
                                row_idx = int(m.group(2)) - 1
                                if row_idx > max_series_len + 60 or col_idx >= 300:
                                    elem.clear()
                                    continue

                                ctype = elem.attrib.get("t", "")
                                text_val = ""
                                if ctype == "s":
                                    v_el = elem.find(v_tag)
                                    if v_el is not None and v_el.text and v_el.text.isdigit():
                                        sidx = int(v_el.text)
                                        if sidx < len(shared_strings):
                                            text_val = shared_strings[sidx]
                                elif ctype == "inlineStr":
                                    text_val = "".join(el.text or "" for el in elem.iter(t_tag))
                                elif ctype in ("b", "e"):
                                    text_val = ""
                                else:
                                    v_el = elem.find(v_tag)
                                    if v_el is not None and v_el.text:
                                        text_val = v_el.text

                                if text_val:
                                    grid_dict.setdefault(row_idx, {})[col_idx] = text_val
                                    if row_idx > max_r_seen:
                                        max_r_seen = row_idx
                                    if col_idx > max_c_seen:
                                        max_c_seen = col_idx
                                elem.clear()
                except Exception:
                    continue

                if max_r_seen < 0 or max_c_seen < 0:
                    continue
                n_r = min(max_r_seen + 1, max_series_len + 65)
                n_c = min(max_c_seen + 1, 300)
                grid: list[list[str]] = [[""] * n_c for _ in range(n_r)]
                for r_i, cols_map in grid_dict.items():
                    if r_i < n_r:
                        row_list = grid[r_i]
                        for c_i, val_str in cols_map.items():
                            if c_i < n_c:
                                row_list[c_i] = val_str

                rem = max_series_per_file - len(all_series)
                s_list, rej = extract_series_from_grid(
                    grid,
                    sheet_name=sname,
                    file_hash=file_hash,
                    min_len=min_len,
                    max_series_len=max_series_len,
                    max_series_out=min(per_sheet_cap, rem),
                )
                all_series.extend(s_list)
                total_rejected += rej
    except Exception:
        return [], 0

    return all_series, total_rejected


def parse_delimited_bytes(
    data: bytes,
    *,
    filename: str,
    file_hash: str,
    min_len: int = 12,
    max_series_len: int = 4096,
    max_series_per_file: int = 120,
) -> tuple[list[dict[str, Any]], int]:
    """Parse CSV, TSV, or whitespace-delimited numeric text tables."""
    # Reject binary payloads mislabeled as text/csv/tsv (e.g., legacy OLE .xls/.doc or TIFF)
    if b"\x00" in data[:8192]:
        return [], 0
    try:
        text = data.decode("utf-8-sig", errors="replace").replace("\x00", "")
    except Exception:
        return [], 0

    lines = [ln for ln in text.splitlines() if ln.strip() and not ln.lstrip().startswith("#")]
    if len(lines) < min_len:
        return [], 0

    sample = "\n".join(lines[:30])
    ext = Path(filename).suffix.lower()
    if ext in (".tsv", ".tab"):
        delim = "\t"
    elif ext == ".csv":
        delim = "," if sample.count(",") >= sample.count(";") else ";"
    else:
        # Auto-detect delimiter for .txt / .dat
        counts = {d: sample.count(d) for d in ("\t", ",", ";")}
        best_d, best_cnt = max(counts.items(), key=lambda kv: kv[1])
        delim = best_d if best_cnt >= len(lines[:30]) else None

    grid: list[list[str]] = []
    try:
        if delim:
            reader = csv.reader(io.StringIO("\n".join(lines[: max_series_len + 60])), delimiter=delim)
            for row in reader:
                if row:
                    grid.append(row[:300])
        else:
            for ln in lines[: max_series_len + 60]:
                parts = ln.split()
                if len(parts) >= 2:
                    grid.append(parts[:300])
    except csv.Error:
        return [], 0

    if not grid:
        return [], 0
    return extract_series_from_grid(
        grid,
        sheet_name="table",
        file_hash=file_hash,
        min_len=min_len,
        max_series_len=max_series_len,
        max_series_out=max_series_per_file,
    )


def extract_series_from_file_bytes(
    data: bytes,
    *,
    filename: str,
    min_len: int = 12,
    max_series_len: int = 4096,
    max_series_per_file: int = 120,
    allow_archive: bool = True,
) -> tuple[list[dict[str, Any]], int]:
    """Dispatch extraction by file type, including bounded .zip / .tar.gz unpacking."""
    low = filename.lower()
    file_hash = hashlib.sha1(data[:65536] + filename.encode("utf-8", "ignore")).hexdigest()[:12]

    if low.endswith(".xlsx"):
        return parse_xlsx_bytes(
            data,
            file_hash=file_hash,
            min_len=min_len,
            max_series_len=max_series_len,
            max_series_per_file=max_series_per_file,
        )
    if low.endswith((".csv", ".tsv", ".tab", ".txt", ".dat")):
        return parse_delimited_bytes(
            data,
            filename=filename,
            file_hash=file_hash,
            min_len=min_len,
            max_series_len=max_series_len,
            max_series_per_file=max_series_per_file,
        )
    if allow_archive and low.endswith(".zip"):
        out: list[dict[str, Any]] = []
        rej_tot = 0
        try:
            with zipfile.ZipFile(io.BytesIO(data)) as zf:
                uncompressed_budget = 45 * 1024 * 1024
                for info in zf.infolist():
                    if len(out) >= max_series_per_file:
                        break
                    iname = info.filename
                    if info.is_dir() or "__MACOSX" in iname or os.path.basename(iname).startswith("."):
                        continue
                    if not iname.lower().endswith((".xlsx", ".csv", ".tsv", ".txt", ".dat")):
                        continue
                    if info.file_size <= 0 or info.file_size > 15 * 1024 * 1024:
                        continue
                    if info.file_size > uncompressed_budget:
                        continue
                    uncompressed_budget -= info.file_size
                    sub_bytes = zf.read(info)
                    sub_series, sub_rej = extract_series_from_file_bytes(
                        sub_bytes,
                        filename=os.path.basename(iname),
                        min_len=min_len,
                        max_series_len=max_series_len,
                        max_series_per_file=max_series_per_file - len(out),
                        allow_archive=False,
                    )
                    for rec in sub_series:
                        rec["inner_file"] = iname
                    out.extend(sub_series)
                    rej_tot += sub_rej
        except Exception:
            return [], 0
        return out, rej_tot

    if allow_archive and (low.endswith(".tar.gz") or low.endswith(".tgz") or low.endswith(".tar")):
        out = []
        rej_tot = 0
        try:
            with tarfile.open(fileobj=io.BytesIO(data), mode="r:*") as tf:
                uncompressed_budget = 35 * 1024 * 1024
                for member in tf.getmembers():
                    if len(out) >= max_series_per_file:
                        break
                    if not member.isfile() or member.size <= 0 or member.size > 10 * 1024 * 1024:
                        continue
                    mname = member.name
                    if not mname.lower().endswith((".csv", ".tsv", ".dat", ".txt", ".xlsx")):
                        continue
                    # Skip LaTeX/bib/log text in arXiv tarballs
                    if any(mname.lower().endswith(bad) for bad in (".tex", ".bbl", ".aux", ".log", ".sty", ".cls", "readme.txt", "license.txt")):
                        continue
                    if member.size > uncompressed_budget:
                        continue
                    uncompressed_budget -= member.size
                    fobj = tf.extractfile(member)
                    if fobj is None:
                        continue
                    sub_bytes = fobj.read()
                    sub_series, sub_rej = extract_series_from_file_bytes(
                        sub_bytes,
                        filename=os.path.basename(mname),
                        min_len=min_len,
                        max_series_len=max_series_len,
                        max_series_per_file=max_series_per_file - len(out),
                        allow_archive=False,
                    )
                    for rec in sub_series:
                        rec["inner_file"] = mname
                    out.extend(sub_series)
                    rej_tot += sub_rej
        except Exception:
            return [], 0
        return out, rej_tot

    return [], 0


# ---------------------------------------------------------------------------
# Candidate File Descriptors & Source Harvesters
# ---------------------------------------------------------------------------


@dataclass
class CandidateFile:
    source: str
    download_url: str
    filename: str
    doi: str | None = None
    related_dois: list[str] = field(default_factory=list)
    pmcid: str | None = None
    zenodo_id: str | None = None
    figshare_id: str | None = None
    dryad_doi: str | None = None
    paper_url: str | None = None
    title: str = ""
    journal: str = ""
    pub_date: str = ""
    size_bytes: int = 0
    is_retracted: bool = False
    extra_meta_url: str | None = None


def is_supported_data_filename(name: str, *, allow_txt: bool = True, allow_zip: bool = True) -> bool:
    low = name.lower()
    if low.endswith((".xlsx", ".csv", ".tsv", ".dat")):
        return True
    if allow_txt and low.endswith(".txt"):
        # Exclude PMC article full-text dump files (e.g. PMC13800000.1.txt) and READMEs
        base = os.path.basename(low)
        if base.startswith("pmc") or "readme" in base or "license" in base or "manifest" in base:
            return False
        return True
    if allow_zip and low.endswith(".zip"):
        return True
    return False


# --- Source 1: pmc_recent (AWS S3 public bucket pmc-oa-opendata, post-Blacklight cutoff) ---


def discover_pmc_recent(
    http: HttpClient,
    bl: BlindspotFilter,
    limit: int,
    max_file_bytes: int,
) -> Iterator[CandidateFile]:
    """Stream post-cutoff 2026 PMC OA S3 supplementary files directly via S3 ListObjectsV2."""
    # Blacklight highest S3 PMCID is PMC13771699 (Nov 10, 2026).
    # Prefixes PMC1378..PMC1386 cover ~80,000+ fresh Nov 11 - Dec 14, 2026 OA articles!
    prefixes = [
        "PMC1386",
        "PMC1385",
        "PMC1384",
        "PMC1383",
        "PMC1382",
        "PMC1381",
        "PMC1380",
        "PMC1379",
        "PMC1378",
    ]
    ns = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
    yielded_articles: set[str] = set()
    yielded = 0

    for prefix in prefixes:
        if yielded >= limit:
            break
        token: str | None = None
        pages = 0
        while yielded < limit and pages < 200:
            pages += 1
            qs = f"list-type=2&prefix={prefix}&max-keys=1000"
            if token:
                qs += f"&continuation-token={urllib.parse.quote(token, safe='')}"
            url = f"https://pmc-oa-opendata.s3.amazonaws.com/?{qs}"
            xml_text, code, err = http.get_text(url, timeout=20)
            if not xml_text or code != 200:
                log(f"[pmc_recent] S3 list failed prefix={prefix}: code={code} err={err}")
                break
            try:
                root = ET.fromstring(xml_text)
            except Exception:
                break

            # Group supplementary files by PMCID folder within this page
            per_pmc: dict[str, list[tuple[str, int, str]]] = {}
            for c in root.findall(".//s3:Contents", ns):
                key_el = c.find("s3:Key", ns)
                sz_el = c.find("s3:Size", ns)
                lm_el = c.find("s3:LastModified", ns)
                if key_el is None or sz_el is None or not key_el.text:
                    continue
                key = key_el.text
                sz = int(sz_el.text or "0")
                lm = (lm_el.text or "")[:10] if lm_el is not None else ""
                if "/" not in key:
                    continue
                folder, fname = key.split("/", 1)
                m = re.match(r"^PMC(\d+)(?:\.\d+)?$", folder)
                if not m:
                    continue
                num = int(m.group(1))
                # Strictly enforce 8-digit post-cutoff PMCID >= 13771700
                if num < bl.pmc_min_id:
                    continue
                pmcid = f"PMC{num}"
                if pmcid in bl.pmcids:
                    continue
                if sz < 512 or sz > max_file_bytes:
                    continue
                # Prioritize direct spreadsheets (.xlsx/.csv/.tsv) in PMC S3 to avoid wasting bandwidth on figure-image zips
                if not fname.lower().endswith((".xlsx", ".csv", ".tsv")):
                    continue
                per_pmc.setdefault(folder, []).append((key, sz, lm))

            for folder, files in per_pmc.items():
                if yielded >= limit:
                    break
                pmcid = folder.split(".")[0]
                if pmcid in yielded_articles:
                    continue
                # Prefer .xlsx/.csv/.tsv over .zip/.txt; take up to 2 data files per article
                files.sort(key=lambda x: (0 if x[0].lower().endswith((".xlsx", ".csv", ".tsv")) else 1, x[1]))
                yielded_articles.add(pmcid)
                yielded += 1
                for key, sz, lm in files[:2]:
                    yield CandidateFile(
                        source="pmc_recent",
                        download_url=f"https://pmc-oa-opendata.s3.amazonaws.com/{urllib.parse.quote(key, safe='/')}",
                        filename=os.path.basename(key),
                        pmcid=pmcid,
                        paper_url=f"https://pmc.ncbi.nlm.nih.gov/articles/{pmcid}/",
                        pub_date=lm,
                        size_bytes=sz,
                        extra_meta_url=f"https://pmc-oa-opendata.s3.amazonaws.com/{folder}/{folder}.json",
                    )

            trunc = root.find(".//s3:IsTruncated", ns)
            next_tok = root.find(".//s3:NextContinuationToken", ns)
            if trunc is not None and trunc.text == "true" and next_tok is not None and next_tok.text:
                token = next_tok.text
            else:
                break


# --- Source 2: springer_recent (Post-cutoff Nature / NatComm / CommBio / SciRep via OpenAlex) ---


def discover_springer_recent(
    http: HttpClient,
    bl: BlindspotFilter,
    limit: int,
    max_file_bytes: int,
) -> Iterator[CandidateFile]:
    """Discover post-Nov-27-2026 Nature-family OA articles with static-content.springer.com Source Data."""
    # Nature Communications (2041-1723), Communications Biology (2399-3642),
    # Scientific Reports (2045-2322), Nature (0028-0836)
    issns = ["2041-1723", "2399-3642", "2045-2322", "0028-0836"]
    yielded = 0
    seen_dois: set[str] = set()

    for issn in issns:
        if yielded >= limit:
            break
        cursor = "*"
        pages = 0
        while yielded < limit and pages < 30:
            pages += 1
            url = (
                f"https://api.openalex.org/works?"
                f"filter=primary_location.source.issn:{issn},from_publication_date:2026-11-28"
                f"&per-page=50&cursor={urllib.parse.quote(cursor, safe='')}"
            )
            data, code, err = http.get_json(url, timeout=20)
            if not data or code != 200:
                log(f"[springer_recent] OpenAlex issn={issn} failed: code={code} err={err}")
                break
            results = data.get("results", [])
            if not results:
                break

            for w in results:
                if yielded >= limit:
                    break
                doi = normalize_doi(w.get("doi"))
                if not doi or doi in seen_dois:
                    continue
                if w.get("is_retracted"):
                    continue
                overlap, _ = bl.is_blacklight_overlap(doi=doi, title=w.get("title"))
                if overlap:
                    continue
                seen_dois.add(doi)

                slug = doi.split("/", 1)[-1]
                art_url = f"https://www.nature.com/articles/{slug}"
                html, hcode, _ = http.get_text(art_url, timeout=15, max_bytes=2 * 1024 * 1024)
                if not html or hcode != 200:
                    continue
                esm_urls = sorted(
                    set(
                        re.findall(
                            r"https://static-content\.springer\.com/esm/[^\"'\s<>]+\.(?:xlsx|csv|tsv|zip)",
                            html,
                            re.I,
                        )
                    )
                )
                if not esm_urls:
                    continue
                esm_urls.sort(key=lambda u: (0 if u.lower().endswith((".xlsx", ".csv")) else 1, u))
                yielded += 1
                journal = ((w.get("primary_location") or {}).get("source") or {}).get("display_name") or "Nature Portfolio"
                for esm in esm_urls[:3]:
                    yield CandidateFile(
                        source="springer_recent",
                        download_url=esm,
                        filename=os.path.basename(urllib.parse.unquote(esm)),
                        doi=doi,
                        paper_url=f"https://doi.org/{doi}",
                        title=w.get("title") or "",
                        journal=journal,
                        pub_date=w.get("publication_date") or "",
                    )

            next_cursor = (data.get("meta") or {}).get("next_cursor")
            if not next_cursor or next_cursor == cursor:
                break
            cursor = next_cursor


# --- Source 3: plos_recent (Post-Oct-30-2026 PLOS OA supplements via PLOS Solr API) ---


def discover_plos_recent(
    http: HttpClient,
    bl: BlindspotFilter,
    limit: int,
    max_file_bytes: int,
) -> Iterator[CandidateFile]:
    """Discover post-Nov-1-2026 PLOS articles with XLSX/CSV/TSV supplementary files."""
    yielded = 0
    start = 0
    rows_per_page = 40

    while yielded < limit and start < 2500:
        q = urllib.parse.quote(
            "publication_date:[2026-11-01T00:00:00Z TO 2026-12-31T23:59:59Z] AND doc_type:full AND (XLSX OR CSV OR TSV)"
        )
        url = (
            f"https://api.plos.org/search?q={q}"
            f"&fl=id,title,journal,publication_date&rows={rows_per_page}&start={start}&wt=json"
        )
        data, code, err = http.get_json(url, timeout=20)
        if not data or code != 200:
            log(f"[plos_recent] PLOS Solr failed start={start}: code={code} err={err}")
            break
        docs = (data.get("response") or {}).get("docs", [])
        if not docs:
            break
        start += len(docs)

        for doc in docs:
            if yielded >= limit:
                break
            doi = normalize_doi(doc.get("id"))
            if not doi:
                continue
            title = doc.get("title") or ""
            if isinstance(title, list):
                title = title[0] if title else ""
            overlap, _ = bl.is_blacklight_overlap(doi=doi, title=title)
            if overlap:
                continue

            # Fetch article JATS XML to locate spreadsheet supplementary files directly
            xml_url = f"https://journals.plos.org/plosone/article/file?id={urllib.parse.quote(doi)}&type=manuscript"
            xml_text, xcode, _ = http.get_text(xml_url, timeout=18, max_bytes=3 * 1024 * 1024)
            if not xml_text or xcode != 200:
                continue

            # Match <supplementary-material> blocks mentioning XLSX/CSV/TSV/ZIP/XLS
            suppl_candidates: list[tuple[str, str]] = []
            for block in re.findall(r"<supplementary-material[^>]*>.*?</supplementary-material>", xml_text, re.S):
                href_m = re.search(r'xlink:href="([^"]+)"', block)
                if not href_m:
                    continue
                sid = href_m.group(1)
                if re.search(r"\b(xlsx|csv|tsv|zip|spreadsheet|excel|table)\b", block, re.I):
                    # Guess extension from caption text for parser dispatch
                    ext_m = re.search(r"\b(xlsx|csv|tsv|zip)\b", block, re.I)
                    ext = f".{ext_m.group(1).lower()}" if ext_m else ".xlsx"
                    clean_sid = sid.replace("info:doi/", "")
                    dl_url = f"https://journals.plos.org/plosone/article/file?type=supplementary&id={urllib.parse.quote(clean_sid)}"
                    suppl_candidates.append((dl_url, f"{clean_sid.split('/')[-1]}{ext}"))

            if not suppl_candidates:
                continue
            yielded += 1
            journal = doc.get("journal") or "PLOS"
            pub_date = str(doc.get("publication_date") or "")[:10]
            for dl_url, fname in suppl_candidates[:3]:
                yield CandidateFile(
                    source="plos_recent",
                    download_url=dl_url,
                    filename=fname,
                    doi=doi,
                    paper_url=f"https://doi.org/{doi}",
                    title=str(title),
                    journal=str(journal),
                    pub_date=pub_date,
                )


# --- Source 4: zenodo (Recent 2024-2026 empirical datasets with .xlsx/.csv files) ---


def discover_zenodo(
    http: HttpClient,
    bl: BlindspotFilter,
    limit: int,
    max_file_bytes: int,
) -> Iterator[CandidateFile]:
    """Discover recent Zenodo datasets containing .xlsx/.csv/.tsv files, prioritizing journal-DOI-linked records."""
    queries = [
        "xlsx",
        "csv",
        "source data",
        "supplementary",
    ]
    seen_ids: set[str] = set()
    yielded = 0

    for q in queries:
        if yielded >= limit:
            break
        page = 1
        while yielded < limit and page <= 40:
            url = (
                f"https://zenodo.org/api/records?type=dataset&sort=mostrecent"
                f"&q={urllib.parse.quote(q)}&size=25&page={page}"
            )
            data, code, err = http.get_json(url, timeout=25)
            if not data or code != 200:
                log(f"[zenodo] query='{q}' page={page} failed: code={code} err={err}")
                break
            hits = (data.get("hits") or {}).get("hits", [])
            if not hits:
                break
            page += 1

            for rec in hits:
                if yielded >= limit:
                    break
                zid = str(rec.get("id", ""))
                if not zid or zid in seen_ids:
                    continue
                seen_ids.add(zid)

                meta = rec.get("metadata") or {}
                pub_date = str(meta.get("publication_date") or "")
                if pub_date and pub_date < "2024-01-01":
                    continue

                title = str(meta.get("title") or "")
                z_doi = normalize_doi(rec.get("doi"))
                related_dois: list[str] = []
                for rel in meta.get("related_identifiers") or []:
                    if rel.get("scheme") == "doi" or "10." in str(rel.get("identifier", "")):
                        rd = normalize_doi(rel.get("identifier"))
                        if rd and rd != z_doi:
                            related_dois.append(rd)

                overlap, _ = bl.is_blacklight_overlap(
                    doi=z_doi,
                    related_dois=related_dois,
                    zenodo_id=zid,
                    title=title,
                )
                if overlap:
                    continue

                files = rec.get("files") or []
                good_files = []
                for f in files:
                    key = str(f.get("key") or "")
                    sz = int(f.get("size") or 0)
                    dl = (f.get("links") or {}).get("self")
                    if not dl or sz < 512 or sz > max_file_bytes:
                        continue
                    if is_supported_data_filename(key, allow_txt=False, allow_zip=True):
                        good_files.append((key, sz, dl))
                if not good_files:
                    continue

                good_files.sort(key=lambda x: (0 if x[0].lower().endswith((".xlsx", ".csv", ".tsv")) else 1, x[1]))
                primary_doi = related_dois[0] if related_dois else z_doi
                yielded += 1
                for key, sz, dl in good_files[:3]:
                    yield CandidateFile(
                        source="zenodo",
                        download_url=dl,
                        filename=os.path.basename(key),
                        doi=primary_doi,
                        related_dois=related_dois,
                        zenodo_id=zid,
                        paper_url=f"https://doi.org/{primary_doi}" if primary_doi else f"https://zenodo.org/records/{zid}",
                        title=title,
                        journal="Zenodo",
                        pub_date=pub_date[:10],
                        size_bytes=sz,
                    )


# --- Source 5: dataverse (Harvard Dataverse public API; 0/500 in Blacklight) ---


def discover_dataverse(
    http: HttpClient,
    bl: BlindspotFilter,
    limit: int,
    max_file_bytes: int,
) -> Iterator[CandidateFile]:
    """Discover recent Harvard Dataverse empirical .xlsx/.csv/.tab data files (0/500 in Blacklight)."""
    queries = [
        ("xlsx", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"),
        ("csv", "text/tab-separated-values"),
        ("data", "text/csv"),
    ]
    seen_datasets: set[str] = set()
    yielded = 0

    for q, ctype in queries:
        if yielded >= limit:
            break
        start = 0
        while yielded < limit and start < 1500:
            file_filter = urllib.parse.quote(f'fileContentType:"{ctype}"')
            url = (
                f"https://dataverse.harvard.edu/api/search?q={urllib.parse.quote(q)}"
                f"&type=file&fq={file_filter}"
                f"&sort=date&order=desc&per_page=40&start={start}"
            )
            data, code, err = http.get_json(url, timeout=20)
            if not data or code != 200:
                log(f"[dataverse] query={q} start={start} failed: code={code} err={err}")
                break
            items = (data.get("data") or {}).get("items", [])
            if not items:
                break
            start += len(items)

            for it in items:
                if yielded >= limit:
                    break
                fid = it.get("file_id")
                sz = int(it.get("size_in_bytes") or 0)
                ds_pid = str(it.get("dataset_persistent_id") or "")
                fname = str(it.get("name") or "")
                # Restrict to Harvard Dataverse local files (doi:10.7910/...) with known positive size
                if not fid or not ds_pid.startswith("doi:10.7910/"):
                    continue
                if sz < 512 or sz > max_file_bytes:
                    continue
                if not fname.lower().endswith((".xlsx", ".csv", ".tsv", ".tab")):
                    continue
                doi = normalize_doi(ds_pid)
                if not doi or doi in seen_datasets:
                    continue
                title = str(it.get("dataset_name") or fname)
                overlap, _ = bl.is_blacklight_overlap(doi=doi, title=title)
                if overlap:
                    continue
                seen_datasets.add(doi)
                yielded += 1
                yield CandidateFile(
                    source="dataverse",
                    download_url=f"https://dataverse.harvard.edu/api/access/datafile/{fid}?format=original",
                    filename=os.path.basename(fname),
                    doi=doi,
                    paper_url=f"https://doi.org/{doi}",
                    title=title,
                    journal="Harvard Dataverse",
                    pub_date=str(it.get("published_at") or "")[:10],
                    size_bytes=sz,
                )


# --- Source 6: figshare (Figshare API v2 datasets; only 2/500 in Blacklight) ---


def discover_figshare(
    http: HttpClient,
    bl: BlindspotFilter,
    limit: int,
    max_file_bytes: int,
) -> Iterator[CandidateFile]:
    """Discover recent Figshare datasets containing .xlsx/.csv/.tsv/.zip tables."""
    seen_ids: set[str] = set()
    yielded = 0
    page = 1

    while yielded < limit and page <= 80:
        url = (
            f"https://api.figshare.com/v2/articles?item_type=3"
            f"&order=published_date&order_direction=desc&page_size=40&page={page}"
        )
        items, code, err = http.get_json(url, timeout=20)
        if not isinstance(items, list) or code != 200 or not items:
            log(f"[figshare] list page={page} failed: code={code} err={err}")
            break
        page += 1

        for item in items:
            if yielded >= limit:
                break
            fid = str(item.get("id", ""))
            if not fid or fid in seen_ids:
                continue
            seen_ids.add(fid)

            det, dcode, _ = http.get_json(f"https://api.figshare.com/v2/articles/{fid}", timeout=15)
            if not isinstance(det, dict) or dcode != 200:
                continue

            title = str(det.get("title") or "")
            f_doi = normalize_doi(det.get("doi"))
            res_doi = normalize_doi(det.get("resource_doi"))
            rel_dois = [res_doi] if res_doi and res_doi != f_doi else []

            overlap, _ = bl.is_blacklight_overlap(
                doi=f_doi,
                related_dois=rel_dois,
                title=title,
            )
            if overlap:
                continue

            good_files = []
            for f in det.get("files") or []:
                fname = str(f.get("name") or "")
                sz = int(f.get("size") or 0)
                dl = f.get("download_url")
                if not dl or sz < 512 or sz > max_file_bytes:
                    continue
                if is_supported_data_filename(fname, allow_txt=False, allow_zip=True):
                    good_files.append((fname, sz, dl))

            if not good_files:
                continue
            good_files.sort(key=lambda x: (0 if x[0].lower().endswith((".xlsx", ".csv", ".tsv")) else 1, x[1]))
            primary_doi = res_doi or f_doi
            yielded += 1
            for fname, sz, dl in good_files[:3]:
                yield CandidateFile(
                    source="figshare",
                    download_url=dl,
                    filename=os.path.basename(fname),
                    doi=primary_doi,
                    related_dois=rel_dois,
                    figshare_id=fid,
                    paper_url=f"https://doi.org/{primary_doi}" if primary_doi else str(det.get("url_public_html") or ""),
                    title=title,
                    journal="Figshare",
                    pub_date=str(det.get("published_date") or "")[:10],
                    size_bytes=sz,
                )


# --- Source 7: arxiv_data (Recent arXiv e-print tarballs with bundled CSV/TSV/DAT tables) ---


def discover_arxiv_data(
    http: HttpClient,
    bl: BlindspotFilter,
    limit: int,
    max_file_bytes: int,
) -> Iterator[CandidateFile]:
    """Discover recent 2025-2026 arXiv papers and inspect source tarballs for bundled numeric tables."""
    cats = ["q-bio.QM", "stat.AP", "cond-mat.mtrl-sci", "cs.LG"]
    seen_ids: set[str] = set()
    yielded = 0
    atom_ns = {"a": "http://www.w3.org/2005/Atom"}

    for cat in cats:
        if yielded >= limit:
            break
        start = 0
        while yielded < limit and start < 400:
            url = (
                f"https://export.arxiv.org/api/query?search_query=cat:{cat}"
                f"&sortBy=submittedDate&sortOrder=descending&start={start}&max_results=40"
            )
            xml_text, code, err = http.get_text(url, timeout=20)
            if not xml_text or code != 200:
                log(f"[arxiv_data] API cat={cat} failed: code={code} err={err}")
                break
            try:
                root = ET.fromstring(xml_text)
            except Exception:
                break
            entries = root.findall("a:entry", atom_ns)
            if not entries:
                break
            start += len(entries)

            for entry in entries:
                if yielded >= limit:
                    break
                id_el = entry.find("a:id", atom_ns)
                title_el = entry.find("a:title", atom_ns)
                pub_el = entry.find("a:published", atom_ns)
                if id_el is None or not id_el.text:
                    continue
                aid = id_el.text.rstrip("/").split("/")[-1]
                if aid in seen_ids:
                    continue
                seen_ids.add(aid)
                title = re.sub(r"\s+", " ", (title_el.text or "").strip()) if title_el is not None else ""
                pub_date = (pub_el.text or "")[:10] if pub_el is not None else ""
                doi = f"10.48550/arxiv.{aid.split('v')[0]}"

                overlap, _ = bl.is_blacklight_overlap(doi=doi, title=title)
                if overlap:
                    continue

                yielded += 1
                yield CandidateFile(
                    source="arxiv_data",
                    download_url=f"https://arxiv.org/e-print/{aid}",
                    filename=f"arxiv_{aid}.tar.gz",
                    doi=doi,
                    paper_url=f"https://arxiv.org/abs/{aid}",
                    title=title,
                    journal=f"arXiv:{cat}",
                    pub_date=pub_date,
                )


DISCOVERERS = {
    "pmc_recent": discover_pmc_recent,
    "springer_recent": discover_springer_recent,
    "plos_recent": discover_plos_recent,
    "zenodo": discover_zenodo,
    "dataverse": discover_dataverse,
    "figshare": discover_figshare,
    "arxiv_data": discover_arxiv_data,
}


# ---------------------------------------------------------------------------
# Worker: Fetch, Enrich Metadata, Enforce Dedup, Extract Clean Series
# ---------------------------------------------------------------------------


def process_candidate(
    cand: CandidateFile,
    http: HttpClient,
    bl: BlindspotFilter,
    *,
    min_len: int,
    max_series_len: int,
    max_series_per_file: int,
    max_file_bytes: int,
    keep_files_dir: Path | None,
) -> dict[str, Any]:
    """Download one candidate file, verify zero overlap, and extract clean numeric series."""
    result: dict[str, Any] = {
        "source": cand.source,
        "status": "ok",
        "series": [],
        "rejected_degenerate": 0,
        "bytes_downloaded": 0,
    }

    # Optional lightweight metadata enrichment for PMC S3 (1.2 KB JSON right next to the data file)
    if cand.extra_meta_url:
        meta, mcode, _ = http.get_json(cand.extra_meta_url, timeout=12)
        if isinstance(meta, dict) and mcode == 200:
            if meta.get("is_retracted"):
                result["status"] = "skipped_retracted"
                return result
            cand.doi = normalize_doi(meta.get("doi")) or cand.doi
            cand.title = str(meta.get("title") or cand.title)
            if meta.get("citation") and not cand.journal:
                cand.journal = str(meta["citation"]).split(".")[0][:80]
            if cand.doi:
                cand.paper_url = f"https://doi.org/{cand.doi}"

    # Re-verify zero Blacklight overlap after metadata enrichment
    overlap, reason = bl.is_blacklight_overlap(
        doi=cand.doi,
        related_dois=cand.related_dois,
        pmcid=cand.pmcid,
        zenodo_id=cand.zenodo_id,
        url=cand.download_url,
        title=cand.title,
    )
    if overlap:
        result["status"] = f"skipped_blacklight:{reason}"
        return result

    raw, code, err = http.get_bytes(cand.download_url, max_bytes=max_file_bytes, timeout=30)
    if raw is None or code != 200:
        result["status"] = f"download_failed:{err or code}"
        return result
    result["bytes_downloaded"] = len(raw)

    # Detect actual file type from magic bytes when URL filename is ambiguous (e.g., PLOS)
    eff_name = cand.filename
    if raw[:4] == b"PK\x03\x04":
        if not eff_name.lower().endswith((".xlsx", ".zip")):
            # Distinguish xlsx from generic zip by checking xl/workbook.xml
            try:
                with zipfile.ZipFile(io.BytesIO(raw)) as zf:
                    eff_name = eff_name + (".xlsx" if "xl/workbook.xml" in zf.namelist() else ".zip")
            except Exception:
                pass
    elif raw[:2] == b"\x1f\x8b" and not eff_name.lower().endswith((".tar.gz", ".tgz")):
        eff_name = eff_name + ".tar.gz"
    elif raw[:5] in (b"%PDF-", b"<!DOC", b"<html", b"<HTML"):
        result["status"] = "skipped_non_tabular_magic"
        return result

    if keep_files_dir is not None:
        keep_files_dir.mkdir(parents=True, exist_ok=True)
        safe_id = re.sub(r"[^a-zA-Z0-9._-]+", "_", f"{cand.pmcid or cand.zenodo_id or cand.figshare_id or cand.doi or 'file'}_{eff_name}")[:120]
        (keep_files_dir / safe_id).write_bytes(raw)

    series_list, rejected = extract_series_from_file_bytes(
        raw,
        filename=eff_name,
        min_len=min_len,
        max_series_len=max_series_len,
        max_series_per_file=max_series_per_file,
    )
    result["rejected_degenerate"] = rejected

    out_records: list[dict[str, Any]] = []
    for idx, s in enumerate(series_list):
        inner = s.pop("inner_file", None)
        fname_rec = f"{cand.filename}::{inner}" if inner else cand.filename
        sid_seed = f"{cand.source}|{cand.doi or cand.pmcid or cand.download_url}|{fname_rec}|{s['sheet']}|{s['orientation']}|{s['column']}|{idx}"
        series_id = hashlib.sha1(sid_seed.encode("utf-8")).hexdigest()[:16]
        rec = {
            "series_id": series_id,
            "source": cand.source,
            "doi": cand.doi,
            "related_dois": cand.related_dois,
            "pmcid": cand.pmcid,
            "zenodo_id": cand.zenodo_id,
            "figshare_id": cand.figshare_id,
            "dryad_doi": cand.dryad_doi,
            "paper_url": cand.paper_url,
            "source_data_url": cand.download_url,
            "title": cand.title,
            "journal": cand.journal,
            "pub_date": cand.pub_date,
            "filename": fname_rec,
            **s,
        }
        out_records.append(rec)

    result["series"] = out_records
    if not out_records:
        result["status"] = "parsed_zero_series"
    return result


# ---------------------------------------------------------------------------
# Main Orchestrator
# ---------------------------------------------------------------------------


def run_harvest(args: argparse.Namespace) -> int:
    t0 = time.time()
    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "manifest.jsonl"
    summary_path = out_dir / "harvest_summary.json"
    keep_files_dir = (out_dir / "files") if args.keep_files else None

    bl = BlindspotFilter(Path(args.blindspots) if args.blindspots else DEFAULT_BLINDSPOTS)
    log(
        f"Loaded blindspots filter ({bl.loaded_from}): "
        f"{len(bl.dois)} DOIs, {len(bl.pmcids)} PMCIDs, {len(bl.zenodo_ids)} Zenodo IDs, {len(bl.titles)} titles"
    )

    sources = [s.strip() for s in args.sources.split(",") if s.strip()]
    unknown = [s for s in sources if s not in DISCOVERERS]
    if unknown:
        log(f"ERROR: unknown sources {unknown}; supported: {list(SUPPORTED_SOURCES)}")
        return 2

    limit_per_source = args.limit_per_source if args.limit_per_source is not None else args.limit
    max_file_bytes = int(args.max_file_mb * 1024 * 1024)
    http = HttpClient(timeout=args.timeout, max_bytes=max_file_bytes)

    stats: dict[str, Any] = {
        "started_utc": utc_now(),
        "sources": sources,
        "limit_per_source": limit_per_source,
        "blindspots_path": bl.loaded_from,
        "total_series_extracted": 0,
        "total_files_processed": 0,
        "total_files_with_series": 0,
        "total_bytes_downloaded": 0,
        "total_skipped_blacklight": 0,
        "total_skipped_retracted": 0,
        "total_rejected_degenerate": 0,
        "per_source": {},
    }

    seen_series_ids: set[str] = set()
    write_lock = threading.Lock()

    with manifest_path.open("w", encoding="utf-8") as mf:
        for src in sources:
            t_src = time.time()
            src_stat: dict[str, Any] = {
                "candidates_discovered": 0,
                "files_processed": 0,
                "files_with_series": 0,
                "series_extracted": 0,
                "bytes_downloaded": 0,
                "skipped_blacklight": 0,
                "skipped_retracted": 0,
                "rejected_degenerate": 0,
                "status_counts": Counter(),
                "unique_papers": set(),
            }
            log(f"=== Discovering source='{src}' (limit={limit_per_source} papers/datasets) ===")
            discover_fn = DISCOVERERS[src]

            # Consume discovered candidates incrementally into a bounded thread pool
            with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
                pending: set[concurrent.futures.Future] = set()
                max_in_flight = max(args.workers * 3, 12)

                def drain_one(done_futs: set[concurrent.futures.Future]) -> None:
                    for fut in done_futs:
                        try:
                            res = fut.result()
                        except Exception as exc:
                            src_stat["status_counts"][f"worker_exc:{type(exc).__name__}"] += 1
                            continue
                        src_stat["files_processed"] += 1
                        src_stat["bytes_downloaded"] += res.get("bytes_downloaded", 0)
                        src_stat["rejected_degenerate"] += res.get("rejected_degenerate", 0)
                        st = res.get("status", "unknown")
                        src_stat["status_counts"][st] += 1
                        if st.startswith("skipped_blacklight"):
                            src_stat["skipped_blacklight"] += 1
                        elif st == "skipped_retracted":
                            src_stat["skipped_retracted"] += 1

                        recs = res.get("series") or []
                        if recs:
                            src_stat["files_with_series"] += 1
                            with write_lock:
                                for rec in recs:
                                    sid = rec["series_id"]
                                    if sid in seen_series_ids:
                                        continue
                                    seen_series_ids.add(sid)
                                    paper_key = rec.get("doi") or rec.get("pmcid") or rec.get("zenodo_id") or rec.get("figshare_id") or rec.get("source_data_url")
                                    if paper_key:
                                        src_stat["unique_papers"].add(str(paper_key))
                                    mf.write(json.dumps(rec, separators=(",", ":")) + "\n")
                                    src_stat["series_extracted"] += 1
                                mf.flush()

                try:
                    for cand in discover_fn(http, bl, limit_per_source, max_file_bytes):
                        src_stat["candidates_discovered"] += 1
                        fut = pool.submit(
                            process_candidate,
                            cand,
                            http,
                            bl,
                            min_len=args.min_len,
                            max_series_len=args.max_series_len,
                            max_series_per_file=args.max_series_per_file,
                            max_file_bytes=max_file_bytes,
                            keep_files_dir=keep_files_dir,
                        )
                        pending.add(fut)
                        if len(pending) >= max_in_flight:
                            done, pending = concurrent.futures.wait(pending, return_when=concurrent.futures.FIRST_COMPLETED)
                            drain_one(done)
                except Exception as exc:
                    log(f"[{src}] discovery error: {exc}")
                    src_stat["discovery_error"] = str(exc)

                if pending:
                    done, _ = concurrent.futures.wait(pending)
                    drain_one(done)

            elapsed_src = round(time.time() - t_src, 2)
            src_summary = {
                "candidates_discovered": src_stat["candidates_discovered"],
                "files_processed": src_stat["files_processed"],
                "files_with_series": src_stat["files_with_series"],
                "unique_papers_with_series": len(src_stat["unique_papers"]),
                "series_extracted": src_stat["series_extracted"],
                "bytes_downloaded": src_stat["bytes_downloaded"],
                "skipped_blacklight": src_stat["skipped_blacklight"],
                "skipped_retracted": src_stat["skipped_retracted"],
                "rejected_degenerate": src_stat["rejected_degenerate"],
                "status_counts": dict(src_stat["status_counts"]),
                "elapsed_s": elapsed_src,
            }
            stats["per_source"][src] = src_summary
            stats["total_series_extracted"] += src_summary["series_extracted"]
            stats["total_files_processed"] += src_summary["files_processed"]
            stats["total_files_with_series"] += src_summary["files_with_series"]
            stats["total_bytes_downloaded"] += src_summary["bytes_downloaded"]
            stats["total_skipped_blacklight"] += src_summary["skipped_blacklight"]
            stats["total_skipped_retracted"] += src_summary["skipped_retracted"]
            stats["total_rejected_degenerate"] += src_summary["rejected_degenerate"]
            log(
                f"Done source='{src}': papers={src_summary['unique_papers_with_series']} "
                f"files={src_summary['files_with_series']}/{src_summary['files_processed']} "
                f"series={src_summary['series_extracted']} skipped_bl={src_summary['skipped_blacklight']} "
                f"elapsed={elapsed_src}s"
            )

    stats["finished_utc"] = utc_now()
    stats["elapsed_s"] = round(time.time() - t0, 2)
    stats["manifest_path"] = str(manifest_path)
    stats["manifest_bytes"] = manifest_path.stat().st_size if manifest_path.exists() else 0

    # Optional Parquet export if requested and pyarrow is installed
    if args.parquet and stats["total_series_extracted"] > 0:
        try:
            import pyarrow as pa
            import pyarrow.parquet as pq

            rows_pq = [json.loads(ln) for ln in manifest_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            pq_path = out_dir / "manifest.parquet"
            pq.write_table(pa.Table.from_pylist(rows_pq), pq_path)
            stats["parquet_path"] = str(pq_path)
            stats["parquet_bytes"] = pq_path.stat().st_size
        except Exception as exc:
            stats["parquet_error"] = str(exc)

    summary_path.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    log(
        f"HARVEST COMPLETE: total_series={stats['total_series_extracted']} "
        f"files={stats['total_files_with_series']}/{stats['total_files_processed']} "
        f"manifest={manifest_path} ({stats['manifest_bytes']} bytes) elapsed={stats['elapsed_s']}s"
    )
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Multi-source, zero-overlap scientific data harvester for PRNG Forensics."
    )
    p.add_argument(
        "--sources",
        default="pmc_recent,springer_recent,plos_recent,zenodo,dataverse,figshare",
        help=f"Comma-separated source axes. Supported: {','.join(SUPPORTED_SOURCES)}",
    )
    p.add_argument("--limit", type=int, default=50, help="Target papers/datasets per source")
    p.add_argument(
        "--limit-per-source",
        type=int,
        default=None,
        help="Alias for --limit (takes precedence when specified)",
    )
    p.add_argument("--out", required=True, help="Output directory for manifest.jsonl and harvest_summary.json")
    p.add_argument("--blindspots", default=str(DEFAULT_BLINDSPOTS), help="Path to blindspots.json")
    p.add_argument("--workers", type=int, default=8, help="Concurrent download/parse worker threads")
    p.add_argument("--min-len", type=int, default=12, help="Minimum numeric series length (default: 12)")
    p.add_argument("--max-series-len", type=int, default=4096, help="Maximum points retained per series")
    p.add_argument("--max-series-per-file", type=int, default=120, help="Maximum series extracted per file")
    p.add_argument("--max-file-mb", type=float, default=15.0, help="Maximum individual file download size in MB")
    p.add_argument("--timeout", type=int, default=25, help="Per-HTTP request timeout in seconds")
    p.add_argument("--keep-files", action="store_true", help="Retain downloaded raw files under <out>/files/")
    p.add_argument("--parquet", action="store_true", help="Also emit manifest.parquet if pyarrow is installed")
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    return run_harvest(args)


if __name__ == "__main__":
    raise SystemExit(main())
