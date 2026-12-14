#!/usr/bin/env python3
"""Fast (< 5s) unit and regression test suite for prng-forensics engine & scanner."""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import generators as G
from src.scanner_gpu import (
    ForensicScanner,
    SeriesRecord,
    _require_real_cuda,
    expand_replicate_diffs,
    infer_decimals,
    is_degenerate,
    main as scanner_main,
)


def test_native_c_compiled_and_bit_exact_matlab() -> None:
    assert G.is_native_accelerated(), "Expected embedded C kernel to compile with gcc/clang"
    # MATLAB rng('default') / rng(0) -> seed 5489
    z0 = G.generate_stream("matlab_mt19937_randn", 0, 1236)
    assert np.allclose(
        z0[:5],
        [0.537667139546100, 1.833885014595086, -2.258846861003648, 0.862173320368121, 0.318765239858981],
        atol=1e-14,
    )
    # Nature 2021 reference draws z[1158], z[1159] and 4-decimal scaled angles
    assert np.allclose(z0[1158:1160], [0.395316, -0.870563], atol=1e-6)
    assert np.allclose(np.round(30.0 * z0[1158:1163], 4), [11.8595, -26.1169, -14.9307, -3.2002, -20.6349], atol=0.0)
    # MATLAB rng(1) and rng(42)
    z1 = G.generate_stream("matlab_mt19937_randn", 1, 5)
    assert np.allclose(np.round(z1, 4), [-0.6490, 1.1812, -0.7585, -1.1096, -0.8456], atol=0.0)
    assert round(float(G.generate_stream("matlab_mt19937_randn", 42, 1)[0]), 4) == -0.5382
    # MATLAB rand(1, 5) after rng('default')
    u0 = G.generate_stream("matlab_mt19937_rand", 0, 5)
    assert np.allclose(
        u0,
        [0.814723686393179, 0.905791937075619, 0.126986816293506, 0.913375856139019, 0.632359246225410],
        atol=1e-14,
    )
    # C kernel matches pure-Python fallback
    assert np.max(np.abs(z0[:256] - G._py_matlab_mt19937_randn(0, 256))) < 1e-14


def test_bit_exact_r_mt19937() -> None:
    rn42 = G.generate_stream("r_mt19937_rnorm", 42, 256)
    ru42 = G.generate_stream("r_mt19937_runif", 42, 256)
    assert np.allclose(np.round(rn42[:5], 7), [1.3709584, -0.5646982, 0.3631284, 0.6328626, 0.4042683], atol=0.0)
    assert np.allclose(np.round(ru42[:5], 7), [0.9148060, 0.9370754, 0.2861395, 0.8304476, 0.6417455], atol=0.0)
    # Blacklight Nature 2026 R reference draws (set.seed(123), offset 1383)
    rn123 = G.generate_stream("r_mt19937_rnorm", 123, 1400)
    assert np.allclose(rn123[1383:1388], [0.557246, 0.639356, -1.968662, -0.148816, 0.112464], atol=1e-6)
    # C AS241 qnorm5 matches SciPy ndtri fallback to < 1e-14
    assert np.max(np.abs(rn42 - G._py_r_mt_stream(42, 256, normal=True))) < 1e-14


def test_bit_exact_python_random_and_java() -> None:
    for sd in (0, 1, 42, 20260101, (1 << 33) + 19):
        r1 = random.Random(sd)
        assert np.max(np.abs(G.generate_stream("python_random_random", sd, 128) - [r1.random() for _ in range(128)])) == 0.0
        r2 = random.Random(sd)
        assert np.max(np.abs(G.generate_stream("python_random_gauss", sd, 128) - [r2.gauss(0.0, 1.0) for _ in range(128)])) < 1e-14
        r3 = random.Random(sd)
        assert np.max(np.abs(G.generate_stream("python_random_normalvariate", sd, 128) - [r3.normalvariate(0.0, 1.0) for _ in range(128)])) < 1e-14

    # Java Random seed=42 known first double: 0.7275636800328681
    jd = G.generate_stream("java_random_double", 42, 5)
    assert abs(float(jd[0]) - 0.7275636800328681) < 1e-15


def test_fail_closed_cuda_guard() -> None:
    if not torch.cuda.is_available():
        with pytest.raises(RuntimeError, match="Fail-closed CUDA guard"):
            _require_real_cuda()


def test_decimal_inference_and_degeneracy_filters() -> None:
    assert infer_decimals(np.array([1.2345, 2.3450, -0.1000, 4.5678])) == 4
    assert infer_decimals(np.array([1.0, 2.0, 3.0]), raw_strings=["1.00", "2.00", "3.00"]) == 2
    assert is_degenerate(np.full(20, 5.0))
    assert is_degenerate(np.arange(1, 30, dtype=np.float64), allow_monotonic=False)
    assert is_degenerate(np.linspace(0.0, 10.0, 30), allow_monotonic=True)
    assert not is_degenerate(np.sort(G.generate_stream("numpy_pcg64_normal", 42, 30)), allow_monotonic=True)


def test_replicate_diff_never_cross_pairs_different_papers() -> None:
    z = G.generate_stream("numpy_pcg64_normal", 42, 20)
    r1 = SeriesRecord("p1_c1", z, 4, {"doi": "10.1000/a", "file": "data.xlsx", "sheet": "Sheet1", "column": "A"})
    r2 = SeriesRecord("p2_c1", z + 0.5 * G.generate_stream("numpy_pcg64_normal", 7, 20), 4, {"doi": "10.1000/b", "file": "data.xlsx", "sheet": "Sheet1", "column": "B"})
    diffs = expand_replicate_diffs([r1, r2])
    assert len(diffs) == 0, "Must never cross-pair identically named files across different DOIs"


def test_scanner_smoke_all_transforms_and_cli_blindspots(tmp_path: Path) -> None:
    # Build tiny JSONL manifest with 1 real hit + 1 Blacklight DOI to verify --blindspots dedup + 1 sorted null
    z_pcg = G.generate_stream("numpy_pcg64_normal", 42, 400)[150:180]
    y_hit = np.round(2.5 * z_pcg + 10.0, 4).tolist()
    y_sorted_hit = np.sort(np.round(3.0 * G.generate_stream("r_mt19937_rnorm", 7, 32) + 5.0, 4)).tolist()
    # Unbanked cryptographic-ish seed sorted normal (must NOT trigger sorted FP!)
    y_sorted_null = np.sort(np.round(np.random.default_rng(987654321987).standard_normal(40) * 5.0 + 20.0, 3)).tolist()

    manifest = tmp_path / "manifest.jsonl"
    rows = [
        {"series_id": "net_new_pcg", "doi": "10.9999/netnew.2026.001", "values": y_hit, "decimals": 4, "file": "f1.xlsx", "sheet": "S1", "column": "C1"},
        {"series_id": "net_new_sorted", "doi": "10.9999/netnew.2026.002", "values": y_sorted_hit, "decimals": 4, "file": "f2.xlsx", "sheet": "S1", "column": "C1"},
        {"series_id": "bl_excluded", "doi": "10.1371/journal.pone.0344573", "values": y_hit, "decimals": 4, "file": "f3.xlsx", "sheet": "S1", "column": "C1"},
        {"series_id": "null_sorted", "doi": "10.9999/null.2026.003", "values": y_sorted_null, "decimals": 3, "file": "f4.xlsx", "sheet": "S1", "column": "C1"},
    ]
    manifest.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    out_hits = tmp_path / "hits.jsonl"
    out_sum = tmp_path / "summary.json"
    rc = scanner_main([
        "--manifest", str(manifest),
        "--out-hits", str(out_hits),
        "--summary-out", str(out_sum),
        "--seed-tier", "tier_smoke",
        "--engines", "numpy_pcg64_normal,r_mt19937_rnorm",
        "--stream-length", "1024",
        "--device", "cpu",
        "--blindspots", str(PROJECT_ROOT / "blindspots.json"),
    ])
    assert rc == 0
    hits = [json.loads(ln) for ln in out_hits.read_text(encoding="utf-8").splitlines() if ln.strip()]
    summary = json.loads(out_sum.read_text(encoding="utf-8"))
    assert summary["skipped_blindspot_series"] == 1
    hit_ids = {h["series_id"] for h in hits}
    assert hit_ids == {"net_new_pcg", "net_new_sorted"}
    h_pcg = next(h for h in hits if h["series_id"] == "net_new_pcg")
    assert h_pcg["engine"] == "numpy_pcg64_normal" and h_pcg["seed"] == 42 and h_pcg["offset"] == 150
    assert h_pcg["p_adj"] < 1e-12
    h_sort = next(h for h in hits if h["series_id"] == "net_new_sorted")
    assert h_sort["engine"] == "r_mt19937_rnorm" and h_sort["seed"] == 7 and h_sort["transform"] == "sorted"
    assert h_sort["p_adj"] < 1e-12


def test_open_registry_schema_and_guards(tmp_path: Path) -> None:
    from scripts import verify_registry as reg

    # 1. Production registry passes cleanly and REGISTRY.md is byte-for-byte in sync
    entries, errors = reg.load_and_validate_entries()
    assert errors == [], f"Unexpected registry errors: {errors}"
    assert len(entries) >= 8
    rendered = reg.render_registry_markdown(entries)
    assert (PROJECT_ROOT / "REGISTRY.md").read_text(encoding="utf-8") == rendered

    # 2. Negative controls: duplicate DOI, weak p_adj, missing recipe, and non-neutral framing are rejected
    bad_dir = tmp_path / "entries"
    bad_dir.mkdir()
    sample = dict(entries[0])
    sample["slug"] = "10_9999_test_bad_one"
    sample["doi"] = "10.9999/test.dup"
    sample["pmcid"] = None
    sample["log10_p_adj"] = -5.0  # fails <= -12.0 threshold
    (bad_dir / f"{sample['slug']}.json").write_text(json.dumps(sample), encoding="utf-8")

    dup = dict(entries[0])
    dup["slug"] = "10_9999_test_bad_two"
    dup["doi"] = "10.9999/test.dup"
    dup["pmcid"] = None
    dup["recipe_path"] = "recipes/does_not_exist.py"
    dup["notes"] = "Allegation of deliberate fraud in this synthetic negative test."
    (bad_dir / f"{dup['slug']}.json").write_text(json.dumps(dup), encoding="utf-8")

    dup2 = dict(entries[0])
    dup2["slug"] = "10_9999_test_bad_three"
    dup2["doi"] = "10.9999/test.dup"
    dup2["pmcid"] = None
    (bad_dir / f"{dup2['slug']}.json").write_text(json.dumps(dup2), encoding="utf-8")

    _, bad_errors = reg.load_and_validate_entries(entries_dir=bad_dir)
    joined = "\n".join(bad_errors)
    assert "log10_p_adj" in joined or "-12" in joined
    assert "duplicate DOI" in joined
    assert "does not exist" in joined
    assert "prohibited non-neutral term" in joined
