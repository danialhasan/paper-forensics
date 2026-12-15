"""Cold instrument audit. Real documents are read only from local scout storage."""
from __future__ import annotations

import json
import math
import tempfile
from pathlib import Path

import matplotlib as mpl
import numpy as np
import pymupdf
import pytest
import torch
from matplotlib.figure import Figure
from scipy.special import betainc

from src import generators, scanner_gpu
from src.deep_offset_gpu import DEFAULT_LENGTH, DeepOffsetScanner, _log10_p, main
from src.pdf_vector_extractor import extract_pdf
from src.pdf_quantization import Cells, affine_certificate, coordinate_cells, transform_radius
from src.vector_statistics import Campaign, map_count, rank_log10

SCOUT = Path(tempfile.gettempdir()) / "track_a_scout" / "pdfs"
MATLAB = "matlab_mt19937_randn"
NUMPY = "numpy_mt19937_randn"


def _blind(path: Path, length: int):
    records = extract_pdf(path)
    json.dumps(records, allow_nan=False)
    scanner = DeepOffsetScanner(engines=[NUMPY, MATLAB, "numpy_pcg64_normal"],
                                seeds=[1, 42, 0], stream_length=length, device="cpu")
    hits, summary = scanner.scan_series(records)
    assert summary["effective_trials"] >= summary["actual_trials"] > 0
    json.dumps(hits, allow_nan=False)
    return records, hits


@pytest.mark.skipif(not (SCOUT / "8.pdf").is_file(), reason="Local Nature Communications PDF unavailable")
def test_nature_communications_fig6d():
    records, hits = _blind(SCOUT / "8.pdf", 2**18)
    # Only inspect labels after all pages, transforms and offsets have been scanned.
    traces = {h["drawing_id"]: h for h in hits if h["source_pdf_page"] == 8
              and h["transform"] == "baseline" and h["window_start"] == 0}
    for drawing, offset in {18: 74868, 17: 136411, 15: 145639}.items():
        h = traces[drawing]
        assert (h["engine"], h["seed"], h["offset"]) == (MATLAB, 0, offset)
        assert abs(h["pearson_r"]) > .998 and h["log10_p_adj"] is None and not h["verified_match"]
        assert h["quantization_step_pt"] == pytest.approx(.03522, abs=.0001)
    full = next(r for r in records if r["source_pdf_page"] == 8 and r["drawing_id"] == 15
                and len(r["values"]) == 1024)
    assert len(full["metadata"]["missing_indices"]) == 18


@pytest.mark.skipif(not (SCOUT / "5.pdf").is_file(), reason="Local Immunology PDF unavailable")
def test_immunology_fig4i_p():
    records, hits = _blind(SCOUT / "5.pdf", 8192)
    panels = [h for h in hits if h["source_pdf_page"] == 7 and h["geometry_kind"] == "scatter"
              and h["axis"] == "y" and h["order"] == "draw"]
    assert sorted(h["offset"] for h in panels) == [1140, 1420, 1500, 1660, 1700, 1860, 1940, 2140]
    assert sum(h["n_observed"] for h in panels) == 312
    assert len({i for h in panels for i in h["matched_drawing_ids"]}) == 308
    by_id = {r["series_id"]: r for r in records}
    for h in panels:
        assert (h["engine"], h["seed"]) == (MATLAB, 0)
        assert h["log10_p_adj"] is None and not h["verified_match"] and h["max_abs_err"] < .01
        if h["transform"] == "clipped":
            assert np.all(np.diff(h["draw_indices"]) > 0)
            assert h["subset_penalty"] >= math.comb(h["n_observed"], h["n_points"])
            assert len(by_id[h["series_id"]]["values"]) == h["n_observed"]


def _curve(path: Path):
    # One data unit equals one PDF point. Draw a saturated central peak with
    # two collinear runs, dropping interior vertices before PDF serialization.
    x = np.arange(512)
    noise = np.random.RandomState(42).randn(150512)[150000:]
    y = np.round((90 + 2 * noise + 42 * np.exp(-((x - 256) / 32)**2)) / .035) * .035
    keep = np.ones(len(x), dtype=bool)
    for start in (244, 258):
        y[start:start + 9] = .035 * 3750
        keep[start + 1:start + 8] = False
    fig = Figure(figsize=(8, 3))
    ax = fig.add_axes([0, 0, 1, 1], xlim=(-20, 556), ylim=(0, 216))
    with mpl.rc_context({"path.simplify": False}):
        ax.plot(x[keep], y[keep])
        fig.savefig(path)
    return np.flatnonzero(~keep).tolist()


def test_synthetic_epr_and_jsonl_round_trip(tmp_path):
    path = tmp_path / "spectrum.pdf"
    missing = _curve(path)
    records, hits = _blind(path, 160000)
    full = [r for r in records if len(r["values"]) == 512]
    assert len(full) == 2
    assert full[0]["values"] == full[1]["values"][::-1]
    assert full[0]["metadata"]["missing_indices"] == missing
    assert full[0]["quantization_step_pt"] == pytest.approx(.035, abs=.0001)
    assert any(h["offset"] == 150000 and h["engine"] == NUMPY and h["seed"] == 42
               and h["transform"] == "baseline" and h["log10_p_adj"] is None and not h["verified_match"] for h in hits)
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text("".join(json.dumps(r) + "\n" for r in records))
    reloaded, _ = scanner_gpu.load_series_from_path(manifest)
    assert reloaded[0].metadata["missing_indices"] == missing
    assert reloaded[0].metadata["quantization_step_pt"] == full[0]["quantization_step_pt"]


def test_synthetic_scatter_clipped_and_cli(tmp_path):
    path = tmp_path / "dots.pdf"
    fig = Figure()
    y = generators.generate_stream(MATLAB, 42, 150080)[150000:]
    # Four markers remain visible at the clipping boundaries.
    y[[12, 29, 51, 70]] = [4., -4., 4., -4.]
    fig.subplots().scatter(np.arange(len(y)), y)
    fig.savefig(path)
    records = extract_pdf(path)
    assert {(r["metadata"]["axis"], r["metadata"]["order"]) for r in records} == {
        ("x", "draw"), ("y", "draw"), ("x", "sorted"), ("y", "sorted")}
    assert all(np.all(np.diff(r["values"]) >= 0) for r in records if r["metadata"]["order"] == "sorted")
    out = tmp_path / "hits.jsonl"
    assert main(["--pdf", str(path), "--out", str(out), "--engines", f"{NUMPY},{MATLAB}",
                 "--seeds", "0,42", "--stream-length", "160000", "--device", "cpu"]) == 0
    hit, = [json.loads(line) for line in out.read_text().splitlines()]
    assert (hit["offset"], hit["seed"], hit["engine"], hit["n_points"]) == (150000, 42, MATLAB, 76)
    assert hit["transform"] == "clipped" and hit["log10_p_adj"] is None and not hit["verified_match"]
    assert hit["subset_penalty"] >= math.comb(80, 4)
    assert set(range(80)) - set(hit["observation_indices"]) == {12, 29, 51, 70}


def test_marker_shapes_panels_colours_and_symbol_font(tmp_path):
    path = tmp_path / "markers.pdf"
    fig = Figure(figsize=(8, 6))
    for ax, shape in zip(fig.subplots(2, 2).flat, ("s", "^", "D", "o")):
        for color in ("red", "blue"):
            ax.scatter(np.arange(18), np.sin(np.arange(18)), marker=shape, c=color)
    fig.savefig(path)
    records = extract_pdf(path)
    assert len(records) == 4 * 2 * 4
    assert all(len(r["values"]) == 18 for r in records)
    assert len({r["metadata"]["panel_cluster"].split(":")[0] for r in records}) == 4
    glyph = tmp_path / "glyph.pdf"
    with pymupdf.open() as doc:
        page = doc.new_page()
        for j in range(18):
            page.insert_text((60 + j * 6, 120 + 8 * math.sin(j)), "+", fontsize=7, fontname="symb")
        doc.save(glyph)
    records = extract_pdf(glyph)
    assert len(records) == 4 and all(r["geometry_kind"] == "glyph" for r in records)


def test_thirty_clean_vector_pdfs(tmp_path):
    rng = np.random.default_rng(65651)
    records = []
    for i in range(30):
        x = np.linspace(-5, 5, 160)
        f = Figure(figsize=(4, 3))
        ax = f.subplots()
        scale = 1 + i / 30
        if i % 5 == 0:
            ax.plot(x, 1 / (1 + (scale * x)**2))
            ax.plot(x, np.exp(-(scale * x)**2))
        elif i % 5 == 1:
            ax.scatter(rng.normal(size=48), rng.normal(size=48))
        elif i % 5 == 2:
            ax.bar(np.arange(24), rng.random(24))
        elif i % 5 == 3:
            ax.set_xticks(np.linspace(0, scale, 45), labels=[])
            ax.grid(True)
        else:
            y = rng.normal(size=len(x))
            for k in range(1, len(y)):
                y[k] += .85 * y[k - 1]
            ax.plot(x, y)
        path = tmp_path / f"negative-{i}.pdf"
        with mpl.rc_context({"path.simplify": False}):
            f.savefig(path)
        candidates = extract_pdf(path)
        if i % 5 in (2, 3):
            assert not candidates
        else:
            assert candidates
        records.extend(candidates)
    scanner = DeepOffsetScanner(stream_length=4096, device="cpu")
    hits, summary = scanner.scan_series(records)
    assert summary["actual_trials"] > 1_000_000
    assert hits == []


def test_v1_cli_last_valid_offset_and_diff2(tmp_path):
    length = 4096
    z = np.random.default_rng(1).normal(size=length)
    y = np.round(z[-96:] + .5 * np.arange(96), 5)
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text(json.dumps(dict(series_id="curve", values=y.tolist(), decimals=5)) + "\n")
    out, summary = tmp_path / "hits.jsonl", tmp_path / "summary.json"
    assert main(["--manifest", str(manifest), "--out-hits", str(out), "--summary-out", str(summary),
                 "--engines", "numpy_pcg64_normal", "--seeds", "1,2", "--stream-length", str(length),
                 "--min-effective-trials", "1", "--device", "cpu"]) == 0
    hit = json.loads(out.read_text())
    assert hit["offset"] == length - 96 and hit["transform"] == "diff2"
    assert hit["n_points"] == 96 and hit["baseline_degree"] == 1
    assert hit["interval_certificate"]["max_interval_violation"] < 1e-12
    assert not hit["verified_match"] and hit["p_adj"] is None
    s = json.loads(summary.read_text())
    assert s["effective_trials"] >= s["actual_trials"] == 2 * 2 * (length - 96 + 1)


def test_full_depth_and_quantization_veto():
    z = np.random.default_rng(1).normal(size=DEFAULT_LENGTH)[-100:]
    scanner = DeepOffsetScanner(engines="numpy_pcg64_normal", seeds=[1], device="cpu")
    # Both have overwhelming correlation, but the second fails the physical residual gate.
    records = [scanner_gpu.SeriesRecord(str(j), 100 + 30 * z + j * np.sin(np.arange(100)), 6,
               {"geometry_kind": "polyline", "quantization_step_pt": .01}) for j in [0, 1]]
    hits, info = scanner.scan_series(records)
    assert info["stage1_candidates"] >= 2
    assert [(h["series_id"], h["offset"]) for h in hits] == [("0", DEFAULT_LENGTH - 100)]


def test_stage1_short_columns_avoid_candidate_flood():
    length = 262_144
    rng = np.random.default_rng(2026)
    records = [scanner_gpu.SeriesRecord(str(i), rng.normal(size=12 + i % 13), 8)
               for i in range(50)]
    scanner = DeepOffsetScanner(engines=NUMPY, seeds=[42], stream_length=length, device="cpu")
    _, summary = scanner.scan_series(records)
    candidates = summary["stage1_candidates"]
    elapsed = summary["timing_s"]["total"]
    print(f"Stage 1 emitted {candidates} candidates in {elapsed:.6f} s")
    assert summary["excluded_from_fft"] == 0
    # The seeded columns must exercise the extra winsorized probes as well.
    assert summary["actual_trials"] > sum(length - len(rec.values) + 1 for rec in records)
    assert candidates < 50
    assert elapsed < 2.0


def test_student_tail_including_underflow():
    assert _log10_p(.2, 1., 22) == pytest.approx(math.log10(betainc(11, .5, .2)))
    # df=2 has two-sided tail 1-sqrt(1-x). Check a much deeper tail
    # against the analytic small-x limit for df=4, I_x(2,1/2) ~ 3*x^2/8.
    assert _log10_p(1e-200, 1., 4) == pytest.approx(math.log10(3 / 8) - 400)


def test_equivalent_seeds_and_missing_vertices_never_count_as_evidence():
    values = generators.generate_stream(MATLAB, 0, 4096)[-120:].copy()
    gaps = [5, 45, 76]
    values[gaps] = 0.
    rec = scanner_gpu.SeriesRecord("gapped", values, 6, {
        "geometry_kind": "polyline", "missing_indices": gaps, "quantization_step_pt": .01,
    })
    scanner = DeepOffsetScanner(engines=MATLAB, seeds=[0, 5489], stream_length=4096, device="cpu")
    hits, _ = scanner.scan_series([rec])
    hit, = hits
    assert hit["seed"] == 0 and hit["equivalent_engines"] == [f"{MATLAB}(seed=5489)"]
    assert hit["n_points"] == 117 and hit["offset"] == 4096 - 120
    assert set(hit["observation_indices"]) == set(range(120)) - set(gaps)
    assert hit["draw_indices"] == hit["observation_indices"]


def _small_scanner(**kwargs):
    return DeepOffsetScanner(engines=NUMPY, seeds=[42], stream_length=512, device="cpu",
                             min_effective_trials=1, **kwargs)


def _record(y, kind="scatter", **meta):
    return scanner_gpu.SeriesRecord("control", np.asarray(y), 8, {
        "geometry_kind": kind, "order": "draw", "quantization_step_pt": 0., **meta})


def test_full_depth_quartet_and_masked_diff2_candidate_flood():
    from src.deep_offset_gpu import _probes, _stage1_threshold

    engine = "numpy_mt19937_rand"
    rng = np.random.default_rng(2026)
    coarse = _record(rng.normal(0, 45, 27), quantization_step_pt=16.48)
    # Thousands of accidental quartet matches, including radii below the cap.
    fine = _record(rng.normal(size=96), quantization_step_pt=.005)
    gaps = np.flatnonzero(np.arange(40) % 8 >= 5).tolist()
    curve = _record(rng.normal(size=40), "polyline", missing_indices=gaps)
    diff, = (p for p in _probes(2, curve, DEFAULT_LENGTH) if p.mode == "diff2")
    assert diff.mask.sum() == 15
    assert diff.threshold == _stage1_threshold(15) > .90
    long_curve = _record(rng.normal(size=96), "polyline")
    assert next(p.threshold for p in _probes(3, long_curve, DEFAULT_LENGTH)
                if p.mode == "diff2") == .90

    # Exactly 75% recall with only one intact quartet and no intact fifth
    # point. The quartet is at the very end of the stream, in reverse sign.
    z = generators.generate_stream(engine, 0, DEFAULT_LENGTH)[-120:]
    y = 10. - 2 * z
    bad = np.r_[np.arange(3, 115, 4), 114, 115]
    y[bad] = 50.
    scanner = DeepOffsetScanner(engines=[engine], seeds=[0], device="cpu")
    hits, info = scanner.scan_series([coarse, fine, curve, long_curve, _record(y)])
    assert info["stream_length"] == 2**21
    assert 0 in info["incomplete_candidate_search"] and 4 not in info["incomplete_candidate_search"]
    assert info["stage1_candidates"] < 20
    assert info["statistically_supported"] == info["verified_hits"] == 0
    hit, = hits
    assert (hit["offset"], hit["n_points"]) == (DEFAULT_LENGTH - 120, 90)
    assert hit["unmatched_observations"] == sorted(bad.tolist())


def test_sorted_views_never_borrow_a_pearson_null():
    z = np.random.RandomState(42).randn(512)
    y = np.sort(np.random.RandomState(1).randn(512))
    assert np.corrcoef(np.sort(z), y)[0, 1] > .98
    rows = [_record(v, order=order) for v in (y, np.sort(z), z)
            for order in ("sorted", "x_sorted", "y_sorted")]
    with pytest.raises(ValueError, match="unique series IDs"):
        _small_scanner(exchangeability_evidence={"control": "random order"}).scan_series(rows)
    for i, row in enumerate(rows):
        row.series_id = f"sorted-{i}"
    evidence = {row.series_id: "random order" for row in rows}
    hits, summary = _small_scanner(exchangeability_evidence=evidence).scan_series(rows)
    assert not hits and summary["sorted_discovery_only"] == len(rows)
    assert summary["actual_trials"] == 0 < summary["ledger"]["hypotheses"]
    discoveries = summary["unordered_discoveries"]
    assert len(discoveries) == 6  # Three sorted labels each for z and sort(z).
    for result in discoveries:
        assert result["status"] == "discovery_only" and not result["verified_match"]
        assert "p_adj" not in result
        assert result["log10_subset_penalty"] == pytest.approx(math.log10(math.factorial(512)))


def test_phase_transform_truncation_and_lattice_rejection():
    y = np.array([.125, .625, 1.125])
    cells = coordinate_cells(y, .5, phase=.125, parser_error=.01, transform_error=.02)
    np.testing.assert_allclose(cells.lower, y - .28)
    np.testing.assert_allclose(cells.upper, y + .28)
    with pytest.raises(ValueError, match="Off-lattice"):
        coordinate_cells(y + [.0, .02, .0], .5, phase=.125, parser_error=.01)
    np.testing.assert_allclose(transform_radius([[0, -2], [1, .5]], [.1, .2], [.01, .02]),
                               [.41, .22])
    cells = coordinate_cells([-1., 0., 1.], 1., rule="truncate", phase=0.)
    np.testing.assert_equal(cells.lower, [-2., -1., 1.])
    np.testing.assert_equal(cells.upper, [-1., 1., 2.])


def test_common_witness_at_shared_boundary_and_just_outside():
    z = np.arange(5.)
    # Endpoints both force the middle prediction to be <= 2.5.
    y = np.array([0., 1., 3., 3., 4.])
    cert = affine_certificate(z, coordinate_cells(y, 1., phase=0.))
    assert cert["predicted"][2] == pytest.approx(2.5)
    assert not cert["quantizer_replayed"]
    y[2] += 1e-7
    assert affine_certificate(z, coordinate_cells(y, 1.)) is None
    assert affine_certificate(z, coordinate_cells(np.ones(5), 1.)) is None
    assert affine_certificate(-z, coordinate_cells(z, .01))["coefficients"][0] == pytest.approx(-1.)


def test_frozen_campaign_counts_before_any_pruning():
    options = Campaign(extraction_choices=3, quantizers=2, layouts=4, routes=2)
    rows = [_record(np.ones(40), "polyline"), _record(np.ones(24), order="sorted")]
    _, summary = _small_scanner(campaign=options).scan_series(rows)
    assert not summary["actual_trials"]
    ledger = summary["ledger"]
    # k=12..40, 18..24. Partial spans=18..32. Two ends x two models.
    assert ledger["branches"] == dict(raw=29 + 7, diff2=29, baseline=116, partial=15 * 7)
    assert ledger["hypotheses"] == 3 * 2 * 4 * 2 * 512 * (36 + 29 + 116 + 105)
    assert summary["effective_trials"] == ledger["hypotheses"]
    assert map_count(24, 30, 21) == math.comb(24, 21) * math.comb(30, 21)
    assert map_count(24, 30, 21, True) == map_count(24, 30, 21) * math.factorial(21)
    rows[0].values[:] = np.random.default_rng(13).normal(size=40)
    assert _small_scanner(campaign=options).scan_series(rows)[1]["ledger"] == ledger


def test_rank_evidence_is_external_and_requires_resolved_ranks():
    z = np.random.RandomState(42).randn(512)[60:124]
    rec = _record(-z, quantization={"rule": "nearest", "verified": True})
    hits, _ = _small_scanner().scan_series([rec])
    assert hits[0]["status"] == "coordinate_compatible" and hits[0]["p_adj"] is None
    scanner = _small_scanner(exchangeability_evidence={"control": "iid randomized draw fixture"})
    hits, info = scanner.scan_series([rec])
    h, = hits
    assert h["log10_p_adj"] == pytest.approx(math.log10(2 * info["effective_trials"] / math.factorial(64)))
    assert h["status"] == "statistically_supported_under_named_null"
    assert not h["verified_match"]  # No independent reproduction in this scanner.
    assert rank_log10(z, z, Cells(z - 1, z + 1, True), 1) is None
    assert rank_log10(z, z[::-1], Cells(z, z, True), 1) is None
    for key in ("clipped", "correlated", "discovery_only"):
        rec.metadata[key] = True
        hit, = scanner.scan_series([rec])[0]
        assert hit["p_adj"] is None and hit["null_status"] == "unresolved_null_assumptions"
        del rec.metadata[key]


def test_disjoint_triple_shifts_fail_original_coordinate_gate():
    from src.deep_offset_gpu import _Probe, _verify
    stream = np.random.RandomState(42).randn(512)
    z = stream[100:220]
    y = z + np.repeat(np.sin(np.arange(40)) * .005, 3)
    np.testing.assert_allclose(np.diff(y, 2)[::3], np.diff(z, 2)[::3], atol=1e-14)
    rec = _record(y, "polyline", quantization_step_pt=.0001)
    probe = _Probe(0, np.diff(y, 2), "diff2", .9)
    assert _verify(rec, probe, NUMPY, 42, stream, 100, 1) is None
    hits, info = _small_scanner().scan_series([rec])
    assert info["stage1_candidates"] >= 2 and not hits


def test_masked_correlation_recovers_exact_90_of_120():
    y = np.random.RandomState(42).randn(512)[-120:].copy()
    gaps = np.arange(1, 120, 4)
    y[gaps] = 1e8
    hits, _ = _small_scanner().scan_series([_record(y, "polyline", missing_indices=gaps.tolist())])
    h, = hits
    assert (h["offset"], h["n_observed"], h["n_points"]) == (392, 90, 90)
    assert h["draw_indices"] == sorted(set(range(120)) - set(gaps))
    assert h["p_adj"] is None and not h["verified_match"]


@pytest.mark.parametrize("scale", [1.5, -2.])
def test_ordered_quartets_recover_exact_118_of_150(scale):
    offset = 212
    z = np.random.RandomState(42).randn(512)[offset:offset + 150]
    keep = np.delete(np.arange(150), np.linspace(4, 145, 32, dtype=int))
    hits, _ = _small_scanner().scan_series([_record(10. + scale * z[keep])])
    h, = hits
    assert (h["offset"], h["n_points"]) == (offset, 118)
    assert h["draw_indices"] == keep.tolist() and h["subset_penalty"] == math.comb(150, 118)
    assert not h["verified_match"] and h["p_adj"] is None


@pytest.mark.parametrize("length", [512, 2**21])
def test_quantized_partial_alignment_resolves_competing_draws(length):
    z = np.random.RandomState(42).randn(512)[212:362]
    batch = []
    for j in range(10):
        interior = np.random.default_rng(j).choice(np.arange(1, 149), 116, replace=False)
        keep = np.sort(np.r_[0, interior, 149])
        y = .035 * np.rint((100 + 2 * z[keep]) / .035)
        batch.append(_record(y, quantization_step_pt=.035,
                             quantization={"rule": "nearest", "phase_pt": 0.}))
        batch[-1].series_id = str(j)
    scanner = DeepOffsetScanner(engines=NUMPY, seeds=[42], stream_length=length, device="cpu")
    hits, info = scanner.scan_series(batch)
    assert sorted(h["series_id"] for h in hits) == [str(j) for j in range(10)]
    for h in hits:
        assert (h["offset"], h["n_points"], h["candidate_span"]) == (212, 118, 150)
        assert h["max_abs_err"] <= .0175 + 1e-12
        # Adjacent draws can round to the same ordinate. Replay every
        # recovered draw with the planted scale, intercept and quantum.
        replay = .035 * np.rint((100 + 2 * z[h["draw_indices"]]) / .035)
        np.testing.assert_array_equal(replay, batch[int(h["series_id"])].values)
    assert info["incomplete_candidate_search"]  # Coarse quartets hit the retrieval bound.


def test_quantized_masked_diff2_reaches_interval_verification():
    from src.deep_offset_gpu import _probes, _screen, _stage1_threshold, _verify

    length, offset = DEFAULT_LENGTH, 115821
    stream = generators.generate_stream(NUMPY, 42, length)
    z = stream[offset:offset + 40]
    step = .5
    y = step * np.rint((10 + z + .3 * np.arange(40)) / step)
    gaps = np.flatnonzero(np.arange(40) % 8 >= 5)
    y[gaps] = 0.
    rec = _record(y, "polyline", missing_indices=gaps.tolist(), quantization_step_pt=step)
    probe, = (p for p in _probes(0, rec, length) if p.mode == "diff2")
    assert probe.mask.sum() == 15
    r = np.corrcoef(probe.values[probe.mask], np.diff(z, 2)[probe.mask])[0, 1]
    assert r == pytest.approx(.95736, abs=5e-6)
    assert .95 < probe.threshold <= r < _stage1_threshold(15)

    proposals = _screen(stream[None, :], {len(probe.values): [probe]}, True, torch.device("cpu"), 1)
    assert [k for _, _, k in proposals] == [offset]
    hit = _verify(rec, probe, NUMPY, 42, stream, offset, 1)
    assert (hit["transform"], hit["offset"], hit["n_points"]) == ("diff2", offset, 25)
    assert hit["interval_certificate"]["max_interval_violation"] == 0.
