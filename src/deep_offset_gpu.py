#!/usr/bin/env python3
"""Bounded-batch FFT search of PDF geometry and v1 spreadsheet manifests.

Example:
    python src/deep_offset_gpu.py --input plot.pdf --out hits.jsonl --summary-out scan.json

All offsets are zero-based. For baseline windows, offset is the inferred trace
origin and window_offset is the first tested draw. Output rows are interval
compatibilities. Statistical support requires independent observed-order evidence.
Independent reproduction and final verification are outside this scanner.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterator, Sequence

import numpy as np
import torch
from scipy import stats
from scipy.spatial import cKDTree
from scipy.special import betaln, hyp2f1

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.pdf_quantization import affine_certificate, coordinate_cells
from src.vector_statistics import Campaign, map_count, maximum_span, minimum_matches, rank_log10
from src import generators, scanner_gpu as v1
from src.pdf_vector_extractor import SeriesRecord, extract_pdf

DEFAULT_SEEDS = (0, 1, 2, 42, 123, 1234, 5489, 2024, 2025, 2026)
DEFAULT_LENGTH = 2**21
MARKERS = ("scatter", "glyph")
STAGE1_P = 1e-9
STAGE1_R_CAP = .995
DIFF2_FLOOR = .90
DIFF2_MAX_NOISE_FRACTION = .05
ANCHOR_RADIUS = .01
ANCHOR_FALLBACK_BUDGET = 12
ANCHOR_BINS = 8192


@lru_cache(maxsize=1024)
def _stage1_threshold(n: int) -> float:
    """Two-sided Pearson screening cutoff for n observed values."""
    df = n - 2
    t = float(stats.t.isf(STAGE1_P / 2, df=df))
    return min(math.sqrt(t * t / (t * t + df)), STAGE1_R_CAP)


def _log10_p(residual: float, total: float, df: int) -> float:
    """Two-sided Student t tail with an equivalent log-beta form on underflow."""
    if total <= 0 or residual >= total or df <= 0:
        return 0.
    x = max(residual / total, 1e-300)
    t = math.sqrt(df * (1 - x)) / math.sqrt(x)
    lp = math.log(2.) + float(stats.t.logsf(t, df))
    if not math.isfinite(lp):
        # I_x(a, 1/2) = x^a * 2F1(a,1/2;a+1;x) / (a * B(a,1/2)).
        a = df / 2
        lp = a * math.log(x) - math.log(a) - betaln(a, .5) + math.log(hyp2f1(a, .5, a + 1, x))
    return min(0., float(lp / math.log(10)))


@dataclass
class _Probe:
    index: int
    values: np.ndarray
    mode: str
    threshold: float
    start: int = 0
    mask: np.ndarray | None = None


def _mask(rec):
    mask = np.ones(len(rec.values), dtype=bool)
    gaps = np.asarray(rec.metadata.get("missing_indices", []), dtype=int)
    if np.any((gaps < 0) | (gaps >= len(mask))):
        raise ValueError("Invalid missing index")
    mask[gaps] = False
    return mask


def _sorted(rec):
    return ("sort" in str(rec.metadata.get("order", "")).lower()
            or "sort" in str(rec.transform_hint).lower())


def _quantization_step(rec):
    if rec.metadata.get("geometry_kind"):
        return float(rec.metadata.get("quantization_step_pt", 0.))
    return 10. ** -min(rec.decimals, 15)


def _probes(i: int, rec: v1.SeriesRecord, length: int) -> Iterator[_Probe]:
    y, meta = rec.values, rec.metadata
    n = len(y)
    mask = _mask(rec)
    if n > length or _sorted(rec) or v1.is_degenerate(y[mask], allow_monotonic=True):
        return
    marker = meta.get("geometry_kind") in MARKERS
    if rec.transform_hint != "curve_noise":
        mode = "baseline" if meta.get("baseline") else "raw"
        threshold = _stage1_threshold(int(mask.sum()))
        yield _Probe(i, y, mode, threshold, mask=None if mask.all() else mask)
        if not meta.get("geometry_kind") and mask.all():
            mid = np.median(y)
            limit = 4 * np.median(np.abs(y - mid))
            if limit > 0 and np.max(np.abs(y - mid)) > limit:
                yield _Probe(i, np.clip(y, mid - limit, mid + limit), "raw", threshold)
    if n >= 40 and not marker and not meta.get("baseline"):
        valid = mask[:-2] & mask[1:-1] & mask[2:]
        d = np.diff(np.where(mask, y, 0.), 2)
        observed = d[valid]
        if not v1.is_degenerate(observed, min_len=12):
            threshold = _stage1_threshold(len(observed))
            if threshold > DIFF2_FLOOR:
                # Independent rounding errors have variance q²/12. The
                # [1, -2, 1] filter multiplies it by six. Attenuate r by
                # sqrt(signal variance / observed variance), limiting the
                # allowance because overlapping triples share errors.
                noise = _quantization_step(rec)**2 / 2
                fraction = min(DIFF2_MAX_NOISE_FRACTION, noise / np.var(observed))
                threshold *= math.sqrt(1 - fraction)
            threshold = max(DIFF2_FLOOR, threshold)
            yield _Probe(i, d, "diff2", threshold, mask=None if valid.all() else valid)


def _cells(rec, obs):
    meta = rec.metadata
    model = meta.get("quantization", {})
    step = _quantization_step(rec)

    def error(name):
        bound = np.asarray(model.get(name, 0.), dtype=float)
        return bound[obs] if bound.ndim else bound

    return coordinate_cells(rec.values[obs], step, rule=model.get("rule", "nearest"),
                            phase=model.get("phase_pt"), parser_error=error("parser_error_pt"),
                            transform_error=error("transform_error_pt"),
                            verified=model.get("verified") is True)


def _ordered_edges(y, predicted, radius):
    """Sparse longest common subsequence over *all* admissible edges.

    Visiting each observation's edges in descending order prevents using a
    marker twice, even when a nearest-neighbor assignment would collide.
    """
    order = predicted.argsort()
    sorted_z = predicted[order]
    left = np.searchsorted(sorted_z, y - radius)
    right = np.searchsorted(sorted_z, y + radius, side="right")
    if np.count_nonzero(right > left) < minimum_matches(len(y)):
        return None
    if (right - left).sum() > len(y):
        # Bit-parallel LCS cardinality veto for dense/ambiguous anchor graphs.
        # A bit at j encodes an increase in prefix cardinality at draw j.
        prefix = [0]
        for draw in order:
            prefix.append(prefix[-1] | (1 << int(draw)))
        state = 0
        for lo, hi in zip(left, right):
            edges = prefix[hi] ^ prefix[lo]
            union = state | edges
            state = union & ~(union - ((state << 1) | 1))
        if state.bit_count() < minimum_matches(len(y)):
            return None
    # Fenwick prefix maxima give maximum count, then minimum squared
    # residual, instead of resolving every collision toward the first draw.
    tree = [(0, 0., -1)] * (len(predicted) + 1)
    nodes = []
    best = tree[0]
    for i in np.flatnonzero(right > left):
        for j in np.sort(order[left[i]:right[i]])[::-1]:
            pos = int(j)
            prev = tree[0]
            while pos:
                prev = max(prev, tree[pos])
                pos -= pos & -pos
            score = (prev[0] + 1, prev[1] - (predicted[j] - y[i])**2, len(nodes))
            nodes.append((i, j, prev[2]))
            best = max(best, score)
            pos = int(j) + 1
            while pos < len(tree):
                tree[pos] = max(tree[pos], score)
                pos += pos & -pos
    if best[0] < minimum_matches(len(y)):
        return None
    path = []
    node = best[2]
    while node >= 0:
        i, j, node = nodes[node]
        path.append((i, j))
    return np.asarray(path[::-1]).T


def _quartet_fit(z, v):
    """Use the same FP64 slopes and intercepts for batched retrieval and alignment."""
    zm, vm = z.mean(axis=1), v.mean(axis=1)
    z = z - zm[:, None]
    v = v - vm[:, None]
    zz = np.einsum("ij,ij->i", z, z)
    zv = np.einsum("ij,ij->i", z, v)
    a = np.divide(zv, zz, out=np.zeros_like(zv), where=zz > 1e-30)
    return a, vm - a * zm


def _align(y, stream, offset, start, tol):
    """Extend an intact quartet within the predeclared 75% recall family."""
    n = len(y)
    anchor = stream[offset:offset + 4]
    (a,), (b,) = _quartet_fit(anchor[None, :], y[None, start:start + 4])
    slack = maximum_span(n) - minimum_matches(n)
    lo = max(0, offset - start - slack)
    z = stream[lo:offset - start + n + slack]
    # Allow prediction uncertainty from the four fitted anchors for retrieval
    # only. The joint certificate below never uses this expanded radius.
    eps = 64 * np.finfo(float).eps * max(1., abs(y).max())
    result = _ordered_edges(y, a * z + b, 3 * tol + eps)
    if result is None:
        return None
    obs, draws = result
    for _ in range(2):
        a, b, *_ = v1._ols_fit_fp64(z[draws], y[obs])
        refined = _ordered_edges(y, a * z + b, 1.25 * tol + eps)
        if refined is None:
            break
        obs, draws = refined
    span = draws[-1] - draws[0] + 1
    if span > maximum_span(n) or len(obs) < minimum_matches(span):
        return None
    return obs, lo + draws


def _signatures(values):
    windows = np.lib.stride_tricks.sliding_window_view(values, 4)
    centered = windows - windows.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(centered, axis=1)
    return centered / np.maximum(norms[:, None], 1e-30), norms


def _bin_masks(lo, hi):
    """Bit i marks bins intersecting observation i's retrieval interval."""
    changes = defaultdict(int)
    for i, (left, right) in enumerate(zip(lo, hi)):
        changes[left] ^= 1 << i
        changes[right + 1] ^= 1 << i
    masks = np.zeros(ANCHOR_BINS + 3, dtype=object)
    prev = bits = 0
    for pos in sorted(changes):
        masks[prev:pos] = bits
        bits ^= changes[pos]
        prev = pos
    return masks


def _extend_quartets(stream, y, tol, starts, offsets):
    """Upper-bound the initial ordered match count without requiring a fifth intact draw."""
    n = len(y)
    minimum = minimum_matches(n)
    slack = maximum_span(n) - minimum
    width = n + 2 * slack
    # Mark every bin touched by an observation interval. Ignoring order and
    # allowing observation reuse can only overcount distinct supported draws.
    radius = 3 * tol + 128 * np.finfo(float).eps * max(1., abs(y).max())
    scale = ANCHOR_BINS / (np.ptp(y) + 2 * radius)
    origin = y.min() - radius

    def bins(values):
        return np.clip((values - origin) * scale + 1, 0, ANCHOR_BINS + 2).astype(np.int32)

    left, right = bins(y - radius), bins(y + radius)
    edges = np.zeros(ANCHOR_BINS + 4, dtype=int)
    np.add.at(edges, left, 1)
    np.add.at(edges, right + 1, -1)
    supported = edges.cumsum() > 0
    masks = None
    samples = np.lib.stride_tricks.sliding_window_view(stream, 4)
    targets = np.lib.stride_tricks.sliding_window_view(y, 4)
    ordered = np.sort(y)
    draws = np.arange(width)
    for i in range(0, len(offsets), 1024):
        off, start = offsets[i:i + 1024], starts[i:i + 1024]
        a, b = _quartet_fit(samples[off], targets[start])
        # Clipping stream indices repeats boundary draws, an upper bound.
        indices = off[:, None] - start[:, None] - slack + draws
        pred = a[:, None] * stream[indices.clip(0, len(stream) - 1)] + b[:, None]
        lo = np.searchsorted(ordered, pred.min(axis=1) - radius)
        hi = np.searchsorted(ordered, pred.max(axis=1) + radius, side="right")
        valid = np.flatnonzero(hi - lo >= minimum)
        if not len(valid):
            continue
        keys = bins(pred[valid])
        count = np.count_nonzero(supported[keys], axis=1)
        for k in np.flatnonzero(count >= minimum):
            if masks is None:
                masks = _bin_masks(left, right)
            # Bit-parallel LCS over a superset of _ordered_edges' edges.
            state = 0
            for matches in masks[keys[k, supported[keys[k]]]]:
                union = state | matches
                state = union & ~(union - ((state << 1) | 1))
            if state.bit_count() >= minimum:
                j = valid[k]
                yield int(start[j]), int(off[j])


def _anchors(stream, markers, coverage):
    """Retrieve consecutive quartets in either orientation by spherical distance."""
    if not markers:
        return
    ref, _ = _signatures(stream)
    tree = cKDTree(ref, balanced_tree=False, compact_nodes=False)
    for probe, tol in markers:
        y = probe.values
        query, norms = _signatures(y)
        # Centering cannot increase the quartet's error norm (at most
        # 2*tol). Bound the sine of the angle, then convert to chord length.
        relative = tol / np.maximum(norms, 1e-30)
        radii = 2 * np.sin(.5 * np.arcsin(np.minimum(2 * relative, 1.))) + 1e-10
        usable = norms > 1e-12
        wide = radii > ANCHOR_RADIUS
        if np.any(wide & usable):
            coverage.add(probe.index)
            # For independent uniform errors in [-tol, tol], the two
            # directions perpendicular to the mean and fitted scale have
            # combined variance 2*tol²/3. Keep wide quartets whose typical
            # angular error fits the cap. A spherical cap covers r²/4 per
            # sign, so shrink the fallback radius as the stream grows.
            if len(stream) * ANCHOR_RADIUS**2 / 2 > 1:
                usable &= relative * math.sqrt(2 / 3) <= ANCHOR_RADIUS
                radii[wide] = math.sqrt(2 * ANCHOR_FALLBACK_BUDGET / len(stream))
        valid = np.flatnonzero(usable)
        if not len(valid):
            continue
        starts = np.tile(valid, 2)
        queries = np.vstack((query[valid], -query[valid]))
        matches = tree.query_ball_point(queries, np.minimum(ANCHOR_RADIUS, radii[starts]))
        counts = np.fromiter(map(len, matches), dtype=np.intp)
        if not counts.any():
            continue
        offsets = np.fromiter((k for row in matches for k in row), dtype=np.intp)
        for start, offset in _extend_quartets(stream, y, tol, np.repeat(starts, counts), offsets):
            yield _Probe(probe.index, y, "anchor", 0., start), offset


def _trim(y, z, tol):
    """Propose a subset for the exact common-cell check."""
    minimum = minimum_matches(len(y))
    keep = np.arange(len(y))
    for _ in range(5):
        a, b, *_ = v1._ols_fit_fp64(z[keep], y[keep])
        errors = np.abs(y - (a * z + b))
        good = np.flatnonzero(errors <= tol)
        if len(good) >= minimum:
            return good
        keep = np.argpartition(errors, minimum - 1)[:minimum]
    return good


def _radius(y, cells):
    return float(max(np.max(y - cells.lower), np.max(cells.upper - y)))


def _sorted_discovery(rec, stream, engine, seed):
    """One prespecified unordered offset, two orientations, no null statistic."""
    n = len(rec.values)
    if n > len(stream) or not _mask(rec).all() or v1.is_degenerate(rec.values, allow_monotonic=True):
        return
    idx = np.argsort(rec.values, kind="stable")
    cells = _cells(rec, idx)
    order = np.argsort(stream[:n], kind="stable")
    for mapping in (order, order[::-1]):
        z = stream[mapping]
        cert = affine_certificate(z, cells)
        if cert is None:
            continue
        cert.pop("predicted")
        yield dict(series_id=rec.series_id, engine=engine, seed=seed, offset=0,
                   status="discovery_only", verified_match=False, interval_certificate=cert,
                   observation_indices=idx.tolist(), draw_indices=mapping.tolist(),
                   log10_subset_penalty=math.lgamma(n + 1) / math.log(10.))


def _verify(rec, probe, engine, seed, stream, offset, trials, evidence=None):
    meta, y = rec.metadata, rec.values
    if _sorted(rec):
        return None
    n, mode = len(y), probe.mode
    mask = _mask(rec)
    obs = np.flatnonzero(mask)
    cells = _cells(rec, obs)
    tol = _radius(y[obs], cells)
    if mode == "anchor":
        match = _align(y, stream, offset, probe.start, tol)
        if match is None:
            return None
        obs, draws = match
        offset = int(draws[0])
        mode = "clipped" if len(obs) < n or draws[-1] - offset + 1 != n else "raw"
    else:
        draws = offset + obs
    origin = offset - meta.get("window_start", 0)
    if origin < 0 or len(obs) < 12:
        return None
    # Differences only retrieve candidates. Check every original ordinate,
    # including vertices outside complete triples, against a single model.
    z, target = stream[draws], y[obs]
    cells = _cells(rec, obs)
    degree = int(mode == "diff2")
    t = np.linspace(-1., 1., n)[obs]
    basis = t if degree else None
    cert = affine_certificate(z, cells, basis)
    if cert is None and mode == "baseline" and len(obs) >= 64:
        degree = 3
        basis = np.column_stack((t, t**2, t**3))
        cert = affine_certificate(z, cells, basis)
    if cert is None and mode == "raw" and mask.all() and probe.mode != "anchor":
        obs = _trim(y, z, tol)
        if len(obs) < minimum_matches(n) or len(obs) == n:
            return None
        mode = "clipped"
        draws = offset + obs
        z, target = stream[draws], y[obs]
        cells = _cells(rec, obs)
        cert = affine_certificate(z, cells)
    if cert is None:
        return None
    predicted = cert.pop("predicted")
    a, b, *trend = cert["coefficients"]
    error = target - predicted
    r = float(np.corrcoef(target - (predicted - a * z), z)[0, 1])
    if not np.isfinite(r) or abs(r) < .95:
        return None
    span = int(draws[-1] - offset + 1) if probe.mode == "anchor" else n
    penalty = map_count(n, span, len(obs))
    indices = (draws - offset).tolist()
    extra = {k: meta[k] for k in (
        "geometry_kind", "source_pdf_page", "drawing_id", "quantization_step_pt", "order",
        "axis", "panel_cluster", "shape_signature", "grid_size", "missing_indices", "window_start",
    ) if k in meta}
    extra.update(window_offset=offset, n_observed=int(mask.sum()), tolerance=tol,
                 candidate_span=span, n_missing=int(n - mask.sum()),
                 log10_subset_penalty=math.log10(penalty), interval_certificate=cert,
                 observation_indices=obs.tolist(), draw_indices=indices,
                 residuals=error.tolist(), baseline_degree=degree,
                 lower=cells.lower.tolist(), upper=cells.upper.tolist(),
                 quantization=meta.get("quantization"),
                 unmatched_observations=np.setdiff1d(np.flatnonzero(mask), obs).tolist(),
                 unmatched_draws=np.setdiff1d(np.arange(span), indices).tolist())
    if penalty.bit_length() < 2048:
        extra["subset_penalty"] = penalty
    if meta.get("drawing_ids"):
        extra["matched_drawing_ids"] = [meta["drawing_ids"][i] for i in obs]
    snippet = (f"from src.generators import generate_stream\n"
               f"z = generate_stream({engine!r}, {seed}, {len(stream)})[{offset}:]\n"
               f"fitted = {a!r} * z[{indices}] + ({b!r})")
    if trend:
        snippet += (f"\nimport numpy as np\nt = np.linspace(-1., 1., {n})[{obs.tolist()}]"
                    f"\nfitted += np.polynomial.polynomial.polyval(t, {[0., *trend]})")
    # Do not infer an observed-data null from a reference engine. Accept
    # external evidence only for a complete, unsorted, predeclared draw order.
    lp = adjusted = None
    if (evidence and not degree and mode == "raw" and len(obs) == span == n
            and meta.get("order") == "draw" and not meta.get("discovery_only")
            and not any(meta.get(key) for key in ("clipped", "correlated", "occluded"))
            and not (np.all(np.diff(y) >= 0) or np.all(np.diff(y) <= 0))):
        lp = rank_log10(target, z, cells, a)
        if lp is not None:
            adjusted = min(0., lp + math.log10(trials) + math.log10(penalty))
    supported = adjusted is not None and adjusted < -12
    extra.update(verified_match=False, coordinate_compatible=True,
                 status="statistically_supported_under_named_null" if supported else "coordinate_compatible",
                 null_status="exchangeable_draw_order" if lp is not None else "unresolved_null_assumptions",
                 null_evidence=evidence if lp is not None else None,
                 log10_p_raw=lp, log10_p_adj=adjusted,
                 p_raw=None if lp is None or lp < -323 else 10.**lp,
                 p_adj=None if adjusted is None or adjusted < -323 else 10.**adjusted)
    if meta.get("quantization_step_pt"):
        extra["residuals_in_quanta"] = (error / meta["quantization_step_pt"]).tolist()
    return v1._build_hit_record(
        rec=rec, engine=engine, seed=seed, offset=origin, transform=mode, a=a, b=b,
        decimals=rec.decimals, n_points=len(obs), n_unique=len(np.unique(target)),
        n_exact_rounded=None, n_within_1ulp=None, pearson_r=r,
        max_abs_err=abs(error).max(), rms_err=np.sqrt(np.mean(error**2)),
        log10_p_raw=0., log10_p_adj=0., n_trials=trials, snippet=snippet, extra=extra,
    )


def _screen(bank: np.ndarray, buckets: dict[int, list[_Probe]], diff: bool,
            device: torch.device, batch: int) -> Iterator[tuple[_Probe, int, int]]:
    """Share the bank spectrum and FP64 prefix sums across query batches."""
    x = torch.from_numpy(bank).to(device)
    if diff:
        x = torch.diff(x, n=2)
    x = x - x.mean(dim=1, keepdim=True)
    size = 1 << (x.shape[1] - 1).bit_length()
    spectrum = torch.fft.rfft(x.float(), n=size)
    sums = torch.nn.functional.pad(x.cumsum(1), (1, 0))
    squares = torch.nn.functional.pad(x.square().cumsum(1), (1, 0))
    for width, probes in buckets.items():
        dense = []
        for probe in probes:
            if probe.mask is None:
                dense.append(probe)
                continue
            # Three masked correlations. Neither the centered numerator nor
            # the candidate norm ever sees an interpolated ordinate.
            mask = probe.mask
            weights = torch.as_tensor(mask, device=device, dtype=x.dtype)
            q = np.zeros(width)
            q[mask] = probe.values[mask] - probe.values[mask].mean()
            q /= np.linalg.norm(q)
            count = int(mask.sum())
            valid = x.shape[1] - width + 1
            def correlate(a, b):
                return torch.fft.irfft(torch.fft.rfft(a, n=size) *
                                       torch.fft.rfft(b, n=size).conj(), n=size)[:, :valid]
            variance = correlate(x.square(), weights) - correlate(x, weights).square() / count
            score = correlate(x, torch.as_tensor(q, device=device)).abs()
            score /= variance.clamp_min(1e-24).sqrt()
            for row, offset in (score >= probe.threshold).nonzero().tolist():
                yield probe, row, offset
        probes = dense
        if not probes:
            continue
        var = squares[:, width:] - squares[:, :-width]
        var -= (sums[:, width:] - sums[:, :-width]).square() / width
        inv = var.clamp_min_(1e-24).rsqrt_().float()
        for start in range(0, len(probes), batch):
            group = probes[start:start + batch]
            q = np.stack([p.values for p in group], dtype=np.float64)
            q -= q.mean(axis=1, keepdims=True)
            q /= np.linalg.norm(q, axis=1, keepdims=True)
            kernel = torch.fft.rfft(torch.as_tensor(q, dtype=torch.float32, device=device), n=size)
            cross = torch.fft.irfft(spectrum[:, None] * kernel.conj(), n=size)
            # Circular convolution is linear on these valid (non-wrapping) offsets.
            score = cross[..., :inv.shape[1]].abs_().mul_(inv[:, None])
            thresholds = torch.tensor([p.threshold for p in group], device=device)
            for row, col, k in (score >= thresholds[:, None]).nonzero().tolist():
                yield group[col], row, k


class DeepOffsetScanner:
    """One call is one campaign. Include every input view before pruning.

    exchangeability_evidence maps unique series IDs to independent evidence
    for exchangeable observed draw order. Inferred PDF precision remains
    unsupported even with order evidence. No evidence is assumed by default.
    """

    def __init__(self, *, engines: Sequence[str] | str = "core",
                 seeds: Sequence[int] | None = None, seed_tier: str = "high_yield",
                 stream_length: int = DEFAULT_LENGTH, device: str = "auto",
                 min_effective_trials: float = 1e13, campaign: Campaign = Campaign(),
                 exchangeability_evidence: dict[str, str] | None = None) -> None:
        self.campaign = campaign
        self.exchangeability_evidence = dict(exchangeability_evidence or {})
        self.engines = generators.resolve_engines(engines)
        if seeds is None:
            seeds = DEFAULT_SEEDS if seed_tier == "high_yield" else generators.get_seed_bank(seed_tier)
        self.seeds = list(dict.fromkeys(map(int, seeds)))
        self.stream_length = int(stream_length)
        self.floor = float(min_effective_trials)
        if not self.engines or not self.seeds or not 12 <= self.stream_length <= DEFAULT_LENGTH:
            raise ValueError("Supply engines, seeds and a stream length between 12 and 2097152")
        if any(not isinstance(v, str) or not v.strip() for v in self.exchangeability_evidence.values()):
            raise ValueError("Supply an independent order-evidence reference")
        if not math.isfinite(self.floor) or self.floor < 0:
            raise ValueError("Expected a finite, nonnegative trial floor")
        self.device = v1.resolve_device(device)
        # Match v1's explicit CPU FFT fallback for MPS, which lacks FP64.
        self.fft_device = self.device if self.device.type == "cuda" else torch.device("cpu")

    @torch.inference_mode()
    def scan_series(self, series: Sequence[SeriesRecord | v1.SeriesRecord]
                    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        t0 = time.perf_counter()
        length = self.stream_length
        records = []
        for i, item in enumerate(series):
            rec = v1._record_from_manifest_obj(item, i) if isinstance(item, dict) else item
            if rec is None:
                raise ValueError(f"Invalid series at index {i}")
            records.append(rec)
        if self.exchangeability_evidence:
            ids = [r.series_id for r in records]
            if len(set(ids)) != len(ids):
                raise ValueError("Order evidence requires unique series IDs")
        streams = len(self.engines) * len(self.seeds)
        ledger = self.campaign.freeze(records, streams, length)
        trials = max(self.floor, ledger["hypotheses"])
        buckets = {False: defaultdict(list), True: defaultdict(list)}
        markers, incomplete = [], set()
        unordered = [r for r in records if _sorted(r) and r.metadata.get("geometry_kind") in MARKERS
                     and len(r.values) <= min(512, length)]
        discovery = []
        windows = excluded = 0
        for i, rec in enumerate(records):
            probes = list(_probes(i, rec, length))
            if not probes:
                excluded += 1
                continue
            for p in probes:
                diff = p.mode == "diff2"
                buckets[diff][len(p.values)].append(p)
                windows += length - 2 * diff - len(p.values) + 1
            if (rec.metadata.get("geometry_kind") in MARKERS and rec.metadata.get("order") == "draw"
                    and _mask(rec).all() and len(rec.values) <= 512):
                cells = _cells(rec, np.arange(len(rec.values)))
                markers.append((probes[0], _radius(rec.values, cells)))
        cuda = self.fft_device.type == "cuda"
        pairs = max(1, (2**26 if cuda else 2**22) // (1 << (length - 1).bit_length()))
        chunk = min(32 if cuda else 8, len(self.seeds), max(1, pairs // 2))
        best = {}
        candidates = 0
        gen_s = verify_s = anchor_s = 0.

        def priority(hit):
            return (hit["log10_p_adj"] if hit["log10_p_adj"] is not None else 0.,
                    -hit["n_points"], hit["baseline_degree"], hit["rms_err"])

        def proposals(bank):
            nonlocal anchor_s
            for diff, group in buckets.items():
                if group:
                    yield from _screen(bank, group, diff, self.fft_device,
                                       min(64, max(1, pairs // len(bank))))
            for row, stream in enumerate(bank):
                for rec in unordered:
                    discovery.extend(_sorted_discovery(rec, stream, engine, seeds[row]))
                recovered = set()
                resume = time.perf_counter()
                for p, offset in _anchors(stream, markers, incomplete):
                    if p.index in recovered:
                        continue
                    anchor_s += time.perf_counter() - resume
                    yield p, row, offset
                    resume = time.perf_counter()
                    hit = best.get(p.index)
                    if hit and hit["n_points"] == len(p.values) and hit["engine"] == engine and hit["seed"] == seeds[row]:
                        recovered.add(p.index)
                anchor_s += time.perf_counter() - resume

        for engine in self.engines if windows or unordered else ():
            for start in range(0, len(self.seeds), chunk):
                seeds = self.seeds[start:start + chunk]
                begin = time.perf_counter()
                bank = generators.generate_batch(engine, seeds, length)
                gen_s += time.perf_counter() - begin
                for p, row, offset in proposals(bank):
                    begin = time.perf_counter()
                    candidates += 1
                    seed = seeds[row]
                    rec = records[p.index]
                    hit = _verify(rec, p, engine, seed, bank[row], offset, trials,
                                  self.exchangeability_evidence.get(rec.series_id))
                    verify_s += time.perf_counter() - begin
                    if hit is None:
                        continue
                    prev = best.get(p.index)
                    if prev is None or priority(hit) < priority(prev):
                        best[p.index] = hit
                    elif all(hit.get(key) == prev.get(key) for key in (
                        "offset", "transform", "a", "b", "rms_err", "log10_p_adj",
                        "observation_indices", "draw_indices",
                    )) and (engine, seed) != (prev["engine"], prev["seed"]):
                        aliases = prev.setdefault("equivalent_engines", [])
                        alias = f"{engine}(seed={seed})"
                        if alias not in aliases:
                            aliases.append(alias)
        hits = sorted(best.values(), key=priority)
        elapsed = time.perf_counter() - t0
        return hits, dict(
            device_requested=str(self.device), fft_device=str(self.fft_device),
            engines=self.engines, seeds=self.seeds, num_engines=len(self.engines),
            num_seeds=len(self.seeds), stream_length=length, input_series=len(series),
            actual_trials=windows * streams, actual_trials_unit="FFT windows",
            effective_trials=trials, campaign_alpha=1e-12,
            thresholds=dict(stage1_p=STAGE1_P, stage1_r_cap=STAGE1_R_CAP,
                            raw="two_sided_student_t", baseline="two_sided_student_t",
                            winsorized="two_sided_student_t", diff2="quantization_adjusted_student_t",
                            diff2_floor=DIFF2_FLOOR, diff2_max_noise_fraction=DIFF2_MAX_NOISE_FRACTION,
                            fit=.95),
            inference="conditional_rank_only", independent_reproduction=False,
            stage1_candidates=candidates, verified_hits=sum(h["verified_match"] for h in hits),
            ledger=ledger, coordinate_compatible=len(hits), excluded_from_fft=excluded,
            statistically_supported=sum(h["status"] == "statistically_supported_under_named_null"
                                          for h in hits),
            sorted_discovery_only=sum(_sorted(r) for r in records),
            unordered_offsets=[0], unordered_discoveries=discovery,
            partial_views=len(markers), incomplete_candidate_search=sorted(incomplete),
            partial_search=dict(max_length=512, max_radius=ANCHOR_RADIUS,
                                oversized_quartets=("adaptive" if length * ANCHOR_RADIUS**2 / 2 > 1 else "cap"),
                                fallback_budget=ANCHOR_FALLBACK_BUDGET,
                                min_recall=.75, retrieval="consecutive_quartets"),
            timing_s=dict(total=elapsed, generator_bank=gen_s, stage2_verify=verify_s,
                          anchors=anchor_s),
            windows_per_second=windows * streams / elapsed,
        )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", "--input", "--pdf", type=Path, required=True,
                        help="PDF, PDF directory, or v1 manifest/spreadsheet")
    parser.add_argument("--out-hits", "--out", type=Path, required=True)
    parser.add_argument("--summary-out", type=Path)
    parser.add_argument("--engines", default="core", help="core, extended, all, or comma-separated engines")
    parser.add_argument("--seed-tier", default="high_yield")
    parser.add_argument("--seeds", help="Comma-separated seeds overriding the preset")
    parser.add_argument("--stream-length", type=int, default=DEFAULT_LENGTH)
    parser.add_argument("--min-effective-trials", type=float, default=1e13)
    parser.add_argument("--blindspots", type=Path)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu", "mps"], default="auto")
    args = parser.parse_args(argv)
    scanner = DeepOffsetScanner(
        engines=args.engines, seeds=list(map(int, args.seeds.split(","))) if args.seeds else None,
        seed_tier=args.seed_tier, stream_length=args.stream_length, device=args.device,
        min_effective_trials=args.min_effective_trials,
    )
    path = args.manifest
    dois, pmcids = v1.load_blindspot_sets(args.blindspots)
    records, skipped = [], 0
    if path.suffix.lower() != ".pdf":
        records, skipped = v1.load_series_from_path(path, blindspot_dois=dois, blindspot_pmcids=pmcids)
    pdfs = sorted(path.rglob("*.pdf")) if path.is_dir() else [path] if path.suffix.lower() == ".pdf" else []
    for pdf in pdfs:
        records.extend(extract_pdf(pdf))
    hits, summary = scanner.scan_series(records)
    summary.update(manifest=str(path), skipped_blindspot_series=skipped)
    args.out_hits.parent.mkdir(parents=True, exist_ok=True)
    with args.out_hits.open("w", encoding="utf-8") as out:
        for hit in hits:
            out.write(json.dumps(hit, allow_nan=False) + "\n")
    if args.summary_out:
        args.summary_out.parent.mkdir(parents=True, exist_ok=True)
        args.summary_out.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"[deep_offset_gpu] device={scanner.fft_device} series={len(records)} hits={len(hits)} "
          f"windows/s={summary['windows_per_second']:.0f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
