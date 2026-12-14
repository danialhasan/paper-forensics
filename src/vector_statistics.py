"""Pre-search allocation and conditional rank bounds for fixed-order coordinates."""
from dataclasses import asdict, dataclass
import math
import numpy as np


def minimum_matches(n):
    return max(12, (3 * n + 3) // 4)


def maximum_span(n):
    return 4 * n // 3


@dataclass(frozen=True)
class Campaign:
    """External factors cover alternatives outside the supplied input views.

    Each input view counts even if constant, sorted, or too long to probe.
    Set extraction_choices to cover unmaterialized regroupings/objects, and
    quantizers and routes to the full menu, including earlier campaign runs.
    """
    extraction_choices: int = 1
    quantizers: int = 1
    layouts: int = 1
    routes: int = 1

    def __post_init__(self):
        if any(type(x) is not int or x <= 0 for x in asdict(self).values()):
            raise ValueError("Campaign factors must be positive integers")

    def freeze(self, records, streams, length):
        # Count model/window/length/k tuples, reserving even infeasible
        # combinations. Adaptive anchor search is covered by the full map
        # charge. Both signs are already included in the rank bound.
        raw = differenced = baseline = partial = 0
        for rec in records:
            m = len(rec.values)
            marker = rec.metadata.get("geometry_kind") in ("scatter", "glyph")
            # Curve gaps can be arbitrarily located. Reserve every k>=12
            # for all curve models, including both possible adaptive ends.
            sizes = max(0, m - 11)
            if marker:
                raw += max(0, m - minimum_matches(m) + 1)
                partial += ((maximum_span(m) - minimum_matches(m) + 1)
                            * (m - minimum_matches(m) + 1))
            else:
                raw += sizes
                differenced += sizes  # original-coordinate affine + linear trend
                # Both adaptive ends are reserved even when no peak is found.
                # Each has a flat and a fixed cubic residual-signal model.
                baseline += 2 * 2 * sizes
        branches = dict(raw=raw, diff2=differenced, baseline=baseline, partial=partial)
        factors = dict(**asdict(self), streams=streams, offsets=length,
                       model_window_length_k=sum(branches.values()))
        return dict(input_views=len(records), branches=branches, factors=factors,
                    map_factors={"ordered": "C(m,k)*C(n,k)", "unordered": "C(m,k)*C(n,k)*k!",
                                 "unordered_promotion": False},
                    hypotheses=math.prod(factors.values()))


def map_count(m, n, k, unordered=False):
    count = math.comb(m, k) * math.comb(n, k)
    return count * math.factorial(k) if unordered else count


def rank_log10(y, z, cells, scale):
    """Two-sided conditional bound for a fixed ordered map, resolved ranks only."""
    order = np.argsort(z if scale > 0 else -z)
    if (not cells.verified or len(np.unique(z)) != len(z)
            or np.any(np.diff(y[order]) <= 0)
            or np.any(cells.upper[order[:-1]] >= cells.lower[order[1:]])):
        return None
    return min(0., (math.log(2.) - math.lgamma(len(y) + 1)) / math.log(10.))
