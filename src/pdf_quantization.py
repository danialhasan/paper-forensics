"""Fixed page-coordinate cells and common FP64 affine witnesses.

A feasible closed interval is weaker than deterministic quantizer replay.
An estimated lattice is a discovery hypothesis, never an exporter guarantee.
"""
from dataclasses import dataclass
import numpy as np
from scipy.optimize import linprog


def transform_radius(matrix, radii, error=0.):
    """Propagate local half-widths through one affine linear part, including shear."""
    a, r, e = (np.asarray(x, dtype=float) for x in (matrix, radii, error))
    if a.shape != (2, 2) or r.shape[-1:] != (2,) or (r < 0).any() or (e < 0).any():
        raise ValueError("Invalid transform or uncertainty")
    result = r @ np.abs(a).T + e
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite uncertainty")
    return result


@dataclass(frozen=True)
class Cells:
    lower: np.ndarray
    upper: np.ndarray
    verified: bool = False


def coordinate_cells(values, step=0., *, rule="nearest", phase=None,
                     parser_error=0., transform_error=0., verified=False):
    """Use page units. A specified phase must explain *every* observed token."""
    y = np.asarray(values, dtype=float)
    q = float(step)
    if y.ndim != 1 or not np.isfinite(y).all() or not np.isfinite(q) or q < 0:
        raise ValueError("Invalid coordinates or quantum")
    eps = np.zeros_like(y)
    for error in (parser_error, transform_error):
        e = np.asarray(error, dtype=float)
        if not np.isfinite(e).all() or (e < 0).any():
            raise ValueError("Invalid error bound")
        eps += e
    if phase is not None:
        if not q or not np.isfinite(phase):
            raise ValueError("Invalid phase")
        center = phase + q * np.rint((y - phase) / q)
        if np.any(abs(center - y) > eps + 4 * np.spacing(np.maximum(1., abs(y)))):
            raise ValueError("Off-lattice coordinate")
    else:
        center = y
    if rule == "nearest":
        lo, hi = center - q / 2, center + q / 2
    elif rule == "floor":
        lo, hi = center, center + q
    elif rule == "truncate":
        zero = 0. if phase is None else phase
        lo, hi = center - q * (center <= zero), center + q * (center >= zero)
    elif rule == "unknown":
        lo, hi = center - q, center + q
    else:
        raise ValueError("Unknown rounding rule")
    return Cells(lo - eps, hi + eps, bool(verified and rule != "unknown"
                                         and (q == 0 or phase is not None)))


def affine_certificate(z, cells, basis=None):
    """Find one common scale and baseline inside all closed cells.

    Minimize the largest signed violation on each scale branch. Re-evaluate
    the returned witness independently, without trusting solver tolerances.
    Basis columns are fixed before search and exclude the intercept.
    """
    z = np.asarray(z, dtype=float)
    lo, hi = np.asarray(cells.lower), np.asarray(cells.upper)
    if z.ndim != 1 or z.shape != lo.shape or z.shape != hi.shape or np.any(lo > hi):
        raise ValueError("Inconsistent coordinate cells")
    design = np.column_stack((z, np.ones(len(z))))
    if basis is not None:
        design = np.column_stack((design, basis))
    if not all(np.isfinite(x).all() for x in (design, lo, hi)):
        raise ValueError("Nonfinite input")
    n, p = design.shape
    if n <= p or np.linalg.matrix_rank(design) < p:
        return None
    mid = (lo + hi) / 2
    nuisance = design[:, 1:]
    detrended = mid - nuisance @ np.linalg.lstsq(nuisance, mid, rcond=None)[0]
    span = np.ptp(detrended) - np.max(hi - lo)
    if span <= 0:
        return None
    # Necessary rejection only. A least-squares solution can never certify
    # any candidate. Leave a numerical margin and solve close calls by LP.
    least = np.linalg.lstsq(design, mid, rcond=None)[0]
    uncertainty = np.linalg.norm((hi - lo) / 2)
    guard = 1e-10 * (np.linalg.norm(mid) + np.linalg.norm(abs(design) @ abs(least)))
    if np.linalg.norm(mid - design @ least) > uncertainty + guard:
        return None
    minimum = .5 * span / np.ptp(z)
    constraints = np.column_stack((np.vstack((design, -design)), -np.ones(2 * n)))
    # Center coordinates to keep narrow cells resolvable even on large pages.
    shift = float(mid.mean())
    rhs = np.r_[hi - shift, shift - lo]
    for sign in (1, -1):
        bound = (minimum, None) if sign > 0 else (None, -minimum)
        fit = linprog(np.r_[np.zeros(p), 1.], constraints, rhs,
                      bounds=[bound] + [(None, None)] * p, method="highs",
                      options={"primal_feasibility_tolerance": 1e-10,
                               "dual_feasibility_tolerance": 1e-10})
        if not fit.success:
            continue
        coeff = fit.x[:-1].copy()
        coeff[1] += shift
        predicted = design @ coeff
        violation = np.maximum(lo - predicted, predicted - hi)
        # Forward error bound for a length-p dot product and subtraction.
        rounding = (2 * p + 2) * np.finfo(float).eps * (
            abs(design) @ abs(coeff) + np.maximum(abs(lo), abs(hi)))
        if sign * coeff[0] >= minimum and np.all(violation <= rounding):
            return dict(coefficients=coeff.tolist(), minimum_abs_scale=float(minimum),
                        max_interval_violation=float(max(0., violation.max())),
                        max_fp64_error=float(rounding.max()), verified_cells=cells.verified,
                        quantizer_replayed=False, predicted=predicted)
    return None
