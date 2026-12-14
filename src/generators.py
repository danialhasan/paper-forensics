#!/usr/bin/env python3
"""Bit-exact PRNG stream generator bank with optional self-compiled C acceleration.

Produces deterministic FP64 NumPy arrays of length L for major scientific PRNGs:
- NumPy legacy MT19937 (`numpy_mt19937_randn`, `numpy_mt19937_rand`)
- NumPy modern PCG64 (`numpy_pcg64_normal`, `numpy_pcg64_uniform`)
- NumPy Generator(MT19937) Ziggurat (`numpy_gen_mt19937_normal`)
- MATLAB mt19937ar + 256-layer 53-bit Ziggurat (`matlab_mt19937_randn`, `matlab_mt19937_rand`)
- R Mersenne-Twister + 69069 LCG seeding + Wichura AS241 inversion (`r_mt19937_rnorm`, `r_mt19937_runif`)
- Python stdlib random.Random (`python_random_gauss`, `python_random_random`, `python_random_normalvariate`)
- PyTorch CPU MT19937 (`torch_cpu_randn`, `torch_cpu_rand`, `torch_cpu_randn_f64`, `torch_cpu_rand_f64`, `torch_cpu_randn_scalar`)
- Java java.util.Random 48-bit LCG (`java_random_gaussian`, `java_random_double`)

The embedded C kernel compiles once to `<tempdir>/prng_forensics_native_<arch>_<hash>.so` via `gcc -O3 -shared -fPIC`
(on macOS and Linux Colab) and automatically falls back to pure Python/SciPy if no C compiler is available.
"""

from __future__ import annotations

import ctypes
import hashlib
import math
import os
import platform
import random
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Callable, Iterable, Sequence

import numpy as np

try:
    import torch as _torch
except Exception:  # pragma: no cover - optional if torch not installed
    _torch = None


# ---------------------------------------------------------------------------
# Embedded bit-exact C kernels (MATLAB, R, Python random, Java Random)
# ---------------------------------------------------------------------------

_C_SOURCE = r"""
#include <stdint.h>
#include <stddef.h>
#include <math.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

/* =========================================================================
 * Standard MT19937 (Matsumoto & Nishimura 2002)
 * ========================================================================= */
#define MT_N 624
#define MT_M 397
#define MT_MATRIX_A 0x9908b0dfU
#define MT_UPPER_MASK 0x80000000U
#define MT_LOWER_MASK 0x7fffffffU

typedef struct {
    uint32_t mt[MT_N];
    int mti;
} mt_state_t;

static void mt_init_genrand(mt_state_t *st, uint32_t s) {
    st->mt[0] = s;
    for (int i = 1; i < MT_N; i++) {
        st->mt[i] = (1812433253U * (st->mt[i - 1] ^ (st->mt[i - 1] >> 30)) + (uint32_t)i);
    }
    st->mti = MT_N;
}

static void mt_init_by_array(mt_state_t *st, const uint32_t *init_key, int key_length) {
    mt_init_genrand(st, 19650218U);
    int i = 1, j = 0;
    int k = (MT_N > key_length) ? MT_N : key_length;
    for (; k; k--) {
        st->mt[i] = (st->mt[i] ^ ((st->mt[i - 1] ^ (st->mt[i - 1] >> 30)) * 1664525U))
                  + init_key[j] + (uint32_t)j;
        i++; j++;
        if (i >= MT_N) { st->mt[0] = st->mt[MT_N - 1]; i = 1; }
        if (j >= key_length) j = 0;
    }
    for (k = MT_N - 1; k; k--) {
        st->mt[i] = (st->mt[i] ^ ((st->mt[i - 1] ^ (st->mt[i - 1] >> 30)) * 1566083941U))
                  - (uint32_t)i;
        i++;
        if (i >= MT_N) { st->mt[0] = st->mt[MT_N - 1]; i = 1; }
    }
    st->mt[0] = 0x80000000U;
}

static inline uint32_t mt_u32(mt_state_t *st) {
    uint32_t y;
    static const uint32_t mag01[2] = {0x0U, MT_MATRIX_A};
    if (st->mti >= MT_N) {
        int kk;
        for (kk = 0; kk < MT_N - MT_M; kk++) {
            y = (st->mt[kk] & MT_UPPER_MASK) | (st->mt[kk + 1] & MT_LOWER_MASK);
            st->mt[kk] = st->mt[kk + MT_M] ^ (y >> 1) ^ mag01[y & 0x1U];
        }
        for (; kk < MT_N - 1; kk++) {
            y = (st->mt[kk] & MT_UPPER_MASK) | (st->mt[kk + 1] & MT_LOWER_MASK);
            st->mt[kk] = st->mt[kk + (MT_M - MT_N)] ^ (y >> 1) ^ mag01[y & 0x1U];
        }
        y = (st->mt[MT_N - 1] & MT_UPPER_MASK) | (st->mt[0] & MT_LOWER_MASK);
        st->mt[MT_N - 1] = st->mt[MT_M - 1] ^ (y >> 1) ^ mag01[y & 0x1U];
        st->mti = 0;
    }
    y = st->mt[st->mti++];
    y ^= (y >> 11);
    y ^= (y << 7) & 0x9d2c5680U;
    y ^= (y << 15) & 0xefc60000U;
    y ^= (y >> 18);
    return y;
}

static inline double mt_res53(mt_state_t *st) {
    uint32_t a = mt_u32(st) >> 5;
    uint32_t b = mt_u32(st) >> 6;
    return ((double)a * 67108864.0 + (double)b) * (1.0 / 9007199254740992.0);
}

/* =========================================================================
 * MATLAB mt19937ar rand() & 256-layer 53-bit Ziggurat randn()
 * ========================================================================= */
static int zig_ready = 0;
static double zig_R = 0.0;
static double zig_V = 0.0;
static double zig_x[257];
static double zig_f[257];

static void matlab_zig_init(void) {
    if (zig_ready) return;
    double lo = 3.65415, hi = 3.65416;
    const double sqrt_pi_2 = sqrt(M_PI * 0.5);
    const double inv_sqrt2 = 1.0 / sqrt(2.0);
    for (int iter = 0; iter < 100; iter++) {
        double rm = 0.5 * (lo + hi);
        double vm = rm * exp(-0.5 * rm * rm) + sqrt_pi_2 * erfc(rm * inv_sqrt2);
        double x = rm;
        int ok = 1;
        for (int i = 254; i >= 1; i--) {
            double y = exp(-0.5 * x * x) + vm / x;
            if (y >= 1.0) { ok = 0; break; }
            x = sqrt(-2.0 * log(y));
        }
        if (!ok || (exp(-0.5 * x * x) + vm / x) > 1.0) {
            lo = rm;
        } else {
            hi = rm;
        }
    }
    zig_R = 0.5 * (lo + hi);
    zig_V = zig_R * exp(-0.5 * zig_R * zig_R) + sqrt_pi_2 * erfc(zig_R * inv_sqrt2);
    zig_x[0] = 0.0;
    zig_x[255] = zig_R;
    zig_x[256] = zig_V / exp(-0.5 * zig_R * zig_R);
    double dn = zig_R;
    for (int i = 254; i >= 1; i--) {
        dn = sqrt(-2.0 * log(zig_V / dn + exp(-0.5 * dn * dn)));
        zig_x[i] = dn;
    }
    for (int i = 0; i <= 255; i++) {
        zig_f[i] = exp(-0.5 * zig_x[i] * zig_x[i]);
    }
    zig_f[256] = 0.0;
    zig_ready = 1;
}

void gen_matlab_mt19937_rand_batch(const uint64_t *seeds, int n_seeds, int length, double *out) {
    mt_state_t st;
    for (int s = 0; s < n_seeds; s++) {
        uint32_t sd = (uint32_t)(seeds[s] & 0xffffffffULL);
        if (sd == 0U) sd = 5489U;
        mt_init_genrand(&st, sd);
        double *row = out + (size_t)s * (size_t)length;
        for (int k = 0; k < length; k++) {
            row[k] = mt_res53(&st);
        }
    }
}

void gen_matlab_mt19937_randn_batch(const uint64_t *seeds, int n_seeds, int length, double *out) {
    matlab_zig_init();
    mt_state_t st;
    const double inv_2p52 = 1.0 / 4503599627370496.0;
    const int64_t half_53 = (1LL << 52);
    for (int s = 0; s < n_seeds; s++) {
        uint32_t sd = (uint32_t)(seeds[s] & 0xffffffffULL);
        if (sd == 0U) sd = 5489U;
        mt_init_genrand(&st, sd);
        double *row = out + (size_t)s * (size_t)length;
        for (int k = 0; k < length; k++) {
            for (;;) {
                uint32_t ua = mt_u32(&st);
                uint32_t ub = mt_u32(&st);
                uint32_t idx = ub >> 24;
                uint64_t u53 = (((uint64_t)(ua >> 3)) << 24) | (uint64_t)(ub & 0x00ffffffU);
                double sc = (double)((int64_t)u53 - half_53) * inv_2p52;
                double z = sc * zig_x[idx + 1];
                if (fabs(z) < zig_x[idx]) {
                    row[k] = z;
                    break;
                }
                if (idx == 255U) {
                    for (;;) {
                        double u1 = mt_res53(&st);
                        double u2 = mt_res53(&st);
                        if (u1 <= 0.0) u1 = 1e-300;
                        if (u2 <= 0.0) u2 = 1e-300;
                        double xx = -log(u1) / zig_R;
                        double yy = -log(u2);
                        if (yy + yy >= xx * xx) {
                            row[k] = (sc >= 0.0) ? (zig_R + xx) : -(zig_R + xx);
                            break;
                        }
                    }
                    break;
                } else {
                    double uw = mt_res53(&st);
                    if (zig_f[idx + 1] + uw * (zig_f[idx] - zig_f[idx + 1]) < exp(-0.5 * z * z)) {
                        row[k] = z;
                        break;
                    }
                }
            }
        }
    }
}

/* =========================================================================
 * R Mersenne-Twister + 69069 LCG Seeding + Wichura AS241 qnorm5
 * ========================================================================= */
static void r_mt_init(mt_state_t *st, uint32_t seed) {
    for (int j = 0; j < 50; j++) {
        seed = 69069U * seed + 1U;
    }
    /* i_seed[0] consumed before mt[0..623], then FixupSeeds sets mti=624 */
    seed = 69069U * seed + 1U;
    for (int j = 0; j < MT_N; j++) {
        seed = 69069U * seed + 1U;
        st->mt[j] = seed;
    }
    st->mti = MT_N;
}

static inline double r_unif_rand(mt_state_t *st) {
    const double i2_32m1 = 2.328306437080797e-10;
    uint32_t y = mt_u32(st);
    double x = (double)y * 2.3283064365386963e-10;
    if (x <= 0.0) return 0.5 * i2_32m1;
    if ((1.0 - x) <= 0.0) return 1.0 - 0.5 * i2_32m1;
    return x;
}

/* Wichura AS241 (1988) standard normal quantile (lower_tail=1, log_p=0) */
static inline double r_qnorm_std(double p) {
    double q = p - 0.5;
    double r, val;
    if (fabs(q) <= 0.425) {
        r = 0.180625 - q * q;
        val = q * (((((((r * 2509.0809287301226727 +
                         33430.575583588128105) * r + 67265.770927008700853) * r +
                       45921.953931549871457) * r + 13731.693765509461125) * r +
                     1971.5909503065514427) * r + 133.14166789178437745) * r +
                   3.387132872796366608)
            / (((((((r * 5226.495278852854561 +
                     28729.085735721942674) * r + 39307.89580009271061) * r +
                   21213.794301586595867) * r + 5394.1960214247511077) * r +
                 687.1870074920579083) * r + 42.313330701600911252) * r + 1.0);
        return val;
    } else {
        double pp = (q > 0.0) ? (1.0 - p) : p;
        r = sqrt(-log(pp));
        if (r <= 5.0) {
            r += -1.6;
            val = (((((((r * 7.7454501427834140764e-4 +
                         0.0227238449892691845833) * r + 0.24178072517745061177) * r +
                       1.27045825245236838258) * r + 3.64784832476320460504) * r +
                     5.7694972214606914055) * r + 4.6303378461565452959) * r +
                   1.42343711074968357734)
                / (((((((r * 1.05075007164441684324e-9 +
                         5.475938084995344946e-4) * r + 0.0151986665636164571966) * r +
                       0.14810397642748007459) * r + 0.68976733498510000455) * r +
                     1.6763848301838038494) * r + 2.05319162663775882187) * r + 1.0);
        } else {
            r += -5.0;
            val = (((((((r * 2.01033439929228813265e-7 +
                         2.71155556874348757815e-5) * r + 0.0012426609473880784386) * r +
                       0.026532189526576123093) * r + 0.29656057182850489123) * r +
                     1.7848265399172913358) * r + 5.4637849111641143699) * r +
                   6.6579046435011037772)
                / (((((((r * 2.04426310338993978564e-15 +
                         1.4215117583164458887e-7) * r + 1.8463183175100546818e-5) * r +
                       7.868691311456132591e-4) * r + 0.0148753612908506148525) * r +
                     0.13692988092273580531) * r + 0.59983220655588793769) * r + 1.0);
        }
        return (q < 0.0) ? -val : val;
    }
}

void gen_r_mt19937_runif_batch(const uint64_t *seeds, int n_seeds, int length, double *out) {
    mt_state_t st;
    for (int s = 0; s < n_seeds; s++) {
        r_mt_init(&st, (uint32_t)(seeds[s] & 0xffffffffULL));
        double *row = out + (size_t)s * (size_t)length;
        for (int k = 0; k < length; k++) {
            row[k] = r_unif_rand(&st);
        }
    }
}

void gen_r_mt19937_rnorm_batch(const uint64_t *seeds, int n_seeds, int length, double *out) {
    mt_state_t st;
    const double BIG = 134217728.0; /* 2^27 */
    for (int s = 0; s < n_seeds; s++) {
        r_mt_init(&st, (uint32_t)(seeds[s] & 0xffffffffULL));
        double *row = out + (size_t)s * (size_t)length;
        for (int k = 0; k < length; k++) {
            double u1 = r_unif_rand(&st);
            u1 = (double)((int)(BIG * u1)) + r_unif_rand(&st);
            row[k] = r_qnorm_std(u1 / BIG);
        }
    }
}

/* =========================================================================
 * Python stdlib random.Random(int_seed)
 * ========================================================================= */
static void py_mt_init_u64(mt_state_t *st, uint64_t seed) {
    uint32_t key[2];
    int klen;
    if (seed <= 0xffffffffULL) {
        key[0] = (uint32_t)seed;
        klen = 1;
    } else {
        key[0] = (uint32_t)(seed & 0xffffffffULL);
        key[1] = (uint32_t)(seed >> 32);
        klen = 2;
    }
    mt_init_by_array(st, key, klen);
}

void gen_python_random_random_batch(const uint64_t *seeds, int n_seeds, int length, double *out) {
    mt_state_t st;
    for (int s = 0; s < n_seeds; s++) {
        py_mt_init_u64(&st, seeds[s]);
        double *row = out + (size_t)s * (size_t)length;
        for (int k = 0; k < length; k++) {
            row[k] = mt_res53(&st);
        }
    }
}

void gen_python_random_gauss_batch(const uint64_t *seeds, int n_seeds, int length, double *out) {
    mt_state_t st;
    const double twopi = 2.0 * M_PI;
    for (int s = 0; s < n_seeds; s++) {
        py_mt_init_u64(&st, seeds[s]);
        double *row = out + (size_t)s * (size_t)length;
        int has_next = 0;
        double g_next = 0.0;
        for (int k = 0; k < length; k++) {
            if (has_next) {
                row[k] = g_next;
                has_next = 0;
            } else {
                double x2pi = mt_res53(&st) * twopi;
                double g2rad = sqrt(-2.0 * log(1.0 - mt_res53(&st)));
                row[k] = cos(x2pi) * g2rad;
                g_next = sin(x2pi) * g2rad;
                has_next = 1;
            }
        }
    }
}

void gen_python_random_normalvariate_batch(const uint64_t *seeds, int n_seeds, int length, double *out) {
    mt_state_t st;
    const double nv_magic = 4.0 * exp(-0.5) / sqrt(2.0);
    for (int s = 0; s < n_seeds; s++) {
        py_mt_init_u64(&st, seeds[s]);
        double *row = out + (size_t)s * (size_t)length;
        for (int k = 0; k < length; k++) {
            for (;;) {
                double u1 = mt_res53(&st);
                double u2 = 1.0 - mt_res53(&st);
                double z = nv_magic * (u1 - 0.5) / u2;
                double zz = z * z / 4.0;
                if (zz <= -log(u2)) {
                    row[k] = z;
                    break;
                }
            }
        }
    }
}

/* =========================================================================
 * Java java.util.Random(long seed) 48-bit LCG
 * ========================================================================= */
static inline uint32_t java_next(uint64_t *state, int bits) {
    *state = ((*state) * 0x5DEECE66DULL + 0xBULL) & ((1ULL << 48) - 1ULL);
    return (uint32_t)((*state) >> (48 - bits));
}

static inline double java_next_double(uint64_t *state) {
    uint64_t hi = (uint64_t)java_next(state, 26);
    uint64_t lo = (uint64_t)java_next(state, 27);
    return (double)((hi << 27) + lo) * (1.0 / 9007199254740992.0);
}

void gen_java_random_double_batch(const uint64_t *seeds, int n_seeds, int length, double *out) {
    for (int s = 0; s < n_seeds; s++) {
        uint64_t st = (seeds[s] ^ 0x5DEECE66DULL) & ((1ULL << 48) - 1ULL);
        double *row = out + (size_t)s * (size_t)length;
        for (int k = 0; k < length; k++) {
            row[k] = java_next_double(&st);
        }
    }
}

void gen_java_random_gaussian_batch(const uint64_t *seeds, int n_seeds, int length, double *out) {
    for (int s = 0; s < n_seeds; s++) {
        uint64_t st = (seeds[s] ^ 0x5DEECE66DULL) & ((1ULL << 48) - 1ULL);
        double *row = out + (size_t)s * (size_t)length;
        int has_next = 0;
        double g_next = 0.0;
        for (int k = 0; k < length; k++) {
            if (has_next) {
                row[k] = g_next;
                has_next = 0;
            } else {
                double v1, v2, sq;
                do {
                    v1 = 2.0 * java_next_double(&st) - 1.0;
                    v2 = 2.0 * java_next_double(&st) - 1.0;
                    sq = v1 * v1 + v2 * v2;
                } while (sq >= 1.0 || sq == 0.0);
                double mult = sqrt(-2.0 * log(sq) / sq);
                row[k] = v1 * mult;
                g_next = v2 * mult;
                has_next = 1;
            }
        }
    }
}
"""


_NATIVE_LIB: ctypes.CDLL | None = None
_NATIVE_TRIED = False


def _load_native_lib() -> ctypes.CDLL | None:
    """Compile and load the embedded C PRNG kernel (cached in tempfile.gettempdir())."""
    global _NATIVE_LIB, _NATIVE_TRIED
    if _NATIVE_TRIED:
        return _NATIVE_LIB
    _NATIVE_TRIED = True

    cc = shutil.which("gcc") or shutil.which("clang") or shutil.which("cc")
    if not cc:
        return None

    digest = hashlib.sha256(_C_SOURCE.encode("utf-8")).hexdigest()[:12]
    arch = f"{platform.system().lower()}_{platform.machine().lower()}"
    so_path = Path(tempfile.gettempdir()) / f"prng_forensics_native_{arch}_{digest}.so"

    if not so_path.exists():
        c_tmp = Path(tempfile.gettempdir()) / f"prng_forensics_native_{os.getpid()}_{digest}.c"
        so_tmp = Path(tempfile.gettempdir()) / f"prng_forensics_native_{os.getpid()}_{digest}.so"
        try:
            c_tmp.write_text(_C_SOURCE, encoding="utf-8")
            cmd = [cc, "-O3", "-shared", "-fPIC", str(c_tmp), "-lm", "-o", str(so_tmp)]
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
            if res.returncode != 0:
                return None
            os.replace(so_tmp, so_path)
        except Exception:
            return None
        finally:
            for p in (c_tmp, so_tmp):
                try:
                    if p.exists():
                        p.unlink()
                except OSError:
                    pass

    try:
        lib = ctypes.CDLL(str(so_path))
        argtypes = [
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_double),
        ]
        for fn_name in (
            "gen_matlab_mt19937_rand_batch",
            "gen_matlab_mt19937_randn_batch",
            "gen_r_mt19937_runif_batch",
            "gen_r_mt19937_rnorm_batch",
            "gen_python_random_random_batch",
            "gen_python_random_gauss_batch",
            "gen_python_random_normalvariate_batch",
            "gen_java_random_double_batch",
            "gen_java_random_gaussian_batch",
        ):
            fn = getattr(lib, fn_name)
            fn.argtypes = argtypes
            fn.restype = None
        _NATIVE_LIB = lib
    except Exception:
        _NATIVE_LIB = None
    return _NATIVE_LIB


def _run_c_batch(fn_name: str, seeds: Sequence[int], length: int) -> np.ndarray | None:
    lib = _load_native_lib()
    if lib is None:
        return None
    seed_arr = np.ascontiguousarray([int(s) & 0xFFFFFFFFFFFFFFFF for s in seeds], dtype=np.uint64)
    out = np.empty((len(seed_arr), int(length)), dtype=np.float64)
    if len(seed_arr) == 0 or length <= 0:
        return out
    fn = getattr(lib, fn_name)
    fn(
        seed_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        ctypes.c_int(len(seed_arr)),
        ctypes.c_int(int(length)),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    return out


# ---------------------------------------------------------------------------
# Pure-Python reference fallbacks (used only if no C compiler is present)
# ---------------------------------------------------------------------------

_PY_ZIG_CACHE: tuple[float, list[float], list[float]] | None = None


def _py_matlab_zig_tables() -> tuple[float, list[float], list[float]]:
    global _PY_ZIG_CACHE
    if _PY_ZIG_CACHE is not None:
        return _PY_ZIG_CACHE
    lo, hi = 3.65415, 3.65416
    sqrt_pi_2 = math.sqrt(math.pi * 0.5)
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    for _ in range(100):
        rm = 0.5 * (lo + hi)
        vm = rm * math.exp(-0.5 * rm * rm) + sqrt_pi_2 * math.erfc(rm * inv_sqrt2)
        x = rm
        ok = True
        for _i in range(254, 0, -1):
            y = math.exp(-0.5 * x * x) + vm / x
            if y >= 1.0:
                ok = False
                break
            x = math.sqrt(-2.0 * math.log(y))
        if not ok or math.exp(-0.5 * x * x) + vm / x > 1.0:
            lo = rm
        else:
            hi = rm
    r_val = 0.5 * (lo + hi)
    v_val = r_val * math.exp(-0.5 * r_val * r_val) + sqrt_pi_2 * math.erfc(r_val * inv_sqrt2)
    x_tab = [0.0] * 257
    x_tab[255] = r_val
    x_tab[256] = v_val / math.exp(-0.5 * r_val * r_val)
    dn = r_val
    for i in range(254, 0, -1):
        dn = math.sqrt(-2.0 * math.log(v_val / dn + math.exp(-0.5 * dn * dn)))
        x_tab[i] = dn
    f_tab = [math.exp(-0.5 * xv * xv) for xv in x_tab]
    f_tab[256] = 0.0
    _PY_ZIG_CACHE = (r_val, x_tab, f_tab)
    return _PY_ZIG_CACHE


def _py_matlab_mt19937_randn(seed: int, length: int) -> np.ndarray:
    r_val, x_tab, f_tab = _py_matlab_zig_tables()
    mt_seed = 5489 if (int(seed) & 0xFFFFFFFF) == 0 else (int(seed) & 0xFFFFFFFF)
    rs = np.random.RandomState(mt_seed)
    chunk_size = max(4 * length, 256)
    buf = rs.randint(0, 2**32, size=chunk_size, dtype=np.uint64)
    pos = 0

    def next_u32() -> int:
        nonlocal buf, pos
        if pos >= len(buf):
            buf = rs.randint(0, 2**32, size=chunk_size, dtype=np.uint64)
            pos = 0
        v = int(buf[pos])
        pos += 1
        return v

    def next_unif() -> float:
        a = next_u32() >> 5
        b = next_u32() >> 6
        return (a * 67108864.0 + b) / 9007199254740992.0

    out = np.empty(length, dtype=np.float64)
    half_53 = 1 << 52
    inv_2p52 = 1.0 / 4503599627370496.0
    for k in range(length):
        while True:
            ua = next_u32()
            ub = next_u32()
            idx = ub >> 24
            u53 = ((ua >> 3) << 24) | (ub & 0xFFFFFF)
            sc = (u53 - half_53) * inv_2p52
            z = sc * x_tab[idx + 1]
            if abs(z) < x_tab[idx]:
                out[k] = z
                break
            if idx == 255:
                while True:
                    u1 = max(next_unif(), 1e-300)
                    u2 = max(next_unif(), 1e-300)
                    xx = -math.log(u1) / r_val
                    yy = -math.log(u2)
                    if yy + yy >= xx * xx:
                        out[k] = (r_val + xx) if sc >= 0.0 else -(r_val + xx)
                        break
                break
            else:
                if f_tab[idx + 1] + next_unif() * (f_tab[idx] - f_tab[idx + 1]) < math.exp(-0.5 * z * z):
                    out[k] = z
                    break
    return out


def _py_r_mt_stream(seed: int, length: int, normal: bool) -> np.ndarray:
    s = int(seed) & 0xFFFFFFFF
    for _ in range(50):
        s = (69069 * s + 1) & 0xFFFFFFFF
    s = (69069 * s + 1) & 0xFFFFFFFF  # i_seed[0]
    mt = [0] * 624
    for j in range(624):
        s = (69069 * s + 1) & 0xFFFFFFFF
        mt[j] = s
    mti = 624
    upper, lower, matrix_a = 0x80000000, 0x7FFFFFFF, 0x9908B0DF
    i2_32m1 = 2.328306437080797e-10

    def unif_rand() -> float:
        nonlocal mti
        if mti >= 624:
            for kk in range(227):
                y = (mt[kk] & upper) | (mt[kk + 1] & lower)
                mt[kk] = mt[kk + 397] ^ (y >> 1) ^ (matrix_a if (y & 1) else 0)
            for kk in range(227, 623):
                y = (mt[kk] & upper) | (mt[kk + 1] & lower)
                mt[kk] = mt[kk - 227] ^ (y >> 1) ^ (matrix_a if (y & 1) else 0)
            y = (mt[623] & upper) | (mt[0] & lower)
            mt[623] = mt[396] ^ (y >> 1) ^ (matrix_a if (y & 1) else 0)
            mti = 0
        y = mt[mti]
        mti += 1
        y ^= (y >> 11)
        y ^= (y << 7) & 0x9D2C5680
        y ^= (y << 15) & 0xEFC60000
        y ^= (y >> 18)
        x = y * 2.3283064365386963e-10
        if x <= 0.0:
            return 0.5 * i2_32m1
        if 1.0 - x <= 0.0:
            return 1.0 - 0.5 * i2_32m1
        return x

    if not normal:
        return np.array([unif_rand() for _ in range(length)], dtype=np.float64)

    from scipy.special import ndtri

    big = 134217728.0
    ps = np.empty(length, dtype=np.float64)
    for k in range(length):
        u1 = unif_rand()
        ps[k] = (int(big * u1) + unif_rand()) / big
    return np.asarray(ndtri(ps), dtype=np.float64)


# ---------------------------------------------------------------------------
# Individual Engine Functions (all return deterministic 1D FP64 np.ndarray)
# ---------------------------------------------------------------------------

def numpy_mt19937_randn(seed: int, length: int = 4096) -> np.ndarray:
    return np.random.RandomState(int(seed) & 0xFFFFFFFF).randn(int(length)).astype(np.float64, copy=False)


def numpy_mt19937_rand(seed: int, length: int = 4096) -> np.ndarray:
    return np.random.RandomState(int(seed) & 0xFFFFFFFF).rand(int(length)).astype(np.float64, copy=False)


def numpy_pcg64_normal(seed: int, length: int = 4096) -> np.ndarray:
    return np.random.default_rng(int(seed)).standard_normal(int(length)).astype(np.float64, copy=False)


def numpy_pcg64_uniform(seed: int, length: int = 4096) -> np.ndarray:
    return np.random.default_rng(int(seed)).random(int(length)).astype(np.float64, copy=False)


def numpy_gen_mt19937_normal(seed: int, length: int = 4096) -> np.ndarray:
    return np.random.Generator(np.random.MT19937(int(seed))).standard_normal(int(length)).astype(np.float64, copy=False)


def matlab_mt19937_randn(seed: int, length: int = 4096) -> np.ndarray:
    res = _run_c_batch("gen_matlab_mt19937_randn_batch", [seed], length)
    if res is not None:
        return res[0]
    return _py_matlab_mt19937_randn(seed, length)


def matlab_mt19937_rand(seed: int, length: int = 4096) -> np.ndarray:
    res = _run_c_batch("gen_matlab_mt19937_rand_batch", [seed], length)
    if res is not None:
        return res[0]
    mt_seed = 5489 if (int(seed) & 0xFFFFFFFF) == 0 else (int(seed) & 0xFFFFFFFF)
    return np.random.RandomState(mt_seed).rand(int(length)).astype(np.float64, copy=False)


def r_mt19937_rnorm(seed: int, length: int = 4096) -> np.ndarray:
    res = _run_c_batch("gen_r_mt19937_rnorm_batch", [seed], length)
    if res is not None:
        return res[0]
    return _py_r_mt_stream(seed, length, normal=True)


def r_mt19937_runif(seed: int, length: int = 4096) -> np.ndarray:
    res = _run_c_batch("gen_r_mt19937_runif_batch", [seed], length)
    if res is not None:
        return res[0]
    return _py_r_mt_stream(seed, length, normal=False)


def python_random_gauss(seed: int, length: int = 4096) -> np.ndarray:
    if int(seed) >= 0:
        res = _run_c_batch("gen_python_random_gauss_batch", [seed], length)
        if res is not None:
            return res[0]
    rng = random.Random(int(seed))
    return np.fromiter((rng.gauss(0.0, 1.0) for _ in range(int(length))), dtype=np.float64, count=int(length))


def python_random_random(seed: int, length: int = 4096) -> np.ndarray:
    if int(seed) >= 0:
        res = _run_c_batch("gen_python_random_random_batch", [seed], length)
        if res is not None:
            return res[0]
    rng = random.Random(int(seed))
    return np.fromiter((rng.random() for _ in range(int(length))), dtype=np.float64, count=int(length))


def python_random_normalvariate(seed: int, length: int = 4096) -> np.ndarray:
    if int(seed) >= 0:
        res = _run_c_batch("gen_python_random_normalvariate_batch", [seed], length)
        if res is not None:
            return res[0]
    rng = random.Random(int(seed))
    return np.fromiter((rng.normalvariate(0.0, 1.0) for _ in range(int(length))), dtype=np.float64, count=int(length))


def torch_cpu_randn(seed: int, length: int = 4096) -> np.ndarray:
    """PyTorch CPU float32 torch.randn stream (note: for L>=16 multiple of 16, matches vector Box-Muller)."""
    if _torch is None:
        raise RuntimeError("PyTorch is required for torch_cpu_randn")
    g = _torch.Generator(device="cpu").manual_seed(int(seed))
    return _torch.randn(int(length), generator=g, dtype=_torch.float32).numpy().astype(np.float64)


def torch_cpu_rand(seed: int, length: int = 4096) -> np.ndarray:
    if _torch is None:
        raise RuntimeError("PyTorch is required for torch_cpu_rand")
    g = _torch.Generator(device="cpu").manual_seed(int(seed))
    return _torch.rand(int(length), generator=g, dtype=_torch.float32).numpy().astype(np.float64)


def torch_cpu_randn_f64(seed: int, length: int = 4096) -> np.ndarray:
    if _torch is None:
        raise RuntimeError("PyTorch is required for torch_cpu_randn_f64")
    g = _torch.Generator(device="cpu").manual_seed(int(seed))
    return _torch.randn(int(length), generator=g, dtype=_torch.float64).numpy().astype(np.float64)


def torch_cpu_rand_f64(seed: int, length: int = 4096) -> np.ndarray:
    if _torch is None:
        raise RuntimeError("PyTorch is required for torch_cpu_rand_f64")
    g = _torch.Generator(device="cpu").manual_seed(int(seed))
    return _torch.rand(int(length), generator=g, dtype=_torch.float64).numpy().astype(np.float64)


def torch_cpu_randn_scalar(seed: int, length: int = 4096) -> np.ndarray:
    """PyTorch CPU scalar Box-Muller stream (matches torch.randn(N) for N<16 and repeated torch.randn(1))."""
    if _torch is None:
        raise RuntimeError("PyTorch is required for torch_cpu_randn_scalar")
    g = _torch.Generator(device="cpu").manual_seed(int(seed))
    # Calling torch.randn(15) uses scalar normal_fill; for length > 15, loop chunks of 14 (even -> preserves pairs)
    n = int(length)
    if n < 16:
        return _torch.randn(n, generator=g, dtype=_torch.float32).numpy().astype(np.float64)
    out = np.empty(n, dtype=np.float64)
    pos = 0
    while pos < n:
        step = min(14, n - pos)
        out[pos : pos + step] = _torch.randn(step, generator=g, dtype=_torch.float32).numpy()
        pos += step
    return out


def java_random_gaussian(seed: int, length: int = 4096) -> np.ndarray:
    res = _run_c_batch("gen_java_random_gaussian_batch", [seed], length)
    if res is not None:
        return res[0]
    st = (int(seed) ^ 0x5DEECE66D) & ((1 << 48) - 1)
    mask = (1 << 48) - 1

    def next_bits(bits: int) -> int:
        nonlocal st
        st = (st * 0x5DEECE66D + 0xB) & mask
        return st >> (48 - bits)

    def next_double() -> float:
        return ((next_bits(26) << 27) + next_bits(27)) / float(1 << 53)

    out = np.empty(int(length), dtype=np.float64)
    has_next = False
    g_next = 0.0
    for k in range(int(length)):
        if has_next:
            out[k] = g_next
            has_next = False
        else:
            while True:
                v1 = 2.0 * next_double() - 1.0
                v2 = 2.0 * next_double() - 1.0
                sq = v1 * v1 + v2 * v2
                if 0.0 < sq < 1.0:
                    break
            mult = math.sqrt(-2.0 * math.log(sq) / sq)
            out[k] = v1 * mult
            g_next = v2 * mult
            has_next = True
    return out


def java_random_double(seed: int, length: int = 4096) -> np.ndarray:
    res = _run_c_batch("gen_java_random_double_batch", [seed], length)
    if res is not None:
        return res[0]
    st = (int(seed) ^ 0x5DEECE66D) & ((1 << 48) - 1)
    mask = (1 << 48) - 1

    def next_bits(bits: int) -> int:
        nonlocal st
        st = (st * 0x5DEECE66D + 0xB) & mask
        return st >> (48 - bits)

    out = np.empty(int(length), dtype=np.float64)
    for k in range(int(length)):
        out[k] = ((next_bits(26) << 27) + next_bits(27)) / float(1 << 53)
    return out


# ---------------------------------------------------------------------------
# Engine Registry, Metadata, and Fast Batch Generation
# ---------------------------------------------------------------------------

GENERATORS: dict[str, Callable[[int, int], np.ndarray]] = {
    "numpy_mt19937_randn": numpy_mt19937_randn,
    "numpy_mt19937_rand": numpy_mt19937_rand,
    "numpy_pcg64_normal": numpy_pcg64_normal,
    "numpy_pcg64_uniform": numpy_pcg64_uniform,
    "matlab_mt19937_randn": matlab_mt19937_randn,
    "matlab_mt19937_rand": matlab_mt19937_rand,
    "r_mt19937_rnorm": r_mt19937_rnorm,
    "r_mt19937_runif": r_mt19937_runif,
    "python_random_gauss": python_random_gauss,
    "python_random_random": python_random_random,
    "torch_cpu_randn": torch_cpu_randn,
    "torch_cpu_rand": torch_cpu_rand,
    "torch_cpu_randn_f64": torch_cpu_randn_f64,
    "torch_cpu_rand_f64": torch_cpu_rand_f64,
    "torch_cpu_randn_scalar": torch_cpu_randn_scalar,
    "python_random_normalvariate": python_random_normalvariate,
    "numpy_gen_mt19937_normal": numpy_gen_mt19937_normal,
    "java_random_gaussian": java_random_gaussian,
    "java_random_double": java_random_double,
}

ENGINE_DIST: dict[str, str] = {
    "numpy_mt19937_randn": "normal",
    "numpy_mt19937_rand": "uniform",
    "numpy_pcg64_normal": "normal",
    "numpy_pcg64_uniform": "uniform",
    "matlab_mt19937_randn": "normal",
    "matlab_mt19937_rand": "uniform",
    "r_mt19937_rnorm": "normal",
    "r_mt19937_runif": "uniform",
    "python_random_gauss": "normal",
    "python_random_random": "uniform",
    "torch_cpu_randn": "normal",
    "torch_cpu_rand": "uniform",
    "torch_cpu_randn_f64": "normal",
    "torch_cpu_rand_f64": "uniform",
    "torch_cpu_randn_scalar": "normal",
    "python_random_normalvariate": "normal",
    "numpy_gen_mt19937_normal": "normal",
    "java_random_gaussian": "normal",
    "java_random_double": "uniform",
}

CORE_ENGINES: tuple[str, ...] = (
    "numpy_mt19937_randn",
    "numpy_mt19937_rand",
    "numpy_pcg64_normal",
    "numpy_pcg64_uniform",
    "matlab_mt19937_randn",
    "matlab_mt19937_rand",
    "r_mt19937_rnorm",
    "r_mt19937_runif",
    "python_random_gauss",
    "python_random_random",
    "torch_cpu_randn",
    "torch_cpu_rand",
)

EXTENDED_ENGINES: tuple[str, ...] = CORE_ENGINES + (
    "torch_cpu_randn_f64",
    "torch_cpu_rand_f64",
    "python_random_normalvariate",
    "numpy_gen_mt19937_normal",
    "java_random_gaussian",
)

ALL_ENGINES: tuple[str, ...] = tuple(GENERATORS.keys())

_C_BATCH_DISPATCH: dict[str, str] = {
    "matlab_mt19937_randn": "gen_matlab_mt19937_randn_batch",
    "matlab_mt19937_rand": "gen_matlab_mt19937_rand_batch",
    "r_mt19937_rnorm": "gen_r_mt19937_rnorm_batch",
    "r_mt19937_runif": "gen_r_mt19937_runif_batch",
    "python_random_gauss": "gen_python_random_gauss_batch",
    "python_random_random": "gen_python_random_random_batch",
    "python_random_normalvariate": "gen_python_random_normalvariate_batch",
    "java_random_gaussian": "gen_java_random_gaussian_batch",
    "java_random_double": "gen_java_random_double_batch",
}


def is_native_accelerated() -> bool:
    return _load_native_lib() is not None


def generate_stream(engine: str, seed: int, length: int = 4096) -> np.ndarray:
    """Generate a single deterministic FP64 PRNG stream of shape (length,)."""
    if engine not in GENERATORS:
        raise ValueError(f"Unknown PRNG engine {engine!r}. Available: {sorted(GENERATORS)}")
    return GENERATORS[engine](int(seed), int(length))


def generate_batch(engine: str, seeds: Sequence[int], length: int = 4096) -> np.ndarray:
    """Generate a deterministic FP64 matrix of shape (len(seeds), length) for an engine."""
    if engine not in GENERATORS:
        raise ValueError(f"Unknown PRNG engine {engine!r}. Available: {sorted(GENERATORS)}")
    seed_list = [int(s) for s in seeds]
    if not seed_list or length <= 0:
        return np.empty((len(seed_list), max(0, int(length))), dtype=np.float64)

    c_fn = _C_BATCH_DISPATCH.get(engine)
    if c_fn is not None and all(s >= 0 for s in seed_list):
        c_res = _run_c_batch(c_fn, seed_list, int(length))
        if c_res is not None:
            return c_res

    fn = GENERATORS[engine]
    out = np.empty((len(seed_list), int(length)), dtype=np.float64)
    for i, s in enumerate(seed_list):
        out[i] = fn(s, int(length))
    return out


# ---------------------------------------------------------------------------
# Tiered Seed Banks
# ---------------------------------------------------------------------------

def _special_high_prior_seeds() -> list[int]:
    special = [
        0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10,
        11, 12, 13, 14, 15, 16, 17, 18, 19, 20,
        21, 22, 23, 24, 25, 32, 37, 42, 43, 50,
        64, 69, 77, 88, 99, 100, 101, 111, 123, 124,
        125, 128, 137, 200, 222, 256, 300, 314, 333, 400,
        420, 444, 500, 512, 555, 666, 700, 777, 800, 888,
        900, 999, 1000, 1001, 1002, 1003, 1004, 1005, 1006, 1007,
        1008, 1009, 1010, 1011, 1012, 1024, 1111, 1234, 1337, 1984,
        1990, 1995, 1999, 2000, 2001, 2002, 2010, 2011, 2012, 2013,
        2014, 2015, 2016, 2017, 2018, 2019, 2020, 2021, 2022, 2023,
        2024, 2025, 2026, 2027, 2028, 2030, 2048, 2222, 3000, 3141,
        3333, 3407, 4000, 4096, 4242, 4321, 5000, 5489, 5555, 6666,
        7777, 8000, 8192, 8888, 9000, 9999, 10000, 11111, 12345, 13337,
        20000, 31415, 42000, 42042, 42069, 42424, 50000, 54321, 65535, 65536,
        77777, 88888, 99999, 100000, 123456, 271828, 314159, 424242, 654321, 987654,
        999999, 1000000, 1234567, 3141592, 12345678, 13371337, 123456789, 987654321,
    ]
    # Add YYYYMM01 dates for 2020..2026 and YYYY0101 for 2015..2027
    for yr in range(2015, 2028):
        special.append(yr * 10000 + 101)
    for yr in range(2022, 2027):
        for mo in range(1, 13):
            special.append(yr * 10000 + mo * 100 + 1)
    return special


def get_seed_bank(tier: str = "tier_common") -> list[int]:
    """Return a deterministic, deduplicated, sorted list of integer seeds for a tier."""
    key = tier.strip().lower()
    if key == "tier_smoke":
        seeds = [
            0, 1, 2, 3, 7, 10, 42, 69, 99, 100, 123, 1001, 1234, 1337,
            2024, 2025, 2026, 3407, 4242, 5489, 7777, 9999, 12345, 314159,
        ]
        return sorted(set(seeds))

    if key == "tier_common":
        seeds = list(range(0, 129)) + _special_high_prior_seeds()
        return sorted(set(seeds))

    if key == "tier_gpu_wide":
        seeds = list(range(0, 4096)) + _special_high_prior_seeds()
        return sorted(set(seeds))

    if key == "tier_k0_ultra":
        seeds = list(range(0, 16384)) + _special_high_prior_seeds()
        return sorted(set(seeds))

    raise ValueError(
        f"Unknown seed tier {tier!r}. Choose from: 'tier_smoke', 'tier_common', 'tier_gpu_wide', 'tier_k0_ultra'"
    )


def resolve_engines(engines: str | Iterable[str] = "core") -> list[str]:
    if isinstance(engines, str):
        key = engines.strip().lower()
        if key == "core":
            return list(CORE_ENGINES)
        if key == "extended":
            return list(EXTENDED_ENGINES)
        if key == "all":
            return list(ALL_ENGINES)
        names = [e.strip() for e in engines.split(",") if e.strip()]
    else:
        names = [str(e).strip() for e in engines if str(e).strip()]
    for name in names:
        if name not in GENERATORS:
            raise ValueError(f"Unknown PRNG engine {name!r}")
    return names


def reproducible_snippet(
    engine: str,
    seed: int,
    offset: int,
    n_points: int,
    a: float,
    b: float,
    decimals: int,
    transform: str = "raw",
) -> str:
    """Return a concise, exact 1-to-3 line snippet in the PRNG's native language."""
    total = int(offset) + int(n_points)
    a_s = f"{a:.10g}"
    b_s = f"{b:+.10g}"
    d = int(decimals)
    tf = transform.lower()

    if engine == "numpy_mt19937_randn":
        base = f"np.random.seed({seed}); z = np.random.randn({total})[{offset}:{total}]"
    elif engine == "numpy_mt19937_rand":
        base = f"np.random.seed({seed}); z = np.random.rand({total})[{offset}:{total}]"
    elif engine == "numpy_pcg64_normal":
        base = f"rng = np.random.default_rng({seed}); z = rng.standard_normal({total})[{offset}:{total}]"
    elif engine == "numpy_pcg64_uniform":
        base = f"rng = np.random.default_rng({seed}); z = rng.random({total})[{offset}:{total}]"
    elif engine == "numpy_gen_mt19937_normal":
        base = f"rng = np.random.Generator(np.random.MT19937({seed})); z = rng.standard_normal({total})[{offset}:{total}]"
    elif engine == "matlab_mt19937_randn":
        rng_call = "rng('default')" if seed == 0 else f"rng({seed})"
        if tf == "sorted":
            return f"{rng_call}; z = sort(randn({n_points}, 1)); y = round({a_s} * z {b_s}, {d});"
        return f"{rng_call}; z = randn({total}, 1); y = round({a_s} * z({offset + 1}:{total}) {b_s}, {d});"
    elif engine == "matlab_mt19937_rand":
        rng_call = "rng('default')" if seed == 0 else f"rng({seed})"
        if tf == "sorted":
            return f"{rng_call}; z = sort(rand({n_points}, 1)); y = round({a_s} * z {b_s}, {d});"
        return f"{rng_call}; z = rand({total}, 1); y = round({a_s} * z({offset + 1}:{total}) {b_s}, {d});"
    elif engine == "r_mt19937_rnorm":
        if tf == "sorted":
            return f"set.seed({seed}); z <- sort(rnorm({n_points})); y <- round({a_s} * z {b_s}, {d})"
        return f"set.seed({seed}); z <- rnorm({total})[{offset + 1}:{total}]; y <- round({a_s} * z {b_s}, {d})"
    elif engine == "r_mt19937_runif":
        if tf == "sorted":
            return f"set.seed({seed}); z <- sort(runif({n_points})); y <- round({a_s} * z {b_s}, {d})"
        return f"set.seed({seed}); z <- runif({total})[{offset + 1}:{total}]; y <- round({a_s} * z {b_s}, {d})"
    elif engine == "python_random_gauss":
        base = f"random.seed({seed}); z = np.array([random.gauss(0, 1) for _ in range({total})])[{offset}:{total}]"
    elif engine == "python_random_random":
        base = f"random.seed({seed}); z = np.array([random.random() for _ in range({total})])[{offset}:{total}]"
    elif engine == "python_random_normalvariate":
        base = f"random.seed({seed}); z = np.array([random.normalvariate(0, 1) for _ in range({total})])[{offset}:{total}]"
    elif engine in ("torch_cpu_randn", "torch_cpu_randn_scalar"):
        gen_len = max(total, 16) if engine == "torch_cpu_randn" and total % 16 != 0 else total
        if engine == "torch_cpu_randn" and gen_len % 16 != 0:
            gen_len = ((gen_len + 15) // 16) * 16
        base = f"torch.manual_seed({seed}); z = torch.randn({gen_len}).numpy()[{offset}:{total}]"
    elif engine == "torch_cpu_rand":
        base = f"torch.manual_seed({seed}); z = torch.rand({total}).numpy()[{offset}:{total}]"
    elif engine == "torch_cpu_randn_f64":
        gen_len = ((total + 15) // 16) * 16 if total % 16 != 0 else total
        base = f"torch.manual_seed({seed}); z = torch.randn({gen_len}, dtype=torch.float64).numpy()[{offset}:{total}]"
    elif engine == "torch_cpu_rand_f64":
        base = f"torch.manual_seed({seed}); z = torch.rand({total}, dtype=torch.float64).numpy()[{offset}:{total}]"
    elif engine == "java_random_gaussian":
        return f"// Java: Random r = new Random({seed}L); // skip {offset}, nextGaussian() * {a_s} {b_s} (round {d}dp)"
    elif engine == "java_random_double":
        return f"// Java: Random r = new Random({seed}L); // skip {offset}, nextDouble() * {a_s} {b_s} (round {d}dp)"
    else:
        base = f"z = generate_stream({engine!r}, {seed}, {total})[{offset}:{total}]"

    if tf == "sorted":
        return f"{base}; y = np.round({a_s} * np.sort(z) {b_s}, {d})"
    if tf == "curve_noise":
        return f"{base}; # high-freq noise component: diff2(y) ~= {a_s} * diff2(z)"
    return f"{base}; y = np.round({a_s} * z {b_s}, {d})"
