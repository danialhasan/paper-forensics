# Gate 2 Independent Audit: Cold Instrument Audit and Harvester Review

**Audit Date:** 2026-12-14  
**Auditor:** Independent Swarm Verifier (`verifier`)  
**Protocol:** AI Science Protocol v2.1 (Live Silicon First, Pre-Committed Falsification, Interleaved Null Controls, Blind Adversarial Auditing)  
**Verdict:** **APPROVED** (Cleared for Google Colab GPU Pilot Launch under hard ceiling `<= 240.0 CU`)

---

## 1. Independent Generator Exactness Verification (`src/generators.py`)

Independently tested `src/generators.py` (`native_c_accelerated=True`, 12 core engines, `tier_common=313` seeds, `tier_gpu_wide=4,209` seeds) against independent reference libraries and primary Blacklight recipe constants:

| PRNG Family | Independent Reference Check | Observed Result | Status |
| :--- | :--- | :--- | :---: |
| **MATLAB `mt19937ar` `randn` & `rand`** | Checked `seed=0 == seed=5489` (`rng('default')`), C kernel vs. pure-Python fallback (`<= 1e-14`), `rand` vs. `RandomState(5489).rand` (`0.0` diff), and Blacklight Nature 2021 recipe `z[1158:1160]` (`0.395316`, `-0.870563`) | Exact `0.395316`, `-0.870563`; `0.0` diff on `seed=0` vs. `5489` and `rand` | **PASS** |
| **R `Mersenne-Twister` `rnorm` & `runif`** | Checked 69069 LCG + Wichura AS241 `qnorm5` C kernel vs. pure-Python SciPy `ndtri` fallback (`<= 1e-14`) and Blacklight Nature 2026 recipe `set.seed(123)` `z[1383:1388]` (`0.557246`, `0.639356`, `-1.968662`, `-0.148816`, `0.112464`) | Exact 6-decimal match on all 5 reference draws (`max diff <= 1e-14` vs. SciPy `ndtri`) | **PASS** |
| **NumPy Legacy `MT19937` (`randn`/`rand`)** | Checked against `np.random.RandomState(42)` | Max abs diff `0.0` | **PASS** |
| **NumPy Modern `PCG64` (`normal`/`uniform`)** | Checked against `np.random.default_rng(1001)` | Max abs diff `0.0` | **PASS** |
| **PyTorch CPU (`randn`/`rand`, f32 & f64)** | Checked against `torch.Generator(device="cpu").manual_seed(3407)` including non-multiple-of-16 exact-length offset-0 path (`N=25`) | Max abs diff `0.0` | **PASS** |
| **Python `random` (`random`/`gauss`/`normalvariate`)** | Checked C kernel vs. Python stdlib `random.Random(seed)` across seeds `0`, `1`, `42`, `77`, and `2^40 + 7` | Max abs diff `0.0` (`random`), `<= 1e-15` (`gauss` / `normalvariate`) | **PASS** |
| **Fail-Closed CUDA Guard (`_require_real_cuda`)** | Invoked `_require_real_cuda()` on local macOS (no CUDA) | Raised `RuntimeError` cleanly (fail-closed) | **PASS** |

---

## 2. Scanner Statistical Soundness and GPU Scaling Audit (`src/scanner_gpu.py`)

Audited `src/scanner_gpu.py` line by line:

- **Zero Circular Wrap-Around in Batched FFT Cross-Correlation:** Queries are zero-mean unit-norm padded to power-of-2 `L = 4096`, correlated via `irfft(conj(rfft(q)) * rfft(z))[:, :, :L - N + 1]` and divided by exact FP64 cumulative-sum local standard deviations (`cs1`, `cs2`), eliminating both wrap-around artifacts and catastrophic cancellation.
- **Exact Residual-Ratio Student-t Tail & Conservative Bonferroni Correction:** `log10_pearson_p_from_ss` evaluates `ss_res / ss_tot` in log space via `scipy.stats.t.logsf` (zero cancellation near `|r| = 1`), adjusted by `n_trials_effective = max(1e8, total_series_ops * num_engines * num_seeds * L)` plus exact combinatorial penalties (`comb(n, k_drop)` for up to 10% clipped points, `n*(n+1)/2` for sub-window expansion, `x2` for dual high-pass filters in `curve_noise`).
- **Valid Null Distributions for Non-Raw Transforms:**
  - `curve_noise`: uses Bartlett effective degrees of freedom (`max(35/18, empirical)` for MA(2) `diff2`, `floor >= 2.0` for `savgol_11_3`) with `p_adj < 1e-15`, `N >= 40`, and `>= 95%` high-frequency variance removal.
  - `sorted`: evaluates significance on density-weighted order-statistic spacings (`w_i * diff(sort(y))`, asymptotically i.i.d. `Exp(1)` with null correlation `0`, defeating the ~0.98 spurious correlation of raw sorted Gaussians), requiring `r_sp >= 0.995`, `p_adj < 1e-12`, and exact decimal rounding consistency.
- **Colab GPU VRAM Footprint:** With `seed_chunk_size = 2048`, `query_chunk_size = 16`, `L = 4096`, per-engine peak FFT workspace is ~1.5-2.0 GB VRAM (comfortably fits L4 24 GB, A100, H100, and G4 96 GB).

---

## 3. Independent Execution of Unit Tests and Full Cold Instrument Audit

Executed locally from scratch on Python 3.11 (all verbose logs redirected to temporary files):

1. **Unit Tests (`pytest -q tests/test_prng_forensics.py`):** **7/7 PASSED** in `1.44s`.
2. **Cold Instrument Audit (`src/cold_audit.py --device cpu --seed-tier tier_common`):** **`OVERALL: PASS`** in `107.92s` (`native_c=True`, 12 engines, 313 seeds, `L=4096`):
   - **Test 1 (Blacklight Ground-Truth Blind Reproduction, zero hardcoded seeds/offsets): 6/6 PASS (`14.21s`)**
     - `plos_2026_mt19937`: `numpy_mt19937_randn`, `seed=42`, `off=0`, `15/15` exact (`a=0.25, b=3.58`), `log10_p_adj = -171.73` (`3.22e9` trials)
     - `nature_2021_matlab_randn`: `matlab_mt19937_randn`, `seed=0` (`5489`), `off=1158`, `78/78` exact (`a=30, b=0`), `log10_p_adj = -447.85` (`1.22e9` trials)
     - `nature_2026_r_rnorm`: `r_mt19937_rnorm`, `seed=123`, `off=1383`, row-oriented `Figure5e`, `15/15` exact, `log10_p_adj = -12.08` (`1.00e8` trials)
     - `comm_med_2026_pcg64`: `numpy_pcg64_normal`, `seed=42`, `off=480`, row-oriented `Source Data Fig 6(a)`, `16/16` exact, `log10_p_adj = -41.78` (`3.14e9` trials)
     - `cell_reports_2026_python_random`: `python_random_random`, `seed=77`, `off=0`, `N=120` partial column (`108` exact, 7 capped at `4.2`), `log10_p_adj = -247.26` (`1.27e13` trials)
     - `nature_2026_pcg64_n10_gate`: `0` scanner hits on `N=10 < 12` gate; direct PCG64 `seed=1001` bit-exact correlation `1.0`
   - **Test 2 (Planted Canaries + Negative Degeneracy Canaries): 11/11 PASS, 0 spurious (`5.12s`)**
     - Recovered all 11 synthetic canaries (`PCG64 normal/uniform`, `R rnorm/runif`, `MATLAB randn`, `PyTorch CPU exact25` & `offset128`, `Python random.gauss`, `replicate_diff`, `curve_noise` `log10_p_adj = -42.10`, `sorted` `log10_p_adj = -131.10`) with `0` false positives across real biological host columns and 4 degenerate negative canaries.
   - **Test 3 (Interleaved Null Controls): PASS (`0 / 1,104 FP`, `FPR = 0.000000`, `88.59s`)**
     - Breakdown: `154` real post-cutoff PMC biological + `200` shuffled biological + `300` short noisy rounded (`N=12..20`) + `200` AR(1)/AR(2) curves (`N=48..100`) + `250` sorted normal/uniform (`N=16..80`), `135` replicate diffs, `629` curve_noise, `904` sorted -> `6.74e10` effective trials, `14` Stage 1 candidates -> **`0` verified hits**.

---

## 4. Harvester, Deduplication, and CLI Compatibility Audit (`src/harvester.py`, `blindspots.json`)

- **500/500 Blacklight Exclusion Verified:** Independently ran `harvester.BlindspotFilter("blindspots.json")` against all 500 rows of Blacklight's `seeded_in_paper.csv` (`paper_link`, `source_data_link`, DOIs, PMCIDs, Zenodo IDs): **`0` of 500 missed** (`500/500` excluded). All 6 Blacklight positive fixtures excluded (`True`); all 3 post-cutoff PMC biological null-control fixtures admitted (`False`).
- **Live 7-Source Smoke Manifest Integration Verified:** Independently scanned the local smoke-test `manifest.jsonl` (`684` live series across `pmc_recent`, `springer_recent`, `plos_recent`, `zenodo`, `dataverse`, `figshare`, `arxiv_data` + `1,231` replicate diffs) through `src/scanner_gpu.py --blindspots blindspots.json`: `0` Blacklight overlaps, `0` malformed/NaN series, `5.34e10` effective trials, `44` Stage 1 candidates -> `0` false positives (`71.05s` on CPU, `0.17s` generator bank, `0.005s` Stage 2).
- **End-to-End CLI Handshake Verified:** Confirmed `src/colab_campaign.py` (`build_harvester_cmd`, `build_scanner_cmd`, default `--sources` already updated from Dryad to Harvard Dataverse `dataverse`) matches every CLI flag of `src/harvester.py` and `src/scanner_gpu.py`.
- **IP & Workspace Boundary Verified:** Zero proprietary or company references across all files in `prng-forensics/`; zero files touched outside the project repository and temporary scratch directories.
