# Experiment Program and Pre-Committed Falsification Protocol

**Project:** PRNG Forensics (Independent Reproduction and Blind-Spot Extension of Blacklight, December 10, 2026)  
**Date Locked:** 2026-12-14  
**Protocol Standard:** AI Science Protocol v2.1 (Live Silicon First, Pre-Committed Falsification, Interleaved Null Controls, Blind Adversarial Auditing)

---

## 1. Research Hypotheses

- **H1 (Instrument Reproduction):** A clean-room two-stage GPU forensic scanner (`src/generators.py` + `src/scanner_gpu.py`) blindly recovers Blacklight's published recipes on primary-source files across legacy NumPy (`MT19937`), MATLAB (`rng default` `mt19937ar` Ziggurat), R (`set.seed` Wichura `qnorm`), modern NumPy (`PCG64` `default_rng`), and Python (`random.random`) without hardcoding target seeds or offsets, while maintaining `0.000` false-positive rate across `>= 1,000` real and synthetic null-control columns.
- **H2 (Untapped Corpus Yield):** Scanning open-access datasets outside Blacklight's 500-paper catalog across post-cutoff PubMed Central Open Access (`PMC13771700+`, deposited November 11 to December 14, 2026), Zenodo datasets, Harvard Dataverse (replacing Dryad after live KS-03 verification confirmed HTTP 401/403 on anonymous Dryad downloads), Figshare, post-cutoff Springer/Nature and PLOS One supplements, and arXiv data tables yields verifiable, undisclosed PRNG matches at a measurable empirical prevalence rate (including an honest measurement of `0` if a specific repository yields no undisclosed hits).
- **H3 (Untapped PRNG and Transform Blind Spots):** Expanding beyond Blacklight's primary scan axes to cover PyTorch CPU (`torch.randn` / `torch.rand`), expanded `0..4095+` seed spaces, modern NumPy `PCG64`, Python `random`, row-oriented tables, sorted series, pairwise replicate differences, and second-difference curve noise recovers matches that narrow seed banks or column-only raw scanners miss.

---

## 2. Pre-Committed Statistical Thresholds and Acceptance Criteria

Every candidate hit promoted from Stage 1 (GPU correlation screen) to Stage 2 (`verified_match`) and Stage 3 (`triage_candidate`) MUST satisfy ALL of the following hard constraints:

1. **Minimum non-degenerate series length:**
   - Raw, `replicate_diff`, and `sorted` transforms: `N >= 12` finite values with `>= 8` unique values, strictly excluding constant columns, arithmetic progressions / index counters (`diff` constant), monotone axis grids, and binary indicator columns.
   - `curve_noise` transform (`np.diff(y, 2)` correlated against `np.diff(z, 2)`): `N >= 40` finite values with `>= 20` unique values.
2. **Full Look-Elsewhere Bonferroni-Adjusted Significance:**
   - Compute exact two-sided Pearson `r` tail p-value `p_raw` using the exact Student-t / incomplete Beta tail with `df = N - 2` (never Gaussian approximation at extreme `|r|`).
   - Compute full effective trial count:
     `N_trials = num_series_scanned * num_engines * num_seeds * num_offsets_tested * num_transforms`.
   - Require `p_adj = min(1.0, N_trials * p_raw) < 1e-12` (and `p_adj < 1e-15` for `curve_noise`).
3. **Correlation and Exact Decimal Reconstruction:**
   - Raw, `replicate_diff`, and `sorted`: `|r| >= 0.999` in FP64.
   - `curve_noise`: `|r| >= 0.98` in FP64.
   - Printed decimal precision `d` inferred directly from source strings (stripping IEEE-754 serialization tails such as `11.859500000000001 -> d = 4`).
   - Clean exact hit requirement: `100%` of points satisfy `round(a * z[k+i] + b, d) == round(y[i], d)` (or `|y[i] - (a * z[k+i] + b)| <= 0.5001 * 10^-d`).
   - Clipped / partially capped series allowance (for example, values capped at a floor/ceiling such as `100.1%` or `4.2`): `>= 90%` of points within `<= 1.0 * 10^-d` rounding error AND the non-clipped contiguous/bulk subset independently clears `p_adj < 1e-12`.
4. **Zero Overlap with Blacklight's 500 Published Papers:**
   - Strict exclusion against `blindspots.json` across all 500 normalized paper DOIs, all 579 extracted DOIs (including Zenodo/supplement DOIs), all 158 PMCIDs, all 25 Zenodo IDs, all 1,049 URLs, and all 500 normalized article titles.
5. **Primary-Source Disclosure and Retraction Screen (Zero False Accusations):**
   - Retrieve primary article full text (PMC XML, publisher OA text, or Zenodo/Dryad/Figshare dataset metadata and README) plus Crossref metadata (`https://api.crossref.org/works/<doi>`).
   - **Automatic rejection** if ANY of the following hold:
     - Crossref or PMC reports an existing retraction, expression of concern, or correction notice addressing the data.
     - The paper, Methods, figure caption, supplement, or dataset description states that the values are simulated, synthetic, mock, toy, Monte Carlo, bootstrap, permutation, imputed, jittered, or generated from a software RNG.
     - The repository record is a software benchmark, synthetic unit-test fixture, teaching dataset, or method-validation simulation rather than reported empirical measurements.
6. **Independent Verification and Neutral Framing:**
   - Every surviving candidate must be independently reproduced by `@verifier` via a standalone script `recipes/<slug>.py` fetching fresh primary data from the public source URL.
   - All public and archival reporting uses strictly neutral scientific language (mathematical match plus verified absence of disclosure; zero claims of intent or fraud).

---

## 3. Pre-Committed Falsification Criteria ("What Would Change Our Mind")

We lock the following explicit kill switches BEFORE launching any paid Google Colab GPU session:

| Kill Switch ID | Trigger Condition | Pre-Committed Action |
| --- | --- | --- |
| **KS-01 (Instrument Accuracy Failure)** | Cold Instrument Audit fails to recover ANY of the core ground-truth fixtures (`plos_2026_mt19937`, `nature_2021_matlab_randn`, `nature_2026_r_rnorm`, `comm_med_2026_pcg64`, or planted `PyTorch`/`sorted`/`replicate_diff`/`curve_noise` canaries) to exact decimal precision. | **HALT** before spending 0.01 CU on Colab. Fix generator math or scanner transform until 100% blind recovery passes. |
| **KS-02 (Null-Control Leakage)** | Even `1` false positive (`FPR > 0.000`) occurs across the `>= 1,000` real biological and synthetic non-PRNG null-control columns in `src/cold_audit.py`. | **HALT** immediately. Tighten `p_adj` / exact-rounding / degeneracy gates until `0 / >= 1,000` false positives hold cleanly. |
| **KS-03 (Harvester Yield Failure)** | Any corpus source returns HTTP 403/429/timeout or `< 1` valid series per 20 fetched records during the local smoke test or GPU pilot. | Drop or replace that broken source endpoint immediately; do not burn GPU idle time waiting on throttled APIs. |
| **KS-04 (Pilot Zero-Yield or High Burn Rate)** | Pilot scan (`<= 15 CU`, `1,000 to 3,000` papers/datasets) yields `0` undisclosed hits across a specific source axis OR projects `> 240 CU` to reach target scale. | Record the exact honest `0` prevalence upper bound (Clopper-Pearson 95% CI) for low-yield axes and reallocate remaining pilot-to-main budget strictly to the highest-yield verified axes. |
| **KS-05 (Hard Compute Ceiling)** | Cumulative Colab spend in `results/experiment_ledger.json` approaches `240.0 CU` (10% of `2,401.25 CU` baseline). | Hard-stop session immediately, download all checkpoints and raw hits, verify `0` active Colab sessions, and conclude with collected receipts. Never exceed `240.0 CU`. |
| **KS-06 (Zero Net-New Undisclosed Findings After Full Campaign)** | All Stage 2 mathematical hits turn out upon primary-source audit to be disclosed simulations, jitter, imputation, or synthetic benchmarks. | Report the **null finding honestly** without moving statistical thresholds or loosening disclosure filters. Document the full funnel (papers scanned, series scanned, disclosed simulations found, undisclosed matches = 0, exact upper bound). |

---

## 4. Compute Budget and Execution Plan

- **Baseline Balance:** `2,401.25 CU` (verified via `colab usage`).
- **Hard Global Cap:** `240.0 CU` (`<= 10%` of baseline balance).
- **Target Campaign Spend:** `20.0 to 80.0 CU` total.
- **Hardware Priority:** `G4` (96 GB Blackwell) -> `H100` (80 GB) -> `A100` -> `L4` (`COLAB_CLI_ASSIGN_RETRIES=0`, isolated temporary `--config`, detached `nohup` execution, dual-signal log + `nvidia-smi` polling, guaranteed `atexit`/`SIGTERM` teardown).
- **Two-Phase Execution:**
  1. **Phase 1 (Local Zero-CU Gate):** Complete `blindspots.json`, `fixtures/`, `src/harvester.py`, `src/generators.py`, `src/scanner_gpu.py`, `src/cold_audit.py`, `src/colab_campaign.py`, and `src/triage.py`. Pass `@verifier` Gate 2 (Cold Instrument Audit 100% pass + harvester 5-paper live smoke test).
  2. **Phase 2 (Colab GPU Pilot + Scaled Main Campaign):**
     - **Pilot (`<= 15 CU`, ~10–20 min):** Scan `300 to 500` records per untapped source axis (`pmc_recent`, `springer_recent`, `plos_recent`, `zenodo`, `dataverse`, `figshare`, and `arxiv_data`) across the full expanded engine and seed bank. Inspect funnel metrics, hit yield per source, and CU/hour burn rate.
     - **Main Campaign (`20 to 80 CU`, strictly `< 240.0 CU` cumulative):** Scale highest-yield axes to `5,000 to 20,000+` papers/datasets with incremental per-source checkpoint downloads. Immediately tear down Colab VM on completion and verify `No active sessions found on server.`.
     - **Triage and Blind Audit:** Run `src/triage.py`, hand all surviving candidates and standalone `recipes/<slug>.py` scripts to `@verifier` for Gate 3 independent primary-source audit, then render verified summary figures in `figures/`.
