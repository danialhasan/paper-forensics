# Paper Forensics: Open Registry & GPU Verification Archive for Undisclosed Random-Number Data

A living **Open Registry & Verification Archive** ([`REGISTRY.md`](REGISTRY.md)) of independently reproduced published scientific papers whose public supplementary spreadsheets contain undisclosed computer-generated pseudorandom number generator (PRNG) sequences instead of measured empirical data, paired with an **open-source two-stage GPU forensic scanner** and **Cold Instrument Audit** built as an independent replication and blind-spot extension of Blacklight's December 10, 2026 study ([`@BlacklightSci`](https://blacklight.science/posts/papers-report-rng-data/), *Hundreds of papers report randomly generated numbers as data*, 500 published papers).

![Published Supplementary Data vs. Exact PRNG Reconstructions](figures/fig2_verified_findings_overlays.png)

---

## Pillar 1: Open Registry of Independently Verified Undisclosed PRNG Data ([`REGISTRY.md`](REGISTRY.md))

The machine-validated Open Registry tracks published articles where an independent 1-command Python proof script reproduces published spreadsheet cells directly from a deterministic PRNG stream (`p_adj <= 1e-12`) and primary-source checks confirm zero methodological disclosure at verification.

- **Current Archive Scope:** **8 independently verified journal articles** totaling **`4,556` exact matched PRNG cells** across **5 PRNG engines** (`numpy_mt19937_randn`, `numpy_pcg64_normal`, `matlab_mt19937_randn`, `r_mt19937_rnorm`, `python_random_random`) and **6 journals** (*Nature*, *Communications Biology*, *Communications Medicine*, *Cell Reports*, *PLOS One*, *PeerJ*):
  - **3 net-new post-cutoff journal articles** discovered by our GPU campaign (`0` overlap with Blacklight's 500-paper catalog; `3,027` exact raw cells plus 3 `curve_noise` columns).
  - **5 independently reproduced Blacklight benchmark articles** recovered blindly in our Cold Instrument Audit (`1,529` exact matched cells).
- **Open to Community Pull Requests:** Found another published paper with undisclosed PRNG data on X/Twitter, PubPeer, or your own scan? Follow [`CONTRIBUTING.md`](CONTRIBUTING.md) to submit a validated JSON record (`registry/entries/<slug>.json`) and standalone 1-command proof script (`recipes/<slug>.py`). GitHub Actions CI automatically validates the schema, recipe syntax, unique DOIs, neutral framing hygiene, and generated [`REGISTRY.md`](REGISTRY.md) table on every PR.
- **Strictly Neutral Scientific Framing:** Every registry record reports objective, reproducible math (PRNG engine, integer seed, offset, formula, residual, and Bonferroni-adjusted p-value) together with verified absence of disclosure on the verification date, making zero claims regarding author intent.

| Journal | Year | DOI | PRNG / Seed | Exact Matched Cells | Discoverer | 1-Click Proof |
| :--- | :---: | :--- | :--- | :---: | :--- | :--- |
| *Communications Biology* | 2026 | [`10.1038/s42003-026-10749-0`](https://doi.org/10.1038/s42003-026-10749-0) | `numpy_mt19937_randn` (`42, 123, 21, 7`) | **1,820** | `prng-forensics` | [Verify](recipes/10_1038_s42003_026_10749_0.py) |
| *PeerJ* | 2026 | [`10.7717/peerj.22060`](https://doi.org/10.7717/peerj.22060) | `numpy_mt19937_randn` (`500, 540`) | **607** | `prng-forensics` | [Verify](recipes/10_7717_peerj_22060.py) |
| *Communications Biology* | 2026 | [`10.1038/s42003-026-10420-8`](https://doi.org/10.1038/s42003-026-10420-8) | `numpy_mt19937_randn` (`42`) | **600** | `prng-forensics` | [Verify](recipes/10_1038_s42003_026_10420_8.py) |
| *Cell Reports* | 2026 | [`10.1016/j.celrep.2026.117891`](https://doi.org/10.1016/j.celrep.2026.117891) | `python_random_random` (`77, 42, 99, 55, 31`) | **593** | [Blacklight](https://blacklight.science/posts/papers-report-rng-data/) | [Verify](recipes/10_1016_j_celrep_2026_117891.py) |
| *Communications Medicine* | 2026 | [`10.1038/s43856-026-01395-y`](https://doi.org/10.1038/s43856-026-01395-y) | `numpy_pcg64_normal` (`42`) | **528** | [Blacklight](https://blacklight.science/posts/papers-report-rng-data/) | [Verify](recipes/10_1038_s43856_026_01395_y.py) |
| *PLOS One* | 2026 | [`10.1371/journal.pone.0344573`](https://doi.org/10.1371/journal.pone.0344573) | `numpy_mt19937_randn` (`42`) | **315** | [Blacklight](https://blacklight.science/posts/papers-report-rng-data/) | [Verify](recipes/10_1371_journal_pone_0344573.py) |
| *Nature* | 2021 | [`10.1038/s41586-021-03200-3`](https://doi.org/10.1038/s41586-021-03200-3) | `matlab_mt19937_randn` (`5489`) | **78** | [Blacklight](https://blacklight.science/posts/papers-report-rng-data/) | [Verify](recipes/10_1038_s41586_021_03200_3.py) |
| *Nature* | 2026 | [`10.1038/s41586-026-10576-7`](https://doi.org/10.1038/s41586-026-10576-7) | `r_mt19937_rnorm` (`123`) | **15** | [Blacklight](https://blacklight.science/posts/papers-report-rng-data/) | [Verify](recipes/10_1038_s41586_026_10576_7.py) |

See [`REGISTRY.md`](REGISTRY.md) for full entry details, formulas, residual statistics, disclosure statuses, and affected sheets.

---

## Pillar 2: Open-Source GPU Forensics Toolkit & Cold Instrument Audit

This repository also provides the clean-room, two-stage GPU forensic scanner that produced the net-new catches and blind reproductions across major scientific computing runtimes (legacy NumPy `MT19937`, modern NumPy `PCG64`, MATLAB `mt19937ar` Ziggurat, R `Mersenne-Twister` Wichura `qnorm`, Python `random`, PyTorch CPU, and Java `Random`).

After passing a pre-committed Cold Instrument Audit (`6/6` blind reproduction of Blacklight ground-truth recipes, `11/11` planted synthetic canaries, and `0 / 1,104` false positives across real biological and adversarial null controls), we executed a bounded Google Colab GPU campaign spending `11.35` Compute Units (CU) (`4.73%` of our `240.0 CU` pre-committed ceiling) across `5,850` unique post-Blacklight and non-Blacklight papers and datasets (`12,223` files; `207,628` unique raw series plus `380,355` pairwise replicate-difference series = `587,983` total series scanned; `0` overlap with Blacklight's 500-paper catalog).

Across `32,987` Stage-1 GPU candidates, `33` Stage-2 hit records across `6` unique works cleared full Bonferroni look-elsewhere and exact FP64 rounding thresholds with **`0` statistical false positives**. Independent Gate 3 primary-source auditing verified **`3` net-new undisclosed journal articles** (`0.0639%` across `4,695` exhaustive post-cutoff PubMed Central Open Access [PMC OA] papers from November 11 to December 14, 2026; 95% two-sided Clopper-Pearson confidence interval `[0.0132%, 0.1866%]`) and cleanly excluded **`3` mathematical positive controls** (two explicitly disclosed simulations/jitter and one standalone IEEE engineering test feeder).

---

## Version 2 screening pipelines

**Track A** extracts coordinates from [vector PDF figures](src/pdf_vector_extractor.py) and accounts for rounding when the [deep-offset scanner](src/deep_offset_gpu.py) searches pseudorandom streams. The campaign option `--deep-offset` defaults to 2,097,152 draws per stream (L = 2²¹). The local CPU audit used 16,384 draws per stream and recorded zero false-positive promotions across 825 untouched vector PDFs. Of these, 821 reached the fast Fourier transform search. CUDA parity remains unverified while live GPU sweeps are in progress.

**Track B** links [ClinicalTrials.gov v2 records to open-access articles from Europe PMC](clinical_trials/harvest.py). [Stage 1](clinical_trials/dossier_builder.py) compares registered outcomes with published claims and flags possible outcome switches for human review. All 161 Stage 1 tests passed locally.

---

## Quick Start (1-Command Verification & Reproduction)

```bash
# 1. Install minimal Python dependencies (Python 3.11+ recommended)
pip install -r requirements.txt

# 2. Run fast (< 5s) unit and bit-exact PRNG regression suite
pytest -q tests/test_prng_forensics.py

# 3. Validate all Open Registry entries and confirm REGISTRY.md is up to date
python3 scripts/verify_registry.py --check-generated

# 4. Execute all 8 standalone proof recipes live against canonical public URLs (PMC OA S3, Springer ESM, Zenodo)
python3 scripts/verify_registry.py --run-recipes

# 5. Fetch and SHA-256 verify public Cold Audit fixtures (third-party .xlsx files are never committed to git)
python3 scripts/fetch_fixtures.py

# 6. Run the full Cold Instrument Audit (6/6 Blacklight blind recovery, 11/11 canaries, 0/1,104 null FPs)
python3 src/cold_audit.py --device cpu --seed-tier tier_common
```

All verification recipes freshly download the original publisher workbook from its canonical public URL, verify the SHA-256 digest, reconstruct the numeric series in FP64, and print `VERDICT: PASS` with cell-by-cell residuals.

To regenerate all publication figures from the verified audit receipts:

```bash
python3 figures/generate_figures.py
```

---

## 1. Cold Instrument Audit (Baseline Instrument Calibration)

Before spending paid GPU compute, the scanner passed all three pre-committed instrument checks in [`src/cold_audit.py`](src/cold_audit.py) (full independent audit log in [`audit/cold_audit_review.md`](audit/cold_audit_review.md); 12 core engines x 313 common seeds, `L = 4096`):

| Audit Pillar | Scope Tested | Result | Details |
| :--- | :--- | :---: | :--- |
| **Unit & Bit-Exact PRNG Suite** | `tests/test_prng_forensics.py` | **PASS** | Verifies embedded C kernels against NumPy, MATLAB `rng default`, R `set.seed(123)`, Python `random`, PyTorch CPU, Java `Random`, fail-closed CUDA guard, Blacklight dedup, and Open Registry validation. |
| **Test 1: Blacklight Blind Reproduction** | 6 primary-source Blacklight fixtures (zero hardcoded seeds/offsets) | **6 / 6 PASS** | Blindly recovered `plos_2026_mt19937` (`seed=42`), `nature_2021_matlab_randn` (`seed=0/5489, off=1158`), `nature_2026_r_rnorm` (`seed=123, off=1383`, row), `comm_med_2026_pcg64` (`seed=42`, row), `cell_reports_2026_python_random` (`seed=77` + 4 additional mice, partial + cap `4.2`), plus `N < 12` gate + direct PCG64 check on `nature_2026_pcg64_ndvi`. |
| **Test 2: Planted Canaries + Degeneracy** | 11 synthetic PRNG injections + 4 degenerate negative canaries | **11 / 11 PASS** (`0` spurious) | Recovered PCG64 normal/uniform, R `rnorm`/`runif`, MATLAB `randn`, PyTorch CPU exact-length & arbitrary-offset, Python `random.gauss`, `replicate_diff`, `curve_noise` (`log10(p_adj) = -42.10`), and `sorted` (`log10(p_adj) = -131.10`). |
| **Test 3: Interleaved Null Controls** | `1,104` non-PRNG columns (`6.74e10` effective trials) | **0 / 1,104 FP** (`FPR = 0.000000`) | `154` real post-cutoff PMC biological + `200` shuffled biological + `300` short noisy rounded (`N=12..20`) + `200` AR(1)/AR(2) curves (`N=48..100`) + `250` sorted normal/uniform (`N=16..80`); `14` Stage-1 candidates -> `0` verified hits. |

---

## 2. Campaign Funnel and Empirical Prevalence

Full GPU screening funnel across all untapped post-Blacklight and non-Blacklight axes (`11.35 CU` spent from a `2,401.25 CU` baseline, leaving `2,389.90 CU`; `0` statistical false positives across `32,987` Stage-1 GPU candidates; canonical receipts in [`results/campaign_funnel.json`](results/campaign_funnel.json), [`results/experiment_ledger.json`](results/experiment_ledger.json), and [`audit/verified_findings.json`](audit/verified_findings.json)):

![Empirical Screening Funnel and Per-Axis Prevalence](figures/fig1_campaign_funnel_and_axes.png)

| Corpus Axis | Unique Works Scanned | Raw + Replicate-Diff Series | Verified Undisclosed | Point Prevalence | 95% Clopper-Pearson CI (Two-Sided) | 95% One-Sided Upper Bound | Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| Post-cutoff PMC OA (`PMC1380-1386`) | `3,118` | `285,542` | `1` | `0.0321%` | `[0.0008%, 0.1786%]` | `0.1521%` | `10.7717/peerj.22060` (`+1` disclosed bioRxiv control) |
| Post-cutoff PMC OA (`PMC1377-1379`) | `1,577` | `177,381` | `2` | `0.1268%` | `[0.0154%, 0.4574%]` | `0.3987%` | `10.1038/s42003-026-10749-0`, `10.1038/s42003-026-10420-8` |
| **Post-cutoff PMC OA Combined** | **`4,695`** | **`462,923`** | **`3`** | **`0.0639%`** | **`[0.0132%, 0.1866%]`** | **`0.1651%`** | Exhaustive Nov 11 to Dec 14, 2026 PMC OA window (`8` Blacklight overlaps excluded pre-download) |
| PLOS Recent | `457` | `49,254` | `0` | `0.0000%` | `[0.0000%, 0.8039%]` | `0.6534%` | Honest zero measurement (KS-04) |
| Zenodo | `400` | `46,748` | `0` | `0.0000%` | `[0.0000%, 0.9180%]` | `0.7461%` | `1` excluded IEEE test feeder control (Criterion 5) |
| Harvard Dataverse | `187` | `12,608` | `0` | `0.0000%` | `[0.0000%, 1.9533%]` | `1.5892%` | Replaced Dryad under KS-03 (anonymous HTTP 401/403) |
| Figshare | `111` | `11,397` | `0` | `0.0000%` | `[0.0000%, 3.2687%]` | `2.6628%` | `1` excluded disclosed jitter control (`replicate_diff`) |
| **Overall Unique Corpus** | **`5,850`** | **`587,983`** | **`3`** | **`0.0513%`** | **`[0.0106%, 0.1498%]`** | **`0.1325%`** | `12,223` files (`7,282` with series); `32,987` Stage-1 -> `33` Stage-2 records across `6` works (`0` FP) |

> **Kill-Switch KS-03 Dropped Axes (Recorded Honestly):** `springer_recent` (`1,839` pilot raw series + `3,214` replicate diffs, `0` hits; dropped from main scale-up after OpenAlex HTTP 401) and `arxiv_data` (`120` probed, `0` series extracted due to `export.arxiv.org` timeouts) are included in the total `587,983` scanned series and excluded from the per-axis prevalence denominator table.

![Blacklight Catalog Blind Spots and Post-Cutoff Discovery Coverage](figures/fig3_blindspot_extension_comparison.png)

---

## 3. Detailed Audit of Net-New Undisclosed Findings and Excluded Controls

All six works that produced Stage-2 mathematical PRNG matches underwent full Gate 3 primary-source auditing across PMC JATS XML full text, Methods, figure captions, supplementary PDFs, transparent peer review records, Crossref metadata, and linked code repositories ([`audit/verified_findings_audit.md`](audit/verified_findings_audit.md)).

### 3A. Three Verified Net-New Undisclosed Journal Articles (`0` Overlap with Blacklight's 500 Papers)

| Digital Object Identifier (DOI) & PMCID | Journal (Published / PMC Deposit) | Verified Mathematical PRNG Identity | Exact Cells & Scanner Significance | Primary-Source Disclosure Audit | Standalone Recipe |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`10.1038/s42003-026-10749-0`** (`PMC13788032`, 0 citations) | *Communications Biology* (2026-08-15 / 2026-11-20) | `np.random.RandomState` (`seeds 42, 123, 21, 7`) across 5 sheets (`s7d`, `5d`, `5e`, `5f`, `s7e`). Headline `s7d` `CRMP4`: `clip(10*z42[220:440]+50, 20, 80)`. | **`1,820 / 1,820`** exact raw cells (`max_err = 9.59e-14` on `s7d`, `0.0` on `5d`/`5e`/`5f`/`s7e`) + `curve_noise` match on `s7e` `CRMP4` (`log10(p_adj) = -2,808.6` on headline). | Full XML, Methods, Supp. Fig. 7 caption, and `MOESM2` present values as QuPath single-cell immunohistochemistry optical density from 100 colorectal cancer patient specimens; zero PRNG disclosure. | [`recipes/10_1038_s42003_026_10749_0.py`](recipes/10_1038_s42003_026_10749_0.py) |
| **`10.7717/peerj.22060`** (`PMC13863887`, 0 citations) | *PeerJ* (2026-12-10 / 2026-12-10) | `np.random.RandomState(500)` (`Child.LPA.Total = 25*z500[2030:2233]+120`, `Sleep = clip(0.8*z500[3248:3451]+7.2, 5, 12)`) and wide `seed=540` (`Commute_Time_Minutes[2:203] = floor(clip(30*z540[1257:1458]+60, 10, 180))`). | **`607 / 607`** exact raw cells (`max_err = 5.40e-13`, `5.33e-15`, `0.0`; headline `log10(p_adj) = -2,803.0`) + 2 `curve_noise` columns (`Parent.MVPA.weekday`, `Parent.MVPA.weekend`). | Full XML, Materials & Methods, codebook, OSF project, and Zenodo R script present values as raw ActiGraph GT3X+ accelerometer measurements from 203 human child-parent dyads; zero PRNG disclosure. | [`recipes/10_7717_peerj_22060.py`](recipes/10_7717_peerj_22060.py) |
| **`10.1038/s42003-026-10420-8`** (`PMC13796929`, 9 citations) | *Communications Biology* (2026-06-08 / 2026-11-25) | Single stream `z42 = np.random.RandomState(42).randn(600)` across all 6 stacked ensemble sizes (`k = 1..6`) in `Figure 2a Data`, `round(clip(mean + (CI_w/1.35)*z, lo, hi), 4)`. Detected via partial-column `[500:600]` sub-windowing. | **`600 / 600`** exact cells (`max_err = 0.0000`, `0` discrepancies; `k=6` scanner `log10(p_adj) = -261.5`). | Full XML, `MOESM1` Transparent Peer Review, `MOESM2`/`MOESM3`, and GitHub repo describe Fig. 2a as 100 independent LLM runs on Tabula Sapiens; workbook Table of Contents tags `Figure 4a Data` as `"- ACTUAL DATA"` while leaving `Figure 2a Data` untagged without PRNG disclosure. | [`recipes/10_1038_s42003_026_10420_8.py`](recipes/10_1038_s42003_026_10420_8.py) |

### 3B. Three Cleanly Excluded Mathematical Controls (Honoring Pre-Committed Criterion 5)

| Identifier & Source | Mathematical PRNG Match Verified | Gate 3 Ruling | Rationale for Exclusion |
| :--- | :--- | :--- | :--- |
| **`10.5281/zenodo.18442132`** (*PTC Network Dataset*, Zenodo) | `176 / 176` exact to `np.round(3.0 * RandomState(2024).rand(176) + 1.0, 2)` on `trans_69` `Length(km)` (`log10(p_adj) = -413.0`). Receipt in [`recipes/10_5281_zenodo_18442132.py`](recipes/10_5281_zenodo_18442132.py). | `excluded_synthetic_engineering_test_system` | Coupled IEEE 33-bus / 69-bus Power-Transportation-Communication disaster-restoration optimization test feeder with no linked article claiming empirical field measurements. |
| **`10.64898/2026.11.16.767162`** (`PMC13803502`, *MetaboRx*, bioRxiv) | `65 / 65` exact to R `set.seed(42)` `runif` (`max_err = 4.88e-15`, `log10(p_adj) = -867.1`). Wild positive control for R `runif`. | `excluded_disclosed_simulation` | Explicitly disclosed in Abstract, Figure 5b caption, and Supplementary Information S2 as simulated signal drift in a perturbed example dataset. |
| **`10.6084/m9.figshare.35263297.v1`** (*Synodontis trapping data*, Figshare) | `84 / 84` exact via `replicate_diff` (`mean_depth - mean_depth_jitter = -1.0 * RandomState(42).rand(84) + 0.5`, `log10(p_adj) = -1,157.6`). Wild positive control for `replicate_diff`. | `excluded_disclosed_simulation` | Explicitly disclosed via column name `mean_depth_jitter` and accompanied by Python plotting code in the same Figshare deposit. |

---

## 4. Responsible Disclosure and Scientific Framing Policy

1. **Strictly Neutral Mathematical Scope:** A verified match between a published table and a deterministic PRNG stream establishes two objective facts only: (a) an exact mathematical sequence identity verified to rounding or IEEE-754 precision, and (b) an absence of documented simulation, jitter, imputation, or synthetic-generation disclosure in the published article, supplementary files, peer review record, and linked code repositories audited on the stated verification date. It makes no claim regarding author intent, data-generation workflow (for example, post-hoc figure reconstruction, accidental placeholder upload, or other causes), or research ethics.
2. **Pre-Committed Conservative Exclusions:** Under [`program.md`](program.md) Criterion 5, any dataset with disclosed simulation, jitter, imputation, resampling, or synthetic engineering benchmark framing is automatically excluded from undisclosed counts, and any previously retracted or corrected paper is labeled accordingly or filtered out prior to reporting.
3. **Coordinated Notification:** Findings are prepared for neutral, factual notification to the respective corresponding authors, journal editorial and research integrity offices (Springer Nature / *Communications Biology* and *PeerJ*), `@BlacklightSci`, and PubPeer, providing the exact self-contained Python verification scripts so independent parties can reproduce or clarify the published supplementary files.
4. **No Third-Party Publisher File Redistribution:** Publisher `.xlsx` spreadsheets and third-party article XML caches are excluded from git via `.gitignore`. All public benchmark fixtures are referenced strictly by canonical public URL and SHA-256 checksum in [`fixtures/manifest.json`](fixtures/manifest.json) and fetched on demand by [`scripts/fetch_fixtures.py`](scripts/fetch_fixtures.py).

---

## 5. Repository Layout

- [`REGISTRY.md`](REGISTRY.md): Auto-generated master archive table of all independently verified undisclosed PRNG papers (do not edit directly; regenerated via `scripts/verify_registry.py --write-markdown`).
- [`registry/schema.json`](registry/schema.json) and [`registry/entries/`](registry/entries/): JSON Schema (Draft 2020-12) and individual verified JSON records for every archived entry.
- [`scripts/verify_registry.py`](scripts/verify_registry.py): Registry schema validator, recipe syntax/live runner (`--run-recipes`), neutral-framing hygiene gate, and `REGISTRY.md` generator (`--write-markdown` / `--check-generated`).
- [`CONTRIBUTING.md`](CONTRIBUTING.md): Pull Request checklist and scientific inclusion criteria for submitting new findings from X/Twitter, PubPeer, or independent scans.
- [`.github/workflows/verify-registry.yml`](.github/workflows/verify-registry.yml): GitHub Actions CI running `pytest tests/test_prng_forensics.py` and `python3 scripts/verify_registry.py --check-generated` on every push and PR.
- [`program.md`](program.md): Pre-committed experimental protocol, statistical gates, and falsification kill switches (`KS-01` through `KS-06`).
- [`blindspots.json`](blindspots.json): Deduplication sets for all 500 Blacklight papers (`579` normalized DOIs, `158` core / `166` indexed PMCIDs, `25` Zenodo IDs, `1,049` URLs, `500` normalized titles) and PRNG/corpus blind-spot audit.
- [`fixtures/manifest.json`](fixtures/manifest.json) and [`scripts/fetch_fixtures.py`](scripts/fetch_fixtures.py): Canonical URLs, SHA-256 hashes, and 1-command downloader for all 6 Blacklight positive ground-truth fixtures and 3 real biological null-control workbooks.
- [`src/generators.py`](src/generators.py): Bit-exact PRNG stream generator bank with self-compiled C acceleration (`numpy`, `matlab`, `r`, `python`, `torch`, `java`).
- [`src/scanner_gpu.py`](src/scanner_gpu.py): Two-stage GPU/CPU scanner (`rfft` + offset-0 GEMM Stage 1 + exact FP64 Bonferroni/rounding Stage 2 across `raw`, `replicate_diff`, `curve_noise`, and `sorted` transforms).
- [`src/cold_audit.py`](src/cold_audit.py): Cold Instrument Audit harness (`6/6` Blacklight blind recovery, `11/11` planted canaries, `0 / 1,104` null controls).
- [`src/harvester.py`](src/harvester.py), [`src/colab_campaign.py`](src/colab_campaign.py), [`src/triage.py`](src/triage.py): Multi-source zero-overlap harvester, detached Colab GPU orchestrator with strict CU ledger, and primary-source disclosure screener / recipe generator.
- [`recipes/`](recipes/): Standalone 1-command verification scripts for all 8 Open Registry entries (3 net-new discoveries + 5 independently reproduced Blacklight benchmark articles) plus 1 excluded engineering test-system control receipt (`10_5281_zenodo_18442132.py`).
- [`audit/`](audit/): Independent Gate 2 (`cold_audit_review.md`), Gate 3 (`verified_findings_audit.md`, `verified_findings.json`), and Gate 4 (`release_prep_audit.md`) audit receipts.
- [`results/`](results/): Campaign funnel (`campaign_funnel.json`), compute ledger (`experiment_ledger.json`), Stage-2 hit receipts (`raw_hits.jsonl`), and per-stage summaries.
- [`figures/`](figures/): Reproducible figure generator (`generate_figures.py`) and rendered 300-DPI PNG figures (`fig1`, `fig2`, `fig3`).
- [`tests/test_prng_forensics.py`](tests/test_prng_forensics.py): Fast (`< 5s`) unit, bit-exact PRNG, scanner, and Open Registry regression test suite.

---

## Attribution and License

- **Methodology Baseline & Attribution:** Built as an independent open-science replication and extension of Blacklight's December 10, 2026 study ([`https://blacklight.science/posts/papers-report-rng-data/`](https://blacklight.science/posts/papers-report-rng-data/), `@BlacklightSci`).
- **License:** MIT License ([`LICENSE`](LICENSE), Copyright (c) 2026 Danial Hasan).
