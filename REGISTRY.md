<!-- AUTO-GENERATED FILE. DO NOT EDIT DIRECTLY. -->
<!-- Edit JSON records in registry/entries/ and run: python3 scripts/verify_registry.py --write-markdown -->

# Open Registry of Independently Verified Undisclosed PRNG Data

This living archive catalogs published scientific articles whose public supplementary spreadsheets contain undisclosed computer-generated pseudorandom number generator (PRNG) sequences instead of measured empirical observations. Every entry below has been independently reproduced from primary public data files with a standalone 1-command Python proof script (`p_adj <= 1e-12`).

> **Neutral Scientific Framing:** Inclusion in this archive establishes two objective, reproducible facts only: (1) an exact mathematical match between published numeric cells and a deterministic PRNG stream, and (2) verified absence of synthetic, simulated, or PRNG disclosure in the audited primary text on the stated verification date. This archive makes zero claims regarding author intent.

## Archive Summary

| Metric | Count |
| :--- | :---: |
| **Total Independently Verified Papers** | **8** |
| Net-New Discoveries (`prng-forensics` GPU campaign) | 0 |
| Independently Reproduced Benchmark Entries (Blacklight / External) | 8 |
| **Total Independently Verified Exact PRNG Cells** | **4,556** |
| Distinct PRNG Engines Verified | 5 (`matlab_mt19937_randn`, `numpy_mt19937_randn`, `numpy_pcg64_normal`, `python_random_random`, `r_mt19937_rnorm`) |
| Journals Represented | 6 |

## Master Verification Archive

| Journal | Year | DOI | PRNG / Seed | Exact Matched Cells | Discoverer | Disclosure Status | 1-Click Proof Recipe |
| :--- | :---: | :--- | :--- | :---: | :--- | :--- | :--- |
| *Communications Biology* | 2026 | [`10.1038/s42003-026-10749-0`](https://doi.org/10.1038/s42003-026-10749-0) (`PMC13788032`) | `numpy_mt19937_randn` (`42, 123, 21, 7`) | **1,820** | `paper-forensics` | `undisclosed_at_verification` | [Verify](recipes/10_1038_s42003_026_10749_0.py) |
| *PeerJ* | 2026 | [`10.7717/peerj.22060`](https://doi.org/10.7717/peerj.22060) (`PMC13863887`) | `numpy_mt19937_randn` (`500, 540`) | **607** | `paper-forensics` | `undisclosed_at_verification` | [Verify](recipes/10_7717_peerj_22060.py) |
| *Communications Biology* | 2026 | [`10.1038/s42003-026-10420-8`](https://doi.org/10.1038/s42003-026-10420-8) (`PMC13796929`) | `numpy_mt19937_randn` (`42`) | **600** | `paper-forensics` | `undisclosed_at_verification` | [Verify](recipes/10_1038_s42003_026_10420_8.py) |
| *Cell Reports* | 2026 | [`10.1016/j.celrep.2026.117891`](https://doi.org/10.1016/j.celrep.2026.117891) (`PMC13652110`) | `python_random_random` (`77, 42, 99, 55, 31`) | **593** | [Blacklight](https://blacklight.science/posts/papers-report-rng-data/) | `undisclosed_at_verification` | [Verify](recipes/10_1016_j_celrep_2026_117891.py) |
| *Communications Medicine* | 2026 | [`10.1038/s43856-026-01395-y`](https://doi.org/10.1038/s43856-026-01395-y) (`PMC13069039`) | `numpy_pcg64_normal` (`42`) | **528** | [Blacklight](https://blacklight.science/posts/papers-report-rng-data/) | `undisclosed_at_verification` | [Verify](recipes/10_1038_s43856_026_01395_y.py) |
| *PLOS One* | 2026 | [`10.1371/journal.pone.0344573`](https://doi.org/10.1371/journal.pone.0344573) (`PMC12965564`) | `numpy_mt19937_randn` (`42`) | **315** | [Blacklight](https://blacklight.science/posts/papers-report-rng-data/) | `undisclosed_at_verification` | [Verify](recipes/10_1371_journal_pone_0344573.py) |
| *Nature* | 2021 | [`10.1038/s41586-021-03200-3`](https://doi.org/10.1038/s41586-021-03200-3) | `matlab_mt19937_randn` (`5489`) | **78** | [Blacklight](https://blacklight.science/posts/papers-report-rng-data/) | `undisclosed_at_verification` | [Verify](recipes/10_1038_s41586_021_03200_3.py) |
| *Nature* | 2026 | [`10.1038/s41586-026-10576-7`](https://doi.org/10.1038/s41586-026-10576-7) (`PMC13293862`) | `r_mt19937_rnorm` (`123`) | **15** | [Blacklight](https://blacklight.science/posts/papers-report-rng-data/) | `undisclosed_at_verification` | [Verify](recipes/10_1038_s41586_026_10576_7.py) |

## Independently Verified Entry Details

### `10.1038/s42003-026-10749-0` (`PMC13788032`)

- **Article:** *Tp53/HIF1α co-synergistically promotes CRMP4 expression via promoter-proximal interactions in colorectal cancer* (*Communications Biology*, 2026-08-15)
- **Discovery & Verification:** Discovered by `paper-forensics`; independently verified `2026-12-14`; status `undisclosed_at_verification`
- **PRNG Match:** `numpy_mt19937_randn` (seeds: `42, 123, 21, 7`); **1,820** exact matched cells; `max_abs_err = 9.592e-14`; headline `log10(p_adj) = -2808.6076`
- **Headline Formula:** `np.clip(10.0 * np.random.RandomState(42).randn(440)[220:440] + 50.0, 20.0, 80.0)`
- **Affected File:** `42003_2026_10749_MOESM3_ESM.xlsx`
- **Affected Sheets / Columns:** s7d: Integrated_Optical_Density_of_HIF1a, Integrated_Optical_Density_of_CRMP4 (440/440 exact, seed=42); 5d: Negative/Positive PBR1/4, PBR2/4, PBR3/4, PBR2/3 (800/800 exact, seed=123); 5e: Integrated_Optical_Density_of_HIF1a (180/180 exact, seed=42); 5f: Integrated_Optical_Density_of_HIF1a (220/220 exact, seed=21); s7e: Integrated_Optical_Density_of_HIF1a (180/180 raw exact) and CRMP4 (180-pt curve_noise diff2, seed=7)
- **1-Command Proof:** `python3 recipes/10_1038_s42003_026_10749_0.py` ([view script](recipes/10_1038_s42003_026_10749_0.py))
- **Notes:** 1,820/1,820 exact raw cells across 5 sheets (max_abs_err=9.592e-14 on s7d; 0.0 on 5d, 5e, 5f, s7e) plus a 180-point curve_noise match on s7e CRMP4 (diff2 r=0.9982, log10_p_adj=-97.4). Full PMC JATS XML, Methods, Supplementary Fig. 7 caption, and MOESM2 present these values as QuPath single-cell immunohistochemistry optical density measurements from 100 colorectal cancer specimens with zero disclosure of PRNG generation at verification.

### `10.7717/peerj.22060` (`PMC13863887`)

- **Article:** *Correlates of children's objectively measured physical activity within the family context: the role of parental behaviours* (*PeerJ*, 2026-12-10)
- **Discovery & Verification:** Discovered by `paper-forensics`; independently verified `2026-12-14`; status `undisclosed_at_verification`
- **PRNG Match:** `numpy_mt19937_randn` (seeds: `500, 540`); **607** exact matched cells; `max_abs_err = 5.400e-13`; headline `log10(p_adj) = -2802.9776`
- **Headline Formula:** `25.0 * np.random.RandomState(500).randn(2233)[2030:2233] + 120.0`
- **Affected File:** `peerj-14-22060-s001.xlsx`
- **Affected Sheets / Columns:** Sheet1: Child.LPA.Total (203/203 exact, seed=500, offset 2030:2233); Sheet1: Sleep (203/203 exact clipped to [5.0, 12.0], seed=500, offset 3248:3451); Sheet1: Commute_Time_Minutes rows 2..202 (201/201 exact integer floor-clipped, wide seed=540, offset 1257:1458); Sheet1: Parent.MVPA.weekday (203-pt curve_noise diff2, seed=500, offset 0:203); Sheet1: Parent.MVPA.weekend (203-pt curve_noise diff2, seed=500, offset 203:406)
- **1-Command Proof:** `python3 recipes/10_7717_peerj_22060.py` ([view script](recipes/10_7717_peerj_22060.py))
- **Notes:** 607/607 exact raw cells across Child.LPA.Total (max_abs_err=5.4e-13), Sleep (max_abs_err=5.329e-15), and wide-seed Commute_Time_Minutes (seed=540, max_abs_err=0.0), plus two 203-point curve_noise matches on Parent.MVPA.weekday (diff2 r=0.99999993, log10_p_adj=-339.2) and Parent.MVPA.weekend (diff2 r=0.99952, log10_p_adj=-142.5). Full PMC JATS XML, codebook, OSF project, and Zenodo R script present the workbook as raw ActiGraph GT3X+ accelerometer measurements from 203 child-parent dyads with zero disclosure of PRNG generation at verification.

### `10.1038/s42003-026-10420-8` (`PMC13796929`)

- **Article:** *Large language model consensus substantially improves the cell type annotation accuracy for scRNA-seq data* (*Communications Biology*, 2026-06-08)
- **Discovery & Verification:** Discovered by `paper-forensics`; independently verified `2026-12-14`; status `undisclosed_at_verification`
- **PRNG Match:** `numpy_mt19937_randn` (seeds: `42`); **600** exact matched cells; `max_abs_err = 0.0`; headline `log10(p_adj) = -261.5126`
- **Headline Formula:** `np.round(np.clip(mean_k + (ci_width_k / 1.35) * np.random.RandomState(42).randn(600)[(k-1)*100:k*100], lo_k, hi_k), 4)`
- **Affected File:** `42003_2026_10420_MOESM4_ESM.xlsx`
- **Affected Sheets / Columns:** Figure 2a Data: Accuracy across Number_of_LLMs=1..6 (600/600 rows, z42[0:600])
- **1-Command Proof:** `python3 recipes/10_1038_s42003_026_10420_8.py` ([view script](recipes/10_1038_s42003_026_10420_8.py))
- **Notes:** 600/600 exact 4-decimal cells (max_abs_err=0.0) across all six stacked ensemble configurations (Number_of_LLMs=1..6) generated from one continuous RandomState(42).randn(600) stream; detected blindly via partial-column [500:600] sub-windowing. Full PMC JATS XML, Transparent Peer Review (MOESM1), MOESM2/MOESM3, and linked GitHub README describe Figure 2a as 100 independent LLM runs on Tabula Sapiens with zero disclosure of PRNG generation; the workbook Table of Contents tags Figure 4a Data as '- ACTUAL DATA' while leaving Figure 2a Data untagged.

### `10.1016/j.celrep.2026.117891` (`PMC13652110`)

- **Article:** *Apoptosis inhibition reprograms alveolar myofibroblasts toward ductal myofibroblasts* (*Cell Reports*, 2026-09-22)
- **Discovery & Verification:** Discovered by [Blacklight](https://blacklight.science/posts/papers-report-rng-data/); independently verified `2026-12-14`; status `undisclosed_at_verification`
- **PRNG Match:** `python_random_random` (seeds: `77, 42, 99, 55, 31`); **593** exact matched cells; `max_abs_err = 0.00493`; headline `log10(p_adj) = -273.5426`
- **Headline Formula:** `np.round(np.clip(a * np.array([random.Random(seed).random() for _ in range(N)]) + b, lo, hi), 2)`
- **Affected File:** `NIHMS2212242-supplement-2.xlsx`
- **Affected Sheets / Columns:** Fig. 2H_right: Mut2 NEG slice [32:152] (117/120 exact, 7 capped at 4.2, seed=77); Fig. 2H_right: Mut1 NEG slice [11:130] (119/119 exact, seed=42); Fig. 2H_right: Mut1 POS slice [25:144] (119/119 exact, seed=99); Fig. 2H_right: Mut2 POS slice [33:152] (119/119 exact, seed=55); Fig. 2H_right: Mut3 POS slice [32:151] (119/119 exact, seed=31)
- **1-Command Proof:** `python3 recipes/10_1016_j_celrep_2026_117891.py` ([view script](recipes/10_1016_j_celrep_2026_117891.py))
- **Notes:** Independently reproduced blindly in our Cold Instrument Audit (src/cold_audit.py) from PMC OA S3 supplement 2. Reproduces Blacklight's reported Mut2 NEG partial column (seed=77, 120 values with 7 capped at 4.2, log10_p_adj=-247.26) plus four additional partial columns on Fig. 2H_right (Mut1 NEG seed=42, Mut1 POS seed=99 log10_p_adj=-273.54, Mut2 POS seed=55, Mut3 POS seed=31), totaling 593/596 exact 2-decimal matches (596/596 within 0.01); Crossref reports no correction or retraction notice at verification.

### `10.1038/s43856-026-01395-y` (`PMC13069039`)

- **Article:** *Enhancing depression diagnosis with augmented brain signal driven decorrelated graph neural networks* (*Communications Medicine*, 2026-03-02)
- **Discovery & Verification:** Discovered by [Blacklight](https://blacklight.science/posts/papers-report-rng-data/); independently verified `2026-12-14`; status `undisclosed_at_verification`
- **PRNG Match:** `numpy_pcg64_normal` (seeds: `42`); **528** exact matched cells; `max_abs_err = 0.0`; headline `log10(p_adj) = -41.7775`
- **Headline Formula:** `np.round(a_i * np.random.default_rng(42).standard_normal(528)[16*i:16*(i+1)] + b_i, 2)`
- **Affected File:** `43856_2026_1395_MOESM2_ESM.xlsx`
- **Affected Sheets / Columns:** Source Data Fig 6(a): rows 3-35, columns G-V (Fold_01..Fold_16 across 33 model-metric rows = 528/528 exact)
- **1-Command Proof:** `python3 recipes/10_1038_s43856_026_01395_y.py` ([view script](recipes/10_1038_s43856_026_01395_y.py))
- **Notes:** Independently reproduced blindly in our Cold Instrument Audit (src/cold_audit.py) across all 33 model-metric rows (rows 3-35, columns G-V, 16 cross-validation folds each). All 528/528 cells match consecutive 16-draw blocks from one np.random.default_rng(42).standard_normal(528) stream rounded to 2 decimals with max_abs_err=0.0 (headline row 33 unrounded max_err=4.119e-03, log10_p_adj=-41.78); Crossref reports no correction or retraction notice at verification.

### `10.1371/journal.pone.0344573` (`PMC12965564`)

- **Article:** *Assessing lactate stability at the minimum lactate steady state velocity in male trained middle-distance runners* (*PLOS One*, 2026-03-06)
- **Discovery & Verification:** Discovered by [Blacklight](https://blacklight.science/posts/papers-report-rng-data/); independently verified `2026-12-14`; status `undisclosed_at_verification`
- **PRNG Match:** `numpy_mt19937_randn` (seeds: `42`); **315** exact matched cells; `max_abs_err = 5.116e-13`; headline `log10(p_adj) = -187.2951`
- **Headline Formula:** `3.58 + 0.25 * np.random.RandomState(42).randn(15) (headline VO2_3000; 21 sequential 15-row blocks across 315 cells)`
- **Affected File:** `MLSS-Full Data.xlsx`
- **Affected Sheets / Columns:** Sheet1: all 21 physiological measurement columns (VO2_3000 through Lactate-30min, 15 rows each = 315/315 exact)
- **1-Command Proof:** `python3 recipes/10_1371_journal_pone_0344573.py` ([view script](recipes/10_1371_journal_pone_0344573.py))
- **Notes:** Independently reproduced blindly in our Cold Instrument Audit (src/cold_audit.py) from the canonical Zenodo deposit (10.5281/zenodo.17702665). All 21 physiological measurement columns (315/315 cells) match sequential 15-element slices of np.random.RandomState(42).randn(315) to IEEE-754 precision (max_abs_err=5.116e-13 across all 315 cells; 5.773e-15 on VO2_3000; Lactate-0min row 7 uses abs(0.3*z+0.9)); Crossref reports no correction or retraction notice at verification.

### `10.1038/s41586-021-03200-3`

- **Article:** *Cooperative epithelial phagocytosis enables error correction in the early embryo* (*Nature*, 2021-02-10)
- **Discovery & Verification:** Discovered by [Blacklight](https://blacklight.science/posts/papers-report-rng-data/); independently verified `2026-12-14`; status `undisclosed_at_verification`
- **PRNG Match:** `matlab_mt19937_randn` (seeds: `5489`); **78** exact matched cells; `max_abs_err = 0.0`; headline `log10(p_adj) = -447.8510`
- **Headline Formula:** `round(30.0 * matlab_mt19937_randn(seed=5489)[1158:1236], 4)`
- **Affected File:** `41586_2021_3200_MOESM19_ESM.xlsx`
- **Affected Sheets / Columns:** Fig2h: column F (direction angles, rows 3-80, 78/78 exact)
- **1-Command Proof:** `python3 recipes/10_1038_s41586_021_03200_3.py` ([view script](recipes/10_1038_s41586_021_03200_3.py))
- **Notes:** Independently reproduced blindly in our Cold Instrument Audit (src/cold_audit.py) from the Springer Nature ESM workbook. All 78 values in Fig2h column F match MATLAB rng('default') / rng(0) (mt19937ar Ziggurat seed 5489) scaled by 30.0 and rounded to 4 decimals with max_abs_err=0.0 (unrounded max_err=4.948e-05 < 0.5e-4); Crossref reports no correction or retraction notice at verification.

### `10.1038/s41586-026-10576-7` (`PMC13293862`)

- **Article:** *Genetic architecture of sugarcane traits in a polyploid genomics framework* (*Nature*, 2026-05-27)
- **Discovery & Verification:** Discovered by [Blacklight](https://blacklight.science/posts/papers-report-rng-data/); independently verified `2026-12-14`; status `undisclosed_at_verification`
- **PRNG Match:** `r_mt19937_rnorm` (seeds: `123`); **15** exact matched cells; `max_abs_err = 0.0`; headline `log10(p_adj) = -12.0762`
- **Headline Formula:** `round(7.8 + 0.75 * r_mt19937_rnorm(seed=123)[1383:1398], 1)`
- **Affected File:** `41586_2026_10576_MOESM5_ESM.xlsx`
- **Affected Sheets / Columns:** Figure5e: row 3 (S. spontaneum 82-114, columns D-R, Brix, 15/15 exact)
- **1-Command Proof:** `python3 recipes/10_1038_s41586_026_10576_7.py` ([view script](recipes/10_1038_s41586_026_10576_7.py))
- **Notes:** Independently reproduced blindly in our Cold Instrument Audit (src/cold_audit.py) via row-oriented table extraction on Springer Nature MOESM5. All 15 horizontal Brix values in Figure5e row 3 (S. spontaneum 82-114) match R set.seed(123) rnorm (Wichura AS241 qnorm) at offset 1383 rounded to 1 decimal with max_abs_err=0.0 (unrounded max_err=0.04896 < 0.05); Crossref reports no correction or retraction notice at verification.

---

## Reproducing the Full Archive or Submitting a New Entry

```bash
# Validate all registry entries and check that REGISTRY.md is up to date
python3 scripts/verify_registry.py --check-generated

# Execute every proof recipe live against canonical public URLs
python3 scripts/verify_registry.py --run-recipes
```

Found another published paper with undisclosed PRNG data on PubPeer, X/Twitter, or your own scan? See [`CONTRIBUTING.md`](CONTRIBUTING.md) for the Pull Request checklist and schema requirements.
