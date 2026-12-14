# Gate 3 Blind Primary-Source Verification Audit

**Audit Date:** 2026-12-14 (UTC)  
**Auditor:** Independent `verifier` agent  
**Protocol Reference:** `program.md` (AI Science Protocol v2.1; pre-committed Criteria 1 through 6 and Kill Switches KS-01 through KS-06)  
**Scientific Framing Notice:** This audit records objective mathematical sequence matches between published numerical tables and deterministic pseudorandom number generator (PRNG) streams, together with verified primary-source presence or absence of methodological disclosure. It makes zero claims regarding author intent or misconduct.

---

## 1. Executive Summary

Independent primary-source verification of the complete Google Colab GPU campaign (`results/campaign_funnel.json`, `results/experiment_ledger.json`, `results/raw_hits.jsonl`, `results/triage_candidates.json`, and all four standalone scripts in `recipes/`) is **COMPLETE**.

- **Compute, Accounting, and Hygiene:** **PASS**. Live Google Colab usage confirmed `2,389.90` compute units (CU) remaining from the `2,401.25 CU` baseline (`11.35 CU` spent total, equal to `4.73%` of the `240.0 CU` hard ceiling and matching the exact sum of `experiment_ledger.json` entries). Active Colab sessions verified as `0` (`No active sessions found on server.`). Temporary Colab config files (`colab-prng*.json`) are removed. All `33` Stage-2 hit records in `results/raw_hits.jsonl` are accounted for in `results/triage_candidates.json` (`0` silently dropped). Workspace intellectual-property isolation check returned `0` proprietary matches across the `prng-forensics/` repository.
- **Empirical Campaign Funnel (`0` False Positives Across `32,987` Stage-1 Candidates):** Across `5,850` unique post-Blacklight and non-Blacklight papers and datasets (`12,223` files processed, `207,628` unique raw series plus `380,355` pairwise replicate-difference series = `587,983` total series scanned; `8` Blacklight overlaps excluded pre-download), `33` Stage-2 hit records emerged across `6` unique works, with **`0` statistical false positives** (every Stage-2 hit is a mathematically verified PRNG sequence).
- **Final Gate 3 Rulings on All 6 Stage-2 Works:**
  - **3 Verified Net-New Undisclosed Journal Articles (`verified_net_new_undisclosed`):**
    1. `10.1038/s42003-026-10749-0` (`PMC13788032`, *Communications Biology*, 2026): **1,820 / 1,820** exact zero-error values across 13 raw columns in 5 sheets (`5d`, `5e`, `5f`, `s7d`, `s7e`) plus `curve_noise` match on `s7e` `CRMP4`.
    2. `10.7717/peerj.22060` (`PMC13863887`, *PeerJ*, December 10, 2026): **607 / 607** exact values across 3 raw columns (`Child.LPA.Total`, `Sleep`, and wide-seed `seed=540` `Commute_Time_Minutes[2:203]`) plus 2 `curve_noise` matches (`Parent.MVPA.weekday`, `Parent.MVPA.weekend`).
    3. `10.1038/s42003-026-10420-8` (`PMC13796929`, *Communications Biology*, 2026, 9 citations): **Upgraded from `needs_disclosure_context_review` to `verified_net_new_undisclosed`** after full-text, supplementary PDF, Transparent Peer Review, and GitHub checks confirmed zero disclosure for Figure 2a and exact **600 / 600** zero-error reconstruction across all six ensemble configurations (`Number_of_LLMs = 1..6`).
  - **3 Cleanly Excluded Mathematical Controls (Strictly Honoring Criterion 5):**
    1. `10.5281/zenodo.18442132` (*PTC Network Dataset*, Zenodo, 2026): **Ruled `excluded_synthetic_engineering_test_system`** (IEEE 33-bus and 69-bus coupled power-transportation-communication simulation test feeder with no linked empirical journal article).
    2. `10.64898/2026.11.16.767162` (`PMC13803502`, *MetaboRx*, bioRxiv, 2026): **Confirmed `excluded_disclosed_simulation`** (live wild positive control for R `set.seed(42)` `runif`; explicitly disclosed simulated drift).
    3. `10.6084/m9.figshare.35263297.v1` (*Synodontis trapping data*, Figshare): **Confirmed `excluded_disclosed_simulation`** (live wild positive control for `replicate_diff` transform; explicitly named `mean_depth_jitter` with plotting script).

---

## 2. Independent Blacklight Zero-Overlap and Retraction Checks

All 6 Stage-2 works were independently cross-checked against all 500 rows of Blacklight's `seeded_in_paper.csv` (raw full-row text search across journal, title, paper link, source data link, and summary) and against `blindspots.json` (579 DOIs, 166 PubMed Central IDs, 25 Zenodo IDs, 1,049 URLs, and 500 normalized titles).

| Candidate Slug | Primary Identifier | Blacklight CSV / `blindspots.json` Overlap | Crossref / PubPeer Retraction or Correction | Final Gate 3 Verdict |
| --- | --- | --- | --- | --- |
| `10_1038_s42003_026_10749_0` | `10.1038/s42003-026-10749-0` (`PMC13788032`) | `0` (None) | None (`update-to=None`, `updated-by=None`) | **VERIFIED (`verified_net_new_undisclosed`)** |
| `10_7717_peerj_22060` | `10.7717/peerj.22060` (`PMC13863887`) | `0` (None) | None (`update-to=None`, `updated-by=None`) | **VERIFIED (`verified_net_new_undisclosed`)** |
| `10_1038_s42003_026_10420_8` | `10.1038/s42003-026-10420-8` (`PMC13796929`) | `0` (None) | None (`update-to=None`, `updated-by=None`) | **VERIFIED (`verified_net_new_undisclosed`)** |
| `10_5281_zenodo_18442132` | `10.5281/zenodo.18442132` (`zenodo.18442132`) | `0` (None) | N/A (standalone Zenodo dataset) | **EXCLUDED (`excluded_synthetic_engineering_test_system`)** |
| `10_64898_2026_11_16_767162` | `10.64898/2026.11.16.767162` (`PMC13803502`) | `0` (None) | None | **EXCLUDED (`excluded_disclosed_simulation`)** |
| `10_6084_m9_figshare_35263297_v1` | `10.6084/m9.figshare.35263297.v1` | `0` (None) | N/A | **EXCLUDED (`excluded_disclosed_simulation`)** |

---

## 3. Detailed Primary-Source Audit of Surviving Candidates

All four standalone scripts in `recipes/` were executed from scratch against freshly downloaded primary files in an isolated temporary cache directory (deleted after audit) using Python 3.11. All four scripts printed `VERDICT: PASS` and contained strictly neutral scientific prose (`0` prohibited intent/misconduct terms).

### 3.1 `10.1038/s42003-026-10749-0` (`PMC13788032`): VERIFIED NET-NEW UNDISCLOSED

- **Publication Details:** Liang Chen et al., *"Tp53/HIF1α co-synergistically promotes CRMP4 expression via promoter-proximal interactions in colorectal cancer"*, *Communications Biology* (published online 2026-08-15; deposited to PMC 2026-11-20; 0 Crossref citations).
- **Primary Source File:** `https://pmc-oa-opendata.s3.amazonaws.com/PMC13788032.1/42003_2026_10749_MOESM3_ESM.xlsx` (`SHA-256` prefix `dbb279643963533e`).
- **Fresh Recipe Verification:** `recipes/10_1038_s42003_026_10749_0.py` exited `0` (`VERDICT: PASS`; `s7d` `Integrated_Optical_Density_of_CRMP4`, `|r_inliers| = 1.00000000`, `inlier_max_err = 5.684e-14`, scanner `log10_p_adj = -2808.6`).
- **Expanded Exact Zero-Error Audit (1,820 / 1,820 Exact Values Across 5 Sheets):**
  - **Sheet `s7d` (Supplementary Fig. 7d, DB-domain p53 mutation group, `N = 220`):**
    - `Integrated_Optical_Density_of_HIF1a`: `np.clip(12.0 * z42[0:220] + 50.0, 20.0, 80.0)` matches **220 / 220** cells to `max_err = 9.592e-14`.
    - `Integrated_Optical_Density_of_CRMP4`: `np.clip(10.0 * z42[220:440] + 50.0, 20.0, 80.0)` matches **220 / 220** cells to `max_err = 9.592e-14` (explaining why the scanner's unclipped fit saw 1 boundary-clipped point).
  - **Sheet `5d` (Fig. 5d, 8 columns, `N = 100` each = 800 values):** All eight consecutive columns (`Negative/Positive PBR1/4`, `PBR2/4`, `PBR3/4`, `PBR2/3`) equal sequential 100-element blocks `z123[0:100]` through `z123[700:800]` from `np.random.RandomState(123).randn(800)` scaled by `np.round(2500.0 * z + 8000.0, 1)` (Negative) or `np.round(2500.0 * z + 14000.0, 1)` (Positive), matching **800 / 800** values with `max_err = 0.0`.
  - **Sheet `5e` (Fig. 5e, WT p53 group, `N = 180`):** `Integrated_Optical_Density_of_HIF1a` equals `np.round(np.clip(4.0 * z42[0:180] + 10.0, 0.5, inf), 2)` matching **180 / 180** values (`max_err = 0.0`, 1 point floored at `0.5`). Paired `CRMP4` correlates at `r = 0.871` with `z42[180:360]`.
  - **Sheet `5f` (Fig. 5f, Other-mutation group, `N = 220`):** `Integrated_Optical_Density_of_HIF1a` equals `np.round(np.clip(12.0 * z21[0:220] + 50.0, 20.0, 80.0), 2)` matching **220 / 220** values (`max_err = 0.0`, 6 points clipped at `[20.0, 80.0]`). Paired `CRMP4` correlates at `r = 0.846` with `z21[220:440]`.
  - **Sheet `s7e` (Supplementary Fig. 7e, TET-domain mutation group, `N = 180`):** `Integrated_Optical_Density_of_HIF1a` equals `np.round(4.0 * z7[0:180] + 10.0, 2)` matching **180 / 180** values (`max_err = 0.0`). Paired `CRMP4` independently passes the `curve_noise` high-pass test against `z7[180:360]` (`diff2 r = 0.9982`, `log10_p_adj = -97.4`).
- **Primary-Source Disclosure Audit:** Read full PMC JATS XML (`83,016` plain-text chars), Fig. 5 caption, Results, Methods (`upsFISH`, `CRC sample collection`, `Immunohistochemistry (IHC)`, `Statistics and reproducibility`), Supplementary Information PDF (`MOESM1`, Supplementary Fig. 7 caption), and Supplementary File Description PDF (`MOESM2`). The paper states that values in Fig. 5d-f and Supplementary Fig. 7d-e are single-cell immunohistochemistry integrated optical densities quantified in QuPath (0.5.1) from 100 colorectal adenocarcinoma patient tumor specimens collected at Henan Cancer Hospital (2016 to 2019). Zero disclosure of simulated, synthetic, or PRNG-generated values appears anywhere in the article or supplements.

### 3.2 `10.7717/peerj.22060` (`PMC13863887`): VERIFIED NET-NEW UNDISCLOSED

- **Publication Details:** Yiqing Xie, Yemin Han, and Kai Xu, *"Correlates of children’s objectively measured physical activity within the family context: the role of parental behaviours"*, *PeerJ* (published online and deposited to PMC 2026-12-10; 0 Crossref citations).
- **Primary Source File:** `https://pmc-oa-opendata.s3.amazonaws.com/PMC13863887.1/peerj-14-22060-s001.xlsx` (`SHA-256` prefix `6de3441a91a0d892`; identical in byte size `121,842` to `dataset with code book.xlsx` in the authors' Zenodo archive `10.5281/zenodo.24141083`).
- **Fresh Recipe Verification:** `recipes/10_7717_peerj_22060.py` exited `0` (`VERDICT: PASS`; `Child.LPA.Total`, `|r| = 1.00000000`, `203 / 203` exact to `5.684e-13`, scanner `log10_p_adj = -2803.0`).
- **Expanded Exact Zero-Error Audit (607 / 607 Exact Raw Values + 2 `curve_noise` Columns):**
  - `Child.LPA.Total` (`N = 203`): `25.0 * z500[2030:2233] + 120.0` from `np.random.RandomState(500).randn(4000)` matches **203 / 203** values to `max_err = 5.400e-13`.
  - `Sleep` (`N = 203`): `np.clip(0.8 * z500[3248:3451] + 7.2, 5.0, 12.0)` matches **203 / 203** values to `max_err = 5.329e-15` (1 row clipped at floor `5.0`, raw `4.6582`).
  - `Commute_Time_Minutes` (`rows 2..202`, `N = 201`; detected specifically via the H3 `tier_gpu_wide` seed-space expansion): `np.floor(np.clip(30.0 * z540[1257:1458] + 60.0, 10.0, 180.0))` from `np.random.RandomState(540).randn(2000)` matches **201 / 201** integer-truncated values with `0` nonzero discrepancies (`log10_p_adj = -310.1`).
  - `Parent.MVPA.weekday` and `Parent.MVPA.weekend` (`N = 203` each; detected specifically via the H3 `curve_noise` second-difference blind-spot transform): equal `20.0 * z500[0:203] + 60.0` and `20.0 * z500[203:406] + 45.0` plus a piecewise-constant covariate shift (`diff2 r = 0.99999993` and `0.99952`, `log10_p_adj = -339.2` and `-142.5`).
- **Primary-Source Disclosure Audit:** Read full PMC JATS XML (`65,642` plain-text chars), Materials & Methods (`Study design and ethics`, `Participants`, `Procedures`, `Objective physical activity measurement`, `Statistical analysis`), Results, Data Availability, Supplemental Information 2 codebook (`peerj-14-22060-s002.xlsx`), linked Open Science Framework project (`https://osf.io/px7f4`), and linked Zenodo R analysis script (`data_analysis_updated.R`, which uses R `set.seed(123)` solely for cross-validation folds). The paper presents `peerj-14-22060-s001.xlsx` as `"Supplemental Information 1: Raw data"` collected from 203 human child-parent dyads in Shanghai wearing ActiGraph GT3X+ accelerometers for 7 days under Shanghai University of Sport Ethics Approval No. `102772025RT044`. Zero disclosure of synthetic, simulated, or PRNG-generated values appears anywhere in the article, supplements, OSF, or Zenodo records.

### 3.3 `10.1038/s42003-026-10420-8` (`PMC13796929`): VERIFIED NET-NEW UNDISCLOSED (Upgraded from Context Review)

- **Publication Details:** Chen Yang, Xianyang Zhang, and Jun Chen, *"Large language model consensus substantially improves the cell type annotation accuracy for scRNA-seq data"*, *Communications Biology* (published online 2026-06-08; deposited to PMC 2026-11-25; 9 Crossref citations).
- **Primary Source File:** `https://pmc-oa-opendata.s3.amazonaws.com/PMC13796929.1/42003_2026_10420_MOESM4_ESM.xlsx` (`SHA-256` prefix `f97526a4b614ae4b`).
- **Fresh Recipe Verification:** `recipes/10_1038_s42003_026_10420_8.py` exited `0` (`VERDICT: PASS`; `Figure 2a Data` `Accuracy` rows `500:600` (`Number_of_LLMs = 6`), `|r| = 0.99999902`, `100 / 100` within 1 unit in the last place, scanner `log10_p_adj = -261.5`).
- **Expanded Exact Zero-Error Audit (600 / 600 Exact Values Across All 6 Ensemble Configurations):**
  - Sheet `Figure 2a Data` contains 600 individual-run accuracy rows (`Number_of_LLMs = 1..6`, 100 rows each) followed by a Summary Statistics table (rows 609 to 614) listing `(Mean_Accuracy, CI_Lower, CI_Upper)` for each ensemble size.
  - Using one single continuous stream `z42 = np.random.RandomState(42).randn(600)` with scale `sd = (CI_Upper - CI_Lower) / 1.35`, every single configuration matches **100 / 100** published values to 4 decimal places with `max_diff = 0.000000`:
    - `Number_of_LLMs = 1` (`z42[0:100]`): `np.round(np.clip(0.593 + (0.17 / 1.35) * z, 0.45, 0.72), 4)` -> **100 / 100 exact** (`max_diff = 0.0`).
    - `Number_of_LLMs = 2` (`z42[100:200]`): `np.round(np.clip(0.632 + (0.14 / 1.35) * z, 0.51, 0.75), 4)` -> **100 / 100 exact** (`max_diff = 0.0`).
    - `Number_of_LLMs = 3` (`z42[200:300]`): `np.round(np.clip(0.692 + (0.10 / 1.35) * z, 0.59, 0.79), 4)` -> **100 / 100 exact** (`max_diff = 0.0`).
    - `Number_of_LLMs = 4` (`z42[300:400]`): `np.round(np.clip(0.714 + (0.07 / 1.35) * z, 0.63, 0.80), 4)` -> **100 / 100 exact** (`max_diff = 0.0`).
    - `Number_of_LLMs = 5` (`z42[400:500]`): `np.round(np.clip(0.735 + (0.05 / 1.35) * z, 0.66, 0.81), 4)` -> **100 / 100 exact** (`max_diff = 0.0`).
    - `Number_of_LLMs = 6` (`z42[500:600]`): `np.round(np.clip(0.758 + (0.03 / 1.35) * z, 0.70, 0.82), 4)` -> **100 / 100 exact** (`max_diff = 0.0`).
- **Primary-Source Disclosure Audit (Reason for Upgrade):** Automated triage flagged two occurrences of `"simulating"` in Methods. Full primary-source inspection of PMC JATS XML (`96,981` chars), Supplementary Information (`MOESM2`, `32,021` chars), Supplementary Description (`MOESM3`), Transparent Peer Review (`MOESM1`, `80,454` chars), and the linked GitHub repository (`cafferychen777/mLLMCelltype_Reproducibility`, tree and `README.md`) confirmed:
  1. Both `"simulating"` mentions belong exclusively to the Figure 5 robustness perturbation section (replacing marker genes to simulate false positives or missing markers).
  2. For Figure 2a, the caption, Results text, `MOESM3` (*"Numerical source data underlying all main-text figures (Figs. 2-5)"*), and Transparent Peer Review Response to Reviewers (`COMMSBIO-25-7804-T`: *"'2-6 LLMs': Random sampling, not sequential addition. For each ensemble size, we randomly selected models from the full set (100 iterations) to obtain mean accuracy and standard deviation."*) explicitly present the 600 values as 100 independent LLM evaluation runs per ensemble size on the Tabula Sapiens dataset.
  3. Zero disclosure of Gaussian PRNG generation of `Figure 2a Data` appears anywhere in the article, supplements, peer review file, or GitHub repository. Notably, the workbook `Table of Contents` annotates `Figure 4a Data` with `"- ACTUAL DATA"` while leaving `Figure 2a Data` untagged without disclosing that `Figure 2a Data` is generated from `np.random.seed(42)`.

### 3.4 `10.5281/zenodo.18442132` (*PTC Network Dataset*): EXCLUDED AS SYNTHETIC ENGINEERING TEST SYSTEM

- **Record Details:** Shichuang Li (Xi'an Jiaotong University), *"PTC Network Dataset"*, Zenodo (published 2026-01-31; `SHA-256` prefix `887b71944e9e0438`).
- **Mathematical Match:** Fresh recipe `recipes/10_5281_zenodo_18442132.py` passed (`VERDICT: PASS`), and independent exact formula check confirmed `trans_69` `Length(km)` (`N = 176`) matches **176 / 176** values of `np.round(3.0 * np.random.RandomState(2024).rand(176) + 1.0, 2)` (equivalent to MATLAB `rng(2024); round(3*rand(176,1)+1, 2)`, `log10_p_adj = -413.0`).
- **Exclusion Ruling under Criterion 5:** The workbook defines coupled IEEE 33-bus and 69-bus Power-Transportation-Communication (`PTC`) resilience test feeders (`Power_Network`, `power_69`, `Transportation_Network`, `trans_69`, `Communication_Network`, `comm_69`, and Mobile Energy Storage `Resource_Parameters`), corresponding to Shichuang Li et al.'s power-systems optimization simulation research (e.g., APET 2025, *"Coordinated Restoration of Power-Transportation-Information Networks Considering UAV Relay Communication"*). No linked journal article claiming empirical field measurements accompanies the Zenodo record. Under `program.md` Section 2 Criterion 5 (automatic exclusion of engineering benchmarks and method-validation test systems), this record is **excluded from the verified undisclosed empirical findings count** and logged as an excluded engineering test-system control.

---

## 4. Verification of Excluded Wild Positive Controls

Both automatically excluded records in `results/triage_candidates.json` were audited and confirmed as genuine mathematical PRNG matches that properly triggered Criterion 5 disclosure exclusions:

1. **`10.64898/2026.11.16.767162` (`PMC13803502`, *MetaboRx*, bioRxiv 2026-11-16):** Confirmed live wild positive control for R `set.seed(42)` `runif` (`65 / 65` exact to `4.88e-15`, `log10_p_adj = -867.1` on `affected metabolites` `magnitude`, plus two `48 / 48` factor columns). Explicitly disclosed as simulated signal drift in Abstract, captions, and Methods.
2. **`10.6084/m9.figshare.35263297.v1` (*Synodontis trapping data*, Figshare):** Confirmed live wild positive control for the H3 `replicate_diff` transform (`mean_depth - mean_depth_jitter` = `-1.0 * np.random.RandomState(42).rand(84) + 0.5`, `84 / 84` exact to `5.05e-15`, `log10_p_adj = -1157.6`). Explicitly disclosed via column name `mean_depth_jitter` and accompanying Python plotting code.

---

## 5. Verified Empirical Prevalence and Hypothesis Assessment

| Corpus Axis | Verified Undisclosed / Scanned | Point Prevalence | 95% Clopper-Pearson CI (Two-Sided) | 95% One-Sided Upper Bound | Notes |
| --- | --- | --- | --- | --- | --- |
| Post-cutoff PMC OA (`PMC1380-1386`) | `1 / 3,118` | `0.0321%` | `[0.0008%, 0.1786%]` | `0.1521%` | `10.7717/peerj.22060` (`+1` disclosed bioRxiv control) |
| Post-cutoff PMC OA (`PMC1377-1379`) | `2 / 1,577` | `0.1268%` | `[0.0154%, 0.4574%]` | `0.3987%` | `10.1038/s42003-026-10749-0`, `10.1038/s42003-026-10420-8` |
| **Post-cutoff PMC OA Combined** | **`3 / 4,695`** | **`0.0639%`** | **`[0.0132%, 0.1866%]`** | **`0.1651%`** | 100% exhaustive Nov 11 to Dec 14, 2026 PMC OA window |
| PLOS Recent | `0 / 457` | `0.0000%` | `[0.0000%, 0.8039%]` | `0.6534%` | Honest zero measurement (KS-04) |
| Zenodo | `0 / 400` | `0.0000%` | `[0.0000%, 0.9180%]` | `0.7461%` | `1` engineering test-system control excluded (Criterion 5) |
| Harvard Dataverse | `0 / 187` | `0.0000%` | `[0.0000%, 1.9533%]` | `1.5892%` | Replaced Dryad under KS-03 |
| Figshare | `0 / 111` | `0.0000%` | `[0.0000%, 3.2687%]` | `2.6628%` | `1` disclosed jitter control excluded (`replicate_diff`) |
| **Overall Unique Corpus** | **`3 / 5,850`** | **`0.0513%`** | **`[0.0106%, 0.1498%]`** | **`0.1325%`** | `587,983` total series scanned; `0` false positives |

**Pre-Registered Hypothesis Outcomes:**
- **H1 (Instrument Reproduction):** **SUPPORTED** (Gate 2: `6/6` blind Blacklight recovery, `11/11` canaries, `0/1,104` null FP; Gate 3: `0` statistical FP across `32,987` GPU Stage-1 candidates and `587,983` series).
- **H2 (Untapped Corpus Yield):** **SUPPORTED** (`3` verified net-new undisclosed journal articles across `4,695` post-cutoff PMC OA papers, `0.0639%`, 95% CI `[0.0132%, 0.1866%]`, alongside honest `0`-hit Clopper-Pearson upper bounds across PLOS, Zenodo, Dataverse, and Figshare).
- **H3 (Blind-Spot Extension Yield):** **SUPPORTED** (`tier_gpu_wide` caught `seed=540` on `Commute_Time_Minutes` in `10.7717/peerj.22060`; `curve_noise` caught covariate-shifted columns in `10.7717/peerj.22060` and `10.1038/s42003-026-10749-0`; partial-column sub-windowing caught `10.1038/s42003-026-10420-8` inside a 600-row stacked table; and `replicate_diff` caught disclosed jitter in the wild on Figshare).

---

## 6. Non-Blocking Hygiene Notes for `@colab-runner`

1. **Scrubbed expired proxy URL query parameter in `results/experiment_ledger.json` (line 101):** An upload-failure exception traceback captured an expired Colab runtime proxy query parameter; that URL string was scrubbed before public archival commit.
2. **Exclude `10.5281/zenodo.18442132` from headline undisclosed counts in `figures/`:** Use `audit/verified_findings.json` as the canonical input for publication figures (`3` verified net-new undisclosed papers, `3` excluded controls).
