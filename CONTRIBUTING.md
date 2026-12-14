# Contributing to the PRNG Forensics Open Registry

This repository maintains a living, independently verified open archive of published scientific articles whose supplementary spreadsheets contain undisclosed computer-generated pseudorandom number generator (PRNG) streams in place of measured data.

Community pull requests are welcome for newly discovered findings from your own scans, PubPeer discussions, X/Twitter threads, or independent reproductions of previously reported cases.

## Required Inclusion Criteria

Every submitted registry entry must satisfy all five criteria below before merge:

1. **Standalone 1-Command Proof Script (`recipes/<slug>.py`):**
   - Provide an executable Python script under `recipes/<slug>.py` that fetches the canonical primary supplementary file directly from its public publisher, PubMed Central, Zenodo, Figshare, or Dataverse URL (and supports `--local-file` for offline verification).
   - Verify the file SHA-256 digest, reconstruct the exact PRNG sequence from a deterministic engine and seed, print the cell-by-cell comparison, and exit `0` with `VERDICT: PASS`.
2. **Statistical Rigor (`p_adj < 1e-12`):**
   - Series length `N >= 12` finite non-degenerate values (`N >= 40` for second-difference `curve_noise`), excluding constant sequences, index counters, monotone axis grids, and low-cardinality categorical columns.
   - Conservative Bonferroni look-elsewhere adjusted two-sided Student-t significance must satisfy `log10_p_adj <= -12.0` (`p_adj <= 1e-12`), with exact decimal rounding or IEEE-754 floating-point agreement across the verified cells (allowing up to 10% explicit floor/ceiling clipping only when the unclipped bulk independently passes `p_adj < 1e-12`).
3. **Primary-Source Non-Disclosure Audit:**
   - Check the full article text, Methods, figure captions, supplementary descriptions, peer review files (if public), linked code repositories, and Crossref metadata (`https://api.crossref.org/works/<doi>`).
   - Do **not** submit datasets where the paper or repository explicitly discloses simulated, synthetic, toy, bootstrap, Monte Carlo, imputed, or jittered data, or standalone engineering test systems not presented as empirical measurements.
   - If a paper already has a published correction or retraction notice addressing the affected data, record the appropriate `disclosure_status` (`"corrected"` or `"retracted"`) and `notice_url`.
4. **Strictly Neutral, Defamation-Safe Scientific Framing:**
   - State only objective, verifiable facts: the PRNG engine, integer seed(s), offset(s), exact affine or clipped formula, count of matched cells, maximum absolute residual, adjusted p-value, and verified absence of disclosure in the audited primary text on the verification date.
   - Never allege fraud, misconduct, or author intent, and do not include personal email addresses or individual author names in registry notes or commit messages.
5. **Zero Copyrighted Third-Party Data Files Committed:**
   - Never commit publisher `.xlsx`, `.xls`, `.csv`, `.pdf`, `.xml`, or `.html` files into git. Reference files strictly by canonical public URL and SHA-256 checksum.
   - Never include hardcoded local filesystem paths, personal tokens, or secrets.

## How to Submit a New Entry (Pull Request Checklist)

1. **Create the standalone verification recipe:**
   - Add `recipes/<slug>.py` where `<slug>` is the lowercase normalized DOI with punctuation replaced by underscores (for example, `10.1038/s42003-026-10749-0` becomes `10_1038_s42003_026_10749_0`).
   - Run it fresh to confirm exit code `0` and `VERDICT: PASS`:
     ```bash
     python3 recipes/<slug>.py
     ```
2. **Create the registry JSON record:**
   - Add `registry/entries/<slug>.json` conforming to [`registry/schema.json`](registry/schema.json).
   - Credit the original discoverer accurately in `discovered_by` and link the original thread, PubPeer comment, or post in `discovered_source_url` (or `null` if originating directly in this repository).
3. **Validate the registry and regenerate `REGISTRY.md`:**
   ```bash
   python3 scripts/verify_registry.py --write-markdown
   python3 scripts/verify_registry.py --check-generated
   python3 scripts/verify_registry.py --run-recipes --slug <slug>
   ```
4. **Run the unit test suite:**
   ```bash
   pytest -q tests/test_prng_forensics.py
   ```
5. **Open a Pull Request:**
   - GitHub Actions (`.github/workflows/verify-registry.yml`) automatically runs `pytest` and `python3 scripts/verify_registry.py --check-generated` on every PR.
   - Maintainers will independently run `python3 recipes/<slug>.py` against the live primary file and verify the primary-source disclosure check before merging.

## Updating Disclosure Status

If an archived article receives an author clarification, PubPeer post, expression of concern, correction, or retraction, please submit a PR updating `disclosure_status`, `pubpeer_url` or `notice_url`, and a concise dated factual note in `registry/entries/<slug>.json`, then regenerate `REGISTRY.md` with:

```bash
python3 scripts/verify_registry.py --write-markdown
```
