#!/usr/bin/env python3
"""Validate the PRNG Forensics Open Registry and generate REGISTRY.md.

Checks every JSON record under `registry/entries/` against `registry/schema.json`,
verifies unique DOIs and slugs, verifies every referenced `recipe_path` exists and
compiles cleanly, checks neutral-framing and hygiene invariants, and generates or
verifies the root `REGISTRY.md` archive table.

Usage:
  python3 scripts/verify_registry.py
  python3 scripts/verify_registry.py --write-markdown
  python3 scripts/verify_registry.py --check-generated
  python3 scripts/verify_registry.py --run-recipes
  python3 scripts/verify_registry.py --run-recipes --slug 10_7717_peerj_22060
"""

from __future__ import annotations

import argparse
import difflib
import json
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCHEMA_PATH = PROJECT_ROOT / "registry" / "schema.json"
ENTRIES_DIR = PROJECT_ROOT / "registry" / "entries"
REGISTRY_MD_PATH = PROJECT_ROOT / "REGISTRY.md"

PROHIBITED_INTENT_RE = re.compile(
    r"\b("
    r"fraud|fraudulent|fabricat\w*|falsified|falsifying|data falsification|faked|fake data|cheated|cheating|"
    r"misconduct|malicious\w*|deliberately|intentionally|deceptiv\w*|dishonest\w*|"
    r"scam|hoax|forger\w*|forged|plagiari\w*"
    r")\b",
    re.IGNORECASE,
)
EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
FORBIDDEN_PATHS = (
    chr(47) + "Users" + chr(47),
    chr(47) + "opt" + chr(47) + "homebrew",
    chr(47) + "tmp" + chr(47),
)
FORBIDDEN_DASHES = ("\u2014", "\u2013")


def _fallback_validate(entry: dict[str, Any], schema: dict[str, Any]) -> list[str]:
    """Minimal built-in validator matching registry/schema.json if jsonschema is unavailable."""
    errors: list[str] = []
    if not isinstance(entry, dict):
        return ["Entry must be a JSON object"]

    required = schema.get("required", [])
    props = schema.get("properties", {})
    for key in required:
        if key not in entry:
            errors.append(f"Missing required field '{key}'")

    if schema.get("additionalProperties") is False:
        extra = sorted(set(entry.keys()) - set(props.keys()))
        if extra:
            errors.append(f"Unexpected additional properties: {extra}")

    for key, val in entry.items():
        spec = props.get(key)
        if not spec:
            continue
        allowed = spec.get("type")
        allowed_list = allowed if isinstance(allowed, list) else [allowed]
        type_ok = False
        for t in allowed_list:
            if t == "null" and val is None:
                type_ok = True
            elif t == "string" and isinstance(val, str):
                type_ok = True
            elif t == "integer" and isinstance(val, int) and not isinstance(val, bool):
                type_ok = True
            elif t == "number" and isinstance(val, (int, float)) and not isinstance(val, bool):
                type_ok = True
            elif t == "array" and isinstance(val, list):
                type_ok = True
        if not type_ok:
            errors.append(f"Field '{key}' has invalid type {type(val).__name__} (expected {allowed})")
            continue
        if isinstance(val, str):
            if "minLength" in spec and len(val) < spec["minLength"]:
                errors.append(f"Field '{key}' shorter than minLength {spec['minLength']}")
            if "pattern" in spec and not re.search(spec["pattern"], val):
                errors.append(f"Field '{key}' value {val!r} does not match pattern {spec['pattern']!r}")
            if "enum" in spec and val not in spec["enum"]:
                errors.append(f"Field '{key}' value {val!r} not in allowed enum {spec['enum']}")
        elif isinstance(val, (int, float)) and not isinstance(val, bool):
            if "minimum" in spec and val < spec["minimum"]:
                errors.append(f"Field '{key}' value {val} < minimum {spec['minimum']}")
            if "maximum" in spec and val > spec["maximum"]:
                errors.append(f"Field '{key}' value {val} > maximum {spec['maximum']}")
        elif isinstance(val, list):
            if "minItems" in spec and len(val) < spec["minItems"]:
                errors.append(f"Field '{key}' has fewer than {spec['minItems']} items")
            if spec.get("uniqueItems") and len(set(val)) != len(val):
                errors.append(f"Field '{key}' contains duplicate items")
            item_spec = spec.get("items", {})
            item_type = item_spec.get("type")
            for idx, item in enumerate(val):
                if item_type == "integer":
                    if not (isinstance(item, int) and not isinstance(item, bool)):
                        errors.append(f"Field '{key}[{idx}]' must be an integer")
                    elif "minimum" in item_spec and item < item_spec["minimum"]:
                        errors.append(f"Field '{key}[{idx}]' value {item} < minimum {item_spec['minimum']}")
                elif item_type == "string":
                    if not isinstance(item, str):
                        errors.append(f"Field '{key}[{idx}]' must be a string")
                    else:
                        if "minLength" in item_spec and len(item) < item_spec["minLength"]:
                            errors.append(f"Field '{key}[{idx}]' shorter than minLength")
                        if "enum" in item_spec and item not in item_spec["enum"]:
                            errors.append(f"Field '{key}[{idx}]' value {item!r} not in enum")
    return errors


def validate_against_schema(entry: dict[str, Any], schema: dict[str, Any]) -> list[str]:
    try:
        from jsonschema import Draft202012Validator

        validator = Draft202012Validator(schema)
        errs = sorted(validator.iter_errors(entry), key=lambda e: list(e.path))
        return [
            f"{'.'.join(str(p) for p in e.path) or '<root>'}: {e.message}"
            for e in errs
        ]
    except ImportError:
        return _fallback_validate(entry, schema)


def _walk_strings(obj: Any, prefix: str = "") -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    if isinstance(obj, str):
        out.append((prefix, obj))
    elif isinstance(obj, dict):
        for k, v in obj.items():
            out.extend(_walk_strings(v, f"{prefix}.{k}" if prefix else k))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            out.extend(_walk_strings(v, f"{prefix}[{i}]"))
    return out


def load_and_validate_entries(
    schema_path: Path = SCHEMA_PATH,
    entries_dir: Path = ENTRIES_DIR,
    project_root: Path = PROJECT_ROOT,
) -> tuple[list[dict[str, Any]], list[str]]:
    errors: list[str] = []
    if not schema_path.exists():
        return [], [f"Schema file not found: {schema_path}"]
    schema = json.loads(schema_path.read_text(encoding="utf-8"))

    if not entries_dir.exists():
        return [], [f"Entries directory not found: {entries_dir}"]

    entry_files = sorted(entries_dir.glob("*.json"))
    if not entry_files:
        return [], [f"No registry entries found in {entries_dir}"]

    entries: list[dict[str, Any]] = []
    seen_dois: dict[str, str] = {}
    seen_slugs: dict[str, str] = {}
    seen_pmcids: dict[str, str] = {}

    for path in entry_files:
        rel_path = path.relative_to(project_root) if path.is_relative_to(project_root) else path
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            errors.append(f"{rel_path}: invalid JSON ({exc})")
            continue

        schema_errs = validate_against_schema(data, schema)
        for err in schema_errs:
            errors.append(f"{rel_path}: schema error: {err}")
        if schema_errs:
            continue

        slug = data["slug"]
        if slug != path.stem:
            errors.append(f"{rel_path}: slug {slug!r} must match filename stem {path.stem!r}")

        if slug in seen_slugs:
            errors.append(f"{rel_path}: duplicate slug {slug!r} (already in {seen_slugs[slug]})")
        seen_slugs[slug] = str(rel_path)

        doi_norm = data["doi"].strip().lower()
        if doi_norm in seen_dois:
            errors.append(f"{rel_path}: duplicate DOI {data['doi']!r} (already in {seen_dois[doi_norm]})")
        seen_dois[doi_norm] = str(rel_path)

        pmcid = data.get("pmcid")
        if pmcid:
            pmc_norm = pmcid.strip().upper()
            if pmc_norm in seen_pmcids:
                errors.append(f"{rel_path}: duplicate PMCID {pmcid!r} (already in {seen_pmcids[pmc_norm]})")
            seen_pmcids[pmc_norm] = str(rel_path)

        # Verify recipe path exists inside repo and passes Python syntax check
        recipe_rel = data["recipe_path"]
        recipe_abs = (project_root / recipe_rel).resolve()
        recipes_root = (project_root / "recipes").resolve()
        if not recipe_abs.is_relative_to(recipes_root):
            errors.append(f"{rel_path}: recipe_path {recipe_rel!r} escapes recipes/ directory")
        elif not recipe_abs.is_file():
            errors.append(f"{rel_path}: referenced recipe_path does not exist: {recipe_rel}")
        else:
            try:
                src_text = recipe_abs.read_text(encoding="utf-8")
                compile(src_text, str(recipe_rel), "exec")
            except SyntaxError as exc:
                errors.append(f"{rel_path}: syntax error in {recipe_rel} line {exc.lineno}: {exc.msg}")
            for dash in FORBIDDEN_DASHES:
                if dash in src_text:
                    errors.append(f"{rel_path}: forbidden em/en dash found in {recipe_rel}")
            for fp in FORBIDDEN_PATHS:
                if fp in src_text:
                    errors.append(f"{rel_path}: hardcoded path {fp!r} found in {recipe_rel}")

        # Hygiene and neutral scientific framing checks
        for field_name, text in _walk_strings(data):
            for dash in FORBIDDEN_DASHES:
                if dash in text:
                    errors.append(f"{rel_path}: forbidden em/en dash in field '{field_name}'")
            for fp in FORBIDDEN_PATHS:
                if fp in text:
                    errors.append(f"{rel_path}: hardcoded path {fp!r} in field '{field_name}'")
            if EMAIL_RE.search(text):
                errors.append(f"{rel_path}: email address detected in field '{field_name}'")

        intent_match = PROHIBITED_INTENT_RE.search(data["notes"])
        if intent_match:
            errors.append(
                f"{rel_path}: prohibited non-neutral term {intent_match.group(0)!r} in 'notes'"
            )

        entries.append(data)

    return entries, errors


def _escape_md(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ").strip()


def _format_seeds(seeds: list[int]) -> str:
    return ", ".join(str(s) for s in seeds)


def _format_err(val: float) -> str:
    if val == 0.0:
        return "0.0"
    if val < 1e-3:
        return f"{val:.3e}"
    return f"{val:.5g}"


def _sort_entries(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Deterministic ordering: original prng-forensics catches first, then reproductions, by matched cells desc."""
    return sorted(
        entries,
        key=lambda e: (
            0 if e["discovered_by"] == "prng-forensics" else 1,
            -int(e["exact_matched_cells"]),
            e["doi"].lower(),
        ),
    )


def render_registry_markdown(entries: list[dict[str, Any]]) -> str:
    ordered = _sort_entries(entries)
    total_papers = len(ordered)
    net_new_count = sum(1 for e in ordered if e["discovered_by"] == "prng-forensics")
    external_repro_count = total_papers - net_new_count
    total_cells = sum(int(e["exact_matched_cells"]) for e in ordered)
    unique_engines = sorted({e["prng_engine"] for e in ordered})
    unique_journals = sorted({e["journal"] for e in ordered})

    lines: list[str] = [
        "<!-- AUTO-GENERATED FILE. DO NOT EDIT DIRECTLY. -->",
        "<!-- Edit JSON records in registry/entries/ and run: python3 scripts/verify_registry.py --write-markdown -->",
        "",
        "# Open Registry of Independently Verified Undisclosed PRNG Data",
        "",
        "This living archive catalogs published scientific articles whose public supplementary spreadsheets contain undisclosed computer-generated pseudorandom number generator (PRNG) sequences instead of measured empirical observations. Every entry below has been independently reproduced from primary public data files with a standalone 1-command Python proof script (`p_adj <= 1e-12`).",
        "",
        "> **Neutral Scientific Framing:** Inclusion in this archive establishes two objective, reproducible facts only: (1) an exact mathematical match between published numeric cells and a deterministic PRNG stream, and (2) verified absence of synthetic, simulated, or PRNG disclosure in the audited primary text on the stated verification date. This archive makes zero claims regarding author intent.",
        "",
        "## Archive Summary",
        "",
        "| Metric | Count |",
        "| :--- | :---: |",
        f"| **Total Independently Verified Papers** | **{total_papers}** |",
        f"| Net-New Discoveries (`prng-forensics` GPU campaign) | {net_new_count} |",
        f"| Independently Reproduced Benchmark Entries (Blacklight / External) | {external_repro_count} |",
        f"| **Total Independently Verified Exact PRNG Cells** | **{total_cells:,}** |",
        f"| Distinct PRNG Engines Verified | {len(unique_engines)} (`{'`, `'.join(unique_engines)}`) |",
        f"| Journals Represented | {len(unique_journals)} |",
        "",
        "## Master Verification Archive",
        "",
        "| Journal | Year | DOI | PRNG / Seed | Exact Matched Cells | Discoverer | Disclosure Status | 1-Click Proof Recipe |",
        "| :--- | :---: | :--- | :--- | :---: | :--- | :--- | :--- |",
    ]

    for e in ordered:
        year = e["published_date"][:4]
        doi = e["doi"]
        doi_cell = f"[`{doi}`](https://doi.org/{doi})"
        if e.get("pmcid"):
            doi_cell += f" (`{e['pmcid']}`)"
        prng_cell = f"`{e['prng_engine']}` (`{_format_seeds(e['seeds'])}`)"
        cells_cell = f"**{int(e['exact_matched_cells']):,}**"
        disc = _escape_md(e["discovered_by"])
        if e.get("discovered_source_url"):
            disc_cell = f"[{disc}]({e['discovered_source_url']})"
        else:
            disc_cell = f"`{disc}`"
        status_cell = f"`{e['disclosure_status']}`"
        recipe_rel = e["recipe_path"]
        recipe_cell = f"[Verify]({recipe_rel})"
        lines.append(
            f"| *{_escape_md(e['journal'])}* | {year} | {doi_cell} | {prng_cell} | {cells_cell} | {disc_cell} | {status_cell} | {recipe_cell} |"
        )

    lines.extend(
        [
            "",
            "## Independently Verified Entry Details",
            "",
        ]
    )

    for e in ordered:
        pmcid_suffix = f" (`{e['pmcid']}`)" if e.get("pmcid") else ""
        lines.append(f"### `{e['doi']}`{pmcid_suffix}")
        lines.append("")
        lines.append(f"- **Article:** *{_escape_md(e['title'])}* (*{_escape_md(e['journal'])}*, {e['published_date']})")
        disc_line = (
            f"[{e['discovered_by']}]({e['discovered_source_url']})"
            if e.get("discovered_source_url")
            else f"`{e['discovered_by']}`"
        )
        lines.append(
            f"- **Discovery & Verification:** Discovered by {disc_line}; independently verified `{e['independently_verified_date']}`; status `{e['disclosure_status']}`"
        )
        lines.append(
            f"- **PRNG Match:** `{e['prng_engine']}` (seeds: `{_format_seeds(e['seeds'])}`); **{int(e['exact_matched_cells']):,}** exact matched cells; `max_abs_err = {_format_err(float(e['max_abs_err']))}`; headline `log10(p_adj) = {float(e['log10_p_adj']):.4f}`"
        )
        if e.get("exact_formula"):
            lines.append(f"- **Headline Formula:** `{e['exact_formula']}`")
        lines.append(f"- **Affected File:** `{e['affected_file']}`")
        sheets_joined = "; ".join(_escape_md(s) for s in e["affected_sheets_or_columns"])
        lines.append(f"- **Affected Sheets / Columns:** {sheets_joined}")
        lines.append(f"- **1-Command Proof:** `python3 {e['recipe_path']}` ([view script]({e['recipe_path']}))")
        lines.append(f"- **Notes:** {_escape_md(e['notes'])}")
        lines.append("")

    lines.extend(
        [
            "---",
            "",
            "## Reproducing the Full Archive or Submitting a New Entry",
            "",
            "```bash",
            "# Validate all registry entries and check that REGISTRY.md is up to date",
            "python3 scripts/verify_registry.py --check-generated",
            "",
            "# Execute every proof recipe live against canonical public URLs",
            "python3 scripts/verify_registry.py --run-recipes",
            "```",
            "",
            "Found another published paper with undisclosed PRNG data on PubPeer, X/Twitter, or your own scan? See [`CONTRIBUTING.md`](CONTRIBUTING.md) for the Pull Request checklist and schema requirements.",
            "",
        ]
    )

    return "\n".join(lines)


def run_recipes(
    entries: list[dict[str, Any]],
    *,
    slugs: list[str] | None = None,
    timeout: int = 120,
    project_root: Path = PROJECT_ROOT,
) -> tuple[int, int]:
    selected = _sort_entries(entries)
    if slugs:
        wanted = set(slugs)
        selected = [e for e in selected if e["slug"] in wanted]
        missing = wanted - {e["slug"] for e in selected}
        if missing:
            print(f"[ERROR] Unknown slug(s) for --run-recipes: {sorted(missing)}", file=sys.stderr)
            return 0, len(missing)

    passed = 0
    failed = 0
    for e in selected:
        recipe_rel = e["recipe_path"]
        recipe_abs = project_root / recipe_rel
        t0 = time.perf_counter()
        try:
            proc = subprocess.run(
                [sys.executable, str(recipe_abs)],
                cwd=str(project_root),
                capture_output=True,
                text=True,
                timeout=timeout,
            )
            dt = time.perf_counter() - t0
            has_pass = "VERDICT: PASS" in proc.stdout
            if proc.returncode == 0 and has_pass:
                passed += 1
                print(f"[PASS] {e['slug']} ({recipe_rel}) in {dt:.2f}s")
            else:
                failed += 1
                print(
                    f"[FAIL] {e['slug']} ({recipe_rel}) rc={proc.returncode} has_pass={has_pass} in {dt:.2f}s",
                    file=sys.stderr,
                )
                tail = (proc.stdout + "\n" + proc.stderr).strip().splitlines()[-8:]
                for ln in tail:
                    print(f"       {ln}", file=sys.stderr)
        except subprocess.TimeoutExpired:
            failed += 1
            print(f"[FAIL] {e['slug']} ({recipe_rel}) timed out after {timeout}s", file=sys.stderr)
    return passed, failed


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate PRNG Forensics registry and manage REGISTRY.md.")
    parser.add_argument(
        "--write-markdown",
        action="store_true",
        help="Regenerate REGISTRY.md from validated registry/entries/*.json records.",
    )
    parser.add_argument(
        "--check-generated",
        action="store_true",
        help="Fail if REGISTRY.md is missing or out of sync with registry/entries/*.json.",
    )
    parser.add_argument(
        "--run-recipes",
        action="store_true",
        help="Execute standalone proof scripts live and require exit code 0 + 'VERDICT: PASS'.",
    )
    parser.add_argument(
        "--slug",
        action="append",
        default=None,
        help="Optional slug filter (repeatable) when used with --run-recipes.",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=120,
        help="Per-recipe subprocess timeout in seconds (default: 120).",
    )
    args = parser.parse_args(argv)

    entries, errors = load_and_validate_entries()
    if errors:
        print(f"Registry validation FAILED with {len(errors)} error(s):", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    print(
        f"Registry validation PASSED: {len(entries)} entries validated against registry/schema.json "
        f"(0 duplicate DOIs, 0 recipe syntax errors, 0 framing/hygiene issues)."
    )

    rendered = render_registry_markdown(entries)

    if args.write_markdown:
        REGISTRY_MD_PATH.write_text(rendered, encoding="utf-8")
        print(f"Wrote {REGISTRY_MD_PATH.relative_to(PROJECT_ROOT)} ({len(entries)} entries).")

    if args.check_generated:
        if not REGISTRY_MD_PATH.exists():
            print(
                "REGISTRY.md does not exist. Run: python3 scripts/verify_registry.py --write-markdown",
                file=sys.stderr,
            )
            return 1
        existing = REGISTRY_MD_PATH.read_text(encoding="utf-8")
        if existing != rendered:
            print(
                "REGISTRY.md is out of sync with registry/entries/*.json. "
                "Run: python3 scripts/verify_registry.py --write-markdown",
                file=sys.stderr,
            )
            diff = list(
                difflib.unified_diff(
                    existing.splitlines(),
                    rendered.splitlines(),
                    fromfile="REGISTRY.md (committed)",
                    tofile="REGISTRY.md (expected)",
                    lineterm="",
                )
            )
            for ln in diff[:40]:
                print(ln, file=sys.stderr)
            return 1
        print("Generated REGISTRY.md check PASSED (byte-for-byte in sync).")

    if args.run_recipes:
        passed, failed = run_recipes(entries, slugs=args.slug, timeout=args.timeout)
        print(f"Live recipe execution summary: {passed} PASSED, {failed} FAILED.")
        if failed > 0:
            return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
