#!/usr/bin/env python3
"""Download and SHA-256 verify Cold Instrument Audit fixtures from canonical public URLs.

Third-party publisher spreadsheets (.xlsx) are intentionally excluded from git
(see .gitignore). Run this script once after cloning to recreate the exact
positive Blacklight ground-truth fixtures and real biological null controls
used by `src/cold_audit.py`.

Usage:
  python3 scripts/fetch_fixtures.py
  python3 scripts/fetch_fixtures.py --verify-only
  python3 scripts/fetch_fixtures.py --force
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
import urllib.request
import zipfile
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = PROJECT_ROOT / "fixtures" / "manifest.json"
DEFAULT_DEST = PROJECT_ROOT / "fixtures"
USER_AGENT = "prng-forensics-fixture-fetcher/1.0"


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch_entry(entry: dict[str, Any], dest_root: Path, *, force: bool, verify_only: bool, timeout: int) -> bool:
    rel_file = entry["file"]
    target = dest_root / rel_file
    expected_sha = entry.get("sha256")
    url = entry.get("download_url") or entry.get("source_url")
    zip_member = entry.get("zip_member")

    if target.exists() and not force:
        actual_sha = sha256_file(target)
        if not expected_sha or actual_sha == expected_sha:
            print(f"[OK]    {rel_file} (cached, sha256={actual_sha[:16]}...)")
            return True
        if verify_only:
            print(f"[FAIL]  {rel_file} sha256 mismatch: expected {expected_sha}, got {actual_sha}", file=sys.stderr)
            return False
        print(f"[RETRY] {rel_file} hash mismatch; re-downloading...")

    if verify_only:
        print(f"[MISS]  {rel_file} (not present locally)", file=sys.stderr)
        return False

    if not url:
        print(f"[FAIL]  {rel_file} has no download_url in manifest", file=sys.stderr)
        return False

    print(f"[FETCH] {rel_file} <- {url}")
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read()

    if zip_member:
        with zipfile.ZipFile(io.BytesIO(raw)) as zf:
            payload = zf.read(zip_member)
    else:
        payload = raw

    actual_sha = sha256_bytes(payload)
    if expected_sha and actual_sha != expected_sha:
        print(
            f"[FAIL]  {rel_file} downloaded sha256 mismatch: expected {expected_sha}, got {actual_sha}",
            file=sys.stderr,
        )
        return False

    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_suffix(target.suffix + ".tmp")
    tmp_path.write_bytes(payload)
    tmp_path.replace(target)
    print(f"[SAVED] {rel_file} ({len(payload):,} bytes, sha256={actual_sha[:16]}...)")
    return True


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fetch and SHA-256 verify public benchmark fixtures.")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST, help="Path to fixtures/manifest.json")
    parser.add_argument("--dest", type=Path, default=DEFAULT_DEST, help="Destination fixtures directory")
    parser.add_argument("--verify-only", action="store_true", help="Only verify SHA-256 of existing local files")
    parser.add_argument("--force", action="store_true", help="Re-download even when cached files match SHA-256")
    parser.add_argument("--timeout", type=int, default=60, help="HTTP request timeout in seconds")
    args = parser.parse_args(argv)

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    entries = list(manifest.get("positive_fixtures", [])) + list(manifest.get("null_control_fixtures", []))
    if not entries:
        print("No fixture entries found in manifest.", file=sys.stderr)
        return 1

    ok_count = 0
    for entry in entries:
        if fetch_entry(entry, args.dest, force=args.force, verify_only=args.verify_only, timeout=args.timeout):
            ok_count += 1

    print(f"\nFixtures verified: {ok_count}/{len(entries)}")
    return 0 if ok_count == len(entries) else 1


if __name__ == "__main__":
    raise SystemExit(main())
