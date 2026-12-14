"""Run with python -m clinical_trials.harvest. Limit is a cohort size, not a batch increment."""

import argparse
import asyncio
import json
import time
from collections import defaultdict
from pathlib import Path

import httpx
from lxml import etree as ET

from .clients import Clients, search_query
from .jats_parser import PARSER_VERSION, parse_jats
from .store import DEFAULT_DB, Store

FETCH_ERRORS = (httpx.HTTPError, ET.XMLSyntaxError, ValueError, KeyError)


def _error(exc):
    if isinstance(exc, httpx.HTTPStatusError):
        return f"HTTP {exc.response.status_code}"
    return type(exc).__name__


async def harvest(store, clients, query, limit, concurrency=6, *, progress=True):
    if min(limit, concurrency) < 1:
        raise ValueError("limit and concurrency must be positive")
    start = time.monotonic()
    initial = store.summary(query, limit)["fetched"]
    while store.size(query) < limit and (cursor := store.cursor(query)):
        rows, next_cursor = await clients.search(query, cursor)
        store.add_page(query, rows, next_cursor)
    jobs = iter(store.pending(query, limit))
    locks = defaultdict(asyncio.Lock)
    completed = 0

    def report(final=False):
        elapsed = time.monotonic() - start
        stats = store.summary(query, limit)
        new = stats["fetched"] - initial
        stats.update(new_papers=new, seconds=round(elapsed, 2), papers_per_sec=round(new / elapsed, 4),
                     retries=clients.retries)
        if progress:
            if final:
                print(json.dumps(stats, sort_keys=True), flush=True)
            else:
                print(f"Fetched {stats['fetched']}/{stats['selected']} papers, "
                      f"{stats['likely_primary']} likely primary, {stats['prospective']} prospective, "
                      f"{stats['hard_excluded']} excluded, {stats['xml_errors']} XML errors, "
                      f"{stats['registry_errors']} registry errors, {stats['papers_per_sec']} papers/sec",
                      flush=True)
        return stats

    async def process(pmcid):
        claims = store.paper(pmcid)
        if not claims or claims.get("parser_version") != PARSER_VERSION:
            try:
                xml = store.cached_xml(pmcid) or await clients.full_text(pmcid)
                claims = parse_jats(xml, pmcid)
            except FETCH_ERRORS as exc:
                store.save_error(pmcid, _error(exc))
                return
            store.save_paper(pmcid, xml, claims)
        nct = claims["primary_nct_id"]
        study = error = None
        if nct:
            async with locks[nct]:
                study = store.study(nct)
                if not study:
                    try:
                        study = await clients.study(nct)
                    except FETCH_ERRORS as exc:
                        error = _error(exc)
                    else:
                        store.save_study(nct, study)
        store.join(pmcid, claims, study, error)

    async def worker():
        nonlocal completed
        for row in jobs:
            await process(row["pmcid"])
            completed += 1
            if progress and completed % 25 == 0:
                report()

    async with asyncio.TaskGroup() as tasks:
        for _ in range(concurrency):
            tasks.create_task(worker())
    return report(final=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=500)
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    parser.add_argument("--concurrency", type=int, default=6)
    parser.add_argument("--date-from", default="2025-01-01")
    parser.add_argument("--date-to", default="2026-12-14")
    args = parser.parse_args()
    query = search_query(args.date_from, args.date_to)

    async def run():
        with Store(args.db) as store:
            async with Clients(args.concurrency) as clients:
                return await harvest(store, clients, query, args.limit, args.concurrency)

    stats = asyncio.run(run())
    if stats["xml_errors"] or stats["registry_errors"] or stats["missing_pmcid"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
