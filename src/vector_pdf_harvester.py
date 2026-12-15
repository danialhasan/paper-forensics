"""Harvest open-access PDF geometry into a DeepOffsetScanner JSONL manifest.

Limits count distinct eligible papers attempted, including download failures.
Only this invocation contributes to the summary. Reuse of a manifest skips
papers that already have records. A PDF with no eligible records may still
contain vector graphics.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, dataclass, replace
from datetime import date, datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
import hashlib
import io
import json
from pathlib import Path
import re
import sys
import tempfile
import time
from typing import BinaryIO, Iterator, TextIO
from urllib.parse import urlsplit
import xml.etree.ElementTree as ET

import numpy as np
import requests

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.harvester import (BlindspotFilter, DEFAULT_BLINDSPOTS, USER_AGENT,
                           normalize_doi, normalize_pmcid, normalize_title, utc_now)
from src.pdf_vector_extractor import extract_pdf

JOURNALS = {"natcomms_vector": "Nat Commun", "elife_vector": "Elife"}
SOURCES = ("arxiv_vector", "biorxiv_vector", *JOURNALS)
ROOT = Path(tempfile.gettempdir()) / "track_a_v2"
ARXIV = "https://export.arxiv.org/api/query"
EPMC = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
MAX_PDF = 100 * 1024**2


@dataclass(frozen=True)
class Paper:
    source: str
    doi: str
    title: str
    journal: str
    pub_date: str
    paper_url: str
    urls: tuple[str, ...]
    pmcid: str | None = None
    related_dois: tuple[str, ...] = ()

    @property
    def filename(self) -> str:
        return re.sub(r"[^a-zA-Z0-9._-]", "_", self.doi) + ".pdf"


def parse_arxiv(data: bytes) -> Iterator[Paper]:
    for entry in ET.fromstring(data).findall("{*}entry"):
        aid = entry.findtext("{*}id", "").rstrip("/").split("/")[-1]
        if not re.fullmatch(r"2[56]\d{2}\.\d{4,5}(v\d+)?", aid):
            continue
        doi = normalize_doi(entry.findtext("{*}doi"))
        base = aid.split("v")[0]
        yield Paper("arxiv_vector", f"10.48550/arxiv.{base}",
                    " ".join(entry.findtext("{*}title", "").split()), "arXiv",
                    entry.findtext("{*}published", "")[:10], f"https://arxiv.org/abs/{base}",
                    (f"https://arxiv.org/pdf/{aid}.pdf", f"https://arxiv.org/pdf/{aid}"),
                    related_dois=(doi,) if doi else ())


def parse_biorxiv(data: dict) -> Iterator[Paper]:
    for item in data["collection"]:
        doi = normalize_doi(item.get("doi"))
        version = str(item.get("version", "1"))
        if not doi or not version.isdigit():
            continue
        related = normalize_doi(item.get("published"))
        url = f"https://www.biorxiv.org/content/{doi}v{version}"
        yield Paper("biorxiv_vector", doi, item.get("title", ""), "bioRxiv",
                    item.get("date", ""), url, (url + ".full.pdf",),
                    related_dois=(related,) if related else ())


def parse_epmc(source: str, data: dict) -> Iterator[Paper]:
    for item in data["resultList"]["result"]:
        doi = normalize_doi(item.get("doi"))
        pmcid = normalize_pmcid(item.get("pmcid"))
        if not doi or item.get("isOpenAccess", "").upper() != "Y":
            continue
        if source == "natcomms_vector" and doi.startswith("10.1038/s41467-"):
            url = "https://www.nature.com/articles/" + doi.split("/")[1]
        elif source == "elife_vector" and doi.startswith("10.7554/elife."):
            url = "https://elifesciences.org/articles/" + doi.split(".")[2]
        else:
            continue
        # The pilot's unversioned eLife and Europe PMC render links returned
        # HTML or 403 for all 20 papers. Resolve the actual publisher asset.
        urls = [] if source == "elife_vector" else [url + ".pdf"]
        yield Paper(source, doi, item.get("title", ""), JOURNALS[source],
                    item.get("firstPublicationDate", item.get("pubYear", "")),
                    url, tuple(urls), pmcid)


class FetchError(Exception):
    pass


def retry_after(header: str) -> float:
    if header.isdigit():
        return float(header)
    try:
        return max(0., parsedate_to_datetime(header).timestamp() - time.time())
    except (ValueError, TypeError, OverflowError):
        return 0.


class Client:
    """One connection pool with per-host pacing and bounded streaming retries."""

    def __init__(self, session: requests.Session):
        self.session = session
        session.headers["User-Agent"] = USER_AGENT
        self.next_call: dict[str | None, float] = {}

    def fetch(self, url: str, out: BinaryIO, *, params=None, pdf=False) -> int:
        host = urlsplit(url).hostname
        arxiv = host in ("export.arxiv.org", "arxiv.org")
        key = "arxiv.org" if arxiv else host
        limit = MAX_PDF if pdf else 8 * 1024**2
        for attempt in range(3):
            delay = self.next_call.get(key, 0) - time.monotonic()
            if delay > 60:
                # Respect long Retry-After periods without stalling other sources.
                raise FetchError("host deferred by Retry-After")
            if delay > 0:
                time.sleep(delay)
            start = time.monotonic()
            self.next_call[key] = start + (3.1 if arxiv else 1.)
            out.seek(0)
            out.truncate()
            try:
                with self.session.get(url, params=params, stream=True, timeout=(6, 25)) as r:
                    if r.status_code != 200:
                        if r.status_code not in (408, 429, 500, 502, 503, 504):
                            raise FetchError(f"HTTP {r.status_code}")
                        delay = retry_after(r.headers.get("Retry-After", ""))
                        self.next_call[key] = max(self.next_call[key], time.monotonic() + delay)
                        raise requests.HTTPError(f"HTTP {r.status_code}")
                    size = r.headers.get("Content-Length", "")
                    if size.isdigit() and int(size) > limit:
                        raise FetchError("size limit")
                    for chunk in r.iter_content(65536):
                        if time.monotonic() - start > 90:
                            raise requests.Timeout("transfer deadline")
                        if out.tell() + len(chunk) > limit:
                            raise FetchError("size limit")
                        out.write(chunk)
                    length = out.tell()
                    if pdf:
                        out.seek(0)
                        if b"%PDF-" not in out.read(1024):
                            raise FetchError("non-PDF response")
                    return length
            except requests.RequestException as exc:
                if attempt == 2:
                    raise FetchError(str(exc) if isinstance(exc, requests.HTTPError)
                                     else type(exc).__name__) from exc
                time.sleep(2 ** (attempt + 1))

    def metadata(self, url: str, **params) -> bytes:
        buf = io.BytesIO()
        self.fetch(url, buf, params=params)
        return buf.getvalue()


def resolve_elife(client: Client, paper: Paper) -> Paper:
    """Use the versioned PDF from eLife's API. The short URL can serve HTML."""
    article = paper.paper_url.rsplit("/", 1)[-1]
    try:
        data = json.loads(client.metadata(f"https://api.elifesciences.org/articles/{article}"))
    except (FetchError, ValueError):
        return paper
    pdf = data.get("pdf") if isinstance(data, dict) else None
    if isinstance(pdf, str) and re.fullmatch(
            rf"https://cdn\.elifesciences\.org/articles/{article}/elife-{article}-v[0-9]+\.pdf", pdf):
        return replace(paper, urls=(pdf, *paper.urls))
    return paper


def pdf_urls(client: Client, paper: Paper) -> Iterator[str]:
    """Try the publisher first, then a listed, DOI-checked PMC published version."""
    yield from paper.urls
    if not paper.pmcid or paper.source not in JOURNALS:
        return
    base = "https://pmc-oa-opendata.s3.amazonaws.com/"
    try:
        xml = client.metadata(base, **{"list-type": 2, "prefix": paper.pmcid + "."})
        keys = {el.text for el in ET.fromstring(xml).findall(".//{*}Key") if el.text}
        versions = {}
        for key in keys:
            match = re.fullmatch(rf"({re.escape(paper.pmcid)}\.([0-9]+))/\1\.json", key)
            if match:
                versions[int(match[2])] = key
        for version in sorted(versions, reverse=True):
            data = json.loads(client.metadata(base + versions[version]))
            pdf = urlsplit(data.get("pdf_url") or "")
            key = pdf.path.lstrip("/")
            if (data.get("pmcid") == paper.pmcid and data.get("version") == version
                    and normalize_doi(data.get("doi")) == paper.doi
                    and data.get("is_pmc_openaccess") is True and not data.get("is_manuscript")
                    and not data.get("is_retracted") and pdf.scheme == "s3"
                    and pdf.netloc == "pmc-oa-opendata" and key in keys
                    and key == versions[version].removesuffix(".json") + ".pdf"):
                yield base + key
                return
    except (FetchError, ET.ParseError, ValueError):
        return


def discover(client: Client, source: str, end: date) -> Iterator[Paper]:
    cursor = "*"
    offset = 0
    while end >= date(2025, 1, 1):
        if source == "arxiv_vector":
            params = dict(search_query="cat:q-bio.* OR cat:stat.ML OR cat:physics.chem-ph OR cat:cs.LG",
                          sortBy="submittedDate", sortOrder="descending", start=offset, max_results=50)
            raw = client.metadata(ARXIV, **params)
            batch = list(parse_arxiv(raw))
            yield from batch
            if len(batch) < 50:
                return
            offset += 50
        elif source == "biorxiv_vector":
            start = max(date(2025, 1, 1), end - timedelta(days=12))
            url = f"https://api.biorxiv.org/details/biorxiv/{start}/{end}/{offset}"
            data = json.loads(client.metadata(url))
            messages = data.get("messages") or [{}]
            if messages[0].get("status", "ok") != "ok":
                raise FetchError("bioRxiv API returned an error")
            yield from parse_biorxiv(data)
            offset += len(data["collection"])
            if not data["collection"] or offset >= int(messages[0]["total"]):
                end, offset = start - timedelta(days=1), 0
        else:
            query = (f'JOURNAL:"{JOURNALS[source]}" AND OPEN_ACCESS:y AND '
                     f'FIRST_PDATE:[2025-01-01 TO {end}] AND HAS_PDF:y sort_date:y')
            params = dict(query=query, format="json", pageSize=50)
            if cursor != "*":
                params["cursorMark"] = cursor
            data = json.loads(client.metadata(EPMC, **params))
            for paper in parse_epmc(source, data):
                yield resolve_elife(client, paper) if source == "elife_vector" else paper
            nxt = data.get("nextCursorMark")
            if not nxt or nxt == cursor or not data["resultList"]["result"]:
                return
            cursor = nxt


def identities(row: dict) -> set[str]:
    keys = {normalize_doi(d) for d in (row.get("doi"), *(row.get("related_dois") or []))}
    keys.add(normalize_pmcid(row.get("pmcid")))
    title = normalize_title(row.get("title"))
    if len(title) >= 24:
        keys.add("title:" + title)
    return keys - {None}


def skip_reason(paper: Paper, blind: BlindspotFilter, seen: set[str]) -> str | None:
    """Claim the paper's identifiers only after excluding known overlaps."""
    if paper.pub_date[:4] not in ("2025", "2026"):
        return "outside_period"
    if blind.is_blacklight_overlap(doi=paper.doi, related_dois=list(paper.related_dois),
                                   pmcid=paper.pmcid, title=paper.title)[0]:
        return "blindspot"
    if any(blind.is_blacklight_overlap(url=url)[0] for url in (*paper.urls, paper.paper_url)):
        return "blindspot"
    ids = identities(asdict(paper))
    if ids & seen:
        return "duplicate"
    seen.update(ids)
    return None


def process_paper(client: Client, paper: Paper, out: TextIO, keep: bool) -> dict:
    details = asdict(paper)
    details.pop("urls")
    report = dict(doi=paper.doi, pmcid=paper.pmcid, pub_date=paper.pub_date,
                  errors=[], status="download_failed")
    if not paper.urls:
        report["errors"].append(dict(url=paper.paper_url, error="no versioned PDF"))
    start = time.perf_counter()
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        path = Path(tmp) / paper.filename
        for url in pdf_urls(client, paper):
            try:
                with path.open("w+b") as dest:
                    report["bytes"] = client.fetch(url, dest, pdf=True)
            except FetchError as exc:
                report["errors"].append(dict(url=url, error=str(exc)))
                continue
            report["source_url"] = url
            break
        report["download_s"] = time.perf_counter() - start
        if "source_url" not in report:
            return report
        with path.open("rb") as f:
            report["sha256"] = hashlib.file_digest(f, "sha256").hexdigest()
        if keep:
            saved = ROOT / "pdfs" / paper.source / paper.filename
            saved.parent.mkdir(parents=True, exist_ok=True)
            path = path.replace(saved)
        start = time.perf_counter()
        try:
            records = extract_pdf(path)
        except Exception as exc:
            report.update(status="extraction_failed", error=f"{type(exc).__name__}: {exc}")
            return report
        finally:
            report["extract_s"] = time.perf_counter() - start
    counts = Counter(rec["geometry_kind"] for rec in records)
    for rec in records:
        suffix = rec["series_id"].removeprefix(str(path))
        row = dict(rec, **details, file=paper.filename, series_id=paper.filename + suffix,
                   source_url=report["source_url"], pdf_sha256=report["sha256"])
        out.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")
    out.flush()
    status = "vector" if counts["polyline"] + counts["scatter"] else (
        "glyph_only" if counts["glyph"] else "no_eligible_series")
    report.update(status=status, series=dict(counts))
    return report


def summarize(papers: list[dict], limit: int) -> dict:
    counts = Counter()
    for row in papers:
        counts.update(row.get("series", {}))
    downloaded = sum("source_url" in row for row in papers)
    vector = sum(row["status"] == "vector" for row in papers)
    seconds = sum(row.get("extract_s", 0) for row in papers)
    return dict(target=limit, attempted=len(papers), downloaded=downloaded,
                classifications=dict(Counter(row["status"] for row in papers)),
                download_rate=downloaded / len(papers) if papers else None,
                vector_pdfs=vector, vector_rate=vector / downloaded if downloaded else None,
                extraction_failures=sum(row["status"] == "extraction_failed" for row in papers),
                series={k: counts[k] for k in ("polyline", "scatter", "glyph")},
                total_series=counts.total(), extraction_s=seconds,
                extraction_pdfs_per_s=downloaded / seconds if seconds else None, papers=papers)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", default=",".join(SOURCES),
                        help="Comma-separated subset of %(default)s")
    parser.add_argument("--limit-per-source", type=int, default=20)
    parser.add_argument("--out-manifest", type=Path, required=True)
    parser.add_argument("--summary-out", type=Path, required=True)
    parser.add_argument("--blindspots", type=Path, default=DEFAULT_BLINDSPOTS)
    parser.add_argument("--keep-pdfs", action="store_true",
                        help=f"Retain downloaded PDFs in {ROOT}/pdfs/<source>/")
    args = parser.parse_args(argv)
    sources = list(dict.fromkeys(s.strip() for s in args.sources.split(",")))
    if not set(sources) <= set(SOURCES) or args.limit_per_source < 1:
        parser.error(f"Choose sources from {SOURCES} and a positive limit")
    if not args.blindspots.is_file():
        parser.error("Missing blindspots file")
    blind = BlindspotFilter(args.blindspots)
    if not any((blind.dois, blind.pmcids, blind.titles, blind.urls, blind.zenodo_ids)):
        parser.error("No deduplication identifiers found in the blindspots file")
    ROOT.mkdir(parents=True, exist_ok=True)
    manifest, summary = args.out_manifest, args.summary_out
    if len({path.resolve() for path in (manifest, summary, args.blindspots)}) != 3:
        parser.error("Manifest, summary and blindspots must be distinct files")
    for path in (manifest, summary):
        path.parent.mkdir(parents=True, exist_ok=True)
    seen = set()
    if manifest.exists():
        with manifest.open() as f:
            for line in f:
                if line.strip():
                    seen.update(identities(json.loads(line)))
    end = min(date(2026, 12, 31), datetime.now(timezone.utc).date() - timedelta(days=1))
    result = dict(started=utc_now(), discovery_end=str(end), sources={}, manifest=str(manifest),
                  blindspots_sha256=hashlib.sha256(args.blindspots.read_bytes()).hexdigest())
    with requests.Session() as session, manifest.open("a", encoding="utf-8") as out:
        client = Client(session)
        for source in sources:
            papers = []
            skipped = Counter()
            start = time.perf_counter()
            error = None
            candidates = discover(client, source, end)
            while len(papers) < args.limit_per_source:
                try:
                    paper = next(candidates, None)
                except (FetchError, ValueError, KeyError, ET.ParseError) as exc:
                    error = str(exc)
                    break
                if paper is None:
                    break
                reason = skip_reason(paper, blind, seen)
                if reason:
                    skipped[reason] += 1
                    continue
                row = process_paper(client, paper, out, args.keep_pdfs)
                papers.append(row)
                print(source, len(papers), row["status"], row.get("series", row["errors"]), flush=True)
            stats = summarize(papers, args.limit_per_source)
            stats.update(skipped=dict(skipped), discovery_error=error,
                         elapsed_s=time.perf_counter() - start)
            result["sources"][source] = stats
            result["finished"] = utc_now()
            summary.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return int(any(s["attempted"] < s["target"] or not s["downloaded"]
                   for s in result["sources"].values()))


def panel_features(records: list[dict]) -> list[dict]:
    """Freeze the first eligible object in document order, before any PRNG scan.

    One object per paper prevents prolific papers dominating this local audit.
    Keep both axes/orders or both directions and all declared baseline windows.
    """
    for rec in records:
        meta = rec["metadata"]
        kind = rec["geometry_kind"]
        y = np.asarray(rec["values"])
        if kind == "polyline":
            if meta["baseline"] or meta["mixed_spline"] or meta["order"] != "forward":
                continue
            y = np.delete(y, meta["missing_indices"])
            if len(y) < 64 or len(rec["values"]) > 16384:
                continue
            x = np.delete(meta["x_values"], meta["missing_indices"])
            if abs(np.corrcoef(x, y)[0, 1]) > .999999:
                continue
            key = rec["series_id"].rsplit(":", 2)[0]
        elif kind == "scatter":
            if meta["order"] != "draw" or not 24 <= len(y) <= 512:
                continue
            xy = np.column_stack((y, meta["paired_values"]))
            if np.any(np.ptp(xy, axis=0) < 1) or abs(np.corrcoef(xy.T)[0, 1]) > .999999:
                continue
            key = rec["series_id"].rsplit(":", 2)[0]
        else:
            continue
        if len(np.unique(y.round(3))) >= 16:
            return [r for r in records if r["series_id"].rsplit(":", 2)[0] == key]
    return []


def feature_hash(rows):
    """Geometry identity independent of PDF bytes, DOI and publisher."""
    content = hashlib.sha256()
    for rec in rows:
        meta = rec["metadata"]
        for values in (rec["values"], meta.get("x_values", meta.get("paired_values"))):
            content.update(np.asarray(values, dtype="<f8").tobytes())
    return content.hexdigest()


def cache_features(row: dict) -> dict:
    """Recheck retained PDF bytes and cache a deterministic panel selection."""
    paper = Paper(**{k: row[k] for k in Paper.__dataclass_fields__})
    path = ROOT / "pdfs" / paper.source / paper.filename
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != row["sha256"]:
            raise ValueError("PDF hash mismatch")
    records = extract_pdf(path)
    selected = panel_features(records)
    result = dict(doi=paper.doi, source=paper.source, sha256=row["sha256"],
                  available_views=len(records), selected_views=len(selected))
    if selected:
        cache = ROOT / "panels" / (row["sha256"] + ".jsonl")
        cache.parent.mkdir(exist_ok=True)
        with cache.open("x") as out:
            for rec in selected:
                rec.update(asdict(paper), source_url=row["source_url"], retrieved=row["retrieved"],
                           file=paper.filename, pdf_sha256=row["sha256"],
                           series_id=rec["series_id"].replace(str(path), paper.filename))
                out.write(json.dumps(rec, allow_nan=False, separators=(",", ":")) + "\n")
        result.update(feature_sha256=feature_hash(selected), geometry_kind=selected[0]["geometry_kind"])
    return result


def freeze_shard(downloads, index, blind, *, excluded=(), minimum=300):
    """Publish a read-only, content-hashed shard from completed local caches.

    Check identities again across sources and pilot versions. No scanner
    outputs participate in selection. Never replace a previously frozen file.
    """
    manifest = ROOT / "features_v1.jsonl"
    checksum = manifest.with_suffix(".sha256")
    if manifest.exists() or checksum.exists():
        raise FileExistsError("Shard already frozen")
    seen, pdfs, features, series = set(), set(), set(), set()
    for row in excluded:
        seen.update(identities(row))
        if row.get("sha256"):
            pdfs.add(row["sha256"])
    counts, skipped = Counter(), Counter()
    with tempfile.NamedTemporaryFile(dir=ROOT) as tmp:
        digest = hashlib.sha256()
        for row in downloads:
            sha = row.get("sha256")
            if not sha:
                skipped["download_failed"] += 1
                continue
            paper = Paper(**{key: row[key] for key in Paper.__dataclass_fields__})
            reason = skip_reason(paper, blind, seen)
            if reason or sha in pdfs:
                skipped[reason or "duplicate_pdf"] += 1
                continue
            pdfs.add(sha)
            result = index[sha]
            if not result.get("selected_views"):
                skipped["extraction_failed" if "error" in result else "no_eligible_panel"] += 1
                continue
            if result["feature_sha256"] in features:
                skipped["duplicate_feature"] += 1
                continue
            data = (ROOT / "panels" / (sha + ".jsonl")).read_bytes()
            rows = [json.loads(line) for line in data.splitlines()]
            if len(rows) != result["selected_views"] or feature_hash(rows) != result["feature_sha256"]:
                raise ValueError("Feature cache mismatch")
            for view in rows:
                if (view["pdf_sha256"] != sha or view["doi"] != paper.doi
                        or view["source"] != paper.source or view["series_id"] in series):
                    raise ValueError("Invalid feature provenance or duplicate series")
                series.add(view["series_id"])
            features.add(result["feature_sha256"])
            counts[paper.source] += 1
            digest.update(data)
            tmp.write(data)
        if counts.total() < minimum:
            raise ValueError(f"Only {counts.total()} eligible PDFs")
        tmp.flush()
        Path(tmp.name).chmod(0o444)
        manifest.hardlink_to(tmp.name)
    with checksum.open("x") as dest:
        dest.write(f"{digest.hexdigest()}  {manifest.name}\n")
    checksum.chmod(0o444)
    return dict(vector_native=counts.total(), by_source=dict(counts), skipped=dict(skipped),
                views=len(series), sha256=digest.hexdigest())


if __name__ == "__main__":
    raise SystemExit(main())
