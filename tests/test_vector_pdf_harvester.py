"""Offline checks for discovery, PDF streaming and the actual scanner interface."""
from __future__ import annotations

from dataclasses import replace
import io
import json

import numpy as np
import pymupdf
import pytest
import requests

from src import vector_pdf_harvester as vh
from src.deep_offset_gpu import DeepOffsetScanner, v1

ATOM = b"""<feed xmlns="http://www.w3.org/2005/Atom" xmlns:a="http://arxiv.org/schemas/atom">
<entry><id>http://arxiv.org/abs/2602.01234v2</id><title>One
  sufficiently long test title</title><published>2026-02-03T01:02:03Z</published>
<a:doi>https://doi.org/10.1234/Journal.A</a:doi></entry></feed>"""


@pytest.fixture
def paper():
    return next(vh.parse_arxiv(ATOM))


@pytest.fixture(autouse=True)
def isolate(tmp_path, monkeypatch):
    monkeypatch.setattr(vh, "ROOT", tmp_path)
    monkeypatch.setattr(vh.time, "sleep", lambda _: None)

    def unexpected(*args, **kwargs):
        pytest.fail("Unexpected network request")

    monkeypatch.setattr(requests.Session, "get", unexpected)


def test_preprints(paper):
    assert paper.doi == "10.48550/arxiv.2602.01234"
    assert paper.title == "One sufficiently long test title"
    assert paper.pub_date == "2026-02-03"
    assert paper.related_dois == ("10.1234/journal.a",)
    assert paper.urls[0] == "https://arxiv.org/pdf/2602.01234v2.pdf"
    bio, = vh.parse_biorxiv({"collection": [
        {"doi": "10.64898/2026.01.01.001234", "version": "3", "date": "2026-02-02",
         "published": "10.1234/Journal.A"}, {"doi": "invalid"}]})
    assert bio.related_dois == paper.related_dois
    assert bio.urls == ("https://www.biorxiv.org/content/10.64898/2026.01.01.001234v3.full.pdf",)


@pytest.mark.parametrize("source,doi,url", [
    ("natcomms_vector", "10.1038/s41467-025-12345-0",
     "https://www.nature.com/articles/s41467-025-12345-0.pdf"),
    ("elife_vector", "10.7554/eLife.12345", None),
])
def test_europe_pmc(source, doi, url):
    row = dict(doi=doi, pmcid="pmc123", firstPublicationDate="2025-01-01", isOpenAccess="Y")
    item, = vh.parse_epmc(source, {"resultList": {"result": [row, dict(row, isOpenAccess="N")]}})
    assert item.urls == ((url,) if url else ())
    assert item.pub_date == "2025-01-01"


@pytest.mark.parametrize("key,value", [
    ("paper_dois", "10.48550/ARXIV.2602.01234"),
    ("normalized_dois", "10.1234/JOURNAL.A"),
    ("pmcids", "PMC123"),
    ("normalized_titles", "one sufficiently long test title"),
    ("urls", "https://arxiv.org/abs/2602.01234"),
])
def test_blindspot_rejected_before_download(tmp_path, paper, key, value):
    path = tmp_path / "blindspots.json"
    path.write_text(json.dumps({"dedup_sets": {key: [value]}}))
    seen = set()
    assert vh.skip_reason(replace(paper, pmcid="PMC123"), vh.BlindspotFilter(path), seen) == "blindspot"
    assert not seen


def test_duplicate_publication_and_time_filter(paper):
    seen = set()
    blind = vh.BlindspotFilter()
    assert vh.skip_reason(replace(paper, pub_date="2024-01-01"), blind, seen) == "outside_period"
    assert vh.skip_reason(paper, blind, seen) is None
    assert vh.skip_reason(replace(paper, doi="10.1234/journal.a", title="", related_dois=()),
                       blind, seen) == "duplicate"


class Response:
    def __init__(self, body, status=200):
        self.body = body
        self.status_code = status
        self.headers = {}

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def iter_content(self, size):
        yield self.body[:2]
        yield self.body[2:]


def fake_network(monkeypatch, *responses):
    calls = []
    replies = iter(responses)

    def get(self, url, **kwargs):
        assert kwargs["stream"] and kwargs["timeout"]
        calls.append(url)
        return next(replies)

    monkeypatch.setattr(requests.Session, "get", get)
    return calls


def test_stream_to_manifest_and_scan(tmp_path, monkeypatch, paper):
    with pymupdf.open() as doc:
        page = doc.new_page()
        y = np.random.RandomState(42).randn(60)
        page.draw_polyline([(10 + i, 200 + 10 * float(v)) for i, v in enumerate(y)])
        pdf = doc.tobytes()
    calls = fake_network(monkeypatch, Response(ATOM), Response(b"", 503),
                         Response(pdf), Response(ATOM))
    manifest, summary = tmp_path / "manifest.jsonl", tmp_path / "summary.json"
    args = ["--sources", paper.source, "--limit-per-source", "1",
            "--out-manifest", str(manifest), "--summary-out", str(summary)]
    assert vh.main(args) == 0
    assert calls == [vh.ARXIV, paper.urls[0], paper.urls[0]]
    assert not list(tmp_path.rglob("*.pdf"))
    stats = json.loads(summary.read_text())["sources"][paper.source]
    assert stats["downloaded"] == stats["vector_pdfs"] == 1
    assert stats["series"]["polyline"] == 2
    records, skipped = v1.load_series_from_path(manifest)
    assert len(records) == 2 and not skipped
    assert records[0].metadata["campaign_source"] == paper.source
    assert records[0].metadata["geometry_kind"] == "polyline"
    assert records[0].series_id.startswith(paper.filename + ":p1:")
    hits, scan = DeepOffsetScanner(device="cpu", stream_length=128, seeds=[42],
                                   engines=["numpy_mt19937_randn"]).scan_series(records)
    assert scan["input_series"] == 2
    assert hits[0]["doi"] == paper.doi and hits[0]["offset"] == 0
    assert vh.main(args) == 1  # The only entry is already in the manifest.
    assert len(manifest.read_text().splitlines()) == 2
    assert len(calls) == 4


@pytest.mark.parametrize("keep", [True, False])
def test_fallback_and_cleanup_on_extraction_error(monkeypatch, tmp_path, paper, keep):
    calls = fake_network(monkeypatch, Response(b"<html>"), Response(b"%PDF-broken"))
    with requests.Session() as session:
        report = vh.process_paper(vh.Client(session), paper, io.StringIO(), keep)
    assert calls == list(paper.urls)
    assert report["status"] == "extraction_failed"
    assert report["source_url"] == paper.urls[1]
    assert len(list(tmp_path.rglob("*.pdf"))) == int(keep)


def test_reject_oversized_stream(tmp_path, monkeypatch, paper):
    monkeypatch.setattr(vh, "MAX_PDF", 5)
    fake_network(monkeypatch, Response(b"%PDF-123"), Response(b"", 404))
    with requests.Session() as session:
        report = vh.process_paper(vh.Client(session), paper, io.StringIO(), False)
    assert report["status"] == "download_failed"
    assert not list(tmp_path.rglob("*.pdf"))
    assert vh.summarize([report], 1)["vector_rate"] is None


def test_retry_after_does_not_block_other_hosts(monkeypatch, paper):
    busy = Response(b"", 429)
    busy.headers["Retry-After"] = "3600"
    calls = fake_network(monkeypatch, busy, Response(b"{}"))
    with requests.Session() as session:
        client = vh.Client(session)
        with pytest.raises(vh.FetchError, match="deferred"):
            client.metadata(paper.urls[0])
        assert client.metadata(vh.EPMC) == b"{}"
    assert calls == [paper.urls[0], vh.EPMC]


def test_glyph_only_is_scanned_but_excluded_from_vector_yield(monkeypatch, paper):
    fake_network(monkeypatch, Response(b"%PDF-test"))
    record = {"series_id": "glyph", "geometry_kind": "glyph", "values": list(range(15))}
    monkeypatch.setattr(vh, "extract_pdf", lambda path: [record])
    out = io.StringIO()
    with requests.Session() as session:
        report = vh.process_paper(vh.Client(session), paper, out, False)
    stats = vh.summarize([report], 1)
    assert json.loads(out.getvalue())["geometry_kind"] == "glyph"
    assert stats["classifications"] == {"glyph_only": 1}
    assert stats["total_series"] == 1 and stats["vector_rate"] == 0


def test_biorxiv_cursor(monkeypatch):
    def page(i):
        return Response(json.dumps({"collection": [
            {"doi": f"10.1101/2025.01.01.00000{i}", "date": "2025-01-01"}],
            "messages": [{"total": "2", "status": "ok"}]}).encode())

    calls = fake_network(monkeypatch, page(1), page(2))
    with requests.Session() as session:
        rows = list(vh.discover(vh.Client(session), "biorxiv_vector", vh.date(2025, 1, 1)))
    assert len(rows) == 2
    assert calls[0].endswith("/2025-01-01/2025-01-01/0") and calls[1].endswith("/1")


def test_elife_uses_versioned_publisher_pdf(monkeypatch):
    doi = "10.7554/eLife.112233"
    page = {"resultList": {"result": [dict(doi=doi, pmcid="PMC112233",
                                          isOpenAccess="Y", pubYear="2026")]}}
    url = "https://cdn.elifesciences.org/articles/112233/elife-112233-v2.pdf"
    calls = fake_network(monkeypatch, Response(json.dumps(page).encode()),
                         Response(json.dumps({"pdf": url}).encode()))
    with requests.Session() as session:
        item, = vh.discover(vh.Client(session), "elife_vector", vh.date(2026, 12, 1))
    assert calls == [vh.EPMC, "https://api.elifesciences.org/articles/112233"]
    assert item.urls[0] == url
    assert item.urls == (url,)


def test_elife_no_html_fallback_for_unresolved_asset(monkeypatch):
    row = dict(doi="10.7554/elife.113938", isOpenAccess="Y", pubYear="2026")
    item, = vh.parse_epmc("elife_vector", {"resultList": {"result": [row]}})
    calls = fake_network(monkeypatch, Response(b'{"pdf":"https://elifesciences.org/articles/113938.pdf"}'))
    with requests.Session() as session:
        client = vh.Client(session)
        report = vh.process_paper(client, vh.resolve_elife(client, item), io.StringIO(), False)
    assert calls == ["https://api.elifesciences.org/articles/113938"]
    assert report["status"] == "download_failed" and report["errors"][0]["error"] == "no versioned PDF"


def test_multicolor_heatmap_is_not_scatter(tmp_path):
    path = tmp_path / "heatmap.pdf"
    with pymupdf.open() as doc:
        page = doc.new_page()
        for x in range(12):
            for y in range(10):
                box = pymupdf.Rect(20 + 2*x, 20 + 2*y, 22 + 2*x, 22 + 2*y)
                page.draw_rect(box, color=None, fill=(.5, (x + y) % 3 / 3, 0))
        doc.save(path)
    assert vh.extract_pdf(path) == []


def test_shard_integrity_exclusions_and_immutable_replay(tmp_path, paper):
    from dataclasses import asdict
    import hashlib
    with pymupdf.open() as doc:
        page = doc.new_page()
        y = np.random.default_rng(42).normal(size=80)
        page.draw_polyline([(10 + i, 200 + 10 * float(v)) for i, v in enumerate(y)])
        data = doc.tobytes()
    folder = tmp_path / "pdfs" / paper.source
    folder.mkdir(parents=True)
    (folder / paper.filename).write_bytes(data)
    sha = hashlib.sha256(data).hexdigest()
    row = dict(asdict(paper), source_url=paper.urls[0], sha256=sha, retrieved="2026-12-01")
    index = {sha: vh.cache_features(row)}
    duplicate = dict(row, doi="10.1234/other", related_dois=[], title="")
    same_features = dict(duplicate, sha256="a"*64, doi="10.1234/copy")
    index[same_features["sha256"]] = dict(index[sha], sha256=same_features["sha256"])
    blind = vh.BlindspotFilter()
    blind.dois.add("10.1234/excluded")
    rows = [row, row, duplicate, same_features, dict(duplicate, doi="10.1234/excluded")]
    with pytest.raises(ValueError, match="Only 1"):
        vh.freeze_shard(rows, index, blind, minimum=2)
    manifest = tmp_path / "features_v1.jsonl"
    assert not manifest.exists()
    summary = vh.freeze_shard(rows, index, blind, minimum=1)
    assert summary["skipped"] == dict(duplicate=1, duplicate_pdf=1, duplicate_feature=1, blindspot=1)
    assert summary["vector_native"] == 1 and summary["views"] >= 2
    assert not manifest.stat().st_mode & 0o222
    assert hashlib.sha256(manifest.read_bytes()).hexdigest() == summary["sha256"]
    assert manifest.with_suffix(".sha256").read_text() == summary["sha256"] + "  features_v1.jsonl\n"
    with pytest.raises(FileExistsError):
        vh.freeze_shard(rows, index, blind, minimum=1)


@pytest.mark.parametrize("same_doi", [True, False])
def test_pmc_fallback_lists_published_version_and_checks_doi(monkeypatch, same_doi):
    row = dict(doi="10.1038/s41467-026-79093-5", pmcid="PMC123", isOpenAccess="Y", pubYear="2026")
    item, = vh.parse_epmc("natcomms_vector", {"resultList": {"result": [row]}})
    stem = "PMC123.2/PMC123.2"
    listing = f"<List><Key>{stem}.json</Key><Key>{stem}.pdf</Key><Key>supp.pdf</Key></List>"
    data = dict(pmcid="PMC123", version=2, doi=item.doi if same_doi else "10.1234/other",
                is_pmc_openaccess=True, is_manuscript=False,
                pdf_url=f"s3://pmc-oa-opendata/{stem}.pdf?md5=test")
    fake_network(monkeypatch, Response(listing.encode()), Response(json.dumps(data).encode()))
    with requests.Session() as session:
        urls = list(vh.pdf_urls(vh.Client(session), item))
    assert urls[:1] == list(item.urls)
    assert urls[1:] == ([f"https://pmc-oa-opendata.s3.amazonaws.com/{stem}.pdf"] if same_doi else [])
