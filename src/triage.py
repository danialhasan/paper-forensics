#!/usr/bin/env python3
"""Candidate triage, Blacklight zero-overlap filter, primary-source disclosure screener,
and standalone 1-command reproducible recipe generator for PRNG Forensics.

Zero external Python dependencies (pure stdlib) so it runs cleanly on any Python 3.11+.
Maintains strictly neutral scientific framing: reports mathematical PRNG match metrics,
metadata provenance, and disclosure screening results only (never alleges fraud or intent).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
import math
import re
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results"
RECIPES_DIR = PROJECT_ROOT / "recipes"
CACHE_DIR = RESULTS_DIR / "triage_cache"
DEFAULT_BLINDSPOTS = PROJECT_ROOT / "blindspots.json"
DEFAULT_BLACKLIGHT_CSV = Path(tempfile.gettempdir()) / "blacklight_seeded.csv"


def _display_path(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(PROJECT_ROOT.resolve()))
    except ValueError:
        return str(path)

USER_AGENT = "prng-forensics-open-science/1.0 (https://github.com/danialhasan; neutral academic reproducibility audit)"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, default=str) + "\n", encoding="utf-8")
    tmp.replace(path)


# ---------------------------------------------------------------------------
# Normalization & Blacklight Zero-Overlap Index
# ---------------------------------------------------------------------------

DOI_RE = re.compile(r"10\.\d{4,9}/[^\s\"'<>\]\)]+", re.I)
PMCID_RE = re.compile(r"\bPMC\d+\b", re.I)
ZENODO_ID_RE = re.compile(r"(?:zenodo\.org/(?:records?|deposit)/|10\.5281/zenodo\.|zenodo:)(\d+)", re.I)
FIGSHARE_ID_RE = re.compile(r"(?:figshare\.com/articles/[^/\s]+/[^/\s]+/|10\.6084/m9\.figshare\.)(\d+)", re.I)
DATAVERSE_PID_RE = re.compile(r"(?:persistentId=)(doi:10\.7910/DVN/[A-Z0-9]+)", re.I)
ARXIV_ID_RE = re.compile(r"(?:arxiv\.org/(?:abs|pdf|src)/|10\.48550/arxiv\.|arxiv:)(\d{4}\.\d{4,5}(?:v\d+)?)", re.I)


def normalize_doi(raw: str | None) -> str | None:
    if not raw:
        return None
    s = str(raw).strip()
    m = DOI_RE.search(s)
    if not m:
        return None
    doi = m.group(0).strip().rstrip(".,;:)").lower()
    return doi or None


def base_doi_without_version(doi: str | None) -> str | None:
    if not doi:
        return None
    return re.sub(r"(?:[./]v\d+|/\d+)$", "", doi)


def normalize_pmcid(raw: str | None) -> str | None:
    if not raw:
        return None
    m = PMCID_RE.search(str(raw))
    return m.group(0).upper() if m else None


def extract_zenodo_ids(raw: str | None) -> set[str]:
    if not raw:
        return set()
    return set(ZENODO_ID_RE.findall(str(raw)))


def normalize_title(raw: str | None) -> str | None:
    if not raw:
        return None
    cleaned = re.sub(r"<[^>]+>", " ", html.unescape(str(raw)))
    cleaned = re.sub(r"[^a-z0-9]+", " ", cleaned.lower()).strip()
    return cleaned if len(cleaned) >= 12 else None


def make_slug(text: str, max_len: int = 64) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")
    if len(slug) > max_len:
        digest = hashlib.sha1(text.encode("utf-8")).hexdigest()[:8]
        slug = slug[: max_len - 9].rstrip("_") + "_" + digest
    return slug or "candidate"


class BlacklightIndex:
    """Strict zero-overlap lookup against all 500 Blacklight catalog papers."""

    def __init__(self) -> None:
        self.dois: set[str] = set()
        self.base_dois: set[str] = set()
        self.pmcids: set[str] = set()
        self.zenodo_ids: set[str] = set()
        self.urls: set[str] = set()
        self.titles: set[str] = set()
        self.sources_loaded: list[str] = []

    def _add_doi(self, raw: str | None) -> None:
        d = normalize_doi(raw)
        if d:
            self.dois.add(d)
            bd = base_doi_without_version(d)
            if bd and len(bd) >= 10:
                self.base_dois.add(bd)

    def _add_url(self, raw: str | None) -> None:
        if not raw:
            return
        u = str(raw).strip().rstrip("/").lower()
        if u.startswith("http"):
            self.urls.add(u)
        self._add_doi(raw)
        pmc = normalize_pmcid(raw)
        if pmc:
            self.pmcids.add(pmc)
        self.zenodo_ids.update(extract_zenodo_ids(raw))

    def load_csv(self, csv_path: Path) -> int:
        if not csv_path.exists():
            return 0
        count = 0
        with csv_path.open("r", encoding="utf-8", errors="replace", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                count += 1
                self._add_url(row.get("paper_link"))
                self._add_url(row.get("source_data_link"))
                t = normalize_title(row.get("title"))
                if t:
                    self.titles.add(t)
        self.sources_loaded.append(f"{csv_path} ({count} rows)")
        return count

    def load_blindspots_json(self, json_path: Path) -> None:
        if not json_path.exists():
            return
        data = json.loads(json_path.read_text(encoding="utf-8"))

        def walk(obj: Any, key_hint: str = "") -> None:
            if isinstance(obj, dict):
                for k, v in obj.items():
                    walk(v, k.lower())
            elif isinstance(obj, list):
                for item in obj:
                    walk(item, key_hint)
            elif isinstance(obj, str):
                if "doi" in key_hint:
                    self._add_doi(obj)
                elif "pmc" in key_hint:
                    pmc = normalize_pmcid(obj)
                    if pmc:
                        self.pmcids.add(pmc)
                elif "zenodo" in key_hint:
                    self.zenodo_ids.update(extract_zenodo_ids(obj))
                    if obj.isdigit():
                        self.zenodo_ids.add(obj)
                elif "url" in key_hint or "link" in key_hint:
                    self._add_url(obj)
                elif "title" in key_hint:
                    t = normalize_title(obj)
                    if t:
                        self.titles.add(t)
                else:
                    # Catch any raw DOI/PMC/Zenodo identifiers inside flat string lists
                    if obj.lower().startswith(("10.", "https://doi.org/", "http://doi.org/")):
                        self._add_doi(obj)
                    elif obj.upper().startswith("PMC") and obj[3:].isdigit():
                        self.pmcids.add(obj.upper())

        walk(data)
        self.sources_loaded.append(str(json_path))

    def check_overlap(
        self,
        *,
        doi: str | None = None,
        pmcid: str | None = None,
        paper_url: str | None = None,
        source_data_url: str | None = None,
        title: str | None = None,
        extra_dois: list[str] | None = None,
    ) -> str | None:
        candidates_dois: set[str] = set()
        for raw in [doi, paper_url, source_data_url, *(extra_dois or [])]:
            nd = normalize_doi(raw)
            if nd:
                candidates_dois.add(nd)
        for d in candidates_dois:
            if d in self.dois:
                return f"doi_exact:{d}"
            bd = base_doi_without_version(d)
            if bd and bd in self.base_dois:
                return f"doi_base:{bd}"

        for raw in (pmcid, paper_url, source_data_url):
            pmc = normalize_pmcid(raw)
            if pmc and pmc in self.pmcids:
                return f"pmcid_exact:{pmc}"

        for raw in (paper_url, source_data_url, doi):
            for zid in extract_zenodo_ids(raw):
                if zid in self.zenodo_ids:
                    return f"zenodo_id_exact:{zid}"

        for raw in (paper_url, source_data_url):
            if raw:
                u = str(raw).strip().rstrip("/").lower()
                if u in self.urls:
                    return f"url_exact:{u}"

        nt = normalize_title(title)
        if nt and nt in self.titles:
            return f"title_exact:{nt[:80]}"

        return None


# ---------------------------------------------------------------------------
# Polite Cached HTTP & Primary Source Metadata / Full-Text Fetchers
# ---------------------------------------------------------------------------

class CachedFetcher:
    def __init__(self, cache_dir: Path = CACHE_DIR, min_interval_s: float = 0.25, offline: bool = False) -> None:
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.min_interval_s = min_interval_s
        self.offline = offline
        self._last_req_t = 0.0

    def _cache_path(self, key: str, ext: str) -> Path:
        h = hashlib.sha256(key.encode("utf-8")).hexdigest()[:24]
        return self.cache_dir / f"{h}.{ext}"

    def fetch_text(self, url: str, accept: str = "*/*", timeout: int = 25, ext: str = "txt") -> tuple[int, str]:
        cpath = self._cache_path(f"{url}|{accept}", ext)
        if cpath.exists():
            return 200, cpath.read_text(encoding="utf-8", errors="replace")
        if self.offline:
            return 0, ""

        dt = time.time() - self._last_req_t
        if dt < self.min_interval_s:
            time.sleep(self.min_interval_s - dt)
        self._last_req_t = time.time()

        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": accept})
        for attempt in range(2):
            try:
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    status = getattr(resp, "status", 200)
                    raw = resp.read(10 * 1024 * 1024)  # Cap at 10 MB
                    text = raw.decode("utf-8", errors="replace")
                    if status == 200 and text:
                        cpath.write_text(text, encoding="utf-8")
                    return status, text
            except urllib.error.HTTPError as exc:
                if exc.code in (429, 500, 502, 503, 504) and attempt == 0:
                    time.sleep(2.0)
                    continue
                return exc.code, ""
            except Exception:
                if attempt == 0:
                    time.sleep(1.5)
                    continue
                return 0, ""
        return 0, ""

    def fetch_json(self, url: str, timeout: int = 25) -> tuple[int, dict[str, Any] | None]:
        status, text = self.fetch_text(url, accept="application/json", timeout=timeout, ext="json")
        if status == 200 and text:
            try:
                return status, json.loads(text)
            except json.JSONDecodeError:
                return status, None
        return status, None


def strip_html(raw: str) -> str:
    if not raw:
        return ""
    s = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", raw, flags=re.S | re.I)
    s = re.sub(r"<[^>]+>", " ", s)
    s = html.unescape(s)
    return re.sub(r"\s+", " ", s).strip()


def fetch_crossref(fetcher: CachedFetcher, doi: str) -> dict[str, Any]:
    url = f"https://api.crossref.org/works/{urllib.parse.quote(doi, safe='')}"
    status, payload = fetcher.fetch_json(url)
    if status != 200 or not isinstance(payload, dict) or "message" not in payload:
        return {"ok": False, "status": status, "doi": doi}
    msg = payload["message"]

    titles = msg.get("title") or []
    title = strip_html(titles[0]) if titles else ""
    journals = msg.get("container-title") or []
    journal = strip_html(journals[0]) if journals else ""
    abstract = strip_html(msg.get("abstract") or "")

    year = None
    for date_key in ("published-print", "published-online", "published", "issued", "created"):
        parts = (msg.get(date_key) or {}).get("date-parts") or []
        if parts and parts[0]:
            year = parts[0][0]
            break

    # Retraction / editorial notice detection
    notices: list[str] = []
    if msg.get("update-to"):
        for upd in msg["update-to"]:
            lbl = str(upd.get("label") or upd.get("type") or "update")
            notices.append(f"update-to:{lbl}")
    if msg.get("updated-by"):
        for upd in msg["updated-by"]:
            lbl = str(upd.get("label") or upd.get("type") or "updated-by")
            notices.append(f"updated-by:{lbl}")
    relations = msg.get("relation") or {}
    for rel_key, rel_items in relations.items():
        lk = rel_key.lower()
        if any(tok in lk for tok in ("retract", "withdraw", "correct", "errat", "concern", "update")):
            notices.append(f"relation:{rel_key}({len(rel_items)})")
    for ass in msg.get("assertion") or []:
        val = f"{ass.get('name', '')} {ass.get('value', '')}".lower()
        if any(tok in val for tok in ("retract", "withdraw", "expression of concern", "erratum", "corrigendum")):
            notices.append(f"assertion:{val[:80]}")
    title_low = title.lower()
    for tok in ("retracted:", "retraction:", "retraction note", "withdrawn:", "expression of concern", "erratum", "corrigendum"):
        if tok in title_low:
            notices.append(f"title:{tok}")

    oa_links = [
        lnk.get("URL")
        for lnk in (msg.get("link") or [])
        if isinstance(lnk, dict) and lnk.get("URL")
    ]

    return {
        "ok": True,
        "status": 200,
        "doi": doi,
        "title": title,
        "journal": journal,
        "year": year,
        "type": msg.get("type"),
        "citation_count": msg.get("is-referenced-by-count"),
        "abstract": abstract,
        "notices": notices,
        "has_retraction_or_notice": len(notices) > 0,
        "oa_links": oa_links,
    }


def fetch_zenodo_meta(fetcher: CachedFetcher, record_id: str) -> dict[str, Any]:
    url = f"https://zenodo.org/api/records/{record_id}"
    status, data = fetcher.fetch_json(url)
    if status != 200 or not isinstance(data, dict):
        return {"ok": False, "status": status, "record_id": record_id}
    meta = data.get("metadata") or {}
    desc = strip_html(meta.get("description") or "")
    title = strip_html(meta.get("title") or "")
    related_dois: list[str] = []
    for rel in meta.get("related_identifiers") or []:
        ident = str(rel.get("identifier") or "")
        nd = normalize_doi(ident)
        if nd and not nd.startswith("10.5281/zenodo."):
            related_dois.append(nd)
    for m in DOI_RE.findall(desc):
        nd = normalize_doi(m)
        if nd and not nd.startswith("10.5281/zenodo.") and nd not in related_dois:
            related_dois.append(nd)
    return {
        "ok": True,
        "record_id": record_id,
        "doi": normalize_doi(data.get("doi") or meta.get("doi")),
        "title": title,
        "description": desc,
        "keywords": meta.get("keywords") or [],
        "publication_date": meta.get("publication_date"),
        "related_journal_dois": related_dois,
    }


def fetch_dryad_meta(fetcher: CachedFetcher, doi_or_id: str) -> dict[str, Any]:
    encoded = urllib.parse.quote(f"doi:{doi_or_id}" if not doi_or_id.startswith("doi:") else doi_or_id, safe="")
    url = f"https://datadryad.org/api/v2/datasets/{encoded}"
    status, data = fetcher.fetch_json(url)
    if status != 200 or not isinstance(data, dict):
        return {"ok": False, "status": status}
    related_dois: list[str] = []
    for rw in data.get("relatedWorks") or []:
        nd = normalize_doi(rw.get("identifier"))
        if nd and not nd.startswith("10.5061/dryad."):
            related_dois.append(nd)
    desc = " ".join(
        strip_html(str(data.get(k) or ""))
        for k in ("abstract", "methods", "usageNotes")
        if data.get(k)
    )
    return {
        "ok": True,
        "title": strip_html(data.get("title") or ""),
        "description": desc,
        "keywords": data.get("keywords") or [],
        "publication_date": data.get("publicationDate"),
        "related_journal_dois": related_dois,
    }


def fetch_figshare_meta(fetcher: CachedFetcher, article_id: str) -> dict[str, Any]:
    url = f"https://api.figshare.com/v2/articles/{article_id}"
    status, data = fetcher.fetch_json(url)
    if status != 200 or not isinstance(data, dict):
        return {"ok": False, "status": status}
    desc = strip_html(data.get("description") or "")
    related_dois: list[str] = []
    for raw in [data.get("resource_doi"), *(DOI_RE.findall(desc))]:
        nd = normalize_doi(raw)
        if nd and not nd.startswith("10.6084/m9.figshare.") and nd not in related_dois:
            related_dois.append(nd)
    return {
        "ok": True,
        "title": strip_html(data.get("title") or ""),
        "description": desc,
        "keywords": data.get("tags") or [],
        "publication_date": data.get("published_date"),
        "related_journal_dois": related_dois,
    }


def fetch_dataverse_meta(fetcher: CachedFetcher, persistent_id: str) -> dict[str, Any]:
    pid = persistent_id if persistent_id.lower().startswith("doi:") else f"doi:{persistent_id}"
    url = f"https://dataverse.harvard.edu/api/datasets/:persistentId/?persistentId={urllib.parse.quote(pid, safe=':/')}"
    status, data = fetcher.fetch_json(url)
    if status != 200 or not isinstance(data, dict) or data.get("status") != "OK":
        return {"ok": False, "status": status}
    d = data.get("data") or {}
    lv = d.get("latestVersion") or {}
    fields = ((lv.get("metadataBlocks") or {}).get("citation") or {}).get("fields") or []
    title = ""
    descs: list[str] = []
    keywords: list[str] = []
    related_dois: list[str] = []
    for f in fields:
        tn = f.get("typeName")
        val = f.get("value")
        if tn == "title" and isinstance(val, str):
            title = strip_html(val)
        elif tn == "dsDescription" and isinstance(val, list):
            for item in val:
                dv = (item.get("dsDescriptionValue") or {}).get("value") if isinstance(item, dict) else None
                if dv:
                    descs.append(strip_html(str(dv)))
        elif tn == "keyword" and isinstance(val, list):
            for item in val:
                kv = (item.get("keywordValue") or {}).get("value") if isinstance(item, dict) else None
                if kv:
                    keywords.append(str(kv))
        elif tn == "publication" and isinstance(val, list):
            for item in val:
                if not isinstance(item, dict):
                    continue
                for sub_k in ("publicationIDNumber", "publicationURL", "publicationCitation"):
                    sv = (item.get(sub_k) or {}).get("value")
                    if sv:
                        for m in DOI_RE.findall(str(sv)):
                            nd = normalize_doi(m)
                            if nd and not nd.startswith("10.7910/dvn/") and nd not in related_dois:
                                related_dois.append(nd)
    desc = " ".join(descs)
    for m in DOI_RE.findall(desc):
        nd = normalize_doi(m)
        if nd and not nd.startswith("10.7910/dvn/") and nd not in related_dois:
            related_dois.append(nd)
    return {
        "ok": True,
        "title": title,
        "description": desc,
        "keywords": keywords,
        "publication_date": lv.get("releaseTime") or d.get("publicationDate"),
        "related_journal_dois": related_dois,
    }


def fetch_arxiv_meta(fetcher: CachedFetcher, arxiv_id: str) -> dict[str, Any]:
    url = f"https://export.arxiv.org/api/query?id_list={urllib.parse.quote(arxiv_id)}"
    status, xml_text = fetcher.fetch_text(url, accept="application/atom+xml", ext="xml")
    if status != 200 or not xml_text:
        return {"ok": False, "status": status}
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return {"ok": False, "status": status}
    ns = {"a": "http://www.w3.org/2005/Atom", "x": "http://arxiv.org/schemas/atom"}
    entry = root.find("a:entry", ns)
    if entry is None:
        return {"ok": False, "status": status}
    title = strip_html(entry.findtext("a:title", default="", namespaces=ns))
    summary = strip_html(entry.findtext("a:summary", default="", namespaces=ns))
    pub = entry.findtext("a:published", default="", namespaces=ns)
    journal_doi_el = entry.find("x:doi", ns)
    related_dois: list[str] = []
    if journal_doi_el is not None and journal_doi_el.text:
        nd = normalize_doi(journal_doi_el.text)
        if nd:
            related_dois.append(nd)
    return {
        "ok": True,
        "title": title,
        "description": summary,
        "keywords": [],
        "publication_date": pub[:10] if pub else None,
        "related_journal_dois": related_dois,
    }


def parse_jats_xml(xml_text: str) -> dict[str, Any]:
    """Parse JATS XML into title, abstract, methods, captions, data_availability, and full_text."""
    if not xml_text or "<" not in xml_text:
        return {"ok": False}
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        text = strip_html(xml_text)
        return {
            "ok": len(text) > 500,
            "title": "",
            "abstract": "",
            "methods": "",
            "captions": "",
            "data_availability": "",
            "full_text": text,
        }

    def elem_text(el: ET.Element) -> str:
        return re.sub(r"\s+", " ", "".join(el.itertext())).strip()

    title_els = root.findall(".//article-title")
    title = elem_text(title_els[0]) if title_els else ""
    abstract = " ".join(elem_text(el) for el in root.findall(".//abstract"))

    methods_parts: list[str] = []
    data_avail_parts: list[str] = []
    for sec in root.findall(".//sec"):
        sec_type = (sec.attrib.get("sec-type") or "").lower()
        t_el = sec.find("title")
        sec_title = elem_text(t_el).lower() if t_el is not None else ""
        if any(k in sec_type or k in sec_title for k in ("method", "material", "experimental", "statistical")):
            methods_parts.append(elem_text(sec))
        if any(k in sec_type or k in sec_title for k in ("data-availability", "data availability", "code availability")):
            data_avail_parts.append(elem_text(sec))
    for note in root.findall(".//notes") + root.findall(".//fn"):
        nt = elem_text(note)
        if "data availability" in nt.lower() or "supplementary" in nt.lower():
            data_avail_parts.append(nt)

    captions: list[str] = []
    for tag in ("fig", "table-wrap", "supplementary-material"):
        for el in root.findall(f".//{tag}"):
            captions.append(elem_text(el))

    full_text = elem_text(root)
    return {
        "ok": len(full_text) > 400,
        "title": title,
        "abstract": abstract,
        "methods": "\n".join(methods_parts),
        "captions": "\n".join(captions),
        "data_availability": "\n".join(data_avail_parts),
        "full_text": full_text,
    }


def fetch_fulltext(
    fetcher: CachedFetcher,
    *,
    doi: str | None,
    pmcid: str | None,
    crossref_oa_links: list[str] | None = None,
) -> dict[str, Any]:
    """Retrieve primary full text via EuropePMC, NCBI PMC, PLOS manuscript XML, or OA links."""
    resolved_pmcid = normalize_pmcid(pmcid)
    epmc_notices: list[str] = []
    epmc_abstract = ""

    # 1. Resolve PMCID & retraction flags via EuropePMC search
    if doi and not resolved_pmcid:
        q = urllib.parse.quote(f'DOI:"{doi}"')
        url = f"https://www.ebi.ac.uk/europepmc/webservices/rest/search?query={q}&format=json&resultType=core&pageSize=3"
        st, data = fetcher.fetch_json(url)
        if st == 200 and isinstance(data, dict):
            results = (data.get("resultList") or {}).get("result") or []
            for r in results:
                if r.get("pmcid"):
                    resolved_pmcid = normalize_pmcid(r["pmcid"])
                if r.get("abstractText"):
                    epmc_abstract = strip_html(r["abstractText"])
                pub_types = [str(pt).lower() for pt in ((r.get("pubTypeList") or {}).get("pubType") or [])]
                for pt in pub_types:
                    if any(tok in pt for tok in ("retract", "errat", "concern", "withdraw")):
                        epmc_notices.append(f"europepmc_pubtype:{pt}")
                if str(r.get("isOpenAccess") or "").upper() == "Y" and resolved_pmcid:
                    break

    # 2. Fetch JATS XML from EuropePMC
    if resolved_pmcid:
        epmc_xml_url = f"https://www.ebi.ac.uk/europepmc/webservices/rest/{resolved_pmcid}/fullTextXML"
        st, xml_text = fetcher.fetch_text(epmc_xml_url, accept="application/xml", ext="xml")
        if st == 200 and xml_text:
            parsed = parse_jats_xml(xml_text)
            if parsed.get("ok"):
                parsed["pmcid"] = resolved_pmcid
                parsed["source"] = "europepmc_fulltext_xml"
                parsed["epmc_notices"] = epmc_notices
                return parsed

        # 3. Fallback: NCBI PMC E-utilities efetch XML
        ncbi_url = f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=pmc&id={resolved_pmcid}&retmode=xml"
        st, xml_text = fetcher.fetch_text(ncbi_url, accept="application/xml", ext="xml")
        if st == 200 and xml_text:
            parsed = parse_jats_xml(xml_text)
            if parsed.get("ok"):
                parsed["pmcid"] = resolved_pmcid
                parsed["source"] = "ncbi_pmc_efetch_xml"
                parsed["epmc_notices"] = epmc_notices
                return parsed

    # 4. Fallback for PLOS DOIs (direct open JATS XML)
    if doi and doi.startswith("10.1371/journal."):
        plos_url = f"https://journals.plos.org/plosone/article/file?id={urllib.parse.quote(doi)}&type=manuscript"
        st, xml_text = fetcher.fetch_text(plos_url, accept="application/xml", ext="xml")
        if st == 200 and xml_text:
            parsed = parse_jats_xml(xml_text)
            if parsed.get("ok"):
                parsed["pmcid"] = resolved_pmcid
                parsed["source"] = "plos_jats_xml"
                parsed["epmc_notices"] = epmc_notices
                return parsed

    # 5. Fallback: Crossref OA XML/HTML links
    for link in (crossref_oa_links or [])[:3]:
        if any(link.lower().endswith(ext) for ext in (".pdf", ".zip")):
            continue
        st, text = fetcher.fetch_text(link, accept="application/xml,text/html,text/plain", ext="html")
        if st == 200 and len(text) > 1500:
            if "<article" in text[:1000] and "</article>" in text[-1000:]:
                parsed = parse_jats_xml(text)
                if parsed.get("ok"):
                    parsed["pmcid"] = resolved_pmcid
                    parsed["source"] = f"crossref_oa_xml:{link}"
                    parsed["epmc_notices"] = epmc_notices
                    return parsed
            cleaned = strip_html(text)
            if len(cleaned) > 1500:
                return {
                    "ok": True,
                    "pmcid": resolved_pmcid,
                    "source": f"crossref_oa_html:{link}",
                    "title": "",
                    "abstract": epmc_abstract,
                    "methods": "",
                    "captions": "",
                    "data_availability": "",
                    "full_text": cleaned,
                    "epmc_notices": epmc_notices,
                }

    return {
        "ok": False,
        "pmcid": resolved_pmcid,
        "source": "none",
        "title": "",
        "abstract": epmc_abstract,
        "methods": "",
        "captions": "",
        "data_availability": "",
        "full_text": "",
        "epmc_notices": epmc_notices,
    }


# ---------------------------------------------------------------------------
# Disclosure Screening Engine
# ---------------------------------------------------------------------------

DISCLOSURE_PATTERNS: list[tuple[str, str, re.Pattern[str]]] = [
    ("simulation_explicit", "hard", re.compile(
        r"\b(simulated\s+(?:data|dataset|values|drift|signal|low-quality|perturbation|noise|missing)|"
        r"synthetic\s+(?:data|dataset|benchmark|values|noise)|"
        r"perturbed\s+example\s+datasets?|"
        r"simulation\s+study|numerical\s+simulation|monte\s+carlo\s+simulation|"
        r"in\s+silico\s+data|artificially\s+generated|randomly\s+generated|"
        r"data\s+were\s+simulated|values\s+were\s+simulated|"
        r"toy\s+dataset|dummy\s+data|mock\s+data|placeholder\s+data)\b",
        re.I,
    )),
    ("rng_code_explicit", "hard", re.compile(
        r"(\bnp\.random\b|\bdefault_rng\b|\bset\.seed\s*\(|\brng\s*\(\s*['\"]?default|\brandn\s*\(|\brnorm\s*\("
        r"|\bmt19937\b|\bpcg64\b|\bpseudorandom\b|\brandom\s+seed\b|\bseed\s*=\s*\d+\b)",
        re.I,
    )),
    ("noise_imputation_jitter", "hard", re.compile(
        r"\b(gaussian\s+noise|white\s+noise|added\s+noise|noise\s+injection|jittered|random\s+jitter|"
        r"multiple\s+imputation|imputed\s+values|data\s+augmentation|surrogate\s+data)\b",
        re.I,
    )),
    ("simulation_general", "context", re.compile(
        r"\b(simulat(?:ed|ion|ing)|synthetic|monte\s+carlo|bootstrap(?:ping|ped)?|"
        r"imput(?:ed|ation)|jitter(?:ing)?|permutation\s+test|stochastic\s+model|"
        r"random\s+noise|random\s+number|tutorial|example\s+data|test\s+data|demo\s+data)\b",
        re.I,
    )),
]

META_DISCLOSURE_RE = re.compile(
    r"\b(simulat(?:ed|ion|ing)|synthetic|monte\s+carlo|bootstrap|imput(?:ed|ation)|jitter|"
    r"dummy|mock|toy|placeholder|tutorial|demo|test_?data|example_?data|benchmark|"
    r"random|randn|rnorm|seed\d*|noise|surrogate|in[_\s]silico|augmentation)\b",
    re.I,
)


def find_snippets(text: str, pattern: re.Pattern[str], radius: int = 200, max_hits: int = 8) -> list[dict[str, str]]:
    if not text:
        return []
    out: list[dict[str, str]] = []
    for m in pattern.finditer(text):
        start = max(0, m.start() - radius)
        end = min(len(text), m.end() + radius)
        out.append({
            "match": m.group(0),
            "snippet": text[start:end].strip(),
        })
        if len(out) >= max_hits:
            break
    return out


def screen_disclosures(
    *,
    paper_title: str,
    abstract: str,
    dataset_title: str,
    dataset_desc: str,
    file_sheet_col_text: str,
    captions: str,
    methods: str,
    full_text: str,
    fulltext_retrieved: bool,
) -> dict[str, Any]:
    hard_matches: list[dict[str, Any]] = []
    context_matches: list[dict[str, Any]] = []

    # 1. Metadata / file / sheet / column / dataset description / title / abstract / captions
    direct_surfaces = [
        ("file_sheet_col", file_sheet_col_text),
        ("dataset_title", dataset_title),
        ("dataset_description", dataset_desc),
        ("paper_title", paper_title),
        ("abstract", abstract),
        ("captions", captions),
    ]
    for surface, text in direct_surfaces:
        if not text:
            continue
        if surface in ("file_sheet_col", "dataset_title"):
            norm_text = re.sub(r"[_\-./]+", " ", text)
            for sn in find_snippets(norm_text, META_DISCLOSURE_RE, radius=120, max_hits=5):
                hard_matches.append({"surface": surface, "category": "direct_metadata", **sn})
        else:
            for cat, severity, pat in DISCLOSURE_PATTERNS:
                snips = find_snippets(text, pat, radius=200, max_hits=5)
                for sn in snips:
                    entry = {"surface": surface, "category": cat, **sn}
                    if severity == "hard" or surface in ("paper_title", "dataset_description"):
                        hard_matches.append(entry)
                    else:
                        context_matches.append(entry)

    # 2. Methods & Full Text
    for surface, text in (("methods", methods), ("full_text", full_text)):
        if not text:
            continue
        for cat, severity, pat in DISCLOSURE_PATTERNS:
            snips = find_snippets(text, pat, radius=220, max_hits=6)
            for sn in snips:
                entry = {"surface": surface, "category": cat, **sn}
                if severity == "hard":
                    # Explicit simulated/synthetic data or RNG seed in Methods is a strong disclosure signal
                    if surface == "methods" or cat in ("simulation_explicit", "rng_code_explicit"):
                        hard_matches.append(entry)
                    else:
                        context_matches.append(entry)
                else:
                    context_matches.append(entry)

    # Deduplicate snippets
    def dedup(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        seen: set[tuple[str, str]] = set()
        out = []
        for it in items:
            key = (it["surface"], it["snippet"][:120])
            if key not in seen:
                seen.add(key)
                out.append(it)
        return out

    hard_matches = dedup(hard_matches)
    context_matches = dedup(context_matches)

    if hard_matches:
        verdict = "excluded_disclosed_simulation"
    elif not fulltext_retrieved:
        verdict = "needs_manual_fulltext_review"
    elif context_matches:
        verdict = "needs_disclosure_context_review"
    else:
        verdict = "candidate_net_new_undisclosed"

    return {
        "verdict": verdict,
        "hard_disclosure_count": len(hard_matches),
        "context_disclosure_count": len(context_matches),
        "hard_matches": hard_matches[:15],
        "context_matches": context_matches[:15],
    }


# ---------------------------------------------------------------------------
# Statistical Gate Verification & Hit Field Normalization
# ---------------------------------------------------------------------------

def normalize_hit(raw: dict[str, Any]) -> dict[str, Any]:
    """Normalize field names from scanner_gpu.py / harvester.py into one canonical dict."""
    meta = raw.get("meta") if isinstance(raw.get("meta"), dict) else {}
    get = lambda *keys, default=None: next(
        (v for src in (raw, meta) for k in keys if (v := src.get(k)) is not None),
        default,
    )

    doi = normalize_doi(get("doi", "paper_doi", "journal_doi", "paper_link"))
    pmcid = normalize_pmcid(get("pmcid", "pmc_id", "source_url", "source_data_url", "source_data_link", "paper_url"))
    paper_url = get("paper_url", "paper_link") or (f"https://doi.org/{doi}" if doi else None)
    source_data_url = get("source_url", "source_data_url", "source_data_link", "download_url", "file_url", "url")
    title = get("title", "paper_title", "dataset_title") or ""
    source_axis = get("campaign_source", "source", "corpus_source", "axis") or "unknown"

    n_points = int(get("n_points", "n", "length", default=0) or 0)
    n_exact = get("n_exact_rounded", "exact_matches", "n_exact")
    n_exact_int = int(n_exact) if n_exact is not None else None
    n_1ulp = get("n_within_1ulp")
    n_1ulp_int = int(n_1ulp) if n_1ulp is not None else n_exact_int
    pearson_r = float(get("pearson_r", "r", "corr", default=0.0) or 0.0)
    p_adj = get("p_adj", "p_adjusted", "bonferroni_p")
    p_adj_f = float(p_adj) if p_adj is not None else None
    p_raw = get("p_raw", "p_value")
    p_raw_f = float(p_raw) if p_raw is not None else None
    log10_p_adj = get("log10_p_adj")
    log10_p_adj_f = float(log10_p_adj) if log10_p_adj is not None else (math.log10(p_adj_f) if (p_adj_f is not None and p_adj_f > 0) else None)
    log10_p_raw = get("log10_p_raw")
    log10_p_raw_f = float(log10_p_raw) if log10_p_raw is not None else (math.log10(p_raw_f) if (p_raw_f is not None and p_raw_f > 0) else None)

    joined_urls = f"{paper_url or ''} {source_data_url or ''} {doi or ''}"
    fig_m = FIGSHARE_ID_RE.search(joined_urls)
    dv_m = DATAVERSE_PID_RE.search(joined_urls)
    arx_m = ARXIV_ID_RE.search(joined_urls)
    dataverse_pid = (
        dv_m.group(1)
        if dv_m
        else (f"doi:{doi}" if doi and doi.startswith("10.7910/dvn/") else None)
    )

    return {
        "series_id": get("series_id", "id"),
        "source_axis": source_axis,
        "campaign_stage": get("campaign_stage", "stage") or "unknown",
        "doi": doi,
        "pmcid": pmcid,
        "zenodo_id": get("zenodo_id") or (next(iter(extract_zenodo_ids(joined_urls)), None)),
        "figshare_id": get("figshare_id") or (fig_m.group(1) if fig_m else None),
        "dataverse_pid": dataverse_pid,
        "arxiv_id": arx_m.group(1) if arx_m else None,
        "dryad_doi": get("dryad_doi") or (doi if doi and doi.startswith("10.5061/dryad.") else None),
        "paper_url": paper_url,
        "source_data_url": source_data_url,
        "title": title,
        "filename": get("filename", "file_name", "file") or "",
        "sheet": get("sheet", "sheet_name") or "",
        "orientation": get("orientation") or "column",
        "column": get("column", "col", "column_name") or "",
        "column_b": get("column_b", "col_b") or "",
        "row_start": get("row_start", default=0),
        "row_end": get("row_end"),
        "subsegment": get("subsegment"),
        "clipped_dropped": int(get("clipped_dropped", default=0) or 0),
        "n_inliers": get("n_inliers"),
        "exact_length_torch": bool(get("exact_length_torch", default=False)),
        "hp_filter": get("hp_filter"),
        "equivalent_engines": get("equivalent_engines") or [],
        "generator": get("engine", "generator", "prng") or "unknown",
        "seed": get("seed"),
        "offset": int(get("offset", default=0) or 0),
        "transform": get("transform", "mode", default="raw") or "raw",
        "a": float(get("a", "scale", "slope", default=1.0) or 1.0),
        "b": float(get("b", "shift", "intercept", default=0.0) or 0.0),
        "decimals": int(get("decimals", "precision", default=4) or 4),
        "n_points": n_points,
        "n_unique": get("n_unique"),
        "n_exact_rounded": n_exact_int,
        "n_within_1ulp": n_1ulp_int,
        "exact_match_ratio": round(n_1ulp_int / n_points, 4) if (n_1ulp_int is not None and n_points > 0) else None,
        "pearson_r": pearson_r,
        "max_abs_err": get("max_abs_err", "max_err"),
        "rms_err": get("rms_err"),
        "p_raw": p_raw_f,
        "p_adj": p_adj_f,
        "log10_p_raw": log10_p_raw_f,
        "log10_p_adj": log10_p_adj_f,
        "n_trials": get("n_trials", "effective_trials"),
        "reproducible_snippet": get("reproducible_snippet", "recipe", default=""),
        "sample_values": get("sample_values", "values_preview", "values") or [],
        "raw_record": raw,
    }


def passes_statistical_gate(hit: dict[str, Any]) -> tuple[bool, str]:
    n = hit["n_points"]
    r = abs(hit["pearson_r"])
    p_adj = hit["p_adj"]
    log10_p_adj = hit.get("log10_p_adj")
    transform = str(hit["transform"]).lower()
    exact_ratio = hit["exact_match_ratio"]
    n_unique = hit.get("n_unique")

    if n < 12:
        return False, f"n_points={n} < 12"
    if n_unique is not None and int(n_unique) < 8:
        return False, f"n_unique={n_unique} < 8"
    if p_adj is None and log10_p_adj is None:
        return False, "missing_p_adj"

    if transform == "curve_noise":
        if n < 40:
            return False, f"curve_noise_n={n} < 40"
        if r < 0.98:
            return False, f"curve_noise_|r|={r:.6f} < 0.98"
        if log10_p_adj is not None:
            if log10_p_adj >= -15.0:
                return False, f"curve_noise_log10_p_adj={log10_p_adj:.2f} >= -15"
        elif p_adj >= 1e-15:
            return False, f"curve_noise_p_adj={p_adj:.3e} >= 1e-15"
        return True, "ok_curve_noise"

    if log10_p_adj is not None:
        if log10_p_adj >= -12.0:
            return False, f"log10_p_adj={log10_p_adj:.2f} >= -12"
    elif p_adj >= 1e-12:
        return False, f"p_adj={p_adj:.3e} >= 1e-12"
    if r < 0.999:
        return False, f"|r|={r:.6f} < 0.999"
    if exact_ratio is not None and exact_ratio < 0.90:
        return False, f"within_1ulp_ratio={exact_ratio:.3f} < 0.90"
    return True, "ok"


# ---------------------------------------------------------------------------
# Standalone 1-Command Reproducible Recipe Script Generator
# ---------------------------------------------------------------------------

RECIPE_TEMPLATE = '''#!/usr/bin/env python3
"""Independent 1-command reproducibility check for PRNG sequence match.

Neutral scientific record (mathematical match & disclosure audit only; no claims of intent):
- Candidate slug : {slug}
- Primary DOI    : {doi}
- PMCID          : {pmcid}
- Journal / Year : {journal} ({year})
- Title          : {title}
- Source data URL: {source_data_url}
- File / Sheet   : {filename} | sheet={sheet!r} | column={column!r} (col_b={column_b!r})
- PRNG recipe    : generator={generator}, seed={seed}, offset={offset}, transform={transform}
- Affine fit     : y ~= ({a:.12g}) * z[{offset}:{offset_end}] + ({b:.12g})  [decimals={decimals}]
- Scanner stats  : N={n_points}, |r|={abs_r:.8f}, exact_rounded={n_exact_rounded}/{n_points}, p_adj={p_adj_str}
- Triage status  : {verdict} (fulltext_retrieved={fulltext_retrieved})

Usage:
  python3 recipes/{slug}.py
  python3 recipes/{slug}.py --local-file /path/to/downloaded_source_file
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import sys
import tempfile
import urllib.request
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

SPEC = json.loads(r"""{spec_json}""")


def download_source(url: str, cache_dir: Path) -> tuple[Path, str]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    fname = SPEC.get("filename") or url.split("?")[0].rstrip("/").split("/")[-1] or "source_data"
    dest = cache_dir / fname
    if not dest.exists() or dest.stat().st_size == 0:
        req = urllib.request.Request(
            url,
            headers={{"User-Agent": "prng-forensics-repro/1.0"}},
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            dest.write_bytes(resp.read())
    digest = hashlib.sha256(dest.read_bytes()).hexdigest()
    return dest, digest


def extract_series_from_file(path: Path) -> np.ndarray:
    """Extract target series (column or row, with optional replicate_diff & subsegment) from primary file."""
    sheet = SPEC.get("sheet", "")
    column = SPEC.get("column", "")
    orientation = str(SPEC.get("orientation") or "column").lower()
    transform = str(SPEC.get("transform") or "raw").lower()
    sample = SPEC.get("sample_values") or []

    # Primary path: use src.scanner_gpu.extract_spreadsheet to reproduce exact row/column/block extraction
    try:
        from src.scanner_gpu import extract_spreadsheet
        recs = extract_spreadsheet(path)
        if transform == "replicate_diff" and SPEC.get("column_b"):
            rec_a = next((r for r in recs if r.metadata.get("sheet") == sheet and r.metadata.get("column") == column), None)
            rec_b = next((r for r in recs if r.metadata.get("sheet") == sheet and r.metadata.get("column") == SPEC["column_b"]), None)
            if rec_a is not None and rec_b is not None:
                m = min(rec_a.values.size, rec_b.values.size)
                return (rec_a.values[:m] - rec_b.values[:m]).astype(np.float64)
        # Match by sheet + column + orientation, or best prefix match against sample_values
        for r in recs:
            if (not sheet or r.metadata.get("sheet") == sheet) and r.metadata.get("column") == column:
                return r.values.astype(np.float64)
        if sample:
            s_arr = np.asarray(sample, dtype=np.float64)
            for r in recs:
                if r.values.size >= s_arr.size and np.allclose(r.values[: s_arr.size], s_arr, rtol=1e-6, atol=1e-6):
                    return r.values.astype(np.float64)
    except Exception:
        pass

    # Fallback direct extractor (column or row) for xlsx / csv / tsv
    ext = path.suffix.lower()
    if ext in (".xlsx", ".xlsm"):
        import openpyxl
        wb = openpyxl.load_workbook(path, data_only=True, read_only=True)
        ws = wb[sheet] if sheet and sheet in wb.sheetnames else wb.active
        rows = [list(r) for r in ws.iter_rows(values_only=True)]
        wb.close()
    else:
        raw_text = path.read_text(encoding="utf-8", errors="replace")
        delim = "\\t" if ext == ".tsv" else ("," if "," in raw_text[:4096] else None)
        rows = list(csv.reader(io.StringIO(raw_text), delimiter=delim)) if delim else [ln.split() for ln in raw_text.splitlines() if ln.strip()]

    if orientation == "row":
        r_idx = int(SPEC.get("row_start") or 0)
        row = rows[r_idx] if r_idx < len(rows) else []
        vals = []
        for cell in row:
            try:
                v = float(cell)
                if math.isfinite(v):
                    vals.append(v)
            except (TypeError, ValueError):
                pass
        return np.asarray(vals, dtype=np.float64)

    col_idx = None
    start_row = 0
    if column.startswith("col_") and column[4:].isdigit():
        col_idx = int(column[4:])
    else:
        for r_i, row in enumerate(rows[:20]):
            for c_i, cell in enumerate(row):
                if cell is not None and str(cell).strip() == column.strip():
                    col_idx = c_i
                    start_row = r_i + 1
                    break
            if col_idx is not None:
                break
    if col_idx is None:
        col_idx = 0
    vals = []
    for row in rows[start_row:]:
        if col_idx < len(row) and row[col_idx] is not None:
            try:
                v = float(row[col_idx])
                if math.isfinite(v):
                    vals.append(v)
            except (TypeError, ValueError):
                pass
    return np.asarray(vals, dtype=np.float64)


def generate_stream(generator: str, seed: int, length: int, exact_length_torch: bool = False) -> np.ndarray:
    """Reproduce exact PRNG stream using src.generators (or native library fallback)."""
    if exact_length_torch and generator in ("torch_cpu_randn", "torch_cpu_randn_f64"):
        import torch
        dt = torch.float64 if generator.endswith("_f64") else torch.float32
        g = torch.Generator(device="cpu").manual_seed(seed)
        return torch.randn(length, generator=g, dtype=dt).numpy().astype(np.float64)
    try:
        from src import generators as gen_mod
        if hasattr(gen_mod, "generate_stream"):
            return np.asarray(gen_mod.generate_stream(generator, seed, length), dtype=np.float64)
    except Exception:
        pass

    if generator == "numpy_mt19937_randn":
        return np.random.RandomState(seed).randn(length)
    if generator == "numpy_mt19937_rand":
        return np.random.RandomState(seed).rand(length)
    if generator == "numpy_pcg64_normal":
        return np.random.default_rng(seed).standard_normal(length)
    if generator == "numpy_pcg64_uniform":
        return np.random.default_rng(seed).random(length)
    if generator == "python_random_gauss":
        import random
        rng = random.Random(seed)
        return np.array([rng.gauss(0.0, 1.0) for _ in range(length)], dtype=np.float64)
    if generator == "python_random_random":
        import random
        rng = random.Random(seed)
        return np.array([rng.random() for _ in range(length)], dtype=np.float64)
    if generator in ("torch_cpu_randn", "torch_cpu_rand", "torch_cpu_randn_f64"):
        import torch
        dt = torch.float64 if generator.endswith("_f64") else torch.float32
        g = torch.Generator(device="cpu").manual_seed(seed)
        t = torch.randn(length, generator=g, dtype=dt) if "randn" in generator else torch.rand(length, generator=g, dtype=dt)
        return t.numpy().astype(np.float64)
    raise RuntimeError(f"Generator {{generator!r}} requires src/generators.py")


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify PRNG match against primary source data.")
    parser.add_argument("--local-file", type=Path, default=None, help="Use a pre-downloaded local source file")
    parser.add_argument("--cache-dir", type=Path, default=Path(tempfile.gettempdir()) / "prng_verify_{slug}")
    args = parser.parse_args()

    if args.local_file is not None:
        src_path = args.local_file
        sha = hashlib.sha256(src_path.read_bytes()).hexdigest()
    else:
        url = SPEC.get("source_data_url")
        if not url:
            raise RuntimeError("No source_data_url recorded; pass --local-file")
        src_path, sha = download_source(url, args.cache_dir)

    y = extract_series_from_file(src_path)
    transform = str(SPEC.get("transform") or "raw").lower()
    subseg = SPEC.get("subsegment")
    if isinstance(subseg, list) and len(subseg) == 2:
        y = y[int(subseg[0]) : int(subseg[1])]
    n = int(SPEC["n_points"])
    if len(y) > n:
        y = y[:n]

    offset = int(SPEC["offset"])
    exact_torch = bool(SPEC.get("exact_length_torch", False))
    if exact_torch and offset == 0:
        z = generate_stream(SPEC["generator"], int(SPEC["seed"]), len(y), exact_length_torch=True)
    else:
        z_full = generate_stream(SPEC["generator"], int(SPEC["seed"]), offset + len(y) + 64)
        z = z_full[offset : offset + len(y)]

    if transform == "sorted":
        y_cmp = np.sort(y)
        z_cmp = np.sort(z)
        if np.corrcoef(y_cmp, z_cmp)[0, 1] < np.corrcoef(y_cmp, z_cmp[::-1])[0, 1]:
            z_cmp = z_cmp[::-1]
    elif transform == "curve_noise":
        if SPEC.get("hp_filter") == "savgol_11_3":
            from scipy.signal import savgol_filter
            y_cmp = (y - savgol_filter(y, window_length=11, polyorder=3))[5:-5]
            z_cmp = (z - savgol_filter(z, window_length=11, polyorder=3))[5:-5]
        else:
            y_cmp = np.diff(y, n=2)
            z_cmp = np.diff(z, n=2)
    else:
        y_cmp = y
        z_cmp = z

    r_full = float(np.corrcoef(y_cmp, z_cmp)[0, 1])
    # Refit exact OLS affine parameters y_cmp ~= a * z_cmp + b (supporting up to 10% clipped boundary points)
    a_fit, b_fit = np.polyfit(z_cmp, y_cmp, 1)
    k_clip = int(SPEC.get("clipped_dropped") or 0)
    inliers = np.arange(len(y_cmp))
    if k_clip > 0 and len(y_cmp) >= 15 and k_clip <= int(0.10 * len(y_cmp)):
        for _ in range(2):
            res_tmp = np.abs(y_cmp - (a_fit * z_cmp + b_fit))
            inliers = np.sort(np.argsort(res_tmp)[: len(y_cmp) - k_clip])
            a_fit, b_fit = np.polyfit(z_cmp[inliers], y_cmp[inliers], 1)

    r = float(np.corrcoef(y_cmp[inliers], z_cmp[inliers])[0, 1])
    pred = a_fit * z_cmp + b_fit
    abs_err = np.abs(y_cmp - pred)
    inlier_err = abs_err[inliers]
    d = int(SPEC.get("decimals", 4))
    tol = 1.0 * (10.0 ** (-d))
    half_ulp = 0.5001 * (10.0 ** (-d))
    n_within_half_ulp = int(np.sum(inlier_err <= half_ulp))
    n_within_1ulp = int(np.sum(inlier_err <= tol))

    print(f"Source file : {{src_path}} (sha256={{sha[:16]}}...)")
    print(f"Recipe      : {{SPEC['generator']}}(seed={{SPEC['seed']}})[{{offset}}:{{offset + len(y)}}] transform={{transform}}")
    print(f"Affine fit  : y ~= {{a_fit:.10g}} * z + {{b_fit:.10g}}  (decimals={{d}}, clipped_dropped={{k_clip}})")
    print(f"Metrics     : N={{len(y_cmp)}} inliers={{len(inliers)}} |r_full|={{abs(r_full):.8f}} |r_inliers|={{abs(r):.8f}} "
          f"inlier_max_err={{float(inlier_err.max()):.3e}} exact_half_ulp={{n_within_half_ulp}}/{{len(y_cmp)}} within_1ulp={{n_within_1ulp}}/{{len(y_cmp)}}")
    print("First 8 points (published vs reconstructed vs abs_err):")
    for i in range(min(8, len(y_cmp))):
        print(f"  [{{i:3d}}] pub={{y_cmp[i]: .8f}}  rec={{pred[i]: .8f}}  err={{abs_err[i]:.3e}}")

    min_r = 0.98 if transform == "curve_noise" else 0.999
    passed = abs(r) >= min_r and (transform == "curve_noise" or (n_within_1ulp / max(1, len(y_cmp))) >= 0.90)
    print("VERDICT:", "PASS" if passed else "FAIL")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
'''


def write_recipe_script(candidate: dict[str, Any], recipes_dir: Path = RECIPES_DIR) -> Path:
    recipes_dir.mkdir(parents=True, exist_ok=True)
    primary_hit = candidate["hits"][0]
    slug = candidate["slug"]
    recipe_path = recipes_dir / f"{slug}.py"

    spec = {
        "slug": slug,
        "doi": candidate.get("doi"),
        "pmcid": candidate.get("pmcid"),
        "source_data_url": primary_hit.get("source_data_url"),
        "filename": primary_hit.get("filename"),
        "sheet": primary_hit.get("sheet"),
        "orientation": primary_hit.get("orientation"),
        "column": primary_hit.get("column"),
        "column_b": primary_hit.get("column_b"),
        "row_start": primary_hit.get("row_start", 0),
        "subsegment": primary_hit.get("subsegment"),
        "clipped_dropped": primary_hit.get("clipped_dropped", 0),
        "exact_length_torch": primary_hit.get("exact_length_torch", False),
        "hp_filter": primary_hit.get("hp_filter"),
        "sample_values": primary_hit.get("sample_values") or [],
        "generator": primary_hit.get("generator"),
        "seed": primary_hit.get("seed"),
        "offset": primary_hit.get("offset"),
        "transform": primary_hit.get("transform"),
        "a": primary_hit.get("a"),
        "b": primary_hit.get("b"),
        "decimals": primary_hit.get("decimals"),
        "n_points": primary_hit.get("n_points"),
    }
    content = RECIPE_TEMPLATE.format(
        slug=slug,
        doi=candidate.get("doi") or "N/A",
        pmcid=candidate.get("pmcid") or "N/A",
        journal=candidate.get("journal") or "Unknown",
        year=candidate.get("year") or "Unknown",
        title=(candidate.get("title") or "Untitled").replace('"""', "'''"),
        source_data_url=primary_hit.get("source_data_url") or "N/A",
        filename=primary_hit.get("filename") or "",
        sheet=primary_hit.get("sheet") or "",
        column=primary_hit.get("column") or "",
        column_b=primary_hit.get("column_b") or "",
        generator=primary_hit.get("generator"),
        seed=primary_hit.get("seed"),
        offset=primary_hit.get("offset"),
        offset_end=int(primary_hit.get("offset") or 0) + int(primary_hit.get("n_points") or 0),
        transform=primary_hit.get("transform"),
        a=float(primary_hit.get("a") or 1.0),
        b=float(primary_hit.get("b") or 0.0),
        decimals=int(primary_hit.get("decimals") or 4),
        n_points=int(primary_hit.get("n_points") or 0),
        abs_r=abs(float(primary_hit.get("pearson_r") or 0.0)),
        n_exact_rounded=primary_hit.get("n_exact_rounded"),
        p_adj_str=f"{primary_hit['p_adj']:.3e}" if primary_hit.get("p_adj") is not None else "N/A",
        verdict=candidate.get("verdict"),
        fulltext_retrieved=candidate.get("fulltext_retrieved"),
        spec_json=json.dumps(spec, indent=2),
    )
    recipe_path.write_text(content, encoding="utf-8")
    recipe_path.chmod(0o755)
    return recipe_path


# ---------------------------------------------------------------------------
# Main Triage Orchestrator
# ---------------------------------------------------------------------------

def run_triage(
    raw_hits_path: Path,
    *,
    blindspots_path: Path = DEFAULT_BLINDSPOTS,
    blacklight_csv_path: Path = DEFAULT_BLACKLIGHT_CSV,
    out_candidates_path: Path = RESULTS_DIR / "triage_candidates.json",
    out_summary_path: Path = RESULTS_DIR / "triage_summary.json",
    recipes_dir: Path = RECIPES_DIR,
    offline: bool = False,
) -> dict[str, Any]:
    bl = BlacklightIndex()
    bl.load_csv(blacklight_csv_path)
    bl.load_blindspots_json(blindspots_path)

    fetcher = CachedFetcher(offline=offline)

    raw_records: list[dict[str, Any]] = []
    if raw_hits_path.exists():
        for line in raw_hits_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                raw_records.append(json.loads(line))
            except json.JSONDecodeError:
                continue

    # Group normalized hits by canonical paper/dataset key
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    stat_rejected: list[dict[str, Any]] = []
    bl_rejected_pre: list[dict[str, Any]] = []

    for rec in raw_records:
        hit = normalize_hit(rec)
        ok_stat, stat_reason = passes_statistical_gate(hit)
        if not ok_stat:
            stat_rejected.append({"hit": hit, "reason": stat_reason})
            continue
        overlap = bl.check_overlap(
            doi=hit["doi"],
            pmcid=hit["pmcid"],
            paper_url=hit["paper_url"],
            source_data_url=hit["source_data_url"],
            title=hit["title"],
        )
        if overlap:
            bl_rejected_pre.append({"hit": hit, "overlap_reason": overlap})
            continue

        group_key = (
            hit["doi"]
            or hit["pmcid"]
            or (f"zenodo:{hit['zenodo_id']}" if hit["zenodo_id"] else None)
            or hit["source_data_url"]
            or hit["paper_url"]
            or hit["filename"]
            or f"hit_{len(grouped)}"
        )
        grouped[group_key].append(hit)

    candidates: list[dict[str, Any]] = []
    excluded: list[dict[str, Any]] = []
    verdict_counts: dict[str, int] = defaultdict(int)
    verdict_counts["excluded_statistical_gate"] = len(stat_rejected)
    verdict_counts["excluded_blacklight_overlap"] = len(bl_rejected_pre)

    for group_key, hits in grouped.items():
        # Sort hits inside the same paper by strongest statistical evidence (lowest p_adj, largest N)
        hits.sort(key=lambda h: (h["p_adj"] if h["p_adj"] is not None else 1.0, -h["n_points"]))
        top = hits[0]

        doi = top["doi"]
        pmcid = top["pmcid"]
        paper_url = top["paper_url"]
        source_data_url = top["source_data_url"]
        dataset_title = ""
        dataset_desc = ""
        related_journal_dois: list[str] = []

        # 1. Repository metadata lookup (Zenodo / Dataverse / Dryad / Figshare / arXiv)
        repo_meta: dict[str, Any] = {}
        if top["zenodo_id"]:
            repo_meta = fetch_zenodo_meta(fetcher, str(top["zenodo_id"]))
        elif top["dataverse_pid"]:
            repo_meta = fetch_dataverse_meta(fetcher, str(top["dataverse_pid"]))
        elif top["dryad_doi"]:
            repo_meta = fetch_dryad_meta(fetcher, str(top["dryad_doi"]))
        elif top["figshare_id"]:
            repo_meta = fetch_figshare_meta(fetcher, str(top["figshare_id"]))
        elif top["arxiv_id"]:
            repo_meta = fetch_arxiv_meta(fetcher, str(top["arxiv_id"]))

        if repo_meta.get("ok"):
            dataset_title = repo_meta.get("title") or ""
            dataset_desc = repo_meta.get("description") or ""
            related_journal_dois = list(repo_meta.get("related_journal_dois") or [])
            if not doi and related_journal_dois:
                doi = related_journal_dois[0]
            elif doi and doi.startswith(("10.5281/zenodo.", "10.7910/dvn/", "10.5061/dryad.", "10.6084/", "10.48550/")) and related_journal_dois:
                doi = related_journal_dois[0]

        # 2. Crossref lookup on canonical journal DOI (if available)
        cr = fetch_crossref(fetcher, doi) if doi else {"ok": False, "notices": [], "has_retraction_or_notice": False}
        title = (cr.get("title") if cr.get("ok") else "") or top["title"] or dataset_title
        journal = (cr.get("journal") if cr.get("ok") else "") or ""
        year = cr.get("year") if cr.get("ok") else None

        # 3. Secondary Blacklight overlap check AFTER resolving linked journal DOI + title
        overlap_post = bl.check_overlap(
            doi=doi,
            pmcid=pmcid,
            paper_url=paper_url,
            source_data_url=source_data_url,
            title=title,
            extra_dois=related_journal_dois,
        )
        if overlap_post:
            verdict_counts["excluded_blacklight_overlap"] += 1
            excluded.append({
                "group_key": group_key,
                "doi": doi,
                "pmcid": pmcid,
                "title": title,
                "verdict": "excluded_blacklight_overlap",
                "reason": overlap_post,
                "n_matching_series": len(hits),
            })
            continue

        # 4. Primary full-text fetch (EuropePMC / NCBI PMC / PLOS / OA links)
        ft = fetch_fulltext(
            fetcher,
            doi=doi,
            pmcid=pmcid,
            crossref_oa_links=cr.get("oa_links") if cr.get("ok") else [],
        )
        if ft.get("pmcid") and not pmcid:
            pmcid = ft["pmcid"]
            # Re-check PMCID overlap once resolved via EuropePMC!
            overlap_pmc = bl.check_overlap(pmcid=pmcid)
            if overlap_pmc:
                verdict_counts["excluded_blacklight_overlap"] += 1
                excluded.append({
                    "group_key": group_key,
                    "doi": doi,
                    "pmcid": pmcid,
                    "title": title,
                    "verdict": "excluded_blacklight_overlap",
                    "reason": overlap_pmc,
                    "n_matching_series": len(hits),
                })
                continue

        # 5. Retraction / editorial notice check
        all_notices = list(cr.get("notices") or []) + list(ft.get("epmc_notices") or [])
        if all_notices:
            verdict_counts["excluded_retracted_or_noticed"] += 1
            excluded.append({
                "group_key": group_key,
                "doi": doi,
                "pmcid": pmcid,
                "title": title,
                "journal": journal,
                "year": year,
                "verdict": "excluded_retracted_or_noticed",
                "notices": all_notices,
                "n_matching_series": len(hits),
            })
            continue

        # 6. Disclosure screening across paper + dataset + filenames + captions + methods
        file_sheet_col_text = " | ".join(
            filter(None, {f"{h['filename']} {h['sheet']} {h['column']} {h['column_b']}" for h in hits})
        )
        abstract = (ft.get("abstract") or "") or (cr.get("abstract") if cr.get("ok") else "")
        disclosure = screen_disclosures(
            paper_title=title,
            abstract=abstract,
            dataset_title=dataset_title,
            dataset_desc=dataset_desc,
            file_sheet_col_text=file_sheet_col_text,
            captions=ft.get("captions") or "",
            methods=ft.get("methods") or "",
            full_text=ft.get("full_text") or "",
            fulltext_retrieved=bool(ft.get("ok")),
        )
        verdict = disclosure["verdict"]
        verdict_counts[verdict] += 1

        slug_seed = doi or pmcid or (f"zenodo_{top['zenodo_id']}" if top["zenodo_id"] else group_key)
        slug = make_slug(slug_seed)

        entry: dict[str, Any] = {
            "slug": slug,
            "group_key": group_key,
            "verdict": verdict,
            "source_axis": top["source_axis"],
            "doi": doi,
            "pmcid": pmcid,
            "zenodo_id": top["zenodo_id"],
            "paper_url": paper_url or (f"https://doi.org/{doi}" if doi else None),
            "source_data_url": source_data_url,
            "title": title,
            "journal": journal,
            "year": year,
            "citation_count": cr.get("citation_count") if cr.get("ok") else None,
            "blacklight_overlap": False,
            "retraction_notices": all_notices,
            "fulltext_retrieved": bool(ft.get("ok")),
            "fulltext_source": ft.get("source"),
            "fulltext_chars": len(ft.get("full_text") or ""),
            "disclosure_screen": disclosure,
            "n_matching_series": len(hits),
            "hits": [
                {k: v for k, v in h.items() if k != "raw_record"}
                for h in hits
            ],
        }

        if verdict == "excluded_disclosed_simulation":
            excluded.append(entry)
        else:
            recipe_path = write_recipe_script(entry, recipes_dir=recipes_dir)
            entry["recipe_path"] = _display_path(recipe_path)
            candidates.append(entry)

    # Sort surviving candidates: clean undisclosed first, then context review, then manual fulltext; strongest p_adj first
    order = {
        "candidate_net_new_undisclosed": 0,
        "needs_disclosure_context_review": 1,
        "needs_manual_fulltext_review": 2,
    }
    candidates.sort(
        key=lambda c: (
            order.get(c["verdict"], 9),
            c["hits"][0]["p_adj"] if c["hits"][0].get("p_adj") is not None else 1.0,
            -c["hits"][0]["n_points"],
        )
    )

    output_payload = {
        "generated_utc": utc_now(),
        "raw_hits_path": _display_path(raw_hits_path),
        "blacklight_index": {
            "sources_loaded": bl.sources_loaded,
            "dois": len(bl.dois),
            "pmcids": len(bl.pmcids),
            "zenodo_ids": len(bl.zenodo_ids),
            "titles": len(bl.titles),
        },
        "counts": {
            "raw_hit_records": len(raw_records),
            "stat_gate_rejected_hits": len(stat_rejected),
            "blacklight_pre_rejected_hits": len(bl_rejected_pre),
            "unique_papers_triaged": len(grouped),
            "surviving_candidates": len(candidates),
            "excluded_after_metadata": len(excluded),
            "by_verdict": dict(verdict_counts),
        },
        "candidates": candidates,
        "excluded": excluded,
    }
    write_json(out_candidates_path, output_payload)

    summary = {
        "generated_utc": output_payload["generated_utc"],
        "counts": output_payload["counts"],
        "surviving_slugs": [
            {
                "slug": c["slug"],
                "verdict": c["verdict"],
                "doi": c["doi"],
                "pmcid": c["pmcid"],
                "journal": c["journal"],
                "year": c["year"],
                "source_axis": c["source_axis"],
                "generator": c["hits"][0]["generator"],
                "seed": c["hits"][0]["seed"],
                "transform": c["hits"][0]["transform"],
                "n_points": c["hits"][0]["n_points"],
                "p_adj": c["hits"][0]["p_adj"],
                "recipe_path": c.get("recipe_path"),
            }
            for c in candidates
        ],
    }
    write_json(out_summary_path, summary)
    return output_payload


def run_self_test() -> int:
    """Offline zero-network self-test covering Blacklight exclusion, stat gates, disclosures, and recipes."""
    import tempfile

    with tempfile.TemporaryDirectory(prefix="prng_triage_test_") as td:
        tdir = Path(td)
        # 1. Verify real Blacklight CSV loading if present
        bl = BlacklightIndex()
        rows = bl.load_csv(DEFAULT_BLACKLIGHT_CSV)
        if DEFAULT_BLACKLIGHT_CSV.exists():
            assert rows >= 500, f"Expected >=500 Blacklight rows, got {rows}"
            assert bl.check_overlap(doi="10.1371/journal.pone.0344573") is not None
            assert bl.check_overlap(doi="https://doi.org/10.1038/s41586-021-03200-3") is not None
            assert bl.check_overlap(pmcid="PMC13166171") is not None
            assert bl.check_overlap(doi="10.1099/acmi.0.001097.v2") is not None  # base DOI version match!
            assert bl.check_overlap(doi="10.9999/totally-novel-paper-2026") is None

        # 2. Verify disclosure screener catches explicit simulation vs clean text
        d_sim = screen_disclosures(
            paper_title="A new clinical assay",
            abstract="We tested our method on real cohorts.",
            dataset_title="Empirical cohort",
            dataset_desc="Measured samples.",
            file_sheet_col_text="data.xlsx Sheet1 simulated_values",
            captions="",
            methods="",
            full_text="Measured patient cohorts.",
            fulltext_retrieved=True,
        )
        assert d_sim["verdict"] == "excluded_disclosed_simulation"

        d_clean = screen_disclosures(
            paper_title="Spectroscopic measurements of catalytic membranes",
            abstract="Membranes were synthesized and measured across 40 trials.",
            dataset_title="Catalytic spectra",
            dataset_desc="Measured absorbance tables.",
            file_sheet_col_text="Table_S1.xlsx Sheet1 Absorbance_Rep3",
            captions="Figure 2. Absorbance spectra measured at 298 K.",
            methods="All samples were measured in triplicate using a UV-Vis spectrophotometer.",
            full_text="All samples were measured in triplicate using a UV-Vis spectrophotometer.",
            fulltext_retrieved=True,
        )
        assert d_clean["verdict"] == "candidate_net_new_undisclosed"

        # 3. Verify end-to-end offline triage + recipe generation
        hits_p = tdir / "raw_hits.jsonl"
        sample_hits = [
            # Should be excluded by Blacklight overlap
            {
                "doi": "10.1371/journal.pone.0344573",
                "source_data_url": "https://zenodo.org/records/17702665/files/data.csv",
                "engine": "numpy_mt19937_randn",
                "seed": 42,
                "offset": 0,
                "transform": "raw",
                "a": 0.25,
                "b": 3.58,
                "decimals": 14,
                "n_points": 15,
                "n_exact_rounded": 15,
                "pearson_r": 1.0,
                "p_adj": 1e-180,
            },
            # Should be excluded by stat gate (p_adj too weak)
            {
                "doi": "10.9999/weak-stat-2026",
                "source_data_url": "https://example.org/weak.csv",
                "engine": "numpy_pcg64_normal",
                "seed": 0,
                "offset": 0,
                "transform": "raw",
                "n_points": 12,
                "n_exact_rounded": 12,
                "pearson_r": 0.9995,
                "p_adj": 1e-8,
            },
            # Should survive offline as needs_manual_fulltext_review and emit valid Python recipe
            {
                "doi": "10.9999/synthetic-test-2026",
                "source_data_url": "https://example.org/table_s2.csv",
                "filename": "table_s2.csv",
                "column": "absorbance",
                "engine": "numpy_pcg64_normal",
                "seed": 1234,
                "offset": 10,
                "transform": "raw",
                "a": 2.5,
                "b": 10.0,
                "decimals": 4,
                "n_points": 30,
                "n_exact_rounded": 30,
                "pearson_r": 0.9999999,
                "p_adj": 1e-80,
                "campaign_source": "zenodo",
            },
        ]
        hits_p.write_text("\n".join(json.dumps(x) for x in sample_hits) + "\n", encoding="utf-8")
        out_cand = tdir / "triage_candidates.json"
        out_sum = tdir / "triage_summary.json"
        rec_dir = tdir / "recipes"
        res = run_triage(
            hits_p,
            out_candidates_path=out_cand,
            out_summary_path=out_sum,
            recipes_dir=rec_dir,
            offline=True,
        )
        assert res["counts"]["surviving_candidates"] == 1
        assert res["counts"]["stat_gate_rejected_hits"] == 1
        if DEFAULT_BLACKLIGHT_CSV.exists():
            assert res["counts"]["blacklight_pre_rejected_hits"] == 1
        rec_file = Path(res["candidates"][0]["recipe_path"])
        assert rec_file.exists()
        # Syntax-check generated recipe script
        compile(rec_file.read_text(encoding="utf-8"), str(rec_file), "exec")

    print(f"SELF_TEST_PASS: triage.py checks passed (Blacklight CSV rows={rows})")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Triage raw PRNG hits and generate reproducible recipes.")
    parser.add_argument("--raw-hits", type=Path, default=RESULTS_DIR / "raw_hits.jsonl")
    parser.add_argument("--blindspots", type=Path, default=DEFAULT_BLINDSPOTS)
    parser.add_argument("--blacklight-csv", type=Path, default=DEFAULT_BLACKLIGHT_CSV)
    parser.add_argument("--out-candidates", type=Path, default=RESULTS_DIR / "triage_candidates.json")
    parser.add_argument("--out-summary", type=Path, default=RESULTS_DIR / "triage_summary.json")
    parser.add_argument("--recipes-dir", type=Path, default=RECIPES_DIR)
    parser.add_argument("--offline", action="store_true", help="Disable network calls (cache/local only)")
    parser.add_argument("--self-test", action="store_true", help="Run offline unit self-test")
    args = parser.parse_args(argv)

    if args.self_test:
        return run_self_test()

    res = run_triage(
        args.raw_hits,
        blindspots_path=args.blindspots,
        blacklight_csv_path=args.blacklight_csv,
        out_candidates_path=args.out_candidates,
        out_summary_path=args.out_summary,
        recipes_dir=args.recipes_dir,
        offline=args.offline,
    )
    print(json.dumps(res["counts"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
