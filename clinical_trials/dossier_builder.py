"""Build compact Stage 1 dossiers with python -m clinical_trials.dossier_builder.

dossier_bytes counts compact UTF-8 JSON, excluding LF. The cap includes LF.
Evidence is verbatim parsed text. Omission counts distinguish missing source data
from budget cuts. A null description can be absent or withheld for space.
An oversized first registry measure or timeframe can have a marked prefix.
The flat Stage 1 fields remain readable by the standalone scorer. For audit,
paper.* rows use sentence/path as quote/locator against sources.paper.
reg indices map the two outcome arrays to sources.reg /outcomesModule.
identity.paper values are candidate XPaths in sources.paper for reconciliation.
identity.reg gives enrollmentInfo, arm labels (or count) and responsible
organization from sources.reg. The cache does not establish sponsor, PI or sites.
signals.current uses the full pre-pack declarations and registry. Evidence IDs
resolve in sources. A null baseline means no admissible history is available.
Hashes cover the cached JATS bytes and extracted study JSON respectively.
"""

import argparse
import hashlib
import json
import re
import sqlite3
import zlib
from contextlib import closing
from itertools import islice
from pathlib import Path
from tempfile import NamedTemporaryFile

from lxml import etree as ET

from .clients import CTGOV, EPMC, _bounds, registration_timing
from .jats_parser import (AMENDMENT, ELSEWHERE, P_VALUE, PRIMARY, REPORTED, ROLE_SECTIONS, SPLIT,
                          TIME, _article_title, _blocks, _context, _normalize, is_secondary_report)
from .store import DEFAULT_DB
from .vllm_prescreen import (_compare, _signals, background_context, declaration_role,
                             declarations, describes_window)

MAX_BYTES = 6144
AUDIT_LINE_BYTES = 6000  # Stage 2 requires a payload strictly below 6,000 bytes.
OUTCOMES = ("primaryOutcomes", "secondaryOutcomes")
SECTIONS = ("abstract", "methods", "outcomes", "results", "disclosures")
DISCLOSURE = re.compile(r"disclosur|amendment|conflicts? of interest|competing interests?|"
                        r"protocol deviations?|changes? to (?:the )?protocol", re.I)


def encode(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()


def _registry_subreport(sections, primary):
    """Check explicit report scope against the full, unpacked registry measures."""
    measures = [_normalize(row.get("measure") or "").casefold() for row in primary]
    if not measures or not all(measures):
        return False
    prose = "\n".join(_normalize(sections[key]) for key in ROLE_SECTIONS)
    # Authors may name the deferred endpoint family without calling it primary.
    # Require that family to identify every registered primary measure.
    for match in re.finditer(r"\b(\w+) (?:end[ -]?points?|outcomes?) (?:and results )?"
                             rf"will be {REPORTED} {ELSEWHERE}", prose, re.I):
        family = match[1].casefold()
        if family != "secondary" and all(m.startswith(family + " ") for m in measures):
            return True
    # A feasibility trial can itself have feasibility as a primary measure.
    return (bool(re.search(r"\b(?:purpose|aim|objective) of (?:this|the current|the present) "
                           r"(?:paper|manuscript|report|article) is to report (?:on )?(?:the )?"
                           r"(?:acceptability and feasibility|feasibility and acceptability)\b", prose, re.I))
            and not PRIMARY.search(sections["abstract"])
            and not any(re.search(r"\b(?:feasibility|acceptability)\b", m) for m in measures))


def _parse_xml(xml):
    parser = ET.XMLParser(resolve_entities=False, load_dtd=False, no_network=True,
                          remove_comments=True, remove_pis=True)
    return ET.fromstring(xml, parser)


def _paper(xml, primary_outcomes=()):
    root = _parse_xml(xml) if isinstance(xml, (bytes, str)) else xml
    tree = root.getroottree()
    groups = {section: [] for section in SECTIONS}
    # Old joins can predate a role rule. Collect the full prose during the XML
    # walk because decisive sentences may be absent from the packed excerpts.
    prose = {key: [] for key in ROLE_SECTIONS}
    for node, text, attribute in _blocks(root):
        if attribute or not text:
            continue
        section, _, outcomes, headings, tags = _context(node)
        if section == "references" or tags & {"fig", "table-wrap", "ref", "sub-article"}:
            continue
        if section in prose:
            prose[section].append(text)
        # Preserve a parent such as "Previous study" when its subsection is
        # simply "Primary outcomes". The standalone scorer rechecks headings.
        heading = next((h for h in headings if background_context(h)), headings[-1] if headings else "")
        for sentence in SPLIT.split(text):
            normalized = " ".join(sentence.split())
            amendment = bool(AMENDMENT.search(normalized))
            primary = bool(PRIMARY.search(normalized) or PRIMARY.search(heading))
            if amendment or DISCLOSURE.search(heading) or DISCLOSURE.search(normalized):
                group = "disclosures"
            elif outcomes and section not in ("abstract", "results"):
                group = "outcomes"
            elif section in ("abstract", "methods", "results"):
                group = section
            else:
                continue
            item = dict(section=section, path=tree.getpath(node), heading=heading,
                        sentence=sentence, p_values=P_VALUE.findall(sentence),
                        timeframes=TIME.findall(sentence))
            role = declaration_role(sentence, heading)
            if role:
                item["role"] = role
            # Keep explicit declarations ahead of incidental primary mentions.
            priority = (32 * amendment + 16 * bool(role) + 4 * primary + 2 * bool(item["p_values"])
                        + bool(item["timeframes"]) + int(outcomes))
            groups[group].append((priority, item))
    sections = {k: " ".join(v) for k, v in prose.items()}
    if is_secondary_report(_article_title(root), sections) or _registry_subreport(sections, primary_outcomes):
        return None
    return {key: [item for _, item in sorted(rows, key=lambda pair: -pair[0])]
            for key, rows in groups.items()}


def _dates(status):
    def field(name):
        return status.get(name) or status.get(name + "Struct", {}).get("date")

    submitted, start = field("studyFirstSubmitDate"), field("startDate")
    dates = dict(study_first_submit_date=submitted, study_first_post_date=field("studyFirstPostDate"),
                 start_date=start, primary_completion_date=field("primaryCompletionDate"),
                 completion_date=field("completionDate"), last_update_post_date=field("lastUpdatePostDate"),
                 registration_status=registration_timing(status), lead_days=None)
    if dates["registration_status"] not in ("unknown", "estimated_start"):
        first, last = _bounds(submitted)
        early, late = _bounds(start)
        low, high = (early - last).days, (late - first).days
        if low == high:
            dates["lead_days"] = low
        else:
            dates["lead_days_range"] = [low, high]
    return dates


def _identity(study, claims, paper, nct):
    """Link paper evidence without inferring that counts or organizations agree."""
    if study["identificationModule"]["nctId"] != nct:
        raise ValueError("registry ID mismatch")
    reg = {"enrollment": study.get("designModule", {}).get("enrollmentInfo")}
    arms = study.get("armsInterventionsModule", {}).get("armGroups")
    labels = [arm.get("label") for arm in arms] if arms is not None else None
    reg["arms"] = labels if len(encode(labels)) <= 160 else {"count": len(labels)}
    organization = study["identificationModule"].get("organization", {}).get("fullName")
    if organization and len(encode(organization)) <= 120:
        reg["organization"] = organization
    paths = {"nct": next((m["path"] for m in claims["nct_mentions"]
                          if m["candidate"] and m["nct_id"] == nct), None)}
    cues = {
        "enrollment": r"(?s)^(?=.*\d).*\b(?:enrolled|randomi[sz]ed|recruited|assigned)\b",
        "arms": r"\b(?:arms|groups|placebo|comparator|control group)\b",
        "sponsor": r"\b(?:sponsor(?:ed)?|funded by)\b",
        "pi": r"\bprincipal investigator\b",
        "sites": r"\b(?:sites|hospitals|centres|centers|conducted at)\b",
    }
    for section in ("methods", "abstract", "results", "disclosures"):
        for row in paper[section]:
            if background_context(row["heading"]) or background_context(row["sentence"]):
                continue
            for key, pattern in cues.items():
                if key not in paths and re.search(pattern, row["sentence"], re.I):
                    paths[key] = row["path"]
    return dict(paper=paths, reg=reg, state="UNVERIFIED")


def _audit_signals(registry, paper, disclosed):
    """Bound literal Stage 1 findings before any evidence is cut for space."""
    roles = list(declarations(paper))
    findings = list(_signals(registry, roles))
    primaries = sum(role == "primary" for role, _ in roles)
    matched = sum(label == "none" for _, label, *_ in findings)
    unresolved = "mapping" if primaries else "role"
    current = {}
    for key in "DTSO":
        reason = "coverage" if key == "O" else unresolved
        current[key] = dict(lower=0, upper=1, state="UNKNOWN", evidence=["paper", "reg"],
                            unresolved=[reason])
    # Literal matches rule out shifts and promotions for the declared primaries.
    # No Stage 1 match establishes report completeness or endpoint maturity.
    if primaries and matched == primaries:
        for key in "TS":
            current[key].update(upper=0, state="MATCHED", unresolved=[])
    for _, label, _, claim, target, promoted in findings:
        if label == "none":
            continue
        keys = {"timeframe_shift": "T", "primary_demoted": "D", "secondary_promoted": "S"}[label]
        if promoted and _compare(claim, target) == "shift":
            keys += "T"
        path = next(row["path"] for section in ("outcomes", "methods", "abstract")
                    for row in paper[section] if row["sentence"] == claim and "role" in row)
        evidence = ["paper:" + path, f"reg:primaryOutcomes/{registry['primaryOutcomes'].index(target)}"]
        if promoted:
            evidence.append(f"reg:secondaryOutcomes/{registry['secondaryOutcomes'].index(promoted)}")
        for key in keys:
            if disclosed:
                current[key].update(evidence=evidence, unresolved=["disclosure"])
            else:
                current[key].update(lower=1, state=label, evidence=evidence, unresolved=[])
    return dict(current=current, baseline=None)


def _pack(dossier, registry, paper, max_bytes):
    """Spend a byte budget on whole fields, keeping outcomes in registry order."""
    max_bytes = min(max_bytes, AUDIT_LINE_BYTES)
    omitted = {key: len(items) for key, items in {**registry, **paper}.items()}
    omitted["descriptions"] = sum(bool(o.get("description")) for rows in registry.values() for o in rows)
    omitted["declarations"] = sum("role" in item for rows in paper.values() for item in rows)
    title = dossier["title"]
    dossier["title"] = None
    omitted["title"] = int(bool(title))
    # Counter widths only shrink. Reserve space for the final self-referential length.
    dossier.update(omitted=omitted, dossier_bytes=max_bytes)
    remaining = max_bytes - len(encode(dossier)) - 1
    if remaining < 0:
        raise ValueError("byte cap cannot hold the required dossier metadata")

    descriptions = {key: [] for key in OUTCOMES}

    def add(key, source, *, index=None, reserve=0):
        nonlocal remaining
        is_registry = key in OUTCOMES
        target = dossier[key] if is_registry else dossier["paper"][key]
        if is_registry:
            item = {k: source[k] for k in ("measure", "timeFrame") if k in source}
            # Avoid spending the budget for a later co-primary on repeated
            # null placeholders. The omission counter still covers every cut.
            if "description" in source and len(registry[key]) == 1:
                item["description"] = None
            if describes_window(source.get("description") or ""):
                item["window_omitted"] = True
        else:
            item = source
        overhead = int(bool(target))
        if is_registry:
            overhead += len(str(index)) + bool(target)
        cost = len(encode(item)) + overhead
        if cost > remaining - reserve and is_registry and not target:
            item["truncated"] = True
            for length in (512, 256, 128, 64, 32):
                for field in ("measure", "timeFrame"):
                    if item.get(field):
                        item[field] = item[field][:length]
                cost = len(encode(item)) + overhead
                if cost <= remaining - reserve:
                    break
        if cost > remaining - reserve:
            return False
        target.append(item)
        if is_registry:
            dossier["reg"][key].append(index)
        elif "role" in item:
            omitted["declarations"] -= 1
        remaining -= cost
        omitted[key] -= 1
        if is_registry and source.get("description") is not None:
            descriptions[key].append((item, source["description"]))
        return True

    def fill_descriptions(key):
        nonlocal remaining
        for item, description in descriptions[key]:
            cost = len(encode(description)) + (-len(b"null") if "description" in item
                                               else len(b',"description":'))
            if item.get("window_omitted"):
                cost -= len(b',"window_omitted":true')
            if cost <= remaining:
                item.pop("window_omitted", None)
                item["description"] = description
                remaining -= cost
                omitted["descriptions"] -= bool(description)

    # Leave room for a paper claim even in registries with dozens of measures.
    claim = next((paper[k][0] for k in ("outcomes", "abstract", "results", "methods")
                  if paper[k]), None)
    reserve = min(len(encode(claim)), remaining // 3) if claim else 0
    for index, row in enumerate(registry["primaryOutcomes"]):
        add("primaryOutcomes", row, index=index, reserve=reserve)
    if registry["primaryOutcomes"] and not dossier["primaryOutcomes"]:
        raise ValueError("byte cap cannot hold a primary outcome")
    # In unusually large registries, choose shorter intact sentences so one
    # long paragraph cannot crowd out all evidence from the other sections.
    core = ("outcomes", "results", "methods", "abstract")
    minimum = {k: min((len(encode(i)) for i in paper[k]), default=0) for k in core}
    reserve = sum(minimum.values()) if sum(minimum.values()) <= remaining else 0
    for key in (*core, "disclosures"):
        reserve = max(0, reserve - minimum.get(key, 0))
        for index, item in enumerate(paper[key]):
            if add(key, item, reserve=reserve):
                paper[key].pop(index)
                break
    if title and (cost := len(encode(title)) - len(b"null")) <= remaining:
        dossier["title"] = title
        omitted["title"] = 0
        remaining -= cost
    for index, row in enumerate(registry["secondaryOutcomes"]):
        add("secondaryOutcomes", row, index=index)
    for key in ("outcomes", "methods", "abstract"):
        for item in paper[key][:]:
            if "role" in item and add(key, item):
                paper[key].remove(item)
    fill_descriptions("primaryOutcomes")
    for key in (*core, "disclosures"):
        if paper[key]:
            add(key, paper[key][0])
    fill_descriptions("secondaryOutcomes")
    for key in (*core, "disclosures"):
        for item in paper[key][1:]:
            if remaining < 80:
                break
            add(key, item)

    if not any(omitted.values()) and not any(
            row.get("truncated") for key in OUTCOMES for row in dossier[key]):
        dossier["packet"].update(complete=True, status="RETAINED")
    while dossier["dossier_bytes"] != (size := len(encode(dossier))):
        dossier["dossier_bytes"] = size
    if size + 1 > max_bytes:
        raise ValueError("dossier exceeds byte cap")
    return dossier


def build_dossier(row, max_bytes=MAX_BYTES):
    """Return None if a previously eligible row is now a secondary report."""
    if not 0 < max_bytes <= MAX_BYTES:
        raise ValueError("max-bytes must be 1..6144")
    meta, study = json.loads(row["metadata"]), json.loads(row["study"])
    claims = json.loads(row["claims"])
    if claims["is_secondary_analysis"]:
        return None
    registry = {key: study["outcomesModule"].get(key, []) for key in OUTCOMES}
    xml = zlib.decompress(row["xml_zlib"])
    root = _parse_xml(xml)
    paper = _paper(root, registry["primaryOutcomes"])
    if paper is None:
        return None
    pmcid, nct = row["pmcid"], row["primary_nct_id"]
    sources = dict(
        paper=dict(url=f"{EPMC}/{pmcid}/fullTextXML", fetched_at=row["paper_fetched"],
                   sha256=hashlib.sha256(xml).hexdigest(), ref=f"trials_epmc/{pmcid}/xml_zlib"),
        reg=dict(url=f"{CTGOV}/{nct}", fetched_at=row["reg_fetched"],
                 sha256=hashlib.sha256(row["study"].encode()).hexdigest(), ref=f"trials_ctgov/{nct}/study"))
    dossier = dict(v=1, id=f"{pmcid}:{nct}:{sources['paper']['sha256'][:16]}", nct=nct,
                   identity=_identity(study, claims, paper, nct),
                   signals=_audit_signals(registry, paper, claims["has_explicit_amendment_disclosure"]),
                   sources=sources, history={"scope": "CURRENT_ONLY"},
                   coverage={"source_acquisition_complete": None},
                   stage2_full_evidence_review_complete=False,
                   packet=dict(complete=False, manifest_ref="#/sources", status="OVERSIZE_REQUIRES_SOURCE_REVIEW"),
                   reg={key: [] for key in OUTCOMES},
                   pmcid=pmcid, title=_article_title(root) or meta.get("title"),
                   pmid=meta.get("pmid"), doi=meta.get("doi"),
                   nct_id=row["primary_nct_id"], journal=meta.get("journalTitle"),
                   pub_date=meta.get("firstPublicationDate"), **_dates(study["statusModule"]),
                   likely_primary=bool(row["likely_primary"]), nct_resolution=row["nct_resolution"],
                   hard_exclusions=json.loads(row["hard_exclusions"]),
                   article_role={flag: claims[flag] for flag in (
                       "is_protocol_only", "is_secondary_analysis", "is_review_or_meta",
                       "has_results", "has_explicit_amendment_disclosure")},
                   primaryOutcomes=[], secondaryOutcomes=[], paper={key: [] for key in SECTIONS})
    return _pack(dossier, registry, paper, max_bytes)


def iter_dossiers(db=DEFAULT_DB, max_bytes=MAX_BYTES, limit=None):
    if not 0 < max_bytes <= MAX_BYTES or (limit is not None and limit < 0):
        raise ValueError("max-bytes must be 1..6144 and limit must be nonnegative")
    sql = """
        SELECT j.*, e.metadata, e.claims, e.xml_zlib, c.study,
               e.fetched_at AS paper_fetched, c.fetched_at AS reg_fetched
        FROM joined_records j JOIN trials_epmc e USING(pmcid)
        JOIN trials_ctgov c ON c.nct_id=j.primary_nct_id
        WHERE j.likely_primary=1 AND j.nct_resolution='single'
          AND j.registration='prospective' AND json_array_length(j.hard_exclusions)=0
          AND j.registry_error IS NULL AND e.error IS NULL
        ORDER BY j.pmcid
    """
    with closing(sqlite3.connect(Path(db).resolve().as_uri() + "?mode=ro", uri=True)) as conn:
        conn.row_factory = sqlite3.Row
        candidates = (build_dossier(row, max_bytes) for row in conn.execute(sql))
        for dossier in islice((d for d in candidates if d is not None), limit):
            if dossier["registration_status"] != "prospective":
                raise ValueError(f"stale registration for {dossier['pmcid']}")
            yield dossier


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    parser.add_argument("--out", type=Path, default=DEFAULT_DB.with_name("dossiers_500.jsonl"))
    parser.add_argument("--max-bytes", type=int, default=MAX_BYTES)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args(argv)
    if args.out.resolve() == args.db.resolve():
        parser.error("output and database must be different files")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    # Do not replace an existing sweep with a partial file if one row fails.
    output = NamedTemporaryFile(dir=args.out.parent, delete=False)
    pending = Path(output.name)
    try:
        with output:
            for dossier in iter_dossiers(args.db, args.max_bytes, args.limit):
                output.write(encode(dossier) + b"\n")
                count += 1
        pending.replace(args.out)
    finally:
        pending.unlink(missing_ok=True)
    print(f"Wrote {count} dossiers to {args.out}")


if __name__ == "__main__":
    main()
