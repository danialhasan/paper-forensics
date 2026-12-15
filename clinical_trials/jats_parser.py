"""Evidence-preserving, rule-based JATS screening. Flags are provisional."""

import re

from lxml import etree as ET

# Increment when screening rules change so a resumed sweep reuses the original XML.
PARSER_VERSION = 6
ROLE_SECTIONS = ("abstract", "background", "methods", "results", "discussion", "other")

NCT = re.compile(r"(?<![a-z0-9])NCT[\s:‐‑-]*([0-9]{8})(?![a-z0-9])", re.I)
PRIMARY = re.compile(
    r"\b(?:co[- ]?)?primary[- ](?:[\w-]+\s+){0,3}(?:outcomes?|end[ -]?points?|"
    r"efficacy measures?)\b|\bmain outcomes?(?: and measures)?\b", re.I)
P_VALUE = re.compile(
    r"\bp(?:[- ]?value)?\s*(?:[<>]=?|[=≤≥≈])\s*(?:\d+(?:[.,]\d+)?|[.,]\d+)"
    r"(?:\s*(?:[eE]|[×x]\s*10\^?)\s*[-−+]?\d+)?", re.I)
TIME = re.compile(
    r"\b(?:(?:at|over|within|after|by|for|during|through|up to)\s+)?"
    r"(?:(?:\d+(?:\.\d+)?(?:\s*(?:[-‐‑–—−]|to|and)\s*\d+)?|one|two|three|four|six|twelve)"
    r"[- ]?(?:postoperative )?(?:minutes?|min|hours?|h(?:rs?)?|days?|d|weeks?|wks?|months?|mo|years?|yrs?)"
    r"|(?:day|week|month|year|hour)s?\s+\d+(?:\s*(?:[-‐‑–—−]|to)\s*\d+)?)\b", re.I)
SPLIT = re.compile(r"(?<!St\.)(?<!Dr\.)(?<!Fig\.)(?<!vs\.)(?<!et al\.)(?<=[.!?])\s+(?=[A-Z0-9(])")
REGISTER = re.compile(r"\b(?:registration|registry|trial[ -](?:number|id)|clinical-trial)\b", re.I)
EXPLICIT = re.compile(
    r"\b(?:trials? (?:registration|registry|number)|(?:study|trial) (?:is |was )?(?:\w+ )?registered|"
    r"we registered|registered (?:with|at|on|in|to)|clinicaltrials?\.gov (?:identifier|number))\b"
    r"|^clinicaltrials?\.gov\s*:", re.I)
BACKGROUND = re.compile(
    r"\b(?:other|earlier|previous|prior(?! to)|ongoing|another|unrelated|separate|subsequent)"
    r"(?: [\w-]+){0,3} (?:trials?|studies|study)\b", re.I)
AMENDMENT = re.compile(
    r"\b(?:amend(?:ed|ments?) (?:the |our |to the )?(?:study |trial )?(?:protocol|trial|primary|outcomes?)"
    r"|protocol amendments?|(?:changed|revised|switched|modified|redefined|replaced) "
    r"(?:(?:the|our|its) )?(?:original )?(?:primary[- ](?:\w+ ){0,2}(?:outcomes?|end[ -]?points?|comparison|analysis)|protocol)"
    r"|(?:protocol|(?:primary|secondary)[- ](?:\w+ ){0,2}(?:outcomes?|end[ -]?points?|comparison|analysis)) "
    r"(?:(?:was|were|has been|had been) )?(?:subsequently )?(?:amended|revised|redefined|modified|switched)"
    r"|(?:protocol|(?:primary|secondary)[- ](?:\w+ ){0,2}(?:outcomes?|end[ -]?points?|comparison|analysis)) "
    r"(?:was|were|has been|had been) (?:subsequently )?changed"
    r"|changes? (?:to|in) (?:the |our )?(?:trial protocol|study protocol|protocol|primary (?:outcome|endpoint))"
    r" (?:were|was|included|occurred|from))\b", re.I)
NEGATED = re.compile(r"\b(?:no|without|never|not)\b.{0,40}\b(?:amend|chang|revis|modif)"
                     r"|\b(?:amendments?|changes?) (?:were|was) (?:never|not)\b"
                     r"|\b(?:any|future|potential|proposed) (?:protocol )?amendments?\b"
                     r"|\bamendments? (?:to the protocol )?(?:will|would|must|require[ds]?)\b"
                     r"|\bprotocol amendments,.{0,120}(?:reviewed|approved)\b", re.I)

# Keep modifiers specific so "secondary outcomes ... analysis" is not a role.
SECONDARY_ANALYSIS = (
    r"(?:secondary,? (?:(?:data|imaging|longitudinal|post[- ]intervention|subgroup|exploratory) ){0,2}analys[ie]s"
    r"|(?:re|sub)[- ]?analys[ie]s|secondary study"
    r"|post[- ]?hoc (?:secondary )?analys[ie]s|pooled analys[ie]s"
    r"|ancillary(?: [\w-]+){0,3} (?:study|analys[ie]s)|sub[- ]?study)"
)
SECONDARY = re.compile(
    rf"\b(?:{SECONDARY_ANALYSIS}|(?:exploratory|subgroup|qualitative|mediation) analys[ie]s"
    r"|(?:economic|process) evaluation|qualitative (?:[\w-]+ ){0,3}study"
    r"|main focus of this article.{0,45}secondary)\b", re.I)
FOLLOW_UP = re.compile(
    r"\b(?:extended|long[- ]term|medium[- ]term|longitudinal|prespecified) follow[- ]?up\b"
    r"|\b(?:long-term|updated|final) (?:overall )?survival (?:results|analysis)\b"
    r"|\byear follow-up study (?:of|after)\b", re.I)
PROTOCOL = re.compile(r"\b(?:study protocol|trial protocol|protocol$|protocol (?:for|of)|rationale and design|design and rationale|"
                      r"design paper|(?:trial|study) design|design of (?:a|the) .*trial)\b", re.I)
REVIEW = re.compile(r"\b(?:(?:systematic|scoping|narrative|literature) review|meta[- ]?analys(?:is|es))\b", re.I)

# Match the authors' description of this report, even in late ethics or data
# availability statements. Ordinary secondary tests in a primary paper can coexist.
REPORT_ROLE = re.compile(
    rf"\b{SECONDARY_ANALYSIS} (?:reported|presented|described|conducted|performed) "
    r"(?:here|in (?:this|the present|the current) (?:report|study|paper|article|manuscript))\b"
    rf"|\b(?:read|interpreted|regarded|considered|viewed|understood) as (?:an? )?{SECONDARY_ANALYSIS}\b"
    r"|\b(?:results|outcomes|findings) (?:presented|reported|analy[sz]ed) "
    r"(?:here|in (?:this|the present|the current) \w+) (?:were|are) (?:obtained as )?secondary\b"
    r"|\bour hypotheses were secondary to the primary (?:goals|aims|objectives)\b"
    r"|\b(?:this|present|current) (?:study|analysis|paper|work) (?:is|was) (?:an? )?"
    r"(?:mechanistic extension of|part of (?:a |the )?"
    r"(?:[\w-]+ ){0,4}(?:trial|RCT))\b"
    r"|\b(?:this|present|current) (?:analysis|study) (?:used|uses) (?:only |cross-sectional )baseline data\b"
    r"|\b(?:this|it) (?:is|was) an exploratory analysis (?:of|using|that leveraged) [^.\n]{0,80}\btrial\b"
    r"|\b(?:we (?:present|report|conducted|performed)|this is) (?:an? )?"
    r"(?:nested qualitative study|cross-sectional analysis of data from)\b"
    r"|\bas part of a larger (?:clinical )?trial that is (?:ongoing|underway)\b"
    r"|\bother primary (?:outcomes?|end[ -]?points?)\b[^.\n]{0,80}\binterim analysis\b"
    r"|\b(?:the|this) report presented here is [^.\n]{0,100}\banalysis of a (?:larger|broader)\b", re.I)

# Keep the publication predicate tied to the primary results. In particular,
# "secondary outcomes will be reported separately" must not exclude a trial.
PRIMARY_RESULTS = (
    r"\b(?:(?:primary|main)[- ](?:(?:clinical|efficacy|safety|trial|study|registered) ){0,2}"
    r"(?:outcomes?|end[ -]?points?|results?|findings)|results of (?:the|this) (?:RCT|trial))\b"
)
PUBLICATION = r"(?:an? )?(?:separate|future|forthcoming|subsequent|another) (?:paper|publication|manuscript|article|report)"
ELSEWHERE = (rf"(?:elsewhere|(?:in|as) {PUBLICATION}"
             r"|separately(?! (?:from|by|for|in (?:table|figure|the supplement))))\b")
# Permit a trial name, identifier or other qualifier between subject and verb.
# Do not cross a sentence, a section boundary or a switch to a different outcome.
QUALIFIER = r"(?:(?!\b(?:secondary|protocol|previous|prior|other|another)\b)[^.;\n]){0,120}?"
REPORTED = r"(?:reported|published|presented|described)"
# A complementary test can accompany primary results. Require both a description
# of this report and evidence that the authors already studied the trial.
COMPLEMENTARY_REPORT = re.compile(
    r"\b(?:this|(?:the )?(?:present|current)) "
    r"(?:(?:study|paper|report|article|manuscript|work) "
    r"(?:is|was|provides|presents|reports|describes) (?:an? )?)?"
    r"(?:complementary|follow[- ]on|follow[- ]up) analys[ie]s\b", re.I)
EARLIER_ANALYSIS = re.compile(
    rf"\bwe (?:previously |earlier |have (?:previously )?)?(?:investigated|examined|analy[sz]ed|{REPORTED}) "
    r"[^.;\n]{0,180}\b(?:in|from|of) (?:the |this )?same (?:randomi[sz]ed )?(?:clinical )?(?:trial|study)\b"
    rf"|{PRIMARY_RESULTS}{QUALIFIER}\b(?:were|was|have been|has been|had been) "
    rf"(?:previously|already) (?:investigated|examined|analy[sz]ed|{REPORTED})\b"
    rf"|\bwe (?:have )?(?:previously|already) (?:investigated|examined|analy[sz]ed|{REPORTED}) "
    rf"(?:the )?(?:registered )?{PRIMARY_RESULTS}", re.I)
PRIMARY_ELSEWHERE = re.compile(
    rf"{PRIMARY_RESULTS}{QUALIFIER}\b(?:"
    rf"(?:will be|to be|are|is|were|was|have been|has been) {REPORTED} {ELSEWHERE}"
    rf"|(?:have been|has been|had been|were|was) (?:(?:already|previously) {REPORTED}|{REPORTED} previously)"
    rf"|(?:were|was) published \[|(?:are|is|were|was|will be) reserved for {PUBLICATION}"
    r"|(?:are|is|were|was) not (?:reported|presented) (?:here|in this (?:paper|article|report|manuscript)))"
    rf"|\bwe (?:will|plan to|intend to) (?:report|publish|present) [^.;\n]{{0,50}}{PRIMARY_RESULTS}{QUALIFIER}{ELSEWHERE}"
    r"|\bthis (?:paper|article|report|manuscript) (?:does not|is not intended to) report [^.;\n]{0,100}"
    + PRIMARY_RESULTS, re.I)

# These narrower study designs can be the primary study themselves. Look
# for evidence that they use a trial's participants or earlier findings.
SUBREPORT = re.compile(
    r"\b(?:were|are) secondary outcomes of the trial\b"
    r"|\ba subset from a [^.]{0,70}\brandomi[sz]ed (?:trial|intervention)\b"
    r"|\ball (?:study )?(?:biomarkers|assays) were (?:quantified|measured) from baseline\b"
    r"|\b(?:female|male|sex|age|gender)-specific analyses [^.]{0,80}\bpreviously reported [\w-]+ results\b", re.I)


def _normalize(value):
    return re.sub("[‐‑–−]", "-", " ".join(value.split()))


def is_secondary_report(title, sections):
    """Apply the same role check to full JATS prose during harvest and dossier export."""
    title = _normalize(title)
    abstract = _normalize(sections["abstract"])
    lead = abstract + " " + _normalize(sections["methods"][:2200])
    role_title = re.sub(r"\btrial (?:and|with) (?:an? )?(?:exploratory )?(?:ancillary study|sub[- ]?study)\b",
                        "trial", title, flags=re.I)
    secondary = (SECONDARY.search(role_title) or re.search(r"\bpost[- ]?hoc\b|\bancillary\b", role_title, re.I)
                 or FOLLOW_UP.search(title) or re.search(r"\byear follow-up of\b", title, re.I))
    # A report can include post hoc tests or a substudy alongside its primary results.
    # Look for authors characterizing the report itself.
    modifiers = r"(?:(?:pre-?specified|(?:pre-?)?planned|retrospective|exploratory|qualitative|post[- ]?hoc),? ){0,3}"
    role = (rf"{modifiers}(?:{SECONDARY_ANALYSIS}|"
            r"(?:extended|long-term|longitudinal) follow[- ]?up(?! (?:period|visit|duration|interval)))\b")
    self_description = re.compile(
        r"\b(?:this|present|current) (?:(?:study|report|paper|article|analysis|manuscript|work) )?"
        r"(?:(?:is|was|reports|presents|describes) )?(?:(?:conducted|performed) as )?(?:an? )?"
        + role, re.I)
    context = "\n".join(_normalize(sections.get(k, "")) for k in ROLE_SECTIONS)
    if secondary or self_description.search(context) or REPORT_ROLE.search(context) or PRIMARY_ELSEWHERE.search(context):
        return True
    if COMPLEMENTARY_REPORT.search(context) and EARLIER_ANALYSIS.search(context):
        return True
    if not PRIMARY.search(lead):
        if SUBREPORT.search(lead):
            return True
        if (re.search(r"\bparticipants (?:[\w-]+ ){0,3}enrolled in a randomi[sz]ed\b", abstract, re.I)
                and re.search(r"\b(?:inter-[\w-]+ agreement|reproducibility)\b", abstract, re.I)):
            return True
    if re.search(r"\bmoderating role\b", title, re.I) and re.search(r"\bprevious findings\b", abstract, re.I):
        return True
    secondary = (re.search(r"\b(?:our (?:study (?:is|was) (?:an? )?)?|"
                              r"we (?:conducted|performed|report|present) (?:an? )?)"
                              + role, abstract, re.I)
                 or re.search(r"\bwe re-?analy[sz]ed\b[^.]{0,140}\b(?:trial|cohort)\b", abstract, re.I)
                 or re.search(r"\b(?:paper|article|manuscript|study) reports? (?:prespecified )?secondary outcomes?\b"
                              r"|\bsecondary outcomes? and (?:is|are) the focus of (?:the present|this) "
                              r"(?:paper|article|manuscript|study)\b"
                              r"|\bobjectives? of this study (?:was|were) to [^.]{0,110}examine secondary outcomes?\b",
                              context, re.I)
                 or re.search(rf"\b{SECONDARY_ANALYSIS} "
                              r"(?:from|of|using)\b|\bmain focus of this article.{0,45}secondary\b"
                              r"|\bpooled analysis included (?:combined )?(?:individual|patient)\b"
                              r"|\bwe (?:evaluate|assess|examine)d? the secondary (?:effects|outcomes) of\b"
                              r"|\b(?:prespecified|prospective longitudinal|long-term|extended) follow-up (?:of|study)\b"
                              r"|\bancillary (?:\w+ ){0,3}study\b", lead, re.I))
    return bool(secondary)


def _roles(title, sections, article_type, results):
    secondary = is_secondary_report(title, sections)
    title = _normalize(title)
    abstract = _normalize(sections["abstract"])
    review = (article_type in {"review-article", "systematic-review", "meta-analysis"}
              or REVIEW.search(title) or re.search(r"\b(?:we (?:performed|conducted)|this is|in this) (?:a )?"
                                                  + REVIEW.pattern, abstract, re.I))
    design = (article_type in {"protocol", "study-protocol"} or PROTOCOL.search(title)
              or re.search(r"\b(?:we|(?:the|this) (?:study|trial)|trial) will (?:recruit|enrol|randomi[sz])"
                           r"|\b(?:patients|participants) will be (?:randomi[sz]ed|randomly assigned|recruited|enrolled)\b"
                           r"|\bprimary (?:outcomes?|end[ -]?points?) will (?:assess|include|be)\b", abstract, re.I)
              or re.search(r"\b(?:this (?:paper|article) (?:describes|presents)|we (?:describe|present)) "
                           r"(?:the |a )?(?:trial |study )?(?:protocol|design)\b", abstract, re.I))
    if design:
        # Protocol journals often use "Results" for recruitment status and planned analyses.
        evidence = _normalize(sections["results"])
        if not evidence and not sections["structured_abstract"]:
            evidence = abstract
        results = results and bool(P_VALUE.search(evidence) or re.search(
            r"\b(?:improved|decreased|increased|reduced|differed|no significant difference|"
            r"no difference|95% CI|95% confidence interval|was associated with)\b"
            r"|\b(?:primary (?:outcome|endpoint)|incidence|mortality) (?:was|occurred in) \d", evidence, re.I))
    return dict(is_secondary_analysis=secondary, is_protocol_only=bool(design and not results),
                is_review_or_meta=bool(review), has_results=results)


def _text(element):
    return "".join(element.itertext()).strip()


def _article_title(root):
    return " ".join(_text(t) for t in root.findall(
        "{*}front/{*}article-meta/{*}title-group/{*}article-title"))


def _tag(element):
    return ET.QName(element).localname


def _context(element):
    lineage = [element, *element.iterancestors()]
    tags = {_tag(node) for node in lineage}
    headings = [" ".join([node.get("sec-type", ""), node.get("content-type", ""),
                           *(_text(t) for t in node if isinstance(t.tag, str) and _tag(t) == "title")]).strip()
                for node in reversed(lineage) if _tag(node) in {"sec", "abstract", "boxed-text"}]
    heading = " ".join(headings).lower()
    registration = bool(REGISTER.search(heading) or "clinical-trial" in tags or any(
        REGISTER.search(node.get("content-type", "")) for node in lineage))
    if tags & {"ref-list", "ref", "mixed-citation", "element-citation"} or re.search(r"\breferences\b|ref-list", heading):
        section = "references"
    elif tags & {"abstract", "trans-abstract"}:
        section = "abstract"
    elif re.search(r"\b(?:discussion|conclusions?)\b", heading):
        section = "discussion"
    elif re.search(r"\b(?:results?|findings)\b", heading):
        section = "results"
    elif re.search(r"\b(?:methods?|methodology|design|procedures|patients and|participants and|materials|experimental section|statistical analysis)\b", heading):
        section = "methods"
    elif re.search(r"\b(?:background|intro|introduction)\b", heading):
        section = "background"
    else:
        section = "other"
    outcomes = bool(re.search(r"outcome|end[ -]?point|efficacy (?:assess|measure)|measures|assessments", heading))
    return section, registration, outcomes, headings, tags


def _blocks(root):
    """Return prose blocks once, plus IDs in attributes and outside paragraphs."""
    for element in root.iter():
        if not isinstance(element.tag, str):
            continue
        tag = _tag(element)
        for key, value in element.attrib.items():
            if NCT.search(value):
                yield element, value, key
        if tag == "p" or (tag in {"abstract", "sec"} and not len(element)):
            yield element, _text(element), None
        elif element.text and NCT.search(element.text) and not any(_tag(a) == "p" for a in element.iterancestors()):
            yield element, element.text, None
        if element.tail and NCT.search(element.tail) and not any(_tag(a) == "p" for a in element.iterancestors()):
            yield element.getparent(), element.tail, None


def _mention_context(element, sentence, attribute):
    """Give URL-only IDs the same local background context as the visible citation."""
    if attribute:
        for parent in element.iterancestors():
            if _tag(parent) == "p":
                label = _text(element)
                for part in SPLIT.split(_text(parent)):
                    if label and label in part:
                        return " ".join(part.split())
                break
    return sentence


def parse_jats(xml: bytes | str, pmcid: str | None = None) -> dict:
    parser = ET.XMLParser(recover=False, resolve_entities=False, load_dtd=False, no_network=True,
                          remove_comments=True, remove_pis=True)
    root = ET.fromstring(xml.encode() if isinstance(xml, str) else xml, parser)
    if _tag(root) != "article":
        raise ValueError("expected a JATS article")
    tree = root.getroottree()
    meta = root.find("{*}front/{*}article-meta")
    title = _article_title(root)
    if meta is not None:
        ids = [_text(t).upper().removeprefix("PMC") for t in meta.findall("{*}article-id")
               if t.get("pub-id-type") in {"pmc", "pmcid"}]
        if pmcid and ids and pmcid[3:] not in ids:
            raise ValueError("article ID mismatch")

    mentions, claims, disclosures = [], [], []
    prose_by_section = {key: [] for key in (*ROLE_SECTIONS, "structured_abstract")}
    results = False
    for element, text, attribute in _blocks(root):
        section, registration, outcomes, headings, tags = _context(element)
        path = tree.getpath(element)
        prose = not attribute and not tags.intersection({"fig", "table-wrap", "ref-list", "ref", "sub-article"})
        if prose and text:
            if section in prose_by_section:
                prose_by_section[section].append(text)
            if section == "abstract" and "sec" in tags:
                prose_by_section["structured_abstract"].append(headings[-1] or "untitled")
                if re.search(r"\b(?:results?|findings)\b", headings[-1], re.I):
                    prose_by_section["results"].append(text)
                    results = True
            if section == "results":
                results = True

        for raw in SPLIT.split(text):
            sentence = " ".join(raw.split())
            evidence = dict(section=section, path=path, headings=headings, sentence=raw)
            for match in NCT.finditer(sentence):
                context = _mention_context(element, sentence, attribute)
                explicit = registration or bool(EXPLICIT.search(context))
                background = (section == "references" or "sub-article" in tags or BACKGROUND.search(context)
                              or (not explicit and section == "abstract" and
                                  re.search(r"\b(?:background|introduction)\b", " ".join(headings), re.I)))
                candidate = not background and (explicit or section in {"abstract", "methods", "results"}
                                                 or (section == "other" and "article-meta" in tags))
                mentions.append(dict(evidence, nct_id="NCT" + match[1], attribute=attribute,
                                     registration_block=explicit and section != "references",
                                     candidate=candidate))
            if not prose or section == "references":
                continue
            if (AMENDMENT.search(sentence) and not NEGATED.search(sentence)
                    and not re.match(r"^supplementary (?:materials?|files?)\b", sentence, re.I)):
                disclosures.append(evidence)
            if section in {"abstract", "methods", "results"} or outcomes:
                if PRIMARY.search(sentence) or (headings and PRIMARY.search(headings[-1])):
                    claims.append(dict(evidence, outcomes_subsection=outcomes,
                                       p_values=P_VALUE.findall(raw), timeframes=TIME.findall(raw)))

    all_ids = sorted({m["nct_id"] for m in mentions})
    candidates = sorted({m["nct_id"] for m in mentions if m["candidate"]})
    resolution = ("single" if len(candidates) == 1 else "ambiguous" if candidates
                  else "background_only" if all_ids else "missing")
    sections = {k: " ".join(v) for k, v in prose_by_section.items()}
    abstract = sections["abstract"]
    results |= bool(re.search(r"(?:^|[.!?]\s+)(?:results|findings)\s*[:.]", abstract, re.I)
                    or (not sections["structured_abstract"] and P_VALUE.search(abstract)))
    flags = _roles(title, sections, root.get("article-type"), results)
    return dict(parser_version=PARSER_VERSION, title=title, nct_ids=all_ids,
                nct_mentions=mentions, candidate_nct_ids=candidates,
                primary_nct_id=candidates[0] if len(candidates) == 1 else None,
                nct_resolution=resolution, multi_nct_ambiguity=resolution == "ambiguous",
                background_only=resolution == "background_only", primary_outcomes=claims,
                amendment_disclosures=disclosures, has_explicit_amendment_disclosure=bool(disclosures),
                **flags)
