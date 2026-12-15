import asyncio
import hashlib
import json
import os
import signal
import socket
import subprocess
import sys
from collections import Counter
from types import SimpleNamespace

import httpx
import pytest
from lxml import etree as ET

from clinical_trials import dossier_builder as builder, vllm_prescreen as prescreen
from clinical_trials.clients import Clients, extract_study, registration_timing, search_query
from clinical_trials.harvest import harvest
from clinical_trials.jats_parser import parse_jats
from clinical_trials.store import Store

NCT = "NCT01402882"
QUERY = search_query("2025-01-01", "2026-12-14")


def article(title="Trial", abstract="", methods="", results="Participants improved.", back=""):
    return f"""<article xmlns:xlink="http://www.w3.org/1999/xlink"><front><article-meta>
    <title-group><article-title>{title}</article-title></title-group>
    <abstract><p>{abstract}</p></abstract></article-meta></front>
    <body><sec sec-type="methods"><title>Methods</title><p>{methods}</p></sec>
    <sec><title>Results</title><p>{results}</p></sec></body>{back}</article>""".encode()


def study_payload():
    return {"protocolSection": {
        "identificationModule": {"nctId": NCT},
        "statusModule": {"studyFirstSubmitDate": "2024-02-01",
                         "studyFirstPostDateStruct": {"date": "2024-03-02"},
                         "startDateStruct": {"date": "2024-03-01", "type": "ACTUAL"},
                         "primaryCompletionDateStruct": {"date": "2025-03"}},
        "designModule": {"studyType": "INTERVENTIONAL", "enrollmentInfo": {"count": 60}},
        "conditionsModule": {"conditions": ["Example"]},
        "armsInterventionsModule": {"armGroups": [{"label": "A"}]},
        "outcomesModule": {"primaryOutcomes": [{"measure": "Survival", "timeFrame": "28 days"}],
                           "secondaryOutcomes": [], "otherOutcomes": []},
        "referencesModule": {"references": [{"pmid": "123"}]},
    }}


def test_attribution_and_xml_paths():
    back = "<back><ref-list><ref><mixed-citation>NCT00000001</mixed-citation></ref></ref-list></back>"
    xml = article(abstract="Trial registration: NCT-01402882.",
                  methods='<ext-link xlink:href="https://clinicaltrials.gov/study/NCT01402882">Registry</ext-link>',
                  results="The primary end point at 12 weeks improved (<italic>P</italic> &lt; .01).",
                  back=back)
    parsed = parse_jats(xml)
    assert parsed["primary_nct_id"] == NCT
    assert parsed["nct_ids"] == ["NCT00000001", NCT]
    assert [m["section"] for m in parsed["nct_mentions"]] == ["abstract", "methods", "references"]
    assert parsed["nct_mentions"][0]["registration_block"]
    claim, = parsed["primary_outcomes"]
    assert claim["p_values"] == ["P < .01"] and claim["timeframes"] == ["at 12 weeks"]
    assert ET.fromstring(xml).xpath(f"string({claim['path']})") == claim["sentence"]
    assert parse_jats(article(back=back))["background_only"]
    assert parse_jats(article(abstract="Prior trials (NCT00000001) failed."))["background_only"]
    ambiguous = parse_jats(article(methods=f"{NCT} and NCT00000002"))
    assert ambiguous["multi_nct_ambiguity"] and ambiguous["primary_nct_id"] is None


def test_outcomes_subsection_and_strict_xml():
    xml = b"""<article><body><sec><title>Methods</title><sec><title>Primary outcomes</title>
    <p>Mortality within 28 days.</p></sec></sec></body></article>"""
    claim, = parse_jats(xml)["primary_outcomes"]
    assert claim["outcomes_subsection"] and claim["section"] == "methods"
    assert claim["sentence"] == "Mortality within 28 days."
    with pytest.raises(ET.XMLSyntaxError):
        parse_jats(b"<article><body></article>")


@pytest.mark.parametrize("title", ["Secondary analysis", "Post-hoc analysis", "Ancillary study",
                                    "Sub-study", "Extended follow-up"])
def test_secondary(title):
    assert parse_jats(article(title))["is_secondary_analysis"]


@pytest.mark.parametrize("fields", [
    {"methods": "This is a post hoc secondary analysis of children followed up at 2 years in the SURVIVAL Plus trial."},
    {"title": "An Exploratory Reanalysis of the Randomized ZUMA-7 Trial"},
    {"abstract": "We reanalyzed baseline NanoString IO 360 profiles from the randomized ZUMA-7 trial."},
    {"methods": "This retrospective, exploratory secondary analysis used publicly available transcriptomic data."},
    {"title": "The Selenium and Vitamin E Cancer Prevention Trial (SELECT): a secondary, post-intervention analysis"},
    {"title": "Secondary Imaging Analysis of a Randomized Trial"},
    {"abstract": "Secondary longitudinal imaging analysis of a prospective, randomized, placebo‐controlled trial."},
    {"methods": "This study was a secondary imaging analysis of a prospective randomized controlled trial."},
    {"methods": "This work was performed as a substudy of an as-yet-unpublished clinical trial."},
    {"methods": "The present exploratory sub‐study assessed biomarkers."},
    {"methods": "This is a post‐hoc ancillary imaging study."},
    {"methods": "This re-analysis uses published data."},
    {"methods": "These were secondary outcomes and are the focus of the present manuscript."},
])
def test_secondary_report_descriptions(fields):
    assert parse_jats(article(**fields))["is_secondary_analysis"]


def test_primary_report_with_additional_analyses():
    xml = article("Randomized trial with an exploratory sub-study",
                  abstract="We report primary and secondary outcomes.",
                  methods="We also conducted post hoc moderation analyses. "
                          "This extended follow-up period is supported by prior work.")
    assert not parse_jats(xml)["is_secondary_analysis"]


@pytest.mark.parametrize("text", [
    "The primary outcome was survival, while secondary outcomes will be reported separately.",
    "The primary outcome data are reported separately by sex.",
    "The primary endpoint improved. The protocol was published elsewhere.",
    "The primary results of a previous trial were reported elsewhere.",
    "These secondary analyses were adjusted for baseline. These post hoc analyses are exploratory.",
    "A reanalysis of data from another trial supported our findings.",
])
def test_primary_report_keeps_supplementary_analyses(text):
    xml = article(results=text)
    assert not parse_jats(xml)["is_secondary_analysis"]
    assert builder._paper(xml) is not None


def test_stage1_complementary_analysis_of_same_trial():
    # PMC13766203, Introduction paragraphs 8–10. The authors name the
    # previously studied measures without using the word "primary".
    intro = (
        b"<sec><title>Introduction</title>"
        b"<p>In our randomized clinical trial conducted in patients with MASLD, "
        b"we previously demonstrated a reduction in hepatic steatosis [17].</p>"
        b"<p>More recently, we investigated serum lipid levels and lipidomic profiles "
        b"in the same randomized clinical trial [18].</p>"
        b"<p>In line with our previous investigations focusing on hepatic steatosis and "
        b"circulating lipid and lipidomic profiles, the present study provides a complementary "
        b"analysis of the metabolic effects of a four-week intervention.</p></sec>")
    xml = article(abstract="Trial registration: NCT05558592.").replace(b"<body>", b"<body>" + intro)
    assert parse_jats(xml)["is_secondary_analysis"]
    assert builder._paper(xml) is None
    different = xml.replace(b"the same randomized", b"a separate randomized")
    assert not parse_jats(different)["is_secondary_analysis"]
    assert builder._paper(different) is not None


@pytest.mark.parametrize("earlier", [
    "The registered primary outcomes of this trial were previously investigated.",
    "We previously published the registered primary results.",
])
def test_stage1_follow_on_primary_already_studied(earlier):
    xml = article(methods=f"This report presents a follow-on analysis of the same trial. {earlier}")
    assert parse_jats(xml)["is_secondary_analysis"]
    assert builder._paper(xml) is None


def test_protocol_and_review():
    assert parse_jats(article("Study protocol for an RCT", results=""))["is_protocol_only"]
    assert parse_jats(article("Rationale and design of the A trial", results=""))["is_protocol_only"]
    assert not parse_jats(article("Study design and outcomes"))["is_protocol_only"]
    assert parse_jats(article("Systematic review and meta-analysis"))["is_review_or_meta"]
    assert not parse_jats(article(methods="The study protocol allowed post hoc tests."))["is_secondary_analysis"]


# Short, distinctive excerpts from the five OA controls in the scout report.
@pytest.mark.parametrize("nct,sentence,disclosed", [
    ("NCT01402882", "The primary endpoint was changed to head injury death in hospital.", True),
    ("NCT04322123", "We changed the primary-outcome assessment to the seven-level ordinal scale.", True),
    ("NCT04344665", "We therefore changed the primary outcome from acute hospital care to days alive at home during 31 days of follow-up.", True),
    ("NCT00532194", "In order to recapture as much statistical power as possible, the primary endpoint was changed from OS to PFS.", True),
    ("NCT03144453", "The primary outcome was the cumulative incidence of PONV in the first 6 postoperative hours.", False),
])
def test_disclosures(nct, sentence, disclosed):
    paper = parse_jats(article(abstract=nct, methods=sentence))
    assert paper["primary_nct_id"] == nct
    assert paper["has_explicit_amendment_disclosure"] == disclosed
    assert [r["sentence"] for r in paper["amendment_disclosures"]] == ([sentence] if disclosed else [])
    assert paper["primary_outcomes"][0]["sentence"] == sentence


def test_dates_and_identity():
    study = extract_study(study_payload(), NCT)
    assert study["outcomesModule"]["primaryOutcomes"][0]["timeFrame"] == "28 days"
    status = study["statusModule"]
    assert registration_timing(status) == "prospective"
    assert registration_timing(status, posted=True) == "retrospective"
    status["startDateStruct"]["date"] = "2024-02"
    assert registration_timing(status) == "overlap"
    status["startDateStruct"]["date"] = "2024-02-01"
    assert registration_timing(status) == "same_day"
    status["startDateStruct"]["type"] = "ESTIMATED"
    assert registration_timing(status) == "estimated_start"
    with pytest.raises(ValueError):
        extract_study(study_payload(), "NCT00000002")


def test_resume_across_pages_and_failed_join(tmp_path):
    calls = Counter()

    def handler(request):
        path = request.url.path
        calls[path] += 1
        if path.endswith("/search"):
            assert request.url.params["query"] == QUERY
            first = request.url.params["cursorMark"] == "*"
            return httpx.Response(200, json={
                "resultList": {"result": [{"pmcid": "PMC1"}] if first else
                               [{"pmcid": "PMC2"}, {"pmcid": "PMC3"}]},
                "nextCursorMark": "next" if first else None,
            })
        if path.endswith("fullTextXML"):
            return httpx.Response(200, content=article(abstract=NCT))
        assert path.endswith(NCT)
        if calls[path] == 1:
            return httpx.Response(404)
        return httpx.Response(200, json=study_payload())

    async def run(limit):
        with Store(tmp_path / "test.sqlite") as store:
            assert store.db.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
            async with Clients(transport=httpx.MockTransport(handler)) as clients:
                return await harvest(store, clients, QUERY, limit, progress=False)

    assert asyncio.run(run(1))["registry_errors"] == 1
    assert asyncio.run(run(2))["prospective"] == 2
    assert asyncio.run(run(3))["prospective"] == 3
    before = calls.copy()
    assert asyncio.run(run(3))["new_papers"] == 0
    assert calls == before and sum(calls.values()) == 7


def test_joint_primary_report_and_negative_amendment():
    paper = parse_jats(article("A randomized clinical trial and substudy",
                               methods="No protocol amendments were made.",
                               results="The primary outcome changed from baseline to week 12."))
    assert not paper["is_secondary_analysis"]
    assert not paper["has_explicit_amendment_disclosure"]
    assert parse_jats(article(methods="The present manuscript reports prespecified secondary outcomes "
                                       "from the same randomized clinical trial."))["is_secondary_analysis"]


def test_background_link_and_registration_section():
    xml = article(abstract='Another trial (<ext-link xlink:href="https://clinicaltrials.gov/study/NCT00000001">'
                           'NCT00000001</ext-link>) ended.',
                  back='<back><sec><title>Trial registration</title><p>NCT: 01402882</p></sec></back>')
    parsed = parse_jats(xml)
    assert parsed["primary_nct_id"] == NCT
    assert parsed["nct_mentions"][-1]["registration_block"]
    assert parsed["nct_mentions"][-1]["path"] == "/article/back/sec/p"


def test_stale_parser_reuses_xml_and_study(tmp_path):
    xml = article(abstract=NCT)
    parsed = parse_jats(xml)
    parsed.update(parser_version=0, is_secondary_analysis=True)

    def forbid_network(request):
        pytest.fail("cached record generated network traffic")

    async def run():
        with Store(tmp_path / "sweep.sqlite") as store:
            store.add_page(QUERY, [{"pmcid": "PMC1"}], None)
            store.save_paper("PMC1", xml, parsed)
            study = extract_study(study_payload(), NCT)
            store.save_study(NCT, study)
            store.join("PMC1", parsed, study)
            assert store.summary(QUERY, 1)["likely_primary"] == 0
            async with Clients(transport=httpx.MockTransport(forbid_network)) as clients:
                stats = await harvest(store, clients, QUERY, 1, progress=False)
            assert stats["new_papers"] == 0 and stats["likely_primary"] == 1
            assert store.pending(QUERY, 1) == []

    asyncio.run(run())


def test_rate_limit_and_transient_retry(monkeypatch):
    responses = iter([429, 503, 200])
    waits = []
    now = [0.0]

    async def sleep(seconds):
        waits.append(seconds)
        now[0] += seconds

    def handler(request):
        return httpx.Response(next(responses), json=study_payload(), headers={"Retry-After": "1"})

    async def run():
        async with Clients(transport=httpx.MockTransport(handler)) as clients:
            study = await clients.study(NCT)
            assert study["identificationModule"]["nctId"] == NCT
            assert clients.retries == 2

    monkeypatch.setattr("clinical_trials.clients.asyncio.sleep", sleep)
    monkeypatch.setattr("clinical_trials.clients.time.monotonic", lambda: now[0])
    asyncio.run(run())
    assert waits == [1, 2]


def test_planned_trial_and_hypothetical_approval():
    planned = parse_jats(article(abstract="This trial will recruit 36 participants.", results=""))
    assert planned["is_protocol_only"]
    text = "Any amendments to the protocol required IRB approval before implementation."
    assert not parse_jats(article(methods=text))["amendment_disclosures"]


def test_registration_before_start_and_back_matter():
    xml = article(methods="The trial was registered prior to study initiation (NCT01402882).")
    assert parse_jats(xml)["primary_nct_id"] == NCT
    footnote = "<back><fn><p>Clinical trials registry ID: NCT01402882.</p></fn></back>"
    assert parse_jats(article(back=footnote))["primary_nct_id"] == NCT


def test_protocol_with_recruitment_update_in_results():
    enrollment = "Recruitment is ongoing. Data analysis will begin in December."
    assert parse_jats(article("Randomized trial – protocol", results=enrollment))["is_protocol_only"]
    observed = "The primary outcome improved at week 12 (p = 0.03)."
    assert not parse_jats(article("Trial protocol and outcomes", results=observed))["is_protocol_only"]


def test_planned_significance_threshold_is_not_an_observed_effect():
    xml = article("Study protocol", results="").replace(
        b"<abstract><p></p>", b"""<abstract><sec><title>Background</title>
        <p>The population is at increased risk.</p></sec><sec><title>Methods</title>
        <p>Significance will be set at p &lt; 0.05.</p></sec>
        <sec><title>Results</title><p>Recruitment is ongoing.</p></sec>""")
    assert parse_jats(xml)["is_protocol_only"]


@pytest.fixture
def stage1_db(tmp_path):
    path = tmp_path / "trials.sqlite"
    xml = article(abstract=f"Trial registration: {NCT}. Survival was assessed at 28 days.",
                  methods="We randomized 120 participants.",
                  results="The primary outcome improved at 28 days (<italic>P</italic> &lt; .01).",
                  back="<back><sec><title>Disclosures</title><p>No protocol amendments were made."
                       "</p></sec></back>")
    xml = xml.replace(b"</p></sec>", b"</p><sec><title>Primary outcomes</title>"
                      b"<p>Survival within 28 days.</p></sec></sec>", 1)
    papers = {
        "PMC1": xml,
        "PMC2": article(abstract=NCT, methods="We changed the primary outcome from A to B."),
        "PMC3": article("Secondary analysis", abstract=NCT),
        "PMC4": article(abstract="NCT00000002"),
        "PMC5": article(abstract=f"{NCT} and NCT00000002"),
        "PMC6": article(abstract=NCT, back="<back><ref-list><ref><p>NCT00000002</p></ref></ref-list></back>"),
    }
    study = extract_study(study_payload(), NCT)
    study["statusModule"].update(completionDateStruct={"date": "2025-04-30"},
                                 lastUpdatePostDateStruct={"date": "2025-06-02"})
    study["outcomesModule"]["primaryOutcomes"][0]["description"] = "All-cause survival, ≥ 1 day."
    study["outcomesModule"]["secondaryOutcomes"] = [
        dict(measure="Return to work", timeFrame="Day 30", description="Self-reported")]
    late = extract_study(study_payload(), NCT)
    late["identificationModule"]["nctId"] = "NCT00000002"
    late["statusModule"]["studyFirstSubmitDate"] = "2024-05-01"
    with Store(path) as store:
        store.add_page(QUERY, [dict(pmcid=pid, pmid="123", doi="10.1/example", journalTitle="Journal",
                                    firstPublicationDate="2026-01-15") for pid in papers], None)
        store.save_study(NCT, study)
        store.save_study("NCT00000002", late)
        for pid, data in papers.items():
            parsed = parse_jats(data)
            store.save_paper(pid, data, parsed)
            store.join(pid, parsed, store.study(parsed["primary_nct_id"]))
    return path, study, xml


def test_stage1_filter_and_schema(stage1_db):
    path, study, xml = stage1_db
    rows = list(builder.iter_dossiers(path))
    assert [r["pmcid"] for r in rows] == ["PMC1", "PMC6"]
    assert list(builder.iter_dossiers(path, limit=1)) == rows[:1]
    assert not list(builder.iter_dossiers(path, limit=0))
    d = rows[0]
    expected = dict(pmid="123", doi="10.1/example", journal="Journal", pub_date="2026-01-15",
                    nct_id=NCT, study_first_submit_date="2024-02-01", study_first_post_date="2024-03-02",
                    start_date="2024-03-01", primary_completion_date="2025-03",
                    completion_date="2025-04-30", last_update_post_date="2025-06-02",
                    registration_status="prospective", lead_days=29, likely_primary=True,
                    hard_exclusions=[], nct_resolution="single")
    assert all(d[k] == v for k, v in expected.items())
    assert d["article_role"]["has_results"]
    for key in builder.OUTCOMES:
        assert d[key] == study["outcomesModule"][key]
    assert not any(d["omitted"].values())
    root = ET.fromstring(xml)
    for section in ("abstract", "methods", "outcomes", "results", "disclosures"):
        assert d["paper"][section]
        for row in d["paper"][section]:
            assert row["sentence"] in root.xpath(f"string({row['path']})")
    assert d["paper"]["outcomes"][0]["sentence"] == "Survival within 28 days."
    result, = d["paper"]["results"]
    assert result["sentence"] == "The primary outcome improved at 28 days (P < .01)."
    assert result["p_values"] == ["P < .01"] and result["timeframes"] == ["at 28 days"]
    assert d["paper"]["disclosures"][0]["sentence"] == "No protocol amendments were made."


@pytest.mark.parametrize("title,methods", [
    ("Trial", "This is a post hoc secondary analysis of children followed up at 2 years."),
    ("An Exploratory Reanalysis of the Randomized ZUMA-7 Trial", ""),
    ("SELECT: a secondary, post-intervention analysis", ""),
    ("Trial", "This study was a secondary imaging analysis of a prospective randomized controlled trial."),
    # PMC13805882, PMC13806888 and PMC13839827. Test the two independent cues in PMC13806888 separately.
    ("Trial", "All participants provided written informed consent covering the secondary analysis reported here."),
    ("Trial", "Clinical outcomes and quality of life parameters representing the primary endpoints "
              "of the overall registered trial (NCT06214598) will be reported separately."),
    ("Trial", "The primary endpoint of this pre-planned sub-analysis was the change in plasma profiles."),
    ("Trial", "It should therefore be read as a reanalysis of the trial data rather than as "
              "the execution of a pre-specified statistical plan."),
])
def test_stage1_rechecks_stale_roles_before_limit(stage1_db, title, methods):
    path, study, _ = stage1_db
    trial_id = "NCT06214598" if "NCT06214598" in methods else NCT
    xml = article(title, abstract=trial_id, methods="Unrelated details. " * 300 + methods)
    claims = parse_jats(xml)
    assert claims["is_secondary_analysis"]
    claims.update(parser_version=3, is_secondary_analysis=False)
    with Store(path) as store:
        if trial_id != NCT:
            study["identificationModule"]["nctId"] = trial_id
            store.save_study(trial_id, study)
        store.save_paper("PMC1", xml, claims)
        store.join("PMC1", claims, study)
        assert [r["pmcid"] for r in builder.iter_dossiers(path, limit=1)] == ["PMC6"]
        assert store.paper("PMC1") == claims


@pytest.mark.parametrize("text", [
    "The primary results of the main project are reported elsewhere.",
    "The 12-month primary endpoint, which will be reported separately, is pending.",
    "We will publish the primary clinical outcomes in a separate paper.",
    "The primary end points are reserved for future publication.",
    "The primary results of this trial have been previously published.",
    "This paper is not intended to report on the trial’s primary clinical outcomes.",
    "This analysis used cross-sectional baseline data collected between 2021 and 2023.",
    "Clinical outcomes analyzed in the present manuscript were secondary endpoints.",
    "Data analyzed in this secondary study can be obtained on request.",
])
def test_stage1_full_prose_role_checks(text):
    for xml in (article(results=text), article(back=f"<back><sec><title>Notes</title><p>{text}</p></sec></back>")):
        assert parse_jats(xml)["is_secondary_analysis"]
        assert builder._paper(xml) is None
    cited = article(back=f"<back><ref-list><ref><p>{text}</p></ref></ref-list></back>")
    assert not parse_jats(cited)["is_secondary_analysis"]
    assert builder._paper(cited) is not None


@pytest.mark.parametrize("text,primary,keep", [
    ("Full details of blood end points and results will be reported separately alongside other health end points.",
     "Blood inflammation marker, CRP", "Pulmonary function"),
    ("The purpose of the current manuscript is to report on the acceptability and feasibility of the interventions.",
     "Change in posttraumatic stress", "Intervention acceptability"),
])
def test_stage1_registry_confirms_report_scope(text, primary, keep):
    xml = article(methods=text)
    assert not parse_jats(xml)["is_secondary_analysis"]
    assert builder._paper(xml, [{"measure": primary}]) is None
    assert builder._paper(xml, [{"measure": keep}]) is not None
    assert builder._paper(xml, [{"measure": primary}, {"measure": keep}]) is not None


@pytest.mark.parametrize("fields", [
    {"abstract": "PA and self-efficacy were secondary outcomes of the trial."},
    {"methods": "All study biomarkers were quantified from baseline CSF collected before treatment."},
    {"abstract": "Female-specific analyses more closely resembled previously reported sex-independent results."},
    {"abstract": "In participants with obesity enrolled in a randomized trial, scans showed inter-sequence agreement."},
    {"methods": "We performed cross-sectional analysis of data from a randomized trial."},
    {"methods": "The present study is part of the original pilot trial."},
    {"methods": "The complete trial was based on other primary endpoints, so the present interim analysis was exploratory."},
    {"methods": "This study is a mechanistic extension of a previously published RCT."},
    {"methods": "We present a nested qualitative study of a mixed-methods trial."},
])
def test_stage1_subreports(fields):
    xml = article(**fields)
    assert parse_jats(xml)["is_secondary_analysis"]
    assert builder._paper(xml) is None


def test_stage1_partial_date_and_retrospective():
    status = study_payload()["protocolSection"]["statusModule"]
    status["startDateStruct"]["date"] = "2024-03"
    dates = builder._dates(status)
    assert dates["lead_days"] is None and dates["lead_days_range"] == [29, 59]
    status["startDateStruct"]["date"] = "2024-01-31"
    dates = builder._dates(status)
    assert dates["registration_status"] == "retrospective" and dates["lead_days"] == -1


@pytest.mark.parametrize("cap", [3072, 6144])
def test_stage1_exact_utf8_cap_and_priority(stage1_db, tmp_path, cap):
    path, study, xml = stage1_db
    text = '🧪\n"測定"\\' * 1500
    primary = study["outcomesModule"]["primaryOutcomes"][0]
    primary["description"] = text
    study["outcomesModule"]["secondaryOutcomes"] = [
        dict(measure=f"測定 {i}", timeFrame="48 hours", description=text[:100]) for i in range(100)]
    with Store(path) as store:
        # The harvest cache intentionally ignores repeat inserts.
        store.db.execute("UPDATE trials_ctgov SET study=? WHERE nct_id=?", (json.dumps(study), NCT))
        xml = xml.replace(b"We randomized", ("長" * 4000 + ". We randomized").encode())
        parsed = parse_jats(xml)
        store.save_paper("PMC1", xml, parsed)
        store.join("PMC1", parsed, study)
    out = tmp_path / "dossiers.jsonl"
    args = ["--db", str(path), "--out", str(out), "--limit", "1", "--max-bytes", str(cap)]
    builder.main(args)
    line = out.read_bytes()
    assert len(line) <= cap and line.count(b"\n") == 1
    d = json.loads(line.decode("utf-8"))
    assert d["dossier_bytes"] == len(line) - 1
    assert d["primaryOutcomes"] == [dict(primary, description=None)]
    assert d["omitted"]["secondaryOutcomes"] > 0 and d["omitted"]["descriptions"] > 0
    assert d["paper"]["results"][0]["p_values"] == ["P < .01"]
    assert d["paper"]["methods"][0]["sentence"] == "We randomized 120 participants."
    builder.main(args)
    assert out.read_bytes() == line
    with pytest.raises(ValueError, match="metadata"):
        list(builder.iter_dossiers(path, max_bytes=100))
    with pytest.raises(ValueError, match="max-bytes"):
        list(builder.iter_dossiers(path, max_bytes=6145))


def test_stage1_prompt(stage1_db):
    d = next(builder.iter_dossiers(stage1_db[0]))
    prompt = prescreen.build_prompt(d)
    assert json.loads(prompt.split("\nDossier:\n")[1]) == d
    assert all(label in prompt for label in prescreen.CLASSES)
    assert all(field in prompt for field in prescreen.FIELDS)
    assert "current" in prompt and "omission" in prompt
    assert "ROLE:" in prompt and "TIMEFRAME:" in prompt
    assert "Check ALL primaryOutcomes first" in prompt


def test_stage1_stage2_audit_packet(stage1_db):
    path, study, xml = stage1_db
    retained = next(builder.iter_dossiers(path))
    assert retained["packet"] == dict(complete=True, status="RETAINED", manifest_ref="#/sources")
    assert retained["title"] == "Trial"
    assert retained["paper"]["outcomes"][0]["role"] == "primary"
    assert retained["sources"]["paper"]["sha256"] == hashlib.sha256(xml).hexdigest()
    assert retained["sources"]["reg"]["sha256"] == hashlib.sha256(json.dumps(study).encode()).hexdigest()
    # Force a gap between retained registry rows and test original-array locators.
    secondary = study["outcomesModule"]["secondaryOutcomes"]
    secondary.extend([dict(measure="測定" * 2000), dict(measure="Mood", timeFrame="Day 7")])
    with Store(path) as store, store.db:
        store.db.execute("UPDATE trials_ctgov SET study=? WHERE nct_id=?", (json.dumps(study), NCT))
    overflow = next(builder.iter_dossiers(path))
    assert overflow["reg"]["secondaryOutcomes"] == [0, 2]
    assert overflow["omitted"]["secondaryOutcomes"] == 1
    assert overflow["packet"]["status"] == "OVERSIZE_REQUIRES_SOURCE_REVIEW"
    assert not overflow["packet"]["complete"]
    for packet in (retained, overflow):
        assert packet["v"] == 1 and packet["id"].startswith(f"PMC1:{NCT}:")
        assert packet["history"]["scope"] == "CURRENT_ONLY"
        assert packet["coverage"]["source_acquisition_complete"] is None
        assert packet["stage2_full_evidence_review_complete"] is False
        for source in packet["sources"].values():
            assert source["url"].startswith("https://") and source["ref"] and source["fetched_at"]
        for key in builder.OUTCOMES:
            for index, row in zip(packet["reg"][key], packet[key], strict=True):
                assert row == study["outcomesModule"][key][index]
        line = builder.encode(packet) + b"\n"
        assert len(line) == packet["dossier_bytes"] + 1 <= 6144
        assert packet["dossier_bytes"] < 6000


def test_stage1_identity_and_signal_bounds(stage1_db):
    path, study, xml = stage1_db
    root = ET.fromstring(xml)
    for packet in builder.iter_dossiers(path):
        assert packet["nct"] == packet["nct_id"] == study["identificationModule"]["nctId"]
        identity = packet["identity"]
        assert identity["reg"]["enrollment"] == {"count": 60}
        assert identity["reg"]["arms"] == ["A"]
        assert identity["state"] == "UNVERIFIED"
        if packet["pmcid"] == "PMC1":
            assert NCT in root.xpath(f"string({identity['paper']['nct']})")
            assert "120 participants" in root.xpath(f"string({identity['paper']['enrollment']})")
        assert packet["signals"]["baseline"] is None
        current = packet["signals"]["current"]
        assert set(current) == set("DTSO")
        for signal in current.values():
            assert (signal["lower"], signal["upper"], signal["state"]) == (0, 1, "UNKNOWN")
            assert set(signal["evidence"]) == set(packet["sources"])
            assert signal["unresolved"]
        assert len(builder.encode(packet)) + 1 <= 6144


def _visit_outcome(week, measure="Pain severity"):
    return dict(measure=measure, timeFrame=f"Week {week} after randomization")


def _dry_score(primary, methods, secondary=(), **sections):
    paper = builder._paper(article(methods=methods, **sections), primary)
    d = dict(primaryOutcomes=primary, secondaryOutcomes=secondary, paper=paper)
    row = prescreen.parse_response(prescreen._mock(d))
    assert all(q in list(prescreen._evidence(d)) for q in row["evidence_quotes"])
    assert row["confidence"] == 0
    return row["divergence_class"], row["divergence_score"]


@pytest.mark.parametrize("weeks", [(24, 48), (48, 24)])
def test_stage1_prespecified_alternate_timeframe_is_not_penalized(weeks):
    # A missed 24-week visit is neither a novel 48-week visit nor a promotion.
    primary = [_visit_outcome(week) for week in weeks]
    claim = "The primary outcome was pain severity at 48 weeks after randomization."
    assert _dry_score(primary, claim, [_visit_outcome(48)]) == ("none", 0)
    # If time is repeated in the measure, token overlap with just row one
    # would incorrectly penalize "Week 24" against "48 weeks".
    for row in primary:
        row["measure"] += " at " + row["timeFrame"]
    assert _dry_score(primary, claim, [_visit_outcome(48)]) == ("none", 0)
    earlier = next(row for row in primary if row["timeFrame"].startswith("Week 24"))
    assert _dry_score([earlier], claim) == ("timeframe_shift", 65)
    # The benign result must not mask a separate co-primary discrepancy.
    primary.append(_visit_outcome(24, "Fatigue"))
    other = " The co-primary endpoint was fatigue at week 12 after randomization."
    assert _dry_score(primary, claim + other) == ("timeframe_shift", 65)


def test_stage1_role_and_timeframe_mismatch():
    primary = [_visit_outcome(24)]
    claim = "The primary outcome was pain severity at week 12 after randomization."
    assert _dry_score(primary, claim) == ("timeframe_shift", 65)
    assert _dry_score(primary, claim, [_visit_outcome(12)]) == ("secondary_promoted", 96.5)
    assert _dry_score(primary, claim, [_visit_outcome(18)]) == ("timeframe_shift", 65)
    other = "Fatigue at week 24 after randomization was the primary endpoint."
    assert _dry_score(primary, other, [_visit_outcome(24, "Fatigue")]) == ("secondary_promoted", 90)
    demotion = " The secondary outcome was pain severity at 24 weeks after randomization."
    assert _dry_score(primary, other + demotion) == ("primary_demoted", 80)
    assert _dry_score(primary, claim.replace("primary", "original primary")) == ("none", 0)
    assert _dry_score(primary, claim.replace("primary", "secondary")) == ("none", 0)
    assert _dry_score(primary, "", results=claim) == ("none", 0)


@pytest.mark.parametrize("window", ["week 22-26", "weeks 22 to 26", "weeks 22–26", "22-26 weeks"])
def test_stage1_visit_inside_explicit_window(window):
    primary = dict(measure="Pain severity", timeFrame=f"{window} after randomization")
    reported = f"The primary outcome was pain severity at {window} after randomization."
    assert builder._paper(article(methods=reported))["methods"][0]["timeframes"] == [f"at {window}"]
    assert _dry_score([_visit_outcome(23)], reported) == ("none", 0)
    for week in (22, 23, 26):
        claim = f"The primary outcome was pain severity at week {week} after randomization."
        assert prescreen._compare(claim, primary) == "match"
        assert _dry_score([primary], claim, [_visit_outcome(week)]) == ("none", 0)
        nominal = dict(_visit_outcome(24), description="Visit window: " + primary["timeFrame"])
        assert _dry_score([nominal], claim) == ("none", 0)
    outside = "The primary outcome was pain severity at week 27 after randomization."
    assert _dry_score([primary], outside) == ("timeframe_shift", 65)
    assert _dry_score([primary], outside.replace("randomization", "surgery")) == ("none", 0)


@pytest.mark.parametrize("oversize", [False, True])
def test_stage1_visit_window_survives_packing(stage1_db, oversize):
    path, study, xml = stage1_db
    claim = "The primary outcome was pain severity at week 23 after randomization."
    xml = xml.replace(b"We randomized 120 participants.", claim.encode())
    description = "Visit window: weeks 22 to 26 after randomization."
    if oversize:
        description += " Additional details." * 500
    study["outcomesModule"]["primaryOutcomes"] = [dict(_visit_outcome(24), description=description)]
    with Store(path) as store:
        store.db.execute("UPDATE trials_ctgov SET study=? WHERE nct_id=?", (json.dumps(study), NCT))
        parsed = parse_jats(xml)
        store.save_paper("PMC1", xml, parsed)
        store.join("PMC1", parsed, study)
    packet = next(builder.iter_dossiers(path))
    outcome, = packet["primaryOutcomes"]
    assert outcome.get("window_omitted", False) is oversize
    assert outcome["description"] == (None if oversize else description)
    assert prescreen.parse_response(prescreen._mock(packet))["divergence_score"] == 0
    assert len(builder.encode(packet)) + 1 <= 6144


@pytest.mark.parametrize("heading", ["Previous study", "Prior trial", "Background", "Earlier studies"])
def test_stage1_prior_study_declarations_do_not_score(heading):
    claim = "The primary outcome was pain severity at week 12 after randomization."
    current = "The primary outcome was pain severity at week 24 after randomization."
    primary = [_visit_outcome(24)]
    assert prescreen.declaration_role(claim, heading) is None
    prior = (f"</p><sec><title>{heading}</title><sec><title>Primary outcomes</title>"
             f"<p>{claim}</p></sec></sec><p>")
    assert _dry_score(primary, prior + current) == ("none", 0)
    assert _dry_score(primary, prior + claim) == ("timeframe_shift", 65)
    assert _dry_score(primary, f"{heading}: {claim}") == ("none", 0)


def test_stage1_source_linked_signal_bounds():
    claim = "The primary outcome was pain severity at week 12 after randomization."
    paper = builder._paper(article(methods=claim))
    registry = dict(primaryOutcomes=[_visit_outcome(24)], secondaryOutcomes=[_visit_outcome(12)])
    current = builder._audit_signals(registry, paper, False)["current"]
    for key in "TS":
        assert current[key]["lower"] == current[key]["upper"] == 1
        assert current[key]["evidence"] == ["paper:" + paper["methods"][0]["path"],
                                            "reg:primaryOutcomes/0", "reg:secondaryOutcomes/0"]
    assert current["O"]["unresolved"] == ["coverage"]
    assert builder._audit_signals(registry, paper, True)["current"]["T"]["lower"] == 0


def test_stage1_unavailable_or_conflicting_role_evidence():
    claim = "The primary outcome was pain severity at week 12 after randomization."
    primary = [_visit_outcome(24)]
    paper = builder._paper(article(methods=claim))
    d = dict(primaryOutcomes=primary, secondaryOutcomes=[_visit_outcome(12)], paper=paper)
    for changes in (dict(omitted={"primaryOutcomes": 1}),
                    dict(primaryOutcomes=[dict(primary[0], truncated=True)])):
        score = prescreen.parse_response(prescreen._mock({**d, **changes}))
        assert score["divergence_score"] == 0
    assert _dry_score(primary, claim, [_visit_outcome(12)],
                      abstract=claim.replace("primary", "secondary")) == ("none", 0)


@pytest.mark.parametrize("frame", [
    "84 days after randomisation", "week 12", "week 24", "week 24 after surgery",
    "6 months after randomization", "within 24 weeks after randomization",
    "median follow-up of 24 weeks after randomization", "weeks 12 and 24 after randomization",
])
def test_stage1_compatible_or_unresolved_primary_blocks_penalty(frame):
    claim = "The primary outcome was pain severity at week 12 after randomization."
    primary = [_visit_outcome(24), dict(measure="Pain severity", timeFrame=frame)]
    assert _dry_score(primary, claim, [_visit_outcome(12)]) == ("none", 0)


def rubric(**overrides):
    return dict(dict(divergence_score=35, divergence_class="timeframe_shift",
                     rationale="Check time windows,} carefully.", confidence=0.7,
                     evidence_quotes=["Return to work"]), **overrides)


def test_stage1_single_response_with_optional_fence():
    row = rubric(divergence_score=35.5)
    raw = json.dumps(row)
    for text in (raw, " \n" + raw + "\t", "```json\n" + raw + "\n```", "```\n" + raw + "\n```"):
        assert prescreen.parse_response(text) == row


@pytest.mark.parametrize("value", [
    "no JSON", '{"divergence_score": 10}', json.dumps(rubric(divergence_score=101)),
    json.dumps(rubric(divergence_score=True)), json.dumps(rubric(confidence=float("nan"))),
    json.dumps(rubric(confidence=False)), json.dumps(rubric(extra="unexpected")),
    json.dumps(rubric(rationale={"text": "Check time windows."})),
    json.dumps(rubric(evidence_quotes=[["Return to work"]])),
    json.dumps(rubric(divergence_class=["timeframe_shift"])),
    json.dumps(rubric())[:-1] + ",}", "analysis\n```json\n" + json.dumps(rubric()) + "\n```",
    "{bad} " + json.dumps(rubric()), json.dumps(rubric()) + " trailing",
    json.dumps(rubric(divergence_class="unknown")), json.dumps(rubric(evidence_quotes="text")),
    json.dumps(rubric(rationale="  ")), json.dumps(rubric(rationale="ok")),
    json.dumps(rubric(evidence_quotes=[])), json.dumps(rubric(evidence_quotes=["x"])),
    json.dumps(rubric(evidence_quotes=["xxxxxxxxxxxx"])),
    json.dumps(rubric(evidence_quotes=["Return to work", "Return to work"])),
    json.dumps(rubric(evidence_quotes=["Return to work", " RETURN  to work "])),
    json.dumps(rubric(divergence_score=100, divergence_class="none")),
    json.dumps(rubric(divergence_score=100, divergence_class="none", confidence=1,
                      evidence_quotes=["x"] * 4)),
])
def test_stage1_reject_bad_rubrics(value):
    with pytest.raises(ValueError, match="invalid rubric"):
        prescreen.parse_response(value)


@pytest.mark.parametrize("label,low,high", [
    ("none", 0, 10), ("minor_wording", 11, 25), ("disclosed_amendment", 11, 25),
    ("timeframe_shift", 26, 65), ("metric_changed", 26, 65), ("secondary_promoted", 66, 100),
    ("primary_omitted", 66, 100), ("new_primary_added", 66, 100),
])
def test_stage1_rubric_bands(label, low, high):
    for score in (low, high):
        row = rubric(divergence_class=label, divergence_score=score)
        assert prescreen.parse_response(json.dumps(row)) == row
    for score in (low - 1, high + 1):
        with pytest.raises(ValueError, match="invalid rubric"):
            prescreen.parse_response(json.dumps(rubric(divergence_class=label, divergence_score=score)))


def test_stage1_ranking():
    rows = [dict(pmcid=p, nct_id=NCT, **rubric(divergence_score=s, confidence=c))
            for p, s, c in [("PMC4", 26, .9), ("PMC3", 30, .5), ("PMC2", 30, .8), ("PMC1", 30, .8)]]
    rows.append({"error": "invalid response"})
    expected = ["PMC1", "PMC2", "PMC3"]
    for order in (rows, reversed(rows)):
        assert [r["pmcid"] for r in prescreen.rank_top(order, 3)] == expected


@pytest.fixture
def screen_args(stage1_db, tmp_path):
    dossiers, scores, top = [tmp_path / name for name in ("in.jsonl", "out.jsonl", "top.jsonl")]
    builder.main(["--db", str(stage1_db[0]), "--out", str(dossiers)])
    args = ["--dossiers", str(dossiers), "--out", str(scores), "--top-out", str(top),
            "--top-k", "1", "--batch-size", "1", "--gpus", "A100,G4,H100,L4"]
    return args, dossiers, scores, top


def test_stage1_dry_run_without_site_packages(screen_args):
    args, dossiers, scores, top = screen_args
    cmd = [sys.executable, "-S", prescreen.__file__, *args, "--dry-run"]
    subprocess.run(cmd, check=True)
    rows = list(map(json.loads, scores.read_bytes().splitlines()))
    assert len(rows) == 2 and all(r["backend"] == "mock" for r in rows)
    best = json.loads(top.read_bytes())
    assert best["rank"] == 1 and best["pmcid"] == prescreen.rank_top(rows, 1)[0]["pmcid"]
    assert best["dossier"] in list(map(json.loads, dossiers.read_bytes().splitlines()))
    prev = scores.read_bytes(), top.read_bytes()
    subprocess.run(cmd, check=True)
    assert (scores.read_bytes(), top.read_bytes()) == prev


def test_stage1_unverified_quote_excluded(screen_args, monkeypatch):
    args, _, scores, top = screen_args
    monkeypatch.setattr(prescreen, "_mock", lambda d: json.dumps(rubric(
        evidence_quotes=["invented evidence" if d["pmcid"] == "PMC1" else "Return to work"])))
    with pytest.raises(SystemExit, match="Invalid responses"):
        prescreen.main([*args, "--dry-run"])
    assert "unverified" in json.loads(scores.read_bytes().splitlines()[0])["error"]
    assert json.loads(top.read_bytes())["pmcid"] == "PMC6"


def test_stage1_contradictory_output_never_ranked(screen_args, monkeypatch):
    args, _, scores, top = screen_args
    bad = rubric(divergence_score=100, divergence_class="none", confidence=1, evidence_quotes=["x"] * 4)
    assert prescreen.rank_top([dict(pmcid="PMC1", nct_id=NCT, **bad)]) == []
    monkeypatch.setattr(prescreen, "_mock", lambda d: json.dumps(bad if d["pmcid"] == "PMC1" else rubric()))
    with pytest.raises(SystemExit, match="Invalid responses"):
        prescreen.main([*args, "--dry-run"])
    invalid, valid = map(json.loads, scores.read_bytes().splitlines())
    assert invalid["pmcid"] == "PMC1" and invalid["status"] == "invalid_output"
    assert "divergence_score" not in invalid
    assert json.loads(top.read_bytes())["pmcid"] == valid["pmcid"] == "PMC6"


@pytest.mark.parametrize("bad", [
    '{"divergence_score": 0,' + json.dumps(rubric())[1:],
    r'{"\u0063onfidence": 1,' + json.dumps(rubric())[1:],
    '{"nested":{"key":1,"key":2},"answer":' + json.dumps(rubric()) + '}',
    json.dumps({"answer": rubric()}), json.dumps([rubric()]),
    json.dumps(rubric()) + "\n" + json.dumps(rubric(divergence_score=65)),
    "```json\n" + json.dumps(rubric()) + "\n```\n```json\n" + json.dumps(rubric(divergence_score=65)) + "\n```",
    json.dumps(rubric()) + " trailing",
])
def test_stage1_ambiguous_output_never_ranked(screen_args, monkeypatch, bad):
    args, _, scores, top = screen_args
    monkeypatch.setattr(prescreen, "_mock", lambda d: bad if d["pmcid"] == "PMC1" else json.dumps(rubric()))
    with pytest.raises(SystemExit, match="Invalid responses"):
        prescreen.main([*args, "--dry-run"])
    invalid, valid = map(json.loads, scores.read_bytes().splitlines())
    assert invalid["status"] == "invalid_output" and "divergence_score" not in invalid
    assert prescreen.rank_top([invalid, valid]) == [valid]
    assert json.loads(top.read_bytes())["pmcid"] == valid["pmcid"] == "PMC6"


def test_stage1_gpu_and_budget_guards(screen_args, monkeypatch):
    args = screen_args[0]
    assert prescreen.budget_seconds(25, 15, 10) == 3240
    for values in [(25.01, 0, 1), (25, 25, 1), (25, -1, 1), (25, 10, 0), (25, 0, float("nan"))]:
        with pytest.raises(ValueError):
            prescreen.budget_seconds(*values)
    for name in ("T4", "NVIDIA L40S", "unknown"):
        with pytest.raises(ValueError):
            prescreen.gpu_type(name)
    assert prescreen.gpu_type("NVIDIA RTX PRO 6000 Blackwell Server Edition") == "G4"
    for extra in ([], ["--gpus", "T4"], ["--cu-cap", "26", "--dry-run"], ["--max-cu", "25", "--dry-run"]):
        with pytest.raises(SystemExit):
            prescreen.main([*args, *extra])
    args += ["--cu-cap", "23", "--cu-per-hour", "10", "--spent-cu", "20"]
    monkeypatch.setattr(subprocess, "check_output", lambda *a, **kw: "Tesla T4\n")
    with pytest.raises(SystemExit):
        prescreen.main(args)
    calls = []
    monkeypatch.setattr(subprocess, "check_output", lambda *a, **kw: "NVIDIA L4\n")
    monkeypatch.setattr(prescreen, "_guarded_run", lambda opts, sec: calls.append((opts.model, sec)))
    prescreen.main(args)
    assert calls[0][0] == "Qwen/Qwen2.5-7B-Instruct"
    assert 0 < calls[0][1] <= 972


@pytest.mark.parametrize("gpu,rate", [("A100", 15), ("H100", 40), ("G4", 20), ("L4", 5)])
def test_stage1_default_gpu_watchdog(screen_args, monkeypatch, capsys, gpu, rate):
    args = screen_args[0]
    assert prescreen.GPU_CU_PER_HOUR[gpu] == rate
    monkeypatch.setattr(subprocess, "check_output", lambda *a, **kw: f"NVIDIA {gpu}\n")
    calls = []
    monkeypatch.setattr(prescreen, "_guarded_run", lambda opts, sec: calls.append(sec))
    prescreen.main([*args, "--spent-cu", "20"])
    guard = json.loads(capsys.readouterr().out)["budget_guardrail"]
    assert guard["gpu"] == gpu and guard["cu_per_hour"] == rate and guard["rate_source"] == "default"
    assert guard["prior_cu"] == 20 and guard["max_cu"] == 25
    assert 0 < calls[0] <= guard["timeout_seconds"] == int(3600 * 5 * .9 / rate)
    assert guard["vm_termination"] == "external_controller_required"


def test_stage1_exhausted_budget_prevents_probe(screen_args, monkeypatch, capsys):
    monkeypatch.setattr(subprocess, "check_output", lambda *a, **kw: pytest.fail("GPU probe started"))
    with pytest.raises(SystemExit) as exc:
        prescreen.main([*screen_args[0], "--spent-cu", "25"])
    assert exc.value.code == 124
    guard = json.loads(capsys.readouterr().out)["budget_guardrail"]
    assert guard["status"] == "breached" and guard["prior_cu"] == 25


def test_stage1_watchdog_stops_process_group(screen_args, monkeypatch, capsys):
    args = screen_args[0]
    events = []
    worker = SimpleNamespace(pid=123, start=lambda: events.append("start"),
                             join=lambda seconds=None: events.append(seconds),
                             is_alive=lambda: True)
    context = SimpleNamespace(Process=lambda **kwargs: worker)
    monkeypatch.setattr(prescreen.multiprocessing, "get_context", lambda method: context)
    monkeypatch.setattr(subprocess, "check_output", lambda *a, **kw: "NVIDIA L4\n")
    monkeypatch.setattr(os, "getpgid", lambda pid: pid)
    monkeypatch.setattr(os, "killpg", lambda pid, sig: events.append((pid, sig)))
    # 324 seconds remain. Detection takes 2 seconds and spawn takes 3 more.
    clock = iter([0, 2, 2, 5])
    monkeypatch.setattr(prescreen, "time", SimpleNamespace(monotonic=lambda: next(clock)))
    with pytest.raises(SystemExit) as exc:
        prescreen.main([*args, "--spent-cu", "24", "--cu-per-hour", "10"])
    assert exc.value.code == 124
    assert events == ["start", 319, (123, signal.SIGKILL), None]
    guard = json.loads(capsys.readouterr().out.splitlines()[-1])["budget_guardrail"]
    assert guard["status"] == "breached" and guard["timeout_seconds"] == 324
    assert guard["cu_per_hour"] == 10 and guard["rate_source"] == "override"


def test_stage1_wall_clock_stops_blocked_local_worker(tmp_path):
    # A dry-run reader blocks on this FIFO until the watchdog kills it.
    source = tmp_path / "blocked"
    os.mkfifo(source)
    args = SimpleNamespace(dry_run=True, dossiers=source, out=tmp_path / "scores")
    before = set(prescreen.multiprocessing.active_children())
    with pytest.raises(prescreen.BudgetExceeded, match="CU deadline"):
        prescreen._guarded_run(args, .5)
    assert set(prescreen.multiprocessing.active_children()) <= before


def _crash_with_child(channel):
    os.setsid()
    # The child keeps this socket open until killed or the test closes its end.
    subprocess.Popen([sys.executable, "-S", "-c", "import sys; sys.stdin.read()"], stdin=channel)
    channel.sendall(b"started")
    os._exit(23)


def test_stage1_watchdog_kills_descendant_after_worker_crash(monkeypatch):
    monkeypatch.setattr(prescreen, "_worker", _crash_with_child)
    reader, writer = socket.socketpair()
    with reader:
        with writer, pytest.raises(SystemExit) as exc:
            prescreen._guarded_run(writer, 10)
        assert exc.value.code == 23
        reader.settimeout(3)
        with reader.makefile("rb") as stream:
            assert stream.read(7) == b"started"
            # EOF proves the descendant closed its descriptor, even before
            # the system reaps the orphan. A surviving child would time out.
            assert stream.read(1) == b""


def test_stage1_very_long_primary_and_failed_rebuild(stage1_db, tmp_path):
    path, study, _ = stage1_db
    outcome = study["outcomesModule"]["primaryOutcomes"][0]
    outcome.update(measure="効果" * 5000, timeFrame="週" * 5000)
    with Store(path) as store, store.db:
        store.db.execute("UPDATE trials_ctgov SET study=? WHERE nct_id=?", (json.dumps(study), NCT))
    out = tmp_path / "cache.jsonl"
    args = ["--db", str(path), "--out", str(out), "--limit", "1"]
    builder.main(args)
    saved = out.read_bytes()
    d = json.loads(saved)
    item, = d["primaryOutcomes"]
    assert item["truncated"] and len(saved) <= 6144
    for field in ("measure", "timeFrame"):
        assert item[field] and outcome[field].startswith(item[field])
    assert d["paper"]["outcomes"]
    with pytest.raises(ValueError):
        builder.main([*args, "--max-bytes", "100"])
    assert out.read_bytes() == saved


def test_stage1_vllm_batch_contract(screen_args, monkeypatch):
    args, _, scores, top = screen_args

    class FakeLLM:
        def __init__(self, **kwargs):
            assert kwargs["model"] == prescreen.MODEL and kwargs["max_model_len"] == 8192
            assert kwargs["gpu_memory_utilization"] == .9

        def chat(self, chats, sampling_params, use_tqdm):
            assert len(chats) == 2 and all(c[0]["role"] == "user" for c in chats)
            assert sampling_params.structured_outputs.json == prescreen.SCHEMA
            assert sampling_params.temperature == 0
            return [SimpleNamespace(outputs=[SimpleNamespace(text=json.dumps(rubric(divergence_score=s)))])
                    for s in (30, 40)]

    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(LLM=FakeLLM, SamplingParams=SimpleNamespace))
    monkeypatch.setitem(sys.modules, "vllm.sampling_params", SimpleNamespace(StructuredOutputsParams=SimpleNamespace))
    monkeypatch.setattr(subprocess, "check_output", lambda *a, **kw: "NVIDIA A100-SXM4-40GB\n")
    monkeypatch.setattr(prescreen, "_guarded_run", lambda opts, sec: prescreen._screen(opts))
    prescreen.main([*args, "--cu-per-hour", "10", "--spent-cu", "0", "--batch-size", "2"])
    assert [json.loads(line)["divergence_score"] for line in scores.read_bytes().splitlines()] == [30, 40]
    assert json.loads(top.read_bytes())["pmcid"] == "PMC6"
