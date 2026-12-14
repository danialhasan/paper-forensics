"""Public, unauthenticated Europe PMC and ClinicalTrials.gov v2 reads."""

import asyncio
import calendar
import re
import time
from datetime import date
from email.utils import parsedate_to_datetime

import httpx

EPMC = "https://www.ebi.ac.uk/europepmc/webservices/rest"
CTGOV = "https://clinicaltrials.gov/api/v2/studies"
MODULES = (
    "identificationModule", "statusModule", "designModule", "conditionsModule",
    "armsInterventionsModule", "outcomesModule", "referencesModule",
)


def search_query(date_from: str, date_to: str) -> str:
    if date.fromisoformat(date_from) > date.fromisoformat(date_to):
        raise ValueError("date-from must not exceed date-to")
    return ('ACCESSION_TYPE:nct AND OPEN_ACCESS:y AND PUB_TYPE:"Randomized Controlled Trial" '
            f'AND FIRST_PDATE:[{date_from} TO {date_to}]')


def extract_study(payload: dict, nct_id: str) -> dict:
    protocol = payload["protocolSection"]
    if protocol["identificationModule"]["nctId"] != nct_id:
        raise ValueError("registry ID mismatch")
    study = {key: protocol.get(key, {}) for key in MODULES}
    # v2 uses a date struct for posting and a scalar for submission.
    status = study["statusModule"].copy()
    status.setdefault("studyFirstPostDate", status.get("studyFirstPostDateStruct", {}).get("date"))
    study["statusModule"] = status
    return study


def _bounds(value: str) -> tuple[date, date]:
    if len(value) == 4:
        return date(int(value), 1, 1), date(int(value), 12, 31)
    if len(value) == 7:
        first = date.fromisoformat(value + "-01")
        return first, first.replace(day=calendar.monthrange(first.year, first.month)[1])
    day = date.fromisoformat(value)
    return day, day


def registration_timing(status: dict, *, posted: bool = False) -> str:
    """Strictly before start. Preserve unresolved precision and estimated starts."""
    start = status.get("startDateStruct", {})
    event = status.get("studyFirstSubmitDate")
    if posted:
        event = status.get("studyFirstPostDate") or status.get("studyFirstPostDateStruct", {}).get("date")
    if not event or not start.get("date"):
        return "unknown"
    if start.get("type") == "ESTIMATED":
        return "estimated_start"
    try:
        lo, hi = _bounds(event)
        earliest, latest = _bounds(start["date"])
    except ValueError:
        return "unknown"
    if hi < earliest:
        return "prospective"
    if lo > latest:
        return "retrospective"
    return "same_day" if lo == hi == earliest == latest else "overlap"


def _retry_after(value: str) -> float:
    try:
        return float(value)
    except ValueError:
        try:
            return parsedate_to_datetime(value).timestamp() - time.time()
        except (TypeError, ValueError, OverflowError):
            return 0


class Clients:
    def __init__(self, concurrency: int = 6, *, transport=None):
        if concurrency < 1:
            raise ValueError("concurrency must be positive")
        self._slots = asyncio.Semaphore(concurrency)
        self._http = httpx.AsyncClient(
            transport=transport, follow_redirects=True, trust_env=False,
            timeout=httpx.Timeout(60, connect=10, write=10, pool=10),
            limits=httpx.Limits(max_connections=concurrency),
            headers={"User-Agent": "OpenScience-TrialReports/1.0 (academic research; public data)"},
        )
        self._pacing = {base: asyncio.Lock() for base in (EPMC, CTGOV)}
        self._next = dict.fromkeys(self._pacing, 0.0)
        self.retries = 0

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        await self._http.aclose()

    async def _get(self, base, path, **params):
        for attempt in range(5):
            delay = 2 ** attempt
            try:
                async with self._slots:
                    async with self._pacing[base]:
                        while self._next[base] > time.monotonic():
                            await asyncio.sleep(self._next[base] - time.monotonic())
                        self._next[base] = time.monotonic() + 0.34
                    response = await self._http.get(f"{base}/{path}", params=params)
                response.raise_for_status()
                return response
            except httpx.HTTPStatusError as error:
                code = error.response.status_code
                if attempt == 4 or (code != 429 and code < 500):
                    raise
                delay = max(delay, _retry_after(error.response.headers.get("Retry-After", "")))
                if code == 429:
                    self._next[base] = max(self._next[base], time.monotonic() + delay)
            except httpx.TransportError:
                if attempt == 4:
                    raise
            self.retries += 1
            await asyncio.sleep(delay)

    async def search(self, query: str, cursor: str = "*", page_size: int = 100):
        response = await self._get(EPMC, "search", query=query, format="json",
                                   resultType="lite", cursorMark=cursor, pageSize=page_size)
        data = response.json()
        rows = data["resultList"]["result"]
        next_cursor = data.get("nextCursorMark")
        return rows, next_cursor if rows and next_cursor != cursor else None

    async def full_text(self, pmcid: str) -> bytes:
        if not re.fullmatch(r"PMC[0-9]+", pmcid):
            raise ValueError("invalid PMCID")
        return (await self._get(EPMC, f"{pmcid}/fullTextXML")).content

    async def study(self, nct_id: str) -> dict:
        if not re.fullmatch(r"NCT[0-9]{8}", nct_id):
            raise ValueError("invalid NCT identifier")
        return extract_study((await self._get(CTGOV, nct_id)).json(), nct_id)
