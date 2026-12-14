"""Durable page ordering and independent paper, study and screening checkpoints."""

import json
import sqlite3
import tempfile
import zlib
from collections import Counter
from pathlib import Path

from .clients import registration_timing
from .jats_parser import PARSER_VERSION

DEFAULT_DB = Path(tempfile.gettempdir()) / "track_b_sweep" / "trials.sqlite"

SCHEMA = """
CREATE TABLE IF NOT EXISTS trials_epmc (
    pmcid TEXT PRIMARY KEY, metadata TEXT NOT NULL, xml_zlib BLOB, claims TEXT, error TEXT,
    fetched_at TEXT
);
CREATE TABLE IF NOT EXISTS trials_ctgov (
    nct_id TEXT PRIMARY KEY, study TEXT NOT NULL, fetched_at TEXT DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS joined_records (
    pmcid TEXT PRIMARY KEY REFERENCES trials_epmc, primary_nct_id TEXT,
    nct_resolution TEXT NOT NULL, likely_primary INTEGER NOT NULL,
    registration TEXT NOT NULL, first_post TEXT NOT NULL, hard_exclusions TEXT NOT NULL,
    registry_error TEXT
);
CREATE TABLE IF NOT EXISTS harvest_cursor (
    query TEXT PRIMARY KEY, next_cursor TEXT
);
CREATE TABLE IF NOT EXISTS cohort (
    query TEXT NOT NULL, position INTEGER NOT NULL, pmcid TEXT REFERENCES trials_epmc,
    metadata TEXT NOT NULL, PRIMARY KEY(query, position), UNIQUE(query, pmcid)
);
"""


def screen(claims, study=None, registry_error=None):
    """Keep paper roles, timing and disclosure separate, including overlapping flags."""
    flags = [key for key in ("is_secondary_analysis", "is_protocol_only", "is_review_or_meta")
             if claims[key]]
    likely = bool(claims["primary_nct_id"] and claims["has_results"] and not flags)
    if claims["has_explicit_amendment_disclosure"]:
        flags.append("has_explicit_amendment_disclosure")
    status = study["statusModule"] if study else {}
    return (claims["primary_nct_id"], claims["nct_resolution"], likely,
            registration_timing(status), registration_timing(status, posted=True),
            json.dumps(flags), registry_error)


class Store:
    def __init__(self, path=DEFAULT_DB):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path, timeout=10)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA foreign_keys=ON")
        self.db.executescript(SCHEMA)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.db.close()

    def cursor(self, query):
        row = self.db.execute("SELECT next_cursor FROM harvest_cursor WHERE query=?", (query,)).fetchone()
        return row[0] if row else "*"

    def size(self, query):
        return self.db.execute("SELECT count(*) FROM cohort WHERE query=?", (query,)).fetchone()[0]

    def add_page(self, query, rows, next_cursor):
        # Commit the entire page with its continuation, including the unused tail.
        with self.db:
            offset = self.size(query)
            for row in rows:
                pmcid = row.get("pmcid") or None
                metadata = json.dumps(row)
                if pmcid:
                    self.db.execute("INSERT OR IGNORE INTO trials_epmc(pmcid,metadata) VALUES (?,?)",
                                    (pmcid, metadata))
                inserted = self.db.execute("INSERT OR IGNORE INTO cohort VALUES (?,?,?,?)",
                                           (query, offset + 1, pmcid, metadata))
                offset += inserted.rowcount
            self.db.execute("INSERT OR REPLACE INTO harvest_cursor VALUES (?,?)", (query, next_cursor))

    def pending(self, query, limit):
        return self.db.execute("""
            SELECT c.pmcid FROM cohort c JOIN trials_epmc e USING(pmcid)
            LEFT JOIN joined_records j USING(pmcid)
            WHERE c.query=? AND c.position<=? AND c.pmcid IS NOT NULL
            AND (j.pmcid IS NULL OR j.registry_error IS NOT NULL
                 OR json_extract(e.claims,'$.parser_version') IS NOT ?) ORDER BY c.position
            """, (query, limit, PARSER_VERSION)).fetchall()

    def paper(self, pmcid):
        row = self.db.execute("SELECT claims FROM trials_epmc WHERE pmcid=?", (pmcid,)).fetchone()
        return json.loads(row[0]) if row and row[0] else None

    def cached_xml(self, pmcid):
        row = self.db.execute("SELECT xml_zlib FROM trials_epmc WHERE pmcid=?", (pmcid,)).fetchone()
        return zlib.decompress(row[0]) if row and row[0] else None

    def save_paper(self, pmcid, xml, claims):
        with self.db:
            self.db.execute("DELETE FROM joined_records WHERE pmcid=?", (pmcid,))
            self.db.execute("""UPDATE trials_epmc SET xml_zlib=?, claims=?, error=NULL,
                               fetched_at=coalesce(fetched_at,CURRENT_TIMESTAMP) WHERE pmcid=?""",
                            (zlib.compress(xml, 3), json.dumps(claims), pmcid))

    def save_error(self, pmcid, error):
        with self.db:
            self.db.execute("UPDATE trials_epmc SET error=? WHERE pmcid=?", (error, pmcid))

    def study(self, nct):
        row = self.db.execute("SELECT study FROM trials_ctgov WHERE nct_id=?", (nct,)).fetchone()
        return json.loads(row[0]) if row else None

    def save_study(self, nct, study):
        with self.db:
            self.db.execute("INSERT OR IGNORE INTO trials_ctgov(nct_id,study) VALUES (?,?)",
                            (nct, json.dumps(study)))

    def join(self, pmcid, claims, study=None, error=None):
        with self.db:
            self.db.execute("INSERT OR REPLACE INTO joined_records VALUES (?,?,?,?,?,?,?,?)",
                            (pmcid, *screen(claims, study, error)))

    def summary(self, query, limit):
        rows = self.db.execute("""
            SELECT c.pmcid, e.error, json_array_length(e.claims,'$.nct_ids') AS num_ids,
                   j.nct_resolution, j.likely_primary, j.registration, j.first_post,
                   j.hard_exclusions, j.registry_error
            FROM cohort c LEFT JOIN trials_epmc e USING(pmcid) LEFT JOIN joined_records j USING(pmcid)
            WHERE c.query=? AND c.position<=? ORDER BY c.position
            """, (query, limit)).fetchall()
        parsed = [r for r in rows if r["num_ids"] is not None]
        joined = [r for r in parsed if r["nct_resolution"]]
        primary = [r for r in joined if r["likely_primary"]]
        flags = [json.loads(r["hard_exclusions"]) for r in joined]
        timing = Counter(r["registration"] for r in primary)
        return dict(selected=len(rows), fetched=len(parsed), missing_pmcid=sum(not r["pmcid"] for r in rows),
                    xml_errors=sum(bool(r["error"]) for r in rows),
                    registry_errors=sum(bool(r["registry_error"]) for r in joined),
                    single_cited=sum(r["num_ids"] == 1 for r in parsed),
                    resolution=dict(Counter(r["nct_resolution"] for r in joined)),
                    likely_primary=len(primary), prospective=timing["prospective"],
                    submission=dict(timing), posting=dict(Counter(r["first_post"] for r in primary)),
                    hard_excluded=sum(bool(f) for f in flags),
                    exclusions=dict(Counter(key for f in flags for key in f)),
                    prospective_after_exclusions=sum(r["registration"] == "prospective" and
                                                      r["hard_exclusions"] == "[]" for r in primary))
