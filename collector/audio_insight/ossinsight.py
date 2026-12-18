# Part of audio-insight
#
# SPDX-FileCopyrightText: 2026 Jamie Bullock
# SPDX-License-Identifier: Zlib

"""Deleted-repo estimate and seed coverage check from the OSSInsight (PingCAP) `github_repos` release.

The release keeps repos that have since been deleted, with their name, description and topics. Repos created in the
chosen months pass the audio gate on those fields alone (no README or build files), and each is then looked up by its
legacy GraphQL id: an id that no longer resolves is a repo deleted or made private. Renamed repos keep their id.
"""

import base64
import datetime as dt
import json
from collections.abc import Callable, Iterator
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import duckdb
from pydantic import BaseModel

from .classify import Inputs, gate, load_taxonomy, passes
from .discover import month_range
from .github import GitHub
from .precision import wilson
from .store import Store

FIRST_MONTH = "2018-01"
# The release's newest created_at is 2026-10-22.
LAST_MONTH = "2026-10"
CHECK_BATCH = 100
FETCH_ROWS = 50_000
SCAN_THREADS = 2
SCAN_MEMORY = "1GB"


class Candidate(BaseModel):
    database_id: int
    full_name: str
    created_at: str
    description: str | None
    topics: list[str]
    evidence: list[str]


class FileScan(BaseModel):
    name: str
    rows: int
    undated: int
    candidates: list[Candidate]


def repo_files(data: Path) -> list[Path]:
    return sorted((data / "github_repos").glob("github_repos-*.parquet"), key=lambda p: int(p.stem.rsplit("-", 1)[1]))


def topics_file(data: Path) -> Path:
    return data / "github_repo_topics" / "github_repo_topics-0.parquet"


def _bounds(first: str, last: str) -> tuple[str, str]:
    months = month_range(first, last)
    return months[0][0].isoformat(), (months[-1][1] + dt.timedelta(days=1)).isoformat()


def _rows(con: duckdb.DuckDBPyConnection) -> Iterator[tuple]:
    while batch := con.fetchmany(FETCH_ROWS):
        yield from batch


def scan_file(path: Path, topics: Path, first: str, last: str, rules: dict) -> FileScan:
    """Non-fork repos created in the months first..last whose name, description and topics pass the audio gate."""
    tax = load_taxonomy(rules)
    start, end = _bounds(first, last)
    con = duckdb.connect(config={"threads": SCAN_THREADS, "memory_limit": SCAN_MEMORY})
    undated = con.execute(
        "SELECT count(*) FROM read_parquet(?) WHERE created_at IS NULL AND NOT coalesce(is_fork, false)", [str(path)]
    ).fetchone()[0]
    lo, hi = con.execute("SELECT min(repo_id), max(repo_id) FROM read_parquet(?)", [str(path)]).fetchone()
    con.execute("""
        WITH t AS (SELECT repo_id, list(topic ORDER BY topic) AS topics FROM read_parquet(?)
                   WHERE repo_id BETWEEN ? AND ? AND topic IS NOT NULL GROUP BY repo_id)
        SELECT r.repo_id, r.repo_name, r.created_at, r.description, coalesce(t.topics, [])
        FROM read_parquet(?) r LEFT JOIN t USING (repo_id)
        WHERE NOT coalesce(r.is_fork, false) AND r.repo_name IS NOT NULL AND r.created_at >= ? AND r.created_at < ?
    """, [str(topics), lo, hi, str(path), start, end])
    rows, found = 0, []
    for repo_id, name, created, description, repo_topics in _rows(con):
        rows += 1
        inputs = Inputs(full_name=name, description=description, topics=repo_topics, readme=None, build={},
                        readme_bytes=None, commits_by_90d=None, commit_count=None, template_source=None)
        evidence = gate(inputs, tax)
        if passes(evidence):
            found.append(Candidate(database_id=repo_id, full_name=name, created_at=f"{created:%Y-%m-%dT%H:%M:%SZ}",
                                   description=description, topics=repo_topics, evidence=evidence))
    con.close()
    return FileScan(name=path.name, rows=rows, undated=undated, candidates=found)


def scan(store: Store, data: Path, first: str, last: str, rules: dict, workers: int,
         log: Callable[[str], None]) -> None:
    """Scan every file not yet scanned for these months, recording each file's candidates as it finishes."""
    months = f"{first}..{last}"
    done = {row[0] for row in store.db.execute("SELECT name FROM ossinsight_files WHERE months = ?", (months,))}
    todo = [p for p in repo_files(data) if p.name not in done]
    with ProcessPoolExecutor(workers) as pool:
        futures = [pool.submit(scan_file, p, topics_file(data), first, last, rules) for p in todo]
        for future in futures:
            result = future.result()
            with store.transaction():
                for c in result.candidates:
                    store.db.execute("INSERT OR IGNORE INTO ossinsight_repos VALUES (?, ?, ?, ?, ?, ?, NULL, NULL)",
                                     (c.database_id, c.full_name, c.created_at, c.description, json.dumps(c.topics),
                                      json.dumps(c.evidence)))
                store.db.execute("INSERT INTO ossinsight_files VALUES (?, ?, ?, ?, ?, ?)",
                                 (result.name, months, result.rows, result.undated, len(result.candidates),
                                  dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")))
            log(f"{result.name}: {result.rows} repos in range, {result.undated} without a creation date, "
                f"{len(result.candidates)} pass the gate")


def legacy_id(database_id: int) -> str:
    return base64.b64encode(f"010:Repository{database_id}".encode()).decode()


def presence_query(ids: list[int]) -> str:
    parts = [f"r{i}: node(id: {json.dumps(legacy_id(d))}) {{ id }}" for i, d in enumerate(ids)]
    return "query {\n" + "\n".join(parts) + "\n}"


def check(store: Store, gh: GitHub, now: dt.datetime) -> tuple[int, int]:
    """Look up every candidate not yet checked; returns (checked, unchecked after an error other than NOT_FOUND)."""
    ids = [row[0] for row in store.db.execute(
        "SELECT database_id FROM ossinsight_repos WHERE checked_at IS NULL ORDER BY database_id")]
    checked = unclear = 0
    for k in range(0, len(ids), CHECK_BATCH):
        chunk = ids[k:k + CHECK_BATCH]
        body = gh.graphql(presence_query(chunk))
        errors = {e["path"][0]: e for e in body.get("errors") or [] if e.get("path")}
        with store.transaction():
            for i, database_id in enumerate(chunk):
                alias = f"r{i}"
                if body["data"].get(alias) is not None:
                    present = 1
                elif errors.get(alias, {}).get("type") == "NOT_FOUND":
                    present = 0
                else:
                    unclear += 1
                    continue
                store.db.execute("UPDATE ossinsight_repos SET present = ?, checked_at = ? WHERE database_id = ?",
                                 (present, now.strftime("%Y-%m-%dT%H:%M:%SZ"), database_id))
                checked += 1
    return checked, unclear


class Cohort(BaseModel):
    month: str
    gated: int
    gone: int
    gone_low: float
    gone_high: float
    present: int
    found: int
    found_low: float
    found_high: float
    found_gone: int
    unchecked: int


def cohorts(store: Store, first: str, last: str) -> list[Cohort]:
    """Per creation month: gated repos, how many are gone, and how many of those still present discovery found.

    `found_gone` counts repos the collector found that no longer resolve by legacy id; it should be about zero, and a
    large value means the lookup itself is failing.
    """
    start, end = _bounds(first, last)
    rows = store.db.execute("""
        SELECT substr(o.created_at, 1, 7) AS month, count(*), coalesce(sum(o.present = 0), 0),
               coalesce(sum(o.present = 1), 0), coalesce(sum(o.present = 1 AND r.id IS NOT NULL), 0),
               coalesce(sum(o.present = 0 AND r.id IS NOT NULL), 0), coalesce(sum(o.present IS NULL), 0)
        FROM ossinsight_repos o LEFT JOIN repos r ON r.database_id = o.database_id
        WHERE o.created_at >= ? AND o.created_at < ?
        GROUP BY month ORDER BY month
    """, (start, end)).fetchall()
    out = []
    for month, gated, gone, present, found, found_gone, unchecked in rows:
        checked = gated - unchecked
        gone_low, gone_high = wilson(gone, checked) if checked else (0.0, 0.0)
        found_low, found_high = wilson(found, present) if present else (0.0, 0.0)
        out.append(Cohort(month=month, gated=gated, gone=gone, gone_low=gone_low, gone_high=gone_high,
                          present=present, found=found, found_low=found_low, found_high=found_high,
                          found_gone=found_gone, unchecked=unchecked))
    return out
