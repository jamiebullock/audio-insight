# Part of audio-insight
#
# SPDX-FileCopyrightText: 2026 Jamie Bullock
# SPDX-License-Identifier: Zlib

"""Deleted-repo estimate and seed coverage check from the OSSInsight (PingCAP) `github_repos` release.

The release keeps repos that have since been deleted. Repos deleted before OSSInsight refreshed them have a name but no
creation date, description or topics, so every row is gated on its name alone, and a row without a creation date takes
its creation month from its repo id, which rises with creation time. Rows with a date are also gated on name,
description and topics, for a second figure. Each candidate is then looked up by its legacy GraphQL id: an id that no
longer resolves is a repo deleted or made private. Renamed repos keep their id.
"""

import base64
import bisect
import datetime as dt
import json
from collections.abc import Callable, Iterator
from concurrent.futures import ProcessPoolExecutor
from itertools import accumulate
from pathlib import Path

import duckdb
from pydantic import BaseModel

from .classify import Inputs, Taxonomy, gate, load_taxonomy, passes
from .discover import FIRST_MONTH, month_range
from .github import GitHub
from .precision import wilson
from .store import Store

# The release's newest created_at is 2026-10-22.
LAST_MONTH = "2026-10"
CHECK_BATCH = 100
FETCH_ROWS = 50_000
SCAN_THREADS = 2
SCAN_MEMORY = "1GB"
NON_FORK = "NOT coalesce(is_fork, false)"
# Three undated rows in the release have an empty repo_name.
NAMED = "contains(repo_name, '/')"


class Candidate(BaseModel):
    database_id: int
    full_name: str
    month: str
    created_at: str | None
    description: str | None
    topics: list[str]
    name_evidence: list[str]
    evidence: list[str] | None


class FileScan(BaseModel):
    name: str
    dated: int
    undated_in_range: int
    undated: int
    candidates: list[Candidate]


Bounds = list[tuple[str, int | None]]


def repo_files(data: Path) -> list[Path]:
    return sorted((data / "github_repos").glob("github_repos-*.parquet"), key=lambda p: int(p.stem.rsplit("-", 1)[1]))


def topics_file(data: Path) -> Path:
    return data / "github_repo_topics" / "github_repo_topics-0.parquet"


def _connect() -> duckdb.DuckDBPyConnection:
    return duckdb.connect(config={"threads": SCAN_THREADS, "memory_limit": SCAN_MEMORY})


def _month_starts(first: str, last: str) -> list[dt.date]:
    months = month_range(first, last)
    return [start for start, _ in months] + [months[-1][1] + dt.timedelta(days=1)]


def month_bounds(data: Path, first: str, last: str) -> Bounds:
    """The first repo id of each month first..last and of the month after, None when no dated repo comes later.

    A month starts at the k-th smallest id among rows with a creation date, where k is the number of those rows created
    before the month, so a few ids out of creation order do not move a boundary.
    """
    con = _connect()
    files = repo_files(data)
    by_month: dict[str, int] = {}
    per_file = []
    for f in files:
        counts = con.execute("SELECT strftime(created_at, '%Y-%m'), count(*) FROM read_parquet(?) "
                             "WHERE created_at IS NOT NULL GROUP BY 1", [str(f)]).fetchall()
        for month, n in counts:
            by_month[month] = by_month.get(month, 0) + n
        per_file.append(sum(n for _, n in counts))
    file_starts = [0, *accumulate(per_file)]
    bounds = []
    for start in _month_starts(first, last):
        month = f"{start:%Y-%m}"
        rank = sum(n for m, n in by_month.items() if m < month)
        k = bisect.bisect_right(file_starts, rank) - 1
        first_id = None
        if k < len(files):
            first_id = con.execute("SELECT repo_id FROM read_parquet(?) WHERE created_at IS NOT NULL ORDER BY repo_id "
                                   "LIMIT 1 OFFSET ?", [str(files[k]), rank - file_starts[k]]).fetchone()[0]
        bounds.append((month, first_id))
    con.close()
    return bounds


def month_of(repo_id: int, bounds: Bounds) -> str | None:
    """The month whose id range holds `repo_id`, from bounds as month_bounds gives them."""
    month = None
    for name, first_id in bounds[:-1]:
        if first_id is None or first_id > repo_id:
            break
        month = name
    end = bounds[-1][1]
    return month if end is None or repo_id < end else None


def _rows(con: duckdb.DuckDBPyConnection) -> Iterator[tuple]:
    while batch := con.fetchmany(FETCH_ROWS):
        yield from batch


def _inputs(name: str, description: str | None, topics: list[str]) -> Inputs:
    return Inputs(full_name=name, description=description, topics=topics, readme=None, build={}, readme_bytes=None,
                  commits_by_90d=None, commit_count=None, template_source=None)


def _candidate(tax: Taxonomy, bounds: Bounds, repo_id: int, name: str, created: dt.datetime | None,
               description: str | None, topics: list[str]) -> Candidate | None:
    evidence = gate(_inputs(name, description, topics), tax) if created else None
    if evidence is not None and not evidence:
        return None
    name_evidence = gate(_inputs(name, None, []), tax)
    if not passes(name_evidence) and not (evidence and passes(evidence)):
        return None
    month = f"{created:%Y-%m}" if created else month_of(repo_id, bounds)
    return Candidate(database_id=repo_id, full_name=name, month=month,
                     created_at=f"{created:%Y-%m-%dT%H:%M:%SZ}" if created else None, description=description,
                     topics=topics, name_evidence=name_evidence, evidence=evidence)


def scan_file(path: Path, topics: Path, bounds: Bounds, rules: dict) -> FileScan:
    """Candidates among the non-fork rows created in the bounded months, by creation date or else by repo id."""
    tax = load_taxonomy(rules)
    starts = _month_starts(bounds[0][0], bounds[-2][0])
    first_id, end_id = bounds[0][1], bounds[-1][1]
    con = _connect()
    in_range = "? IS NOT NULL AND repo_id >= ? AND (? IS NULL OR repo_id < ?)"
    id_args = [first_id, first_id, end_id, end_id]
    undated, undated_in_range = con.execute(
        f"SELECT count(*), count(*) FILTER (WHERE {in_range}) FROM read_parquet(?) "
        f"WHERE created_at IS NULL AND {NON_FORK} AND {NAMED}", [*id_args, str(path)]).fetchone()
    lo, hi = con.execute("SELECT min(repo_id), max(repo_id) FROM read_parquet(?)", [str(path)]).fetchone()
    con.execute(f"""
        WITH t AS (SELECT repo_id, list(topic ORDER BY topic) AS topics FROM read_parquet(?)
                   WHERE repo_id BETWEEN ? AND ? AND topic IS NOT NULL GROUP BY repo_id)
        SELECT repo_id, r.repo_name, r.created_at, r.description, coalesce(t.topics, [])
        FROM read_parquet(?) r LEFT JOIN t USING (repo_id)
        WHERE {NON_FORK} AND {NAMED}
          AND ((r.created_at >= ? AND r.created_at < ?) OR (r.created_at IS NULL AND {in_range}))
    """, [str(topics), lo, hi, str(path), starts[0], starts[-1], *id_args])
    dated, found = 0, []
    for repo_id, name, created, description, repo_topics in _rows(con):
        dated += created is not None
        candidate = _candidate(tax, bounds, repo_id, name, created, description, repo_topics)
        if candidate:
            found.append(candidate)
    con.close()
    return FileScan(name=path.name, dated=dated, undated_in_range=undated_in_range, undated=undated, candidates=found)


def scan(store: Store, data: Path, first: str, last: str, rules: dict, workers: int,
         log: Callable[[str], None]) -> None:
    """Scan every file not yet scanned for these months, recording each file's candidates as it finishes."""
    months = f"{first}..{last}"
    done = {row[0] for row in store.db.execute("SELECT name FROM ossinsight_scanned WHERE months = ?", (months,))}
    todo = [p for p in repo_files(data) if p.name not in done]
    if not todo:
        return
    bounds = month_bounds(data, first, last)
    with store.transaction():
        store.db.executemany("INSERT OR REPLACE INTO ossinsight_months VALUES (?, ?)", bounds)
    log(f"month boundaries by repo id: {bounds[0][0]} from {bounds[0][1]}, {bounds[-1][0]} from {bounds[-1][1]}")
    with ProcessPoolExecutor(workers) as pool:
        futures = [pool.submit(scan_file, p, topics_file(data), bounds, rules) for p in todo]
        for future in futures:
            result = future.result()
            with store.transaction():
                for c in result.candidates:
                    store.db.execute(
                        "INSERT OR IGNORE INTO ossinsight_candidates VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, NULL)",
                        (c.database_id, c.full_name, c.month, c.created_at, c.description, json.dumps(c.topics),
                         json.dumps(c.name_evidence), int(passes(c.name_evidence)),
                         None if c.evidence is None else json.dumps(c.evidence),
                         int(c.evidence is not None and passes(c.evidence))))
                store.db.execute("INSERT INTO ossinsight_scanned VALUES (?, ?, ?, ?, ?, ?, ?)",
                                 (result.name, months, result.dated, result.undated_in_range, result.undated,
                                  len(result.candidates), dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")))
            log(f"{result.name}: {result.dated} dated and {result.undated_in_range} undated repos in range "
                f"({result.undated} undated in all), {len(result.candidates)} candidates")


def legacy_id(database_id: int) -> str:
    return base64.b64encode(f"010:Repository{database_id}".encode()).decode()


def presence_query(ids: list[int]) -> str:
    parts = [f"r{i}: node(id: {json.dumps(legacy_id(d))}) {{ id }}" for i, d in enumerate(ids)]
    return "query {\n" + "\n".join(parts) + "\n}"


def check(store: Store, gh: GitHub, now: dt.datetime) -> tuple[int, int]:
    """Look up every candidate not yet checked; returns (checked, unchecked after an error other than NOT_FOUND)."""
    ids = [row[0] for row in store.db.execute(
        "SELECT database_id FROM ossinsight_candidates WHERE checked_at IS NULL ORDER BY database_id")]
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
                store.db.execute("UPDATE ossinsight_candidates SET present = ?, checked_at = ? WHERE database_id = ?",
                                 (present, now.strftime("%Y-%m-%dT%H:%M:%SZ"), database_id))
                checked += 1
    return checked, unclear


class Cohort(BaseModel):
    """One creation month. `name_*` counts every candidate gated on its name, `by_id` those dated by repo id; the rest
    counts dated candidates gated on name, description and topics, with how many still present the collector found."""
    month: str
    name_gated: int
    name_gone: int
    name_low: float
    name_high: float
    by_id: int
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


def _interval(k: int, n: int) -> tuple[float, float]:
    return wilson(k, n) if n else (0.0, 0.0)


def cohorts(store: Store, first: str, last: str) -> list[Cohort]:
    """Per creation month, the gone share of candidates by each gate.

    `found_gone` counts repos the collector found that no longer resolve by legacy id; it should be about zero, and a
    large value means the lookup itself is failing.
    """
    rows = store.db.execute("""
        SELECT o.month, sum(o.name_gated), sum(o.name_gated AND o.present = 0),
               sum(o.name_gated AND o.present IS NOT NULL), sum(o.name_gated AND o.created_at IS NULL),
               sum(o.gated), sum(o.gated AND o.present = 0), sum(o.gated AND o.present IS NOT NULL),
               sum(o.gated AND o.present = 1), sum(o.gated AND o.present = 1 AND r.id IS NOT NULL),
               sum(o.present = 0 AND r.id IS NOT NULL), sum(o.present IS NULL)
        FROM ossinsight_candidates o LEFT JOIN repos r ON r.database_id = o.database_id
        WHERE o.month BETWEEN ? AND ?
        GROUP BY o.month ORDER BY o.month
    """, (first, last)).fetchall()
    out = []
    for month, n_gated, n_gone, n_checked, by_id, gated, gone, checked, present, found, found_gone, unchecked in rows:
        name_low, name_high = _interval(n_gone, n_checked)
        gone_low, gone_high = _interval(gone, checked)
        found_low, found_high = _interval(found, present)
        out.append(Cohort(month=month, name_gated=n_gated, name_gone=n_gone, name_low=name_low, name_high=name_high,
                          by_id=by_id, gated=gated, gone=gone, gone_low=gone_low, gone_high=gone_high, present=present,
                          found=found, found_low=found_low, found_high=found_high, found_gone=found_gone,
                          unchecked=unchecked))
    return out
