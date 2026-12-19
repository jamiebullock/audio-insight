# Part of audio-insight
#
# SPDX-FileCopyrightText: 2026 Jamie Bullock
# SPDX-License-Identifier: Zlib

import datetime as dt
import json
from pathlib import Path

import duckdb
import httpx
import pytest

from audio_insight import ossinsight
from audio_insight.precision import wilson
from audio_insight.rules import DEFAULT_RULES, load_rules
from audio_insight.store import Repo, Store
from conftest import FIXTURES, FakeGitHub

RECORDED = json.loads((FIXTURES / "ossinsight.json").read_text())
RULES = load_rules(DEFAULT_RULES)
NOW = dt.datetime(2026, 12, 18, tzinfo=dt.UTC)
GATED = RECORDED["presence"]["ids"]
FORK, UNDATED, OUTSIDE = 189703529, 188353472, 189678610
GONE = [189928310, 189911432]
# Recorded with a date and description; made to look like a repo deleted before OSSInsight refreshed it.
UNDATED_AUDIO = 189911432


@pytest.fixture
def data(tmp_path: Path) -> Path:
    """The recorded rows as a release directory, with one row moved to 2017, one left without date or description, and
    one more undated row with an empty name."""
    repos = [dict(r) for r in RECORDED["repos"]]
    nameless = next(dict(r) for r in repos if r["repo_id"] == UNDATED_AUDIO)
    repos.append(nameless | {"repo_id": UNDATED_AUDIO + 1, "repo_name": "", "created_at": None, "description": None})
    for r in repos:
        if r["repo_id"] == OUTSIDE:
            r["created_at"] = "2017-12-31 23:59:59"
        if r["repo_id"] == UNDATED_AUDIO:
            r.update(created_at=None, description=None)
    for name in ("github_repos", "github_repo_topics"):
        (tmp_path / name).mkdir()
    con = duckdb.connect()
    con.execute("CREATE TABLE r (repo_id INTEGER, repo_name VARCHAR, description VARCHAR, is_fork BOOLEAN, "
                "created_at TIMESTAMP)")
    con.executemany("INSERT INTO r VALUES (?, ?, ?, ?, ?)",
                    [[r["repo_id"], r["repo_name"], r["description"], r["is_fork"], r["created_at"]] for r in repos])
    con.execute("CREATE TABLE t (repo_id INTEGER, topic VARCHAR)")
    con.executemany("INSERT INTO t VALUES (?, ?)", RECORDED["topics"])
    con.execute(f"COPY r TO '{tmp_path}/github_repos/github_repos-0.parquet' (FORMAT parquet)")
    con.execute(f"COPY t TO '{tmp_path}/github_repo_topics/github_repo_topics-0.parquet' (FORMAT parquet)")
    return tmp_path


def scanned(data: Path) -> Store:
    store = Store(data / "c.db")
    ossinsight.scan(store, data, "2018-01", "2026-10", RULES, 1, lambda line: None)
    return store


def bounds(data: Path) -> ossinsight.Bounds:
    return ossinsight.month_bounds(data, "2018-01", "2026-10")


def recorded_presence(request: httpx.Request) -> httpx.Response:
    """Answer each id in the query as the recorded response answered it, whatever the order."""
    body = RECORDED["presence"]["body"]
    errors = {e["path"][0]: e for e in body["errors"]}
    answers = {d: (body["data"][f"r{i}"], errors.get(f"r{i}")) for i, d in enumerate(GATED)}
    query = json.loads(request.content)["query"]
    asked = {query.index(ossinsight.legacy_id(d)): d for d in GATED if ossinsight.legacy_id(d) in query}
    ids = [asked[k] for k in sorted(asked)]
    assert query == ossinsight.presence_query(ids)
    data = {f"r{i}": answers[d][0] for i, d in enumerate(ids)}
    errs = [{**answers[d][1], "path": [f"r{i}"]} for i, d in enumerate(ids) if answers[d][1]]
    return httpx.Response(200, json={"data": data, "errors": errs})


def test_months_start_at_the_ids_ranked_by_creation_date(data):
    b = dict(bounds(data))
    dated_ids = sorted(r["repo_id"] for r in RECORDED["repos"] if r["created_at"] and r["repo_id"] != UNDATED_AUDIO)
    assert b["2018-01"] == b["2019-06"] == dated_ids[1]
    assert b["2019-07"] is None and b["2026-11"] is None
    assert ossinsight.month_of(UNDATED_AUDIO, bounds(data)) == "2019-06"
    assert ossinsight.month_of(UNDATED, bounds(data)) is None


def test_scan_gates_dated_rows_both_ways_and_undated_rows_on_their_name(data):
    result = ossinsight.scan_file(data / "github_repos" / "github_repos-0.parquet", ossinsight.topics_file(data),
                                  bounds(data), RULES)
    got = {c.database_id: c for c in result.candidates}
    assert sorted(got) == sorted(GATED)
    assert (result.dated, result.undated_in_range, result.undated) == (6, 1, 2)
    undated = got[UNDATED_AUDIO]
    assert (undated.month, undated.created_at, undated.evidence, undated.name_evidence) == (
        "2019-06", None, None, ["g-core-terms"])
    go_vst = got[189754052]
    assert go_vst.topics == ["golang", "vst-plugin", "vst2"] and go_vst.created_at == "2019-06-01T16:22:25Z"
    assert go_vst.name_evidence == ["g-name-format"] and go_vst.evidence == ["g-name-format", "g-topic"]
    assert got[189978486].name_evidence == [] and got[189978486].evidence == ["g-topic"]
    assert {FORK, UNDATED, OUTSIDE}.isdisjoint(got)


def test_scanned_files_are_not_scanned_again(data):
    store = scanned(data)
    store.db.execute("DELETE FROM ossinsight_candidates")
    ossinsight.scan(store, data, "2018-01", "2026-10", RULES, 1, lambda line: None)
    assert store.db.execute("SELECT count(*) FROM ossinsight_candidates").fetchone()[0] == 0
    ossinsight.scan(store, data, "2019-06", "2019-06", RULES, 1, lambda line: None)
    assert store.db.execute("SELECT count(*) FROM ossinsight_candidates").fetchone()[0] == len(GATED)


def test_legacy_id_is_the_one_the_api_reports():
    warning = RECORDED["presence"]["body"]["extensions"]["warnings"][0]["data"]
    assert ossinsight.legacy_id(GATED[0]) == warning["legacy_global_id"]


def test_check_records_present_and_gone(data):
    store = scanned(data)
    assert ossinsight.check(store, FakeGitHub(recorded_presence).gh, NOW) == (len(GATED), 0)
    present = dict(store.db.execute("SELECT database_id, present FROM ossinsight_candidates"))
    assert present == {d: int(d not in GONE) for d in GATED}
    nothing = FakeGitHub(lambda req: pytest.fail("all checked"))
    assert ossinsight.check(store, nothing.gh, NOW) == (0, 0)


def test_other_errors_leave_the_repo_unchecked(data):
    store = scanned(data)
    body = {"data": {f"r{i}": None for i in range(len(GATED))},
            "errors": [{"type": "FORBIDDEN", "path": [f"r{i}"]} for i in range(len(GATED))]}
    assert ossinsight.check(store, FakeGitHub(lambda req: httpx.Response(200, json=body)).gh, NOW) == (0, len(GATED))
    unchecked = store.db.execute("SELECT count(*) FROM ossinsight_candidates WHERE checked_at IS NULL").fetchone()[0]
    assert unchecked == len(GATED)


def test_cohorts_count_gone_and_found_repos(data):
    store = scanned(data)
    ossinsight.check(store, FakeGitHub(recorded_presence).gh, NOW)
    for database_id in (GATED[1], GONE[0]):
        store.put(Repo(id=f"R_{database_id}", database_id=database_id, full_name=f"a/{database_id}", html_url="",
                       created_at="2019-06-01T00:00:00Z", first_seen_at="2026-12-08T00:00:00Z"))
    [june] = ossinsight.cohorts(store, "2018-01", "2026-10")
    assert (june.month, june.name_gated, june.by_id, june.name_gone) == ("2019-06", 3, 1, 1)
    assert (june.gated, june.gone, june.present, june.found, june.found_gone, june.unchecked) == (4, 1, 3, 1, 1, 0)
    assert (june.name_low, june.name_high) == wilson(1, 3)
    assert (june.gone_low, june.gone_high) == wilson(1, 4)
    assert (june.found_low, june.found_high) == wilson(1, 3)
