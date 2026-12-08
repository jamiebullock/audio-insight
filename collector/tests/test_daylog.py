# Part of audio-insight
#
# SPDX-FileCopyrightText: 2026 Jamie Bullock
# SPDX-License-Identifier: Zlib

import datetime as dt
import gzip
import json

import httpx

from audio_insight import daylog, discover
from audio_insight.discover import record_candidate
from audio_insight.store import Store
from conftest import FakeGitHub, item, page

DAY = dt.date(2026, 12, 7)
NOW = dt.datetime(2026, 12, 7, 4, 23, 5, tzinfo=dt.UTC)


def router(routes):
    def handler(req: httpx.Request) -> httpx.Response:
        key = (req.url.params["q"], int(req.url.params["page"]))
        return httpx.Response(200, json=routes[key])
    return handler


def test_window_is_previous_two_days():
    assert daylog.window(DAY) == (dt.date(2026, 12, 5), dt.date(2026, 12, 6))


def test_sweep_merges_seeds_from_recorded_page(search_page):
    q_range = "created:2026-12-05..2026-12-06"
    both = search_page["items"][1]
    routes = {
        (f"a {q_range}", 1): search_page,
        (f"b {q_range}", 1): page([both]),
    }
    fake = FakeGitHub(router(routes))
    rows, meta = daylog.sweep(fake.gh, {"s-a": "a", "s-b": "b"}, *daylog.window(DAY), "2026-12-07T04:23:05Z")
    assert len(rows) == 3
    by_name = {r.full_name: r for r in rows}
    assert by_name[both["full_name"]].seeds == ["s-a", "s-b"]
    assert by_name[both["full_name"]].topics == both["topics"]
    assert [r.created_at for r in rows] == sorted(r.created_at for r in rows)
    assert meta.incomplete == [] and meta.truncated == []


def test_slice_over_cap_splits_by_day(search_page):
    t = search_page["items"][0]
    routes = {
        ("a created:2026-12-05..2026-12-06", 1): page([item(t, 1)], total=1500),
        ("a created:2026-12-05..2026-12-05", 1): page([item(t, 2)]),
        ("a created:2026-12-06..2026-12-06", 1): page([item(t, 3)]),
    }
    fake = FakeGitHub(router(routes))
    rows, meta = daylog.sweep(fake.gh, {"s-a": "a"}, *daylog.window(DAY), "x")
    assert [r.id for r in rows] == [2, 3]
    assert meta.truncated == []


def test_single_day_over_cap_is_recorded_as_truncated(search_page):
    t = search_page["items"][0]
    routes = {("a created:2026-12-05..2026-12-05", p): page([item(t, 100 * p + k) for k in range(100)], total=1200)
               for p in range(1, 11)}
    fake = FakeGitHub(router(routes))
    rows, meta = daylog.sweep(fake.gh, {"s-a": "a"}, dt.date(2026, 12, 5), dt.date(2026, 12, 5), "x")
    assert len(rows) == 1000
    assert meta.truncated == ["a created:2026-12-05..2026-12-05"]


def test_paginates_until_total(search_page):
    t = search_page["items"][0]
    q = "a created:2026-12-05..2026-12-06"
    routes = {(q, 1): page([item(t, k) for k in range(100)], total=150),
              (q, 2): page([item(t, k) for k in range(100, 150)], total=150)}
    fake = FakeGitHub(router(routes))
    rows, _ = daylog.sweep(fake.gh, {"s-a": "a"}, *daylog.window(DAY), "x")
    assert len(rows) == 150
    assert len(fake.calls) == 2


def test_stops_at_page_ten_even_if_pages_are_short(search_page):
    fake = FakeGitHub(lambda req: httpx.Response(200, json=page(search_page["items"], total=500)))
    daylog.sweep(fake.gh, {"s-a": "a"}, *daylog.window(DAY), "x")
    assert len(fake.calls) == 10


def test_incomplete_results_retried_then_recorded(search_page):
    fake = FakeGitHub(lambda req: httpx.Response(200, json=page(search_page["items"], incomplete=True)))
    rows, meta = daylog.sweep(fake.gh, {"s-a": "a"}, *daylog.window(DAY), "x")
    assert len(rows) == 3
    assert len(fake.calls) == discover.INCOMPLETE_RETRIES + 1
    assert meta.incomplete == ["a created:2026-12-05..2026-12-06 page 1"]


def test_run_writes_log_and_meta_once(tmp_path, search_page):
    fake = FakeGitHub(lambda req: httpx.Response(200, json=search_page))
    rules = {"version": 0, "seeds": {"s-a": "a"}}
    path = daylog.run(fake.gh, rules, tmp_path, DAY, NOW)
    assert path == tmp_path / "2026" / "12" / "2026-12-07.jsonl.gz"
    rows = daylog.read(path)
    assert len(rows) == 3 and rows[0].seen_at == "2026-12-07T04:23:05Z"
    with gzip.open(path, "rt") as f:
        assert json.loads(f.readline())["seeds"] == ["s-a"]
    meta = json.loads((path.parent / "2026-12-07.meta.json").read_text())
    assert meta["window"] == ["2026-12-05", "2026-12-06"] and meta["rows"] == 3 and meta["requests"] == 1
    before = path.read_bytes()
    assert daylog.run(fake.gh, rules, tmp_path, DAY, NOW) is None
    assert path.read_bytes() == before
    assert len(fake.calls) == 1


def test_import_adds_candidates_and_sightings_once(tmp_path, search_page):
    fake = FakeGitHub(lambda req: httpx.Response(200, json=search_page))
    rules = {"version": 0, "seeds": {"s-a": "a"}}
    daylog.run(fake.gh, rules, tmp_path, DAY, NOW)
    daylog.run(fake.gh, rules, tmp_path, DAY + dt.timedelta(days=1), NOW + dt.timedelta(days=1))
    store = Store(":memory:")
    known = search_page["items"][0]
    record_candidate(store, known, "k-juce", "2026-12-01T00:00:00Z")

    assert daylog.import_logs(store, tmp_path) == (2, 2)
    assert daylog.import_logs(store, tmp_path) == (2, 0)
    assert store.db.execute("SELECT count(*) FROM daylog_sightings").fetchone()[0] == 6
    repo = store.get(known["node_id"])
    assert repo.discovered_by == ["k-juce", "s-a"] and repo.first_seen_at == "2026-12-01T00:00:00Z"
    new = store.get(search_page["items"][1]["node_id"])
    assert new.first_seen_at == "2026-12-07T04:23:05Z" and new.html_url == f"https://github.com/{new.full_name}"
