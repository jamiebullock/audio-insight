# Part of audio-insight
#
# SPDX-FileCopyrightText: 2026 Jamie Bullock
# SPDX-License-Identifier: Zlib

import datetime as dt
import json

import httpx

from audio_insight.discover import discover, month_range
from audio_insight.store import Store
from conftest import FakeGitHub, item, page

NOW = dt.datetime(2026, 12, 8, 12, 0, tzinfo=dt.UTC)


def test_month_range_handles_year_end_and_leap_february():
    assert month_range("2023-12", "2024-02") == [
        (dt.date(2023, 12, 1), dt.date(2023, 12, 31)),
        (dt.date(2024, 1, 1), dt.date(2024, 1, 31)),
        (dt.date(2024, 2, 1), dt.date(2024, 2, 29)),
    ]


def router(search_page: dict, baseline: int = 7_000_000):
    t = search_page["items"][0]

    def handler(req: httpx.Request) -> httpx.Response:
        q = req.url.params["q"]
        if q.startswith("created:"):
            return httpx.Response(200, json=page([], total=baseline))
        if q.startswith("a "):
            both = [item(t, 1, "2025-06-03T00:00:00Z"), item(t, 2, "2025-06-04T00:00:00Z")]
            return httpx.Response(200, json=page(both))
        return httpx.Response(200, json=page([item(t, 2, "2025-06-04T00:00:00Z")]))
    return handler


def test_discover_records_candidates_slices_and_baseline(search_page):
    store = Store(":memory:")
    fake = FakeGitHub(router(search_page))
    discover(store, fake.gh, {"s-a": "a", "s-b": "b"}, "2025-06", "2025-06", NOW)
    assert [(r.id, r.discovered_by) for r in store.select()] == [("R_1", ["s-a"]), ("R_2", ["s-a", "s-b"])]
    slices = store.db.execute(
        "SELECT seed_id, start, end, results, incomplete FROM discovery_slices ORDER BY seed_id").fetchall()
    assert [tuple(s) for s in slices] == [
        ("s-a", "2025-06-01", "2025-06-30", 2, "[]"),
        ("s-b", "2025-06-01", "2025-06-30", 1, "[]"),
    ]
    baseline = store.db.execute("SELECT month, total_count FROM baseline_new_repos").fetchone()
    assert tuple(baseline) == ("2025-06", 7_000_000)
    assert [c.url.params["q"] for c in fake.calls] == [
        "a created:2025-06-01..2025-06-30",
        "b created:2025-06-01..2025-06-30",
        "created:2025-06-01..2025-06-30",
    ]


def test_discover_resumes_after_completed_slices(search_page):
    store = Store(":memory:")
    discover(store, FakeGitHub(router(search_page)).gh, {"s-a": "a"}, "2025-06", "2025-06", NOW)
    fake = FakeGitHub(router(search_page))
    discover(store, fake.gh, {"s-a": "a", "s-b": "b"}, "2025-06", "2025-06", NOW)
    assert [c.url.params["q"] for c in fake.calls] == ["b created:2025-06-01..2025-06-30"]


def test_interrupted_slice_is_not_checkpointed(search_page):
    store = Store(":memory:")

    def failing(req: httpx.Request) -> httpx.Response:
        if req.url.params["q"].startswith("b "):
            return httpx.Response(403, json={"message": "Resource not accessible"})
        return router(search_page)(req)

    try:
        discover(store, FakeGitHub(failing).gh, {"s-a": "a", "s-b": "b"}, "2025-06", "2025-06", NOW)
    except httpx.HTTPStatusError:
        pass
    done = [r[0] for r in store.db.execute("SELECT seed_id FROM discovery_slices")]
    assert done == ["s-a"]
    assert store.db.execute("SELECT count(*) FROM baseline_new_repos").fetchone()[0] == 0


def test_current_month_has_no_baseline(search_page):
    store = Store(":memory:")
    discover(store, FakeGitHub(router(search_page)).gh, {"s-a": "a"}, "2026-12", "2026-12", NOW)
    assert store.db.execute("SELECT count(*) FROM baseline_new_repos").fetchone()[0] == 0


def test_incomplete_slice_is_recorded(search_page):
    t = search_page["items"][0]
    store = Store(":memory:")
    fake = FakeGitHub(lambda req: httpx.Response(200, json=page([item(t, 1)], incomplete=True)))
    discover(store, fake.gh, {"s-a": "a"}, "2025-06", "2025-06", NOW)
    incomplete = json.loads(store.db.execute("SELECT incomplete FROM discovery_slices").fetchone()[0])
    assert incomplete == ["a created:2025-06-01..2025-06-30 page 1"]
    assert store.db.execute("SELECT incomplete FROM baseline_new_repos").fetchone()[0] == 1


def test_slices_searched_before_done_since_are_searched_again(search_page):
    store = Store(":memory:")
    fake = FakeGitHub(router(search_page))
    discover(store, fake.gh, {"a": "a x"}, "2025-06", "2025-06", NOW)
    searched = len(fake.calls)
    assert discover(store, fake.gh, {"a": "a x"}, "2025-06", "2025-06", NOW) == 0
    later = NOW + dt.timedelta(days=30)
    assert discover(store, fake.gh, {"a": "a x"}, "2025-06", "2025-06", later, done_since="2026-12-20T00:00:00Z") == 1
    assert len(fake.calls) == searched + 1
    assert discover(store, fake.gh, {"a": "a x"}, "2025-06", "2025-06", later, done_since="2026-12-20T00:00:00Z") == 0
