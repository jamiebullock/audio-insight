# Part of audio-insight
#
# SPDX-FileCopyrightText: 2026 Jamie Bullock
# SPDX-License-Identifier: Zlib

import datetime as dt
import json

from pydantic import BaseModel

from .github import GitHub
from .store import Repo, Store

FIRST_MONTH = "2018-01"
RESULT_CAP = 1000
PAGE_SIZE = 100
INCOMPLETE_RETRIES = 2
INCOMPLETE_WAIT = 30.0


class SweepMeta(BaseModel):
    incomplete: list[str] = []
    truncated: list[str] = []


def _page(gh: GitHub, query: str, page: int, meta: SweepMeta, per_page: int = PAGE_SIZE) -> dict:
    for _ in range(INCOMPLETE_RETRIES):
        d = gh.search_repositories(query, page=page, per_page=per_page)
        if not d["incomplete_results"]:
            return d
        gh.pause(INCOMPLETE_WAIT)
    d = gh.search_repositories(query, page=page, per_page=per_page)
    if d["incomplete_results"]:
        meta.incomplete.append(f"{query} page {page}")
    return d


def search_slice(gh: GitHub, q: str, start: dt.date, end: dt.date, meta: SweepMeta) -> list[dict]:
    query = f"{q} created:{start.isoformat()}..{end.isoformat()}"
    first = _page(gh, query, 1, meta)
    total = first["total_count"]
    if total > RESULT_CAP:
        if start < end:
            mid = start + dt.timedelta(days=(end - start).days // 2)
            return search_slice(gh, q, start, mid, meta) + search_slice(gh, q, mid + dt.timedelta(days=1), end, meta)
        meta.truncated.append(query)
    items = list(first["items"])
    page = 1
    while len(items) < min(total, RESULT_CAP) and page < RESULT_CAP // PAGE_SIZE:
        page += 1
        d = _page(gh, query, page, meta)
        if not d["items"]:
            break
        items += d["items"]
    return items


def month_range(first: str, last: str) -> list[tuple[dt.date, dt.date]]:
    """Inclusive list of (first day, last day) for the months first..last, given as YYYY-MM."""
    y, m = map(int, first.split("-"))
    end_y, end_m = map(int, last.split("-"))
    months = []
    while (y, m) <= (end_y, end_m):
        nxt = dt.date(y + m // 12, m % 12 + 1, 1)
        months.append((dt.date(y, m, 1), nxt - dt.timedelta(days=1)))
        y, m = nxt.year, nxt.month
    return months


def record_candidate(store: Store, item: dict, seed_id: str, seen_at: str) -> None:
    repo = store.get(item["node_id"])
    if repo is None:
        repo = Repo(
            id=item["node_id"],
            database_id=item["id"],
            full_name=item["full_name"],
            html_url=item["html_url"],
            created_at=item["created_at"],
            pushed_at=item.get("pushed_at"),
            archived=item.get("archived", False),
            is_fork=item.get("fork", False),
            is_template=item.get("is_template", False),
            stars_now=item["stargazers_count"],
            forks_now=item.get("forks_count"),
            language=item.get("language"),
            topics=item.get("topics") or [],
            description=item.get("description"),
            discovered_by=[seed_id],
            first_seen_at=seen_at,
        )
        store.put(repo)
    elif seed_id not in repo.discovered_by:
        store.update(repo.id, discovered_by=sorted([*repo.discovered_by, seed_id]))


def discover_ranges(store: Store, gh: GitHub, seeds: dict[str, str], ranges: list[tuple[dt.date, dt.date]],
                    now: dt.datetime, *, done_since: str | None = None) -> int:
    """Search every seed over each range of creation dates, one checkpointed slice per seed and range.

    A slice searched before `done_since` is searched again. Returns the number of slices searched.
    """
    seen_at = now.strftime("%Y-%m-%dT%H:%M:%SZ")
    searched = 0
    for start, end in ranges:
        for seed_id, q in seeds.items():
            done = store.db.execute(
                "SELECT 1 FROM discovery_slices WHERE seed_id = ? AND start = ? AND end = ? AND done_at >= ?",
                (seed_id, start.isoformat(), end.isoformat(), done_since or ""),
            ).fetchone()
            if done:
                continue
            meta = SweepMeta()
            items = search_slice(gh, q, start, end, meta)
            with store.transaction():
                for it in items:
                    record_candidate(store, it, seed_id, seen_at)
                store.db.execute(
                    "INSERT OR REPLACE INTO discovery_slices VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (seed_id, start.isoformat(), end.isoformat(), len(items),
                     json.dumps(meta.incomplete), json.dumps(meta.truncated), seen_at),
                )
            searched += 1
    return searched


def record_baselines(store: Store, gh: GitHub, first: str, last: str, now: dt.datetime) -> None:
    """Record the count of all new repos for each month first..last that has ended and has no count yet."""
    for start, end in month_range(first, last):
        if end < now.date():
            record_baseline(store, gh, start, end, now.strftime("%Y-%m-%dT%H:%M:%SZ"))


def discover(store: Store, gh: GitHub, seeds: dict[str, str], first: str, last: str, now: dt.datetime, *,
             done_since: str | None = None) -> int:
    """Search every seed over each month first..last and record each ended month's baseline count."""
    searched = discover_ranges(store, gh, seeds, month_range(first, last), now, done_since=done_since)
    record_baselines(store, gh, first, last, now)
    return searched


def record_baseline(store: Store, gh: GitHub, start: dt.date, end: dt.date, fetched_at: str) -> None:
    month = f"{start:%Y-%m}"
    if store.db.execute("SELECT 1 FROM baseline_new_repos WHERE month = ?", (month,)).fetchone():
        return
    meta = SweepMeta()
    d = _page(gh, f"created:{start.isoformat()}..{end.isoformat()}", 1, meta, per_page=1)
    store.db.execute(
        "INSERT INTO baseline_new_repos VALUES (?, ?, ?, ?)",
        (month, d["total_count"], int(bool(meta.incomplete)), fetched_at),
    )
