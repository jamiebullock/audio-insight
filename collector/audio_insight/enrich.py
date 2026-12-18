# Part of audio-insight
#
# SPDX-FileCopyrightText: 2026 Jamie Bullock
# SPDX-License-Identifier: Zlib

import datetime as dt
import json
import math
import re
from collections import deque
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field

import httpx

from .github import GitHub, GraphQLTimeout
from .store import Repo, Store

HEAVY_BATCH = 20
HEAVY_BATCH_CAP = 25
BLOB_BATCH = 50
LIGHT_BATCH = 100
FORK_BATCH = 20
FORK_PAGE = 100
HISTORY_FIRST = 20
WINDOW_FIRST = 10
HISTORY_PAGE = 100
TEXT_LIMIT = 20_000
STAR_PAGE = 30
WEEK_SECONDS = 7 * 86_400
MAX_JUCER_FILES = 3

COMMITS_WINDOW_DAYS = 90
# Fixed-age activity: a non-bot commit in (h, h + 180 d] after creation.
ACTIVITY_WINDOWS = {"active_at_6m": (182, 362), "active_at_12m": (365, 545)}
STAR_WINDOWS = {"stars_at_90d": 90, "stars_at_365d": 365}
FORK_WINDOWS = {"forks_at_90d": 90, "forks_at_365d": 365}
WINDOW_ALIASES = {"active_at_6m": "a6", "active_at_12m": "a12"}

BOT_LOGINS = {"dependabot", "dependabot-preview", "github-actions", "renovate", "renovate-bot"}
BOT_NAME = re.compile(r"\[bot\]$|^(dependabot|renovate|github-actions)\b|[-_ ]bot$", re.IGNORECASE)
BUILD_FILES = {
    "cmakelists.txt", "cargo.toml", "package.json", "makefile", "meson.build",
    "configure.ac", "configure.in", "makefile.am", "makefile.in",
}
README_FALLBACKS = ("readme.rst", "readme.txt", "readme")
TRANSLATED_README = re.compile(r"^readme[._-][a-z]{2}([_-][a-z]{2,4})?\.", re.IGNORECASE)

COMMIT = "committedDate author { name user { login } }"
PAGE_INFO = "pageInfo { hasNextPage endCursor }"
BLOB = "... on Blob { byteSize isBinary text }"
FORK_ORDER = "orderBy: {field: CREATED_AT, direction: ASC}"
CORE_FIELDS = f"""id databaseId nameWithOwner url createdAt pushedAt isArchived archivedAt isFork isTemplate
  templateRepository {{ nameWithOwner }} stargazerCount forkCount description primaryLanguage {{ name }}
  repositoryTopics(first: 20) {{ nodes {{ topic {{ name }} }} }}
  root: object(expression: "HEAD:") {{ ... on Tree {{ entries {{ name type }} }} }}"""


@dataclass
class StageStats:
    processed: int = 0
    gone: int = 0
    splits: int = 0
    failed: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


def parse_time(s: str) -> dt.datetime:
    return dt.datetime.fromisoformat(s)


def iso(t: dt.datetime) -> str:
    return t.astimezone(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def at_age(repo: Repo, days: int) -> dt.datetime:
    return parse_time(repo.created_at) + dt.timedelta(days=days)


def closed(repo: Repo, days: int, now: dt.datetime) -> bool:
    return now >= at_age(repo, days)


def is_bot(author: dict | None) -> bool:
    if not author:
        return False
    login = (author.get("user") or {}).get("login")
    if login:
        return login.endswith("[bot]") or login.lower() in BOT_LOGINS
    return bool(BOT_NAME.search(author.get("name") or ""))


def choose_readme(names: Iterable[str]) -> str | None:
    names = list(names)
    if "README.md" in names:
        return "README.md"
    by_lower = {}
    for n in sorted(names):
        by_lower.setdefault(n.lower(), n)
    for wanted in ("readme.md", *README_FALLBACKS):
        if wanted in by_lower:
            return by_lower[wanted]
    others = [n for n in names if n.lower().startswith("readme") and not TRANSLATED_README.match(n)]
    return min(others, key=lambda n: (len(n), n), default=None)


def build_files(names: Iterable[str]) -> list[str]:
    names = sorted(names)
    jucer = [n for n in names if n.lower().endswith(".jucer")][:MAX_JUCER_FILES]
    return sorted([n for n in names if n.lower() in BUILD_FILES] + jucer)


def _quote(s: str) -> str:
    return json.dumps(s)


def _chunks(items: list, size: int) -> Iterator[list]:
    for k in range(0, len(items), size):
        yield items[k:k + size]


def _alias_errors(body: dict) -> dict[str, dict]:
    out = {}
    for e in body.get("errors") or []:
        path = e.get("path") or []
        if path:
            out.setdefault(path[0], e)
    return out


def _run_batches(
    gh: GitHub, repos: list[Repo], size: int, build: Callable[[list[Repo]], str],
    apply: Callable[[list[Repo], dict], None], stats: StageStats,
) -> None:
    """Run batched queries, halving any batch that times out; a single repo that still times out is skipped."""
    queue = deque(_chunks(repos, size))
    while queue:
        chunk = queue.popleft()
        try:
            body = gh.graphql(build(chunk))
        except GraphQLTimeout:
            if len(chunk) == 1:
                stats.failed.append(chunk[0].id)
                continue
            half = len(chunk) // 2
            queue.extendleft([chunk[half:], chunk[:half]])
            stats.splits += 1
            continue
        apply(chunk, body)


def heavy_windows(repo: Repo, now: dt.datetime) -> dict[str, tuple[int, int]]:
    return {f: w for f, w in ACTIVITY_WINDOWS.items() if getattr(repo, f) is None and closed(repo, w[1], now)}


def needs_commits_by_90d(repo: Repo, now: dt.datetime) -> bool:
    return repo.commits_by_90d is None and closed(repo, COMMITS_WINDOW_DAYS, now)


def needs_heavy(repo: Repo, now: dt.datetime) -> bool:
    if repo.gone_at:
        return False
    return repo.heavy_at is None or needs_commits_by_90d(repo, now) or bool(heavy_windows(repo, now))


def _window_args(repo: Repo, window: tuple[int, int]) -> str:
    since, until = (iso(at_age(repo, d)) for d in window)
    return f"since: {_quote(since)}, until: {_quote(until)}"


def heavy_query(repos: list[Repo], now: dt.datetime) -> str:
    parts = []
    for i, repo in enumerate(repos):
        hist = [f"history(first: {HISTORY_FIRST}) {{ totalCount {PAGE_INFO} nodes {{ {COMMIT} }} }}"]
        if needs_commits_by_90d(repo, now):
            hist.append(f"c90: history(until: {_quote(iso(at_age(repo, COMMITS_WINDOW_DAYS)))}) {{ totalCount }}")
        for f, window in heavy_windows(repo, now).items():
            hist.append(f"{WINDOW_ALIASES[f]}: history({_window_args(repo, window)}, first: {WINDOW_FIRST}) "
                        f"{{ {PAGE_INFO} nodes {{ {COMMIT} }} }}")
        parts.append(f"""r{i}: node(id: {_quote(repo.id)}) {{ ... on Repository {{ {CORE_FIELDS}
  defaultBranchRef {{ target {{ ... on Commit {{ {" ".join(hist)} }} }} }} }} }}""")
    return "query {\n" + "\n".join(parts) + "\n}"


def _more_history(gh: GitHub, repo_id: str, args: str, cursor: str) -> tuple[list[dict], str | None]:
    arg = f"{args}, " if args else ""
    body = gh.graphql(f"""query {{ node(id: {_quote(repo_id)}) {{ ... on Repository {{ defaultBranchRef {{ target {{
  ... on Commit {{ history({arg}first: {HISTORY_PAGE}, after: {_quote(cursor)}) {{
    {PAGE_INFO} nodes {{ {COMMIT} }} }} }}
}} }} }} }} }}""")
    hist = body["data"]["node"]["defaultBranchRef"]["target"]["history"]
    nxt = hist["pageInfo"]["endCursor"] if hist["pageInfo"]["hasNextPage"] else None
    return hist["nodes"], nxt


def human_commits(gh: GitHub, repo_id: str, hist: dict, args: str) -> list[dict]:
    """Non-bot commits on the first page of a history connection that has any, paging past bot-only pages."""
    nodes, info = hist["nodes"], hist["pageInfo"]
    cursor = info["endCursor"] if info["hasNextPage"] else None
    while True:
        humans = [n for n in nodes if not is_bot(n["author"])]
        if humans or cursor is None:
            return humans
        nodes, cursor = _more_history(gh, repo_id, args, cursor)


def parse_heavy(gh: GitHub, repo: Repo, node: dict, now: dt.datetime) -> dict:
    entries = ((node.get("root") or {}).get("entries")) or []
    blobs = [e["name"] for e in entries if e["type"] == "blob"]
    template = node.get("templateRepository")
    fields: dict = dict(
        database_id=node["databaseId"],
        full_name=node["nameWithOwner"],
        html_url=node["url"],
        pushed_at=node["pushedAt"],
        archived=node["isArchived"],
        archived_at=node["archivedAt"],
        is_fork=node["isFork"],
        is_template=node["isTemplate"],
        template_source=template["nameWithOwner"] if template else None,
        stars_now=node["stargazerCount"],
        forks_now=node["forkCount"],
        description=node["description"],
        language=(node.get("primaryLanguage") or {}).get("name"),
        topics=[t["topic"]["name"] for t in node["repositoryTopics"]["nodes"]],
        readme_path=choose_readme(blobs),
        build_files=build_files(blobs),
        first_commit_at=repo.created_at,
        last_checked_at=iso(now),
        heavy_at=iso(now),
    )
    target = ((node.get("defaultBranchRef") or {}).get("target")) or {}
    created = parse_time(repo.created_at)
    if "history" not in target:
        fields.update(commit_count=0, last_commit_at=None, lifespan_days=None, lifespan_clamped=None)
        if needs_commits_by_90d(repo, now):
            fields["commits_by_90d"] = 0
        fields.update({f: False for f in heavy_windows(repo, now)})
        return fields
    hist = target["history"]
    latest = max((parse_time(c["committedDate"]) for c in human_commits(gh, repo.id, hist, "")), default=None)
    fields["commit_count"] = hist["totalCount"]
    fields["last_commit_at"] = iso(latest) if latest else None
    fields["lifespan_days"] = max(0, (latest - created).days) if latest else None
    fields["lifespan_clamped"] = latest < created if latest else None
    if "c90" in target:
        fields["commits_by_90d"] = target["c90"]["totalCount"]
    for f, window in heavy_windows(repo, now).items():
        conn = target[WINDOW_ALIASES[f]]
        fields[f] = bool(human_commits(gh, repo.id, conn, _window_args(repo, window)))
    return fields


def heavy(store: Store, gh: GitHub, now: dt.datetime, *, batch: int = HEAVY_BATCH) -> StageStats:
    stats = StageStats()
    unfinished = ("gone_at IS NULL AND (heavy_at IS NULL OR commits_by_90d IS NULL OR active_at_6m IS NULL "
                  "OR active_at_12m IS NULL)")
    pending = [r for r in store.select(unfinished) if needs_heavy(r, now)]

    def apply(chunk: list[Repo], body: dict) -> None:
        data, errors = body["data"], _alias_errors(body)
        updates = {}
        for i, repo in enumerate(chunk):
            node = data.get(f"r{i}")
            if node is None:
                err = errors.get(f"r{i}", {})
                if err.get("type") == "NOT_FOUND":
                    updates[repo.id] = {"gone_at": iso(now), "last_checked_at": iso(now)}
                    stats.gone += 1
                else:
                    stats.errors.append(f"{repo.full_name}: {err.get('type')} {err.get('message')}")
                continue
            updates[repo.id] = parse_heavy(gh, repo, node, now)
        with store.transaction():
            for repo_id, fields in updates.items():
                store.update(repo_id, **fields)
        stats.processed += len(updates)

    _run_batches(gh, pending, min(batch, HEAVY_BATCH_CAP), lambda c: heavy_query(c, now), apply, stats)
    return stats


LIGHT_FIELDS = "nameWithOwner pushedAt isArchived archivedAt stargazerCount forkCount"


def light_query(repos: list[Repo]) -> str:
    parts = [f"r{i}: node(id: {_quote(r.id)}) {{ ... on Repository {{ {LIGHT_FIELDS} }} }}"
             for i, r in enumerate(repos)]
    return "query {\n" + "\n".join(parts) + "\n}"


def light(store: Store, gh: GitHub, now: dt.datetime, *, since: str, batch: int = LIGHT_BATCH) -> StageStats:
    """Refresh state and counts of every repo not checked since `since`, and find repos that are gone.

    A repo pushed to since its files were fetched has its metadata and files fetched again.
    """
    stats = StageStats()
    pending = store.select(
        "gone_at IS NULL AND heavy_at IS NOT NULL AND (last_checked_at IS NULL OR last_checked_at < ?)", (since,))

    def apply(chunk: list[Repo], body: dict) -> None:
        data, errors = body["data"], _alias_errors(body)
        with store.transaction():
            for i, repo in enumerate(chunk):
                node = data.get(f"r{i}")
                if node is None:
                    err = errors.get(f"r{i}", {})
                    if err.get("type") == "NOT_FOUND":
                        store.update(repo.id, gone_at=iso(now), last_checked_at=iso(now))
                        stats.gone += 1
                    else:
                        stats.errors.append(f"{repo.full_name}: {err.get('type')} {err.get('message')}")
                    continue
                fields: dict = dict(full_name=node["nameWithOwner"], archived=node["isArchived"],
                                    archived_at=node["archivedAt"], stars_now=node["stargazerCount"],
                                    forks_now=node["forkCount"], pushed_at=node["pushedAt"], last_checked_at=iso(now))
                if node["pushedAt"] != repo.pushed_at:
                    fields.update(heavy_at=None, blobs_at=None)
                store.update(repo.id, **fields)
                stats.processed += 1

    _run_batches(gh, pending, batch, light_query, apply, stats)
    return stats


def blob_paths(repo: Repo) -> list[str]:
    return ([repo.readme_path] if repo.readme_path else []) + repo.build_files


def blobs_query(repos: list[Repo]) -> str:
    parts = []
    for i, repo in enumerate(repos):
        files = " ".join(f"f{j}: object(expression: {_quote('HEAD:' + p)}) {{ {BLOB} }}"
                         for j, p in enumerate(blob_paths(repo)))
        parts.append(f"r{i}: node(id: {_quote(repo.id)}) {{ ... on Repository {{ id {files} }} }}")
    return "query {\n" + "\n".join(parts) + "\n}"


def truncate(text: str, limit: int = TEXT_LIMIT) -> str:
    return text.encode()[:limit].decode(errors="ignore")


def blobs(store: Store, gh: GitHub, now: dt.datetime, *, batch: int = BLOB_BATCH) -> StageStats:
    stats = StageStats()
    pending = store.select("gone_at IS NULL AND heavy_at IS NOT NULL AND blobs_at IS NULL")
    empty = [r for r in pending if not blob_paths(r)]
    with store.transaction():
        for repo in empty:
            store.update(repo.id, readme_bytes=None, blobs_at=iso(now))
    stats.processed += len(empty)

    def apply(chunk: list[Repo], body: dict) -> None:
        data, errors = body["data"], _alias_errors(body)
        with store.transaction():
            for i, repo in enumerate(chunk):
                node = data.get(f"r{i}")
                if node is None:
                    if errors.get(f"r{i}", {}).get("type") == "NOT_FOUND":
                        store.update(repo.id, gone_at=iso(now))
                        stats.gone += 1
                    continue
                readme_bytes = None
                for j, path in enumerate(blob_paths(repo)):
                    blob = node.get(f"f{j}")
                    if blob is None:
                        continue
                    text = None if blob["isBinary"] or blob["text"] is None else truncate(blob["text"])
                    store.put_blob(repo.id, path, blob["byteSize"], text)
                    if path == repo.readme_path:
                        readme_bytes = blob["byteSize"]
                store.update(repo.id, readme_bytes=readme_bytes, blobs_at=iso(now))
                stats.processed += 1

    with_files = [r for r in pending if blob_paths(r)]
    _run_batches(gh, with_files, batch, blobs_query, apply, stats)
    return stats


def _pending_windows(repo: Repo, windows: dict[str, int], now: dt.datetime) -> dict[str, int]:
    return {f: d for f, d in windows.items() if getattr(repo, f) is None and closed(repo, d, now)}


def stars_by_window(weeks: list[dict], repo: Repo, windows: dict[str, int]) -> dict[str, int]:
    """Count stars on days that start before creation + N days; days before creation count from creation."""
    out = {}
    for f, days in windows.items():
        cutoff = at_age(repo, days).timestamp()
        out[f] = sum(n for w in weeks for k, n in enumerate(w["days"]) if w["week"] + 86_400 * k < cutoff)
    return out


def fetch_early_weeks(gh: GitHub, repo: Repo, until: dt.datetime, now: dt.datetime) -> list[dict]:
    """Weekly buckets from the creation week until `until`, newest first; reads the oldest pages only."""
    age_weeks = (now - parse_time(repo.created_at)).days // 7 + 2
    page = max(1, math.ceil(age_weeks / STAR_PAGE))
    weeks, last = gh.star_history_page(repo.full_name, page, STAR_PAGE)
    if last is None and not weeks and page > 1:
        _, last = gh.star_history_page(repo.full_name, 1, STAR_PAGE)
        last = last or 1
    if last is not None and last != page:
        page = last
        weeks, _ = gh.star_history_page(repo.full_name, page, STAR_PAGE)
    while page > 1 and weeks and weeks[0]["week"] + WEEK_SECONDS < until.timestamp():
        page -= 1
        newer, _ = gh.star_history_page(repo.full_name, page, STAR_PAGE)
        weeks = newer + weeks
    return weeks


def stars(store: Store, gh: GitHub, now: dt.datetime, *, where: str = "1") -> StageStats:
    stats = StageStats()
    for repo in store.select(f"gone_at IS NULL AND heavy_at IS NOT NULL AND stars_at_365d IS NULL AND ({where})"):
        windows = _pending_windows(repo, STAR_WINDOWS, now)
        if not windows:
            continue
        if repo.stars_now == 0:
            values = dict.fromkeys(windows, 0)
        else:
            try:
                weeks = fetch_early_weeks(gh, repo, max(at_age(repo, d) for d in windows.values()), now)
            except httpx.HTTPStatusError as e:
                stats.errors.append(f"{repo.full_name}: star history HTTP {e.response.status_code}")
                continue
            values = stars_by_window(weeks, repo, windows)
        with store.transaction():
            store.update(repo.id, **values)
        stats.processed += 1
    return stats


FORKS = f"forks(first: {FORK_PAGE}, {FORK_ORDER}) {{ totalCount {PAGE_INFO} nodes {{ createdAt }} }}"


def forks_query(repos: list[Repo]) -> str:
    parts = [f"r{i}: node(id: {_quote(r.id)}) {{ ... on Repository {{ id {FORKS} }} }}" for i, r in enumerate(repos)]
    return "query {\n" + "\n".join(parts) + "\n}"


def _more_forks(gh: GitHub, repo: Repo, cursor: str) -> dict:
    body = gh.graphql(f"""query {{ node(id: {_quote(repo.id)}) {{ ... on Repository {{
  forks(first: {FORK_PAGE}, after: {_quote(cursor)}, {FORK_ORDER}) {{ {PAGE_INFO} nodes {{ createdAt }} }}
}} }} }}""")
    return body["data"]["node"]["forks"]


def forks_by_window(gh: GitHub, repo: Repo, conn: dict, windows: dict[str, int]) -> dict[str, int]:
    until = max(at_age(repo, d) for d in windows.values())
    created = [parse_time(n["createdAt"]) for n in conn["nodes"]]
    info = conn["pageInfo"]
    while info["hasNextPage"] and created and created[-1] < until:
        conn = _more_forks(gh, repo, info["endCursor"])
        created += [parse_time(n["createdAt"]) for n in conn["nodes"]]
        info = conn["pageInfo"]
    return {f: sum(t < at_age(repo, d) for t in created) for f, d in windows.items()}


def forks(store: Store, gh: GitHub, now: dt.datetime, *, where: str = "1", batch: int = FORK_BATCH) -> StageStats:
    stats = StageStats()
    pending = []
    candidates = store.select(f"gone_at IS NULL AND heavy_at IS NOT NULL AND forks_at_365d IS NULL AND ({where})")
    with store.transaction():
        for repo in candidates:
            windows = _pending_windows(repo, FORK_WINDOWS, now)
            if not windows:
                continue
            if repo.forks_now == 0:
                store.update(repo.id, **dict.fromkeys(windows, 0))
                stats.processed += 1
            else:
                pending.append(repo)

    def apply(chunk: list[Repo], body: dict) -> None:
        data, errors = body["data"], _alias_errors(body)
        updates = {}
        for i, repo in enumerate(chunk):
            node = data.get(f"r{i}")
            if node is None:
                if errors.get(f"r{i}", {}).get("type") == "NOT_FOUND":
                    updates[repo.id] = {"gone_at": iso(now)}
                    stats.gone += 1
                continue
            updates[repo.id] = forks_by_window(gh, repo, node["forks"], _pending_windows(repo, FORK_WINDOWS, now))
        with store.transaction():
            for repo_id, fields in updates.items():
                store.update(repo_id, **fields)
        stats.processed += len(updates)

    small = [r for r in pending if (r.forks_now or 0) < FORK_PAGE]
    large = [r for r in pending if (r.forks_now or 0) >= FORK_PAGE]
    _run_batches(gh, small, batch, forks_query, apply, stats)
    _run_batches(gh, large, 1, forks_query, apply, stats)
    return stats
