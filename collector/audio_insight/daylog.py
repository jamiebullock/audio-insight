# Part of audio-insight
#
# SPDX-FileCopyrightText: 2026 Jamie Bullock
# SPDX-License-Identifier: Zlib

import datetime as dt
import gzip
import io
import json
from pathlib import Path

from pydantic import BaseModel

from .github import GitHub

RESULT_CAP = 1000
PAGE_SIZE = 100
INCOMPLETE_RETRIES = 2
INCOMPLETE_WAIT = 30.0


class LogRow(BaseModel):
    id: int
    node_id: str
    full_name: str
    created_at: str
    description: str | None
    topics: list[str]
    language: str | None
    stars: int
    size: int
    seeds: list[str]
    seen_at: str


class SweepMeta(BaseModel):
    incomplete: list[str] = []
    truncated: list[str] = []


def log_path(out_dir: Path, day: dt.date) -> Path:
    return out_dir / f"{day:%Y}" / f"{day:%m}" / f"{day.isoformat()}.jsonl.gz"


def window(day: dt.date) -> tuple[dt.date, dt.date]:
    return day - dt.timedelta(days=2), day - dt.timedelta(days=1)


def _page(gh: GitHub, query: str, page: int, meta: SweepMeta) -> dict:
    for _ in range(INCOMPLETE_RETRIES):
        d = gh.search_repositories(query, page=page, per_page=PAGE_SIZE)
        if not d["incomplete_results"]:
            return d
        gh.pause(INCOMPLETE_WAIT)
    d = gh.search_repositories(query, page=page, per_page=PAGE_SIZE)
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


def sweep(gh: GitHub, seeds: dict[str, str], start: dt.date, end: dt.date, seen_at: str) -> tuple[list[LogRow], SweepMeta]:
    meta = SweepMeta()
    found: dict[str, LogRow] = {}
    for seed_id, q in seeds.items():
        for it in search_slice(gh, q, start, end, meta):
            row = found.get(it["node_id"])
            if row is None:
                row = found[it["node_id"]] = LogRow(
                    id=it["id"],
                    node_id=it["node_id"],
                    full_name=it["full_name"],
                    created_at=it["created_at"],
                    description=it.get("description"),
                    topics=it.get("topics") or [],
                    language=it.get("language"),
                    stars=it["stargazers_count"],
                    size=it["size"],
                    seeds=[],
                    seen_at=seen_at,
                )
            if seed_id not in row.seeds:
                row.seeds.append(seed_id)
    rows = sorted(found.values(), key=lambda r: (r.created_at, r.node_id))
    return rows, meta


def _write_gzip(path: Path, text: str) -> None:
    buf = io.BytesIO()
    with gzip.GzipFile(fileobj=buf, mode="wb", mtime=0) as gz:
        gz.write(text.encode())
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(buf.getvalue())
    tmp.replace(path)


def run(gh: GitHub, rules: dict, out_dir: Path, day: dt.date, now: dt.datetime) -> Path | None:
    path = log_path(out_dir, day)
    if path.exists():
        return None
    start, end = window(day)
    seen_at = now.strftime("%Y-%m-%dT%H:%M:%SZ")
    rows, meta = sweep(gh, rules["seeds"], start, end, seen_at)
    path.parent.mkdir(parents=True, exist_ok=True)
    summary = {
        "date": day.isoformat(),
        "window": [start.isoformat(), end.isoformat()],
        "rules_version": rules["version"],
        "seeds": sorted(rules["seeds"]),
        "rows": len(rows),
        "requests": gh.requests,
        "incomplete": meta.incomplete,
        "truncated": meta.truncated,
        "started_at": seen_at,
    }
    path.with_name(f"{day.isoformat()}.meta.json").write_text(json.dumps(summary, indent=1) + "\n")
    _write_gzip(path, "".join(r.model_dump_json() + "\n" for r in rows))
    return path


def read(path: Path) -> list[LogRow]:
    with gzip.open(path, "rt") as f:
        return [LogRow.model_validate_json(line) for line in f if line.strip()]
