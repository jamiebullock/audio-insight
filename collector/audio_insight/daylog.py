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

from .discover import SweepMeta, search_slice
from .github import GitHub
from .store import Repo, Store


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


def log_path(out_dir: Path, day: dt.date) -> Path:
    return out_dir / f"{day:%Y}" / f"{day:%m}" / f"{day.isoformat()}.jsonl.gz"


def window(day: dt.date) -> tuple[dt.date, dt.date]:
    return day - dt.timedelta(days=2), day - dt.timedelta(days=1)


def sweep(
    gh: GitHub, seeds: dict[str, str], start: dt.date, end: dt.date, seen_at: str
) -> tuple[list[LogRow], SweepMeta]:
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


def import_logs(store: Store, log_dir: Path) -> tuple[int, int]:
    """Record every sighting in the log directory and add unseen repos as candidates; returns (files, new repos)."""
    files = sorted(log_dir.glob("*/*/*.jsonl.gz"))
    added = 0
    for path in files:
        log_date = path.name.removesuffix(".jsonl.gz")
        with store.transaction():
            for row in read(path):
                store.db.execute(
                    "INSERT OR IGNORE INTO daylog_sightings VALUES (?, ?, ?, ?, ?, ?)",
                    (row.node_id, log_date, row.seen_at, row.full_name, row.description, json.dumps(row.seeds)),
                )
                repo = store.get(row.node_id)
                if repo is None:
                    store.put(Repo(
                        id=row.node_id,
                        database_id=row.id,
                        full_name=row.full_name,
                        html_url=f"https://github.com/{row.full_name}",
                        created_at=row.created_at,
                        description=row.description,
                        topics=row.topics,
                        language=row.language,
                        stars_now=row.stars,
                        discovered_by=sorted(row.seeds),
                        first_seen_at=row.seen_at,
                    ))
                    added += 1
                else:
                    store.update(
                        repo.id,
                        discovered_by=sorted(set(repo.discovered_by) | set(row.seeds)),
                        first_seen_at=min(repo.first_seen_at, row.seen_at),
                    )
    return len(files), added
