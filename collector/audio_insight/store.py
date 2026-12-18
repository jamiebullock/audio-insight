# Part of audio-insight
#
# SPDX-FileCopyrightText: 2026 Jamie Bullock
# SPDX-License-Identifier: Zlib

import gzip
import io
import json
import sqlite3
import types
import typing
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from pydantic import BaseModel

SCHEMA_VERSION = 3
BUSY_TIMEOUT = 120.0
IN_DATASET = "labels IS NOT NULL AND labels != '[]'"


class Repo(BaseModel):
    id: str
    database_id: int | None = None
    full_name: str
    html_url: str
    created_at: str
    pushed_at: str | None = None
    archived: bool = False
    archived_at: str | None = None
    is_fork: bool = False
    is_template: bool = False
    template_source: str | None = None
    stars_now: int | None = None
    forks_now: int | None = None
    forks_at_90d: int | None = None
    forks_at_365d: int | None = None
    active_at_6m: bool | None = None
    active_at_12m: bool | None = None
    commits_by_90d: int | None = None
    stars_at_90d: int | None = None
    stars_at_365d: int | None = None
    commit_count: int | None = None
    first_commit_at: str | None = None
    last_commit_at: str | None = None
    lifespan_days: int | None = None
    lifespan_clamped: bool | None = None
    language: str | None = None
    topics: list[str] = []
    description: str | None = None
    readme_path: str | None = None
    readme_bytes: int | None = None
    build_files: list[str] = []
    labels: list[dict] = []
    tier: str | None = None
    audio_evidence: list[str] = []
    substantive: bool | None = None
    discovered_by: list[str] = []
    rules_version: int | None = None
    inputs_hash: str | None = None
    llm_model: str | None = None
    llm_hash: str | None = None
    llm_verdict: dict | None = None
    llm_runs: list[dict] | None = None
    first_seen_at: str
    last_checked_at: str | None = None
    gone_at: str | None = None
    heavy_at: str | None = None
    blobs_at: str | None = None


def _base_type(annotation: object) -> type:
    if isinstance(annotation, types.UnionType):
        annotation = next(a for a in typing.get_args(annotation) if a is not type(None))
    return typing.get_origin(annotation) or annotation


_COLUMN_TYPES = {name: _base_type(f.annotation) for name, f in Repo.model_fields.items()}
COLUMNS = list(_COLUMN_TYPES)
_SQL_TYPES = {str: "TEXT", int: "INTEGER", bool: "INTEGER", list: "TEXT", dict: "TEXT"}
_JSON_TYPES = (list, dict)

_SCHEMA = f"""
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS repos (
  {",\n  ".join(f"{c} {_SQL_TYPES[t]}" + (" PRIMARY KEY" if c == "id" else "") for c, t in _COLUMN_TYPES.items())}
);
CREATE INDEX IF NOT EXISTS repos_created ON repos (created_at);
CREATE TABLE IF NOT EXISTS blobs (
  repo_id TEXT NOT NULL REFERENCES repos (id),
  path TEXT NOT NULL,
  byte_size INTEGER NOT NULL,
  text TEXT,
  PRIMARY KEY (repo_id, path)
);
CREATE TABLE IF NOT EXISTS discovery_slices (
  seed_id TEXT NOT NULL,
  start TEXT NOT NULL,
  end TEXT NOT NULL,
  results INTEGER NOT NULL,
  incomplete TEXT NOT NULL,
  truncated TEXT NOT NULL,
  done_at TEXT NOT NULL,
  PRIMARY KEY (seed_id, start, end)
);
CREATE TABLE IF NOT EXISTS baseline_new_repos (
  month TEXT PRIMARY KEY,
  total_count INTEGER NOT NULL,
  incomplete INTEGER NOT NULL,
  fetched_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS daylog_sightings (
  repo_id TEXT NOT NULL,
  log_date TEXT NOT NULL,
  seen_at TEXT NOT NULL,
  full_name TEXT NOT NULL,
  description TEXT,
  seeds TEXT NOT NULL,
  PRIMARY KEY (repo_id, log_date)
);
CREATE TABLE IF NOT EXISTS ossinsight_months (
  month TEXT PRIMARY KEY,
  first_id INTEGER
);
CREATE TABLE IF NOT EXISTS ossinsight_scanned (
  name TEXT NOT NULL,
  months TEXT NOT NULL,
  dated INTEGER NOT NULL,
  undated_in_range INTEGER NOT NULL,
  undated INTEGER NOT NULL,
  candidates INTEGER NOT NULL,
  done_at TEXT NOT NULL,
  PRIMARY KEY (name, months)
);
CREATE TABLE IF NOT EXISTS ossinsight_candidates (
  database_id INTEGER PRIMARY KEY,
  full_name TEXT NOT NULL,
  month TEXT NOT NULL,
  created_at TEXT,
  description TEXT,
  topics TEXT NOT NULL,
  name_evidence TEXT NOT NULL,
  name_gated INTEGER NOT NULL,
  evidence TEXT,
  gated INTEGER NOT NULL,
  present INTEGER,
  checked_at TEXT
);
CREATE TABLE IF NOT EXISTS snapshot_counts (
  snapshot_date TEXT NOT NULL,
  month TEXT NOT NULL,
  category TEXT NOT NULL,
  count INTEGER NOT NULL,
  substantive_count INTEGER NOT NULL,
  PRIMARY KEY (snapshot_date, month, category)
);
"""


def _to_sql(column: str, value: object) -> object:
    if _COLUMN_TYPES[column] in _JSON_TYPES and value is not None:
        return json.dumps(value, sort_keys=True)
    if isinstance(value, bool):
        return int(value)
    return value


def _from_sql(column: str, value: object) -> object:
    kind = _COLUMN_TYPES[column]
    if value is None:
        return None
    if kind in _JSON_TYPES:
        return json.loads(value)
    if kind is bool:
        return bool(value)
    return value


class Store:
    def __init__(self, path: Path | str):
        self.db = sqlite3.connect(path, isolation_level=None, timeout=BUSY_TIMEOUT)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA journal_mode = WAL")
        self.db.executescript(_SCHEMA)
        found = self.db.execute("SELECT value FROM meta WHERE key = 'schema_version'").fetchone()
        if found is None:
            self.db.execute("INSERT INTO meta VALUES ('schema_version', ?)", (str(SCHEMA_VERSION),))
        elif int(found[0]) in (1, 2):
            self._add_missing_columns()
            self.db.execute("UPDATE repos SET llm_runs = json_array(json(llm_verdict)) "
                            "WHERE llm_verdict IS NOT NULL AND llm_runs IS NULL")
            self.db.execute("UPDATE meta SET value = ? WHERE key = 'schema_version'", (str(SCHEMA_VERSION),))
        elif int(found[0]) != SCHEMA_VERSION:
            raise RuntimeError(f"database schema {found[0]} does not match collector schema {SCHEMA_VERSION}")

    def _add_missing_columns(self) -> None:
        present = {row["name"] for row in self.db.execute("PRAGMA table_info(repos)")}
        for column in COLUMNS:
            if column not in present:
                self.db.execute(f"ALTER TABLE repos ADD COLUMN {column} {_SQL_TYPES[_COLUMN_TYPES[column]]}")

    def close(self) -> None:
        self.db.close()

    @contextmanager
    def transaction(self) -> Iterator[None]:
        # A deferred transaction that reads first fails at once if another connection writes in between;
        # IMMEDIATE waits up to the busy timeout for the write lock.
        self.db.execute("BEGIN IMMEDIATE")
        try:
            yield
        except BaseException:
            self.db.execute("ROLLBACK")
            raise
        self.db.execute("COMMIT")

    def get(self, repo_id: str) -> Repo | None:
        row = self.db.execute("SELECT * FROM repos WHERE id = ?", (repo_id,)).fetchone()
        return None if row is None else self._repo(row)

    def select(self, where: str = "1", params: tuple = (), order: str = "created_at, id") -> list[Repo]:
        rows = self.db.execute(f"SELECT * FROM repos WHERE {where} ORDER BY {order}", params)
        return [self._repo(r) for r in rows]

    def put(self, repo: Repo) -> None:
        values = [_to_sql(c, getattr(repo, c)) for c in COLUMNS]
        self.db.execute(
            f"INSERT OR REPLACE INTO repos ({', '.join(COLUMNS)}) VALUES ({', '.join('?' * len(COLUMNS))})", values
        )

    def update(self, repo_id: str, **fields: object) -> None:
        sets = ", ".join(f"{c} = ?" for c in fields)
        self.db.execute(f"UPDATE repos SET {sets} WHERE id = ?", [*(_to_sql(c, v) for c, v in fields.items()), repo_id])

    def put_blob(self, repo_id: str, path: str, byte_size: int, text: str | None) -> None:
        self.db.execute("INSERT OR REPLACE INTO blobs VALUES (?, ?, ?, ?)", (repo_id, path, byte_size, text))

    def has_blob(self, repo_id: str, path: str) -> bool:
        return self.db.execute("SELECT 1 FROM blobs WHERE repo_id = ? AND path = ?", (repo_id, path)).fetchone() is not None

    def blob_text(self, repo_id: str, path: str) -> str | None:
        row = self.db.execute("SELECT text FROM blobs WHERE repo_id = ? AND path = ?", (repo_id, path)).fetchone()
        return None if row is None else row[0]

    @staticmethod
    def _repo(row: sqlite3.Row) -> Repo:
        return Repo(**{c: v for c in COLUMNS if (v := _from_sql(c, row[c])) is not None})

    def export(self, path: Path) -> int:
        """Write every repo as gzipped JSON lines sorted by id; README and build file text stay in the database."""
        repos = self.select(order="id")
        buf = io.BytesIO()
        with gzip.GzipFile(fileobj=buf, mode="wb", mtime=0) as gz:
            for repo in repos:
                gz.write((repo.model_dump_json() + "\n").encode())
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_bytes(buf.getvalue())
        tmp.replace(path)
        return len(repos)


def rebuild(export_path: Path, db_path: Path) -> int:
    if db_path.exists():
        raise FileExistsError(db_path)
    store = Store(db_path)
    n = 0
    with gzip.open(export_path, "rt") as f, store.transaction():
        for line in f:
            if line.strip():
                store.put(Repo.model_validate_json(line))
                n += 1
    store.close()
    return n
