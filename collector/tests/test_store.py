# Part of audio-insight
#
# SPDX-FileCopyrightText: 2026 Jamie Bullock
# SPDX-License-Identifier: Zlib

import gzip
import sqlite3

import pytest

from audio_insight.discover import record_candidate
from audio_insight.store import SCHEMA_VERSION, Repo, Store, rebuild


def stored(search_page: dict) -> Store:
    store = Store(":memory:")
    for it in search_page["items"]:
        record_candidate(store, it, "t-juce", "2026-12-08T00:00:00Z")
    return store


def test_candidate_from_recorded_search_item(search_page):
    store = stored(search_page)
    it = search_page["items"][0]
    repo = store.get(it["node_id"])
    assert repo.full_name == it["full_name"]
    assert repo.database_id == it["id"]
    assert repo.topics == it["topics"]
    assert repo.stars_now == it["stargazers_count"]
    assert repo.discovered_by == ["t-juce"]
    assert repo.stars_at_90d is None and repo.active_at_6m is None


def test_second_seed_is_added_once(search_page):
    store = stored(search_page)
    it = search_page["items"][0]
    record_candidate(store, it, "k-juce", "2026-12-09T00:00:00Z")
    record_candidate(store, it, "k-juce", "2026-12-09T00:00:00Z")
    repo = store.get(it["node_id"])
    assert repo.discovered_by == ["k-juce", "t-juce"]
    assert repo.first_seen_at == "2026-12-08T00:00:00Z"


def test_export_then_rebuild_round_trips(tmp_path, search_page):
    store = stored(search_page)
    first = store.select()[0]
    store.update(first.id, active_at_6m=False, active_at_12m=True, stars_at_90d=0, lifespan_clamped=True,
                 labels=[{"type": "plugin", "class": "eq", "rule_id": "eq-1"}], build_files=["CMakeLists.txt"])
    store.put_blob(first.id, "README.md", 5, "hello")
    export = tmp_path / "repos.jsonl.gz"
    assert store.export(export) == 3

    assert rebuild(export, tmp_path / "rebuilt.db") == 3
    rebuilt = Store(tmp_path / "rebuilt.db")
    assert rebuilt.select() == store.select()
    assert rebuilt.get(first.id).active_at_6m is False
    assert rebuilt.blob_text(first.id, "README.md") is None

    again = tmp_path / "again.jsonl.gz"
    rebuilt.export(again)
    assert gzip.decompress(again.read_bytes()) == gzip.decompress(export.read_bytes())


def test_export_leaves_out_blob_text(tmp_path, search_page):
    store = stored(search_page)
    store.put_blob(store.select()[0].id, "README.md", 11, "secret text")
    store.export(tmp_path / "e.jsonl.gz")
    assert b"secret text" not in gzip.decompress((tmp_path / "e.jsonl.gz").read_bytes())


def test_rebuild_refuses_existing_database(tmp_path, search_page):
    stored(search_page).export(tmp_path / "e.jsonl.gz")
    Store(tmp_path / "db").close()
    with pytest.raises(FileExistsError):
        rebuild(tmp_path / "e.jsonl.gz", tmp_path / "db")


def test_transaction_rolls_back_on_error(search_page):
    store = stored(search_page)
    repo = store.select()[0]
    with pytest.raises(RuntimeError), store.transaction():
        store.update(repo.id, stars_now=999)
        raise RuntimeError
    assert store.get(repo.id).stars_now == repo.stars_now


def test_repo_model_round_trips_every_column():
    repo = Repo(id="R_1", full_name="a/b", html_url="https://github.com/a/b", created_at="2025-06-01T00:00:00Z",
                first_seen_at="2026-12-08T00:00:00Z", topics=["juce"], audio_evidence=["juce"], substantive=False,
                llm_verdict={"audio": "y", "types": ["plugin"]})
    store = Store(":memory:")
    store.put(repo)
    assert store.get("R_1") == repo


def test_schema_1_database_gains_the_new_columns(tmp_path):
    path = tmp_path / "old.db"
    db = sqlite3.connect(path)
    db.executescript("CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);"
                     "INSERT INTO meta VALUES ('schema_version', '1');"
                     "CREATE TABLE repos (id TEXT PRIMARY KEY, full_name TEXT, html_url TEXT, created_at TEXT,"
                     " first_seen_at TEXT);"
                     "INSERT INTO repos VALUES ('R_1', 'a/b', 'https://github.com/a/b', '2025-06-01', '2025-06-02');")
    db.close()
    store = Store(path)
    assert store.get("R_1").llm_verdict is None
    store.update("R_1", llm_verdict={"audio": "n"})
    assert store.get("R_1").llm_verdict == {"audio": "n"}
    assert store.db.execute("SELECT value FROM meta WHERE key = 'schema_version'").fetchone()[0] == str(SCHEMA_VERSION)


def test_schema_2_database_keeps_its_verdict_as_the_first_run(tmp_path):
    path = tmp_path / "old.db"
    db = sqlite3.connect(path)
    db.executescript("CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);"
                     "INSERT INTO meta VALUES ('schema_version', '2');"
                     "CREATE TABLE repos (id TEXT PRIMARY KEY, full_name TEXT, html_url TEXT, created_at TEXT,"
                     " first_seen_at TEXT, llm_verdict TEXT);"
                     "INSERT INTO repos VALUES ('R_1', 'a/b', 'https://github.com/a/b', '2025-06-01', '2025-06-02',"
                     " '{\"audio\": \"y\"}');"
                     "INSERT INTO repos VALUES ('R_2', 'a/c', 'https://github.com/a/c', '2025-06-01', '2025-06-02',"
                     " NULL);")
    db.close()
    store = Store(path)
    assert store.get("R_1").llm_runs == [{"audio": "y"}]
    assert store.get("R_2").llm_runs is None
