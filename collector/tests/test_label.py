# Part of audio-insight
#
# SPDX-FileCopyrightText: 2026 Jamie Bullock
# SPDX-License-Identifier: Zlib

import threading
from pathlib import Path

import httpx
import pytest

from audio_insight.classify import classify_store, load_taxonomy
from audio_insight.label import Label, Session, make_server, problems, read_sheet, vocabulary, write_sheet
from audio_insight.rules import load_rules
from audio_insight.sample import LABEL_COLUMNS
from audio_insight.store import Repo, Store

TAX = load_taxonomy(load_rules())
VOCAB = vocabulary(TAX)
JUCE_CMAKE = "juce_add_plugin(Plugin FORMATS VST3)"
README = "# Spring\nA spring reverb plugin built with JUCE.\n"


def classified_store() -> Store:
    store = Store(":memory:")
    for n in (1, 2):
        repo = Repo(id=f"R_{n}", full_name=f"someone/repo{n}", html_url=f"https://github.com/someone/repo{n}",
                    created_at="2025-06-01T00:00:00Z", first_seen_at="2025-06-02T00:00:00Z",
                    description="Spring reverb", topics=["audio-plugin"], readme_path="README.md",
                    build_files=["CMakeLists.txt"], blobs_at="2025-06-03T00:00:00Z")
        store.put(repo)
        store.put_blob(repo.id, "README.md", len(README), README)
        store.put_blob(repo.id, "CMakeLists.txt", len(JUCE_CMAKE), JUCE_CMAKE)
    classify_store(store, TAX, None)
    return store


def sheet(tmp_path: Path) -> Path:
    path = tmp_path / "dev.csv"
    write_sheet(path, [Label(html_url=f"https://github.com/someone/repo{n}") for n in (1, 2)])
    return path


@pytest.fixture
def served(tmp_path):
    path = sheet(tmp_path)
    server = make_server(Session(classified_store(), path, VOCAB), port=0)
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    thread.start()
    with httpx.Client(base_url=f"http://127.0.0.1:{server.server_port}") as client:
        yield client, path
    server.shutdown()
    server.server_close()


def test_vocabulary_lists_taxonomy_types_and_classes_each_with_other():
    assert VOCAB.types[-1] == "other-app" and "plugin" in VOCAB.types and "daw" in VOCAB.types
    assert VOCAB.classes[-1] == "other" and {"looper", "sequencer", "eq"} <= set(VOCAB.classes)


@pytest.mark.parametrize("label, expected", [
    (Label(html_url="u", audio="y", types=["plugin"], classes=["reverb"]), []),
    (Label(html_url="u", audio="n"), []),
    (Label(html_url="u", audio="?", notes="unsure: README in Thai"), []),
    (Label(html_url="u"), ["audio is not set"]),
    (Label(html_url="u", audio="y"), ["audio software needs at least one type"]),
    (Label(html_url="u", audio="y", types=["plugin"]), ["a plugin needs at least one class (other if none fits)"]),
    (Label(html_url="u", audio="y", types=["plugin"], classes=["other"], notes="other: vocoder"), []),
    (Label(html_url="u", audio="y", types=["library"]), []),
    (Label(html_url="u", audio="n", types=["plugin"]), ["a repo that is not audio software has no types or classes"]),
    (Label(html_url="u", audio="y", types=["vst"], classes=["chorus"]), ["unknown type vst", "unknown class chorus"]),
])
def test_problems(label, expected):
    assert problems(label, VOCAB) == expected


def test_sheet_round_trip_keeps_order_and_columns(tmp_path):
    path = tmp_path / "s.csv"
    labels = [Label(html_url="b", audio="y", types=["plugin", "library"], classes=["eq", "compressor"], notes="a, b"),
              Label(html_url="a")]
    write_sheet(path, labels)
    assert path.read_text().splitlines()[0] == ",".join(LABEL_COLUMNS)
    assert read_sheet(path) == labels


def test_page_and_items_show_repo_content_without_predictions(served):
    client, _ = served
    assert "<title>Label repositories</title>" in client.get("/").text
    data = client.get("/api/items").json()
    assert data["vocabulary"] == VOCAB.model_dump()
    first = data["items"][0]
    assert first["context"]["readme"] == README and first["context"]["build"] == {"CMakeLists.txt": JUCE_CMAKE}
    assert set(first["context"]) == {"full_name", "html_url", "description", "topics", "language", "commit_count",
                                     "template_source", "readme", "build"}
    assert "rule_id" not in str(data) and "g-build-juce" not in str(data)


def test_save_writes_the_sheet_in_vocabulary_order(served):
    client, path = served
    response = client.post("/api/label", json={"html_url": "https://github.com/someone/repo2", "audio": "y",
                                               "types": ["library", "plugin"], "classes": ["reverb"],
                                               "notes": "template\n  fork"})
    assert response.status_code == 200 and response.json() == {"problems": []}
    saved = read_sheet(path)
    assert saved[0].audio == ""
    assert saved[1] == Label(html_url="https://github.com/someone/repo2", audio="y", types=["plugin", "library"],
                             classes=["reverb"], notes="template fork")


@pytest.mark.parametrize("body", [
    {"html_url": "https://github.com/someone/repo1", "audio": "n", "types": ["plugin"]},
    {"html_url": "https://github.com/someone/repo9", "audio": "n"},
    {"html_url": "https://github.com/someone/repo1", "audio": "maybe"},
])
def test_invalid_labels_are_refused_and_the_sheet_is_unchanged(served, body):
    client, path = served
    before = path.read_bytes()
    response = client.post("/api/label", json=body)
    assert response.status_code == 400 and response.json()["problems"]
    assert path.read_bytes() == before
