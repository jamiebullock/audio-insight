# Part of audio-insight
#
# SPDX-FileCopyrightText: 2026 Jamie Bullock
# SPDX-License-Identifier: Zlib

import json

import pytest

from audio_insight.classify import classify_store, load_taxonomy
from audio_insight.cli import main
from audio_insight.label import Label, write_sheet
from audio_insight.precision import AUDIO, Precision, label_order, precision, score, wilson
from audio_insight.rules import load_rules
from audio_insight.store import Repo, Store

from conftest import FakeClassifier, verdict

TAX = load_taxonomy(load_rules())
JUCE_CMAKE = "juce_add_plugin(Plugin FORMATS VST3)"
ANSWERS = {"Spring reverb": verdict("plugin", main_class="reverb"),
           "Tape delay plugin": verdict("plugin", main_class="delay"),
           "Reverb": verdict("plugin", main_class="reverb"),
           "Step sequencer app": verdict("other-app", main_class="sequencer"),
           "Multitrack editor": verdict("audio-editor")}


def put(store: Store, n: int, description: str) -> str:
    repo = Repo(id=f"R_{n}", full_name=f"someone/repo{n}", html_url=f"https://github.com/someone/repo{n}",
                created_at="2025-06-01T00:00:00Z", first_seen_at="2025-06-02T00:00:00Z", description=description,
                build_files=["CMakeLists.txt"], blobs_at="2025-06-03T00:00:00Z")
    store.put(repo)
    store.put_blob(repo.id, "CMakeLists.txt", len(JUCE_CMAKE), JUCE_CMAKE)
    return repo.html_url


@pytest.mark.parametrize("correct, n, low, high", [(0, 10, 0.0, 0.2775), (30, 30, 0.8865, 1.0), (26, 30, 0.7032, 0.9470)])
def test_wilson_interval(correct, n, low, high):
    assert wilson(correct, n) == pytest.approx((low, high), abs=1e-4)


def test_wilson_interval_without_data_is_uninformative():
    assert wilson(0, 0) == (0.0, 1.0)


@pytest.fixture
def labelled(tmp_path) -> tuple[Store, list[Label]]:
    store = Store(tmp_path / "collector.db")
    reverb, delay, unsure = (put(store, n, d) for n, d in enumerate(("Spring reverb", "Tape delay plugin", "Reverb")))
    classify_store(store, TAX, FakeClassifier(ANSWERS))
    return store, [Label(html_url=reverb, audio="y", types=["plugin"], classes=["reverb"]),
                   Label(html_url=delay, audio="n"),
                   Label(html_url=unsure, audio="?")]


def test_precision_counts_repos_not_audio_as_wrong_and_leaves_out_unsure(labelled):
    store, labels = labelled
    scored, unclassified = score(store, TAX, labels)
    assert unclassified == []
    table = {p.label: p for p in precision(scored, label_order(TAX))}
    assert (table[AUDIO].n, table[AUDIO].correct) == (2, 1)
    assert (table["plugin"].n, table["plugin"].correct) == (2, 1)
    assert (table["reverb"].n, table["reverb"].correct) == (1, 1)
    assert (table["delay"].n, table["delay"].correct) == (1, 0)
    assert (table["synth"].n, table["synth"].correct) == (0, 0)


def test_precision_command_lists_disagreements(labelled, tmp_path, capsys):
    store, labels = labelled
    store.close()
    sheet = tmp_path / "sheet.csv"
    write_sheet(sheet, labels)
    assert main(["precision", "--db", str(tmp_path / "collector.db"), "--sheet", str(sheet), "--rows"]) == 0
    out = capsys.readouterr().out
    assert "2 labelled repos; 0 not yet classified" in out
    assert "repo1  predicted only: audio, delay, plugin; labelled only: -" in out


def test_classes_count_only_on_plugins(tmp_path):
    store = Store(tmp_path / "collector.db")
    app = put(store, 1, "Step sequencer app")
    classify_store(store, TAX, FakeClassifier(ANSWERS))
    [scored], _ = score(store, TAX, [Label(html_url=app, audio="y", types=["other-app"], classes=["sequencer"])])
    assert scored.predicted == scored.labelled == {AUDIO, "other-app"}


def test_repos_not_classified_with_these_rules_are_left_out(tmp_path):
    store = Store(tmp_path / "collector.db")
    reverb = put(store, 1, "Spring reverb")
    classify_store(store, TAX, None)
    scored, unclassified = score(store, TAX, [Label(html_url=reverb, audio="y", types=["plugin"], classes=["reverb"])])
    assert scored == [] and unclassified == [reverb]


def test_merged_label_counts_a_repo_with_any_of_its_labels(tmp_path):
    store = Store(tmp_path / "collector.db")
    editor = put(store, 1, "Multitrack editor")
    classify_store(store, TAX, FakeClassifier(ANSWERS))
    scored, _ = score(store, TAX, [Label(html_url=editor, audio="y", types=["daw"])])
    table = {p.label: p for p in precision(scored, label_order(TAX))}
    assert (table["audio-editor"].n, table["audio-editor"].correct) == (1, 0)
    assert (table["daw-or-audio-editor"].n, table["daw-or-audio-editor"].correct) == (1, 1)


@pytest.mark.parametrize("n, correct, meets", [(30, 30, True), (29, 29, False), (30, 26, True), (30, 25, False)])
def test_bar_needs_thirty_repos_and_a_lower_bound_of_seventy_percent(n, correct, meets):
    low, high = wilson(correct, n)
    assert Precision(label="reverb", n=n, correct=correct, low=low, high=high).meets_bar is meets


def test_precision_command_writes_the_table_for_the_site(labelled, tmp_path):
    store, labels = labelled
    store.close()
    sheet, out = tmp_path / "test_v1.csv", tmp_path / "precision.json"
    write_sheet(sheet, labels)
    assert main(["precision", "--db", str(tmp_path / "collector.db"), "--sheet", str(sheet), "--out", str(out)]) == 0
    written = json.loads(out.read_text())
    assert (written["rules_version"], written["sample"]) == (TAX.version, "test_v1.csv")
    assert (written["labelled_repos"], written["unsure_left_out"]) == (2, 1)
    reverb = next(p for p in written["labels"] if p["label"] == "reverb")
    assert (reverb["n"], reverb["correct"], reverb["meets_bar"]) == (1, 1, False)


def test_precision_command_writes_nothing_while_repos_wait_for_these_rules(tmp_path):
    store = Store(tmp_path / "collector.db")
    reverb = put(store, 1, "Spring reverb")
    classify_store(store, TAX, None)
    store.close()
    sheet, out = tmp_path / "test_v1.csv", tmp_path / "precision.json"
    write_sheet(sheet, [Label(html_url=reverb, audio="y", types=["plugin"], classes=["reverb"])])
    assert main(["precision", "--db", str(tmp_path / "collector.db"), "--sheet", str(sheet), "--out", str(out)]) == 1
    assert not out.exists()
