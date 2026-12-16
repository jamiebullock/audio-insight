# Part of audio-insight
#
# SPDX-FileCopyrightText: 2026 Jamie Bullock
# SPDX-License-Identifier: Zlib

import pytest

from audio_insight.classify import classify_store, load_taxonomy
from audio_insight.cli import main
from audio_insight.label import Label, write_sheet
from audio_insight.precision import AUDIO, label_order, precision, score, wilson
from audio_insight.rules import load_rules
from audio_insight.store import Repo, Store

TAX = load_taxonomy(load_rules())
JUCE_CMAKE = "juce_add_plugin(Plugin FORMATS VST3)"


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
    classify_store(store, TAX)
    return store, [Label(html_url=reverb, audio="y", types=["plugin"], classes=["reverb"]),
                   Label(html_url=delay, audio="n"),
                   Label(html_url=unsure, audio="?")]


def test_precision_counts_repos_not_audio_as_wrong_and_leaves_out_unsure(labelled):
    store, labels = labelled
    table = {p.label: p for p in precision(score(store, TAX, labels), label_order(TAX))}
    assert (table[AUDIO].n, table[AUDIO].correct) == (2, 1)
    assert (table["plugin"].n, table["plugin"].correct) == (2, 1)
    assert (table["reverb"].n, table["reverb"].correct) == (1, 1)
    assert (table["delay"].n, table["delay"].correct) == (1, 0)
    assert "synth" not in table


def test_precision_command_lists_disagreements(labelled, tmp_path, capsys):
    store, labels = labelled
    store.close()
    sheet = tmp_path / "sheet.csv"
    write_sheet(sheet, labels)
    assert main(["precision", "--db", str(tmp_path / "collector.db"), "--sheet", str(sheet), "--rows"]) == 0
    out = capsys.readouterr().out
    assert "2 labelled repos" in out
    assert "repo1  predicted only: audio, delay, plugin; labelled only: -" in out
