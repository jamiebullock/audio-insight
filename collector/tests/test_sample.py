# Part of audio-insight
#
# SPDX-FileCopyrightText: 2026 Jamie Bullock
# SPDX-License-Identifier: Zlib

import csv
import random
from collections import Counter

from audio_insight.classify import classify_store, load_taxonomy
from audio_insight.rules import load_rules
from audio_insight.sample import (LABEL_COLUMNS, NEAR_MISSES, RANDOM_GATED, STRATUM_SIZE, draw_sample, gate_result,
                                  read_urls, split_evenly, strata, write_sample)
from audio_insight.store import Repo, Store

from conftest import FakeClassifier, verdict

TAX = load_taxonomy(load_rules())
JUCE_CMAKE = "juce_add_plugin(Plugin FORMATS VST3)"
ANSWERS = {"Spring reverb": verdict("plugin", main_class="reverb"),
           "Tape delay plugin": verdict("plugin", main_class="delay"),
           "Polyphonic synthesizer": verdict("plugin", main_class="synth"), "A tiny DAW": verdict("daw"),
           "Speech engine plugin": verdict(audio="n")}


def put(store: Store, n: int, description: str, build: bool = True, year: int = 2025) -> None:
    repo = Repo(id=f"R_{n:04}", full_name=f"someone/repo{n}", html_url=f"https://github.com/someone/repo{n}",
                created_at=f"{year}-06-01T00:00:00Z", first_seen_at="2025-06-02T00:00:00Z", description=description,
                build_files=["CMakeLists.txt"] if build else [], blobs_at="2025-06-03T00:00:00Z")
    store.put(repo)
    if build:
        store.put_blob(repo.id, "CMakeLists.txt", len(JUCE_CMAKE), JUCE_CMAKE)


def populated() -> Store:
    store = Store(":memory:")
    kinds = [("Spring reverb", 150), ("Tape delay plugin", 40), ("Polyphonic synthesizer", 12),
             ("A tiny DAW", 5)]
    n = 0
    for description, count in kinds:
        for _ in range(count):
            put(store, n := n + 1, description)
    for _ in range(80):
        put(store, n := n + 1, "Music streaming bot for chat servers", build=False)
    for _ in range(20):
        put(store, n := n + 1, "Expense tracker", build=False)
    for _ in range(10):
        put(store, n := n + 1, "Speech engine plugin")
    classify_store(store, TAX, FakeClassifier(ANSWERS))
    return store


def test_sample_has_random_gated_repos_then_fills_strata():
    drawn = draw_sample(populated(), TAX, seed=1)
    reasons = Counter(d.drawn_as.split(":")[0] for d in drawn)
    assert reasons["random"] == RANDOM_GATED
    assert len({d.repo.id for d in drawn}) == len(drawn)
    counts = Counter(s for d in drawn if d.drawn_as != "near-miss" for s in strata(d.repo))
    assert counts["delay"] >= STRATUM_SIZE and counts["reverb"] >= STRATUM_SIZE
    assert counts["synth"] == 12 and counts["daw"] == 5


def test_random_part_is_spread_evenly_over_creation_years():
    store = Store(":memory:")
    n = 0
    for year, count in [(2019, 5), (2020, 200), (2021, 200)]:
        for _ in range(count):
            put(store, n := n + 1, "Spring reverb", year=year)
    classify_store(store, TAX, FakeClassifier(ANSWERS))
    drawn = draw_sample(store, TAX, seed=3)
    years = Counter(d.repo.created_at[:4] for d in drawn if d.drawn_as == "random")
    assert years["2019"] == 5 and sorted([years["2020"], years["2021"]]) == [47, 48]


def test_split_evenly_caps_small_groups_and_hands_on_the_rest():
    assert split_evenly({"a": 2, "b": 50, "c": 50}, 30, random.Random(0)) == {"a": 2, "b": 14, "c": 14}
    assert sum(split_evenly({"a": 10, "b": 10, "c": 10}, 100, random.Random(0)).values()) == 30
    assert sorted(split_evenly(dict.fromkeys("abcdefgh", 1000), 100, random.Random(0)).values()) == [12] * 4 + [13] * 4


def test_near_misses_fail_the_gate_and_mention_audio():
    drawn = draw_sample(populated(), TAX, seed=1)
    misses = [d.repo for d in drawn if d.drawn_as == "near-miss"]
    assert len(misses) == NEAR_MISSES
    assert all(not r.labels and r.description.startswith("Music streaming") for r in misses)


def test_sample_is_reproducible_and_excludes_earlier_sheets(tmp_path):
    store = populated()
    first = draw_sample(store, TAX, seed=7)
    assert [d.repo.id for d in first] == [d.repo.id for d in draw_sample(store, TAX, seed=7)]

    sheet, predictions = tmp_path / "dev.csv", tmp_path / "pred.csv"
    write_sample(first, 7, sheet, predictions)
    second = draw_sample(store, TAX, seed=8, exclude=read_urls(sheet))
    assert not {d.repo.html_url for d in second} & read_urls(sheet)


def test_label_sheet_carries_no_predictions(tmp_path):
    drawn = draw_sample(populated(), TAX, seed=1)
    sheet, predictions = tmp_path / "dev.csv", tmp_path / "pred.csv"
    write_sample(drawn, 1, sheet, predictions)
    with sheet.open(newline="") as f:
        rows = list(csv.DictReader(f))
    assert tuple(rows[0]) == LABEL_COLUMNS and len(rows) == len(drawn)
    assert all(row[c] == "" for row in rows for c in LABEL_COLUMNS if c != "html_url")
    with predictions.open(newline="") as f:
        predicted = {row["html_url"]: row for row in csv.DictReader(f)}
    assert {row["html_url"] for row in rows} == set(predicted)
    assert Counter(row["gate"] for row in predicted.values()) == {"pass": len(drawn) - NEAR_MISSES,
                                                                   "fail": NEAR_MISSES}


def test_repos_the_classifier_calls_not_audio_are_neither_drawn_nor_near_misses():
    store = populated()
    speech = [r for r in store.select() if r.description == "Speech engine plugin"]
    assert {gate_result(r) for r in speech} == {"not-audio"}
    assert not {d.repo.id for d in draw_sample(store, TAX, seed=1)} & {r.id for r in speech}
