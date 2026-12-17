# Part of audio-insight
#
# SPDX-FileCopyrightText: 2026 Jamie Bullock
# SPDX-License-Identifier: Zlib

import json

from audio_insight.classify import Inputs
from audio_insight.label import Label, read_sheet
from audio_insight.llm import Reference, run_messages
from audio_insight.reference import label_of, load_reviewer, reference_sheet
from audio_insight.store import Repo, Store

from conftest import FIXTURES, FakeClassifier
from test_llm import client, replying

REVIEWER = load_reviewer()
RECORDED = json.loads((FIXTURES / "reference.json").read_text())


def test_recorded_response_gives_labels():
    sent = []
    params = REVIEWER.request(Inputs(**RECORDED["inputs"]))
    [outcome] = run_messages(client(replying(RECORDED["response"], sent=sent)), [("R_1", params)], workers=1,
                             schema=Reference)
    label = label_of(RECORDED["html_url"], outcome.verdict)
    assert (label.audio, label.types, label.classes) == ("y", ["plugin"], ["delay"])
    assert label.notes.startswith("Z-DELAY is a JUCE VST3 vocal delay plugin")
    [body] = sent
    assert body["model"] == REVIEWER.model and body["system"] == REVIEWER.system
    assert body["output_config"]["effort"] == REVIEWER.effort
    assert body["output_config"]["format"]["type"] == "json_schema"


def test_label_of_drops_repeated_names():
    reference = Reference(reason="r", audio="y", types=["plugin", "plugin"], classes=["eq", "eq", "distortion"])
    assert label_of("u", reference) == Label(html_url="u", audio="y", types=["plugin"], classes=["eq", "distortion"],
                                             notes="r")


def _stored(store: Store, n: int, description: str) -> str:
    url = f"https://github.com/someone/repo{n}"
    store.put(Repo(id=f"R_{n}", full_name=f"someone/repo{n}", html_url=url, created_at="2025-06-01T00:00:00Z",
                   first_seen_at="2025-06-02T00:00:00Z", description=description, readme_path="README.md",
                   blobs_at="2025-06-03T00:00:00Z"))
    store.put_blob(f"R_{n}", "README.md", 9, "# Repo\n")
    return url


def test_reference_sheet_labels_each_repo_and_keeps_rows_already_done(tmp_path):
    store = Store(":memory:")
    urls = [_stored(store, n, d) for n, d in enumerate(["Spring reverb", "Speech engine", "Mystery", "Tape delay"])]
    answers = {"Spring reverb": Reference(reason="a reverb", audio="y", types=["plugin"], classes=["reverb"]),
               "Speech engine": Reference(reason="speech", audio="n", types=[], classes=[])}
    done = [Label(html_url=urls[3], audio="y", types=["plugin"], classes=["delay"], notes="earlier")]
    run = FakeClassifier(answers)
    out = tmp_path / "reference.csv"
    tally = reference_sheet(store, REVIEWER, urls, out, done, run)
    assert sorted(run.sent) == ["R_0", "R_1", "R_2"]
    assert (tally.labelled, tally.kept, tally.failed) == (2, 1, [f"{urls[2]}: no answer"])
    sheet = read_sheet(out)
    assert [s.html_url for s in sheet] == urls
    assert [s.audio for s in sheet] == ["y", "n", "", "y"]
    assert sheet[0].notes == "a reverb" and sheet[3].notes == "earlier"
