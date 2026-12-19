# Part of audio-insight
#
# SPDX-FileCopyrightText: 2026 Jamie Bullock
# SPDX-License-Identifier: Zlib

import pytest

from audio_insight.classify import (CLASSIFIER_RULE_ID, Inputs, classify, classify_store, gate, inputs_for,
                                    labels_of, load_taxonomy, passes, readme_head, split_name)
from audio_insight.llm import request_hash
from audio_insight.rules import load_rules
from audio_insight.store import Repo, Store, rebuild

from conftest import FakeClassifier, verdict

TAX = load_taxonomy(load_rules())
RUNS = TAX.classifier.runs

JUCE_CMAKE = "juce_add_plugin(Plugin FORMATS VST3 AU Standalone)\ntarget_link_libraries(Plugin juce::juce_audio_utils)"


def inputs(full_name: str = "someone/project", description: str | None = None, topics: list[str] | None = None,
           readme: str | None = None, build: dict | None = None, **extra) -> Inputs:
    fields = dict(full_name=full_name, description=description, topics=topics or [], readme=readme, build=build or {},
                  readme_bytes=len(readme or ""), commits_by_90d=None, commit_count=None, template_source=None)
    return Inputs(**fields | extra)


def juce_plugin(description: str, **kw) -> Inputs:
    return inputs(description=description, build={"CMakeLists.txt": JUCE_CMAKE}, **kw)


def label(type_: str, class_: str | None = None) -> dict:
    return {"type": type_, "class": class_, "rule_id": CLASSIFIER_RULE_ID}


def test_juce_build_passes_the_gate():
    assert passes(gate(juce_plugin("Simple multiband compressor"), TAX))


@pytest.mark.parametrize("description", [
    "Blazing-fast microfile compressor with integrity checks",
    "An app that compresses video",
    "Image compressor app",
])
def test_file_and_image_compressors_are_not_audio(description):
    readme = "# Compressor\nZstd and gzip under the hood."
    assert gate(inputs("someone/compressor", description, readme=readme), TAX) == []


@pytest.mark.parametrize("description", [
    "OpenCV lens distortion correction for camera calibration",
    "Estimates radial distortion coefficients from checkerboard images",
])
def test_lens_distortion_is_not_audio(description):
    assert gate(inputs("someone/undistort", description, topics=["opencv"]), TAX) == []


@pytest.mark.parametrize("full_name, description, readme, rule", [
    ("someone/v3-10-Cubase-Pro-VST-Collection", "Steinberg Cubase Pro 2025 Descargar Gratis + KeyGen & Serial Key",
     "# Steinberg Cubase Pro 2025\nThe Ultimate Digital Audio Workstation", "x-spam-crack"),
    ("someone/Sylenth1-Crack-hy", "A modified version of the popular synthesizer", None, "x-spam-crack"),
    ("Maximus-FL-Studio/Menu", "A professional mastering and multiband compressor plugin",
     "# Maximus for FL Studio\nUnlock the full version of Maximus.", "x-spam-owner"),
    ("someone/WaveStudio", "Professional audio editor for producers",
     "# WaveStudio\nFree download for Windows 2025. Pre-activated, no license key needed.", "x-spam-readme"),
    ("someone/XLN-Audio-XO-2026", "Download the XLN Audio XO installer for Windows 10 and 11 to organize your drum "
     "samples with an integrated creative sequencer.", "# XLN Audio XO\nA plugin inside your DAW.", "x-spam-installer"),
    ("someone/cubase", "Cubase 13.5 pre-configured environment for professional audio production",
     "# Cubase\nDigital audio workstation.", "x-spam-installer"),
    ("someone/soundpad", "Soundpad 2026 automated deployment pipeline for professional digital audio",
     "# Soundpad\nAudio plugin.", "x-spam-installer"),
    ("someone/darkverb", "Mors Darkverb 2026 Premium Edition Latest Tool & Performance Tweak",
     "# Darkverb\nReverb VST plugin.", "x-spam-installer"),
    ("someone/reverb-clone", "Best Telefunken Echomixer Spring Reverb VST Plugin 2026",
     "# Echomixer\nSpring reverb VST plugin.", "x-spam-installer"),
    ("someone/Pro-Tools-2026-Studio", None,
     "# Pro-Tools-2026-Studio\nA DAW toolkit.\n## Download\n1. **[DOWNLOAD — Click Here](https://example.com)**",
     "x-spam-readme"),
    ("Merging-Pyramix/Pyramix-DAW", "Merging Pyramix brings multitrack recording, editing, mixing, and mastering",
     "# Pyramix\n[![GET Pyramix](https://img.shields.io/badge/GET-Pyramix-B45309?style=for-the-badge)]"
     "(https://merging-pyramix.github.io/Pyramix-DAW/)", "x-spam-get-badge"),
    ("genniv89/sparkitraw-audio-plugin", "SparkitRaw Audio Plugin: Chord-Hold Tempo-Synced Arp Studio Tool",
     "# SparkitRaw\n### PowerShell Setup Button\n[![](files/button.png)](https://genniv89.github.io/)",
     "x-spam-setup-button"),
])
def test_cracked_software_spam_is_rejected(full_name, description, readme, rule):
    evidence = gate(inputs(full_name, description, readme=readme), TAX)
    assert not passes(evidence) and rule in evidence


@pytest.mark.parametrize("topics", [["vst", "download"], ["vst", "softube-download", "softube-collection"]])
def test_download_topics_are_spam(topics):
    evidence = gate(juce_plugin("Analog console emulation plugin", topics=topics), TAX)
    assert not passes(evidence) and "x-spam-topic" in evidence


@pytest.mark.parametrize("description, topics", [
    ("Spring reverb plugin, presets download from the release page", ["vst", "downloader-free"]),
    ("Sample browser plugin; the 2024 rewrite of our drum library", ["soundcloud-downloader"]),
    ("Code for the JUCE hands-on meet-up in June 2024", []),
])
def test_downloads_and_years_alone_are_not_spam(description, topics):
    assert passes(gate(juce_plugin(description, topics=topics), TAX))


def test_crack_as_a_sound_is_not_spam():
    readme = "# Spark\nPrimary source: the loud, impulsive crack of the main electrical discharge. Vinyl crackle too."
    assert passes(gate(juce_plugin("Thermoacoustic synthesizer plugin", readme=readme), TAX))


@pytest.mark.parametrize("full_name", ["someone/someone", "some-org/.github"])
def test_profile_repos_are_rejected(full_name):
    assert gate(inputs(full_name, "I build JUCE audio plugins", readme="Skills: JUCE, VST3, C++"), TAX) == ["x-profile"]


def test_text_to_speech_is_not_audio_software():
    assert not passes(gate(inputs("someone/tts", "Unified text-to-speech plugin with three engines"), TAX))


@pytest.mark.parametrize("full_name", ["someone/final_homework_Lv2", "someone/lv2-final-mission"])
def test_level_two_coursework_is_not_lv2(full_name):
    assert gate(inputs(full_name), TAX) == []


def test_plugin_takes_the_main_class():
    labels = labels_of(verdict("plugin", main_class="reverb"))
    assert labels == [label("plugin", "reverb")]


@pytest.mark.parametrize("main_class", ["none", "other"])
def test_no_class_or_other_gives_no_class(main_class):
    assert labels_of(verdict("plugin", main_class=main_class)) == [label("plugin")]


def test_class_goes_on_the_plugin_when_there_are_several_types():
    labels = labels_of(verdict("library", "plugin", main_class="synth"))
    assert labels == [label("library"), label("plugin", "synth")]


def test_class_goes_on_the_library_or_else_the_first_type():
    assert labels_of(verdict("other-app", "library", main_class="eq")) == [label("other-app"), label("library", "eq")]
    assert labels_of(verdict("daw", main_class="sequencer")) == [label("daw", "sequencer")]


def test_audio_without_a_type_is_other_app():
    assert labels_of(verdict(main_class="synth")) == [label("other-app", "synth")]


@pytest.mark.parametrize("audio", ["n", "?"])
def test_not_audio_gives_no_labels(audio):
    assert labels_of(verdict("plugin", main_class="reverb", audio=audio)) == []


@pytest.mark.parametrize("v, tier", [
    (verdict("plugin", main_class="reverb"), "basic"),
    (verdict("plugin", main_class="granular"), "medium"),
    (verdict("daw", "plugin", main_class="synth"), "complex"),
    (verdict("library", main_class="synth"), None),
    (verdict("other-app", main_class="synth"), None),
    (verdict("plugin", main_class="other"), None),
])
def test_tier(v, tier):
    assert classify(juce_plugin("x"), TAX, v).tier == tier


def test_verdict_is_ignored_when_the_gate_fails():
    result = classify(inputs("someone/tts", "Text-to-speech engine"), TAX, verdict("plugin", main_class="reverb"))
    assert result.labels == [] and result.tier is None


def test_readme_head_drops_markup():
    readme = ("<!-- x -->\n[![build](https://x/badge.svg)](https://x)\n# Title\n<p align='center'>A **reverb**</p>"
              "\n```\ncmake -B build\n```\nSee [the docs](https://example.com).")
    assert readme_head(readme) == "Title A reverb See the docs."


@pytest.mark.parametrize("name, words", [
    ("JuceSynth", "Juce Synth"), ("OB-Xf", "OB Xf"), ("vst_eq.rs", "vst eq rs"), ("EQlibrium", "E Qlibrium"),
])
def test_split_name(name, words):
    assert split_name(name) == words


def test_substantive_needs_thresholds_and_a_closed_window():
    rules = load_rules()
    rules["substantive"] = {"commits_by_90d_min": None, "readme_bytes_min": None}
    assert classify(juce_plugin("Reverb", commits_by_90d=40), load_taxonomy(rules), None).substantive is None
    assert classify(juce_plugin("Reverb", readme="x" * 600), TAX, None).substantive is None


@pytest.mark.parametrize("commits, readme_bytes, expected", [(2, 500, True), (1, 5000, False), (40, 499, False)])
def test_substantive_thresholds(commits, readme_bytes, expected):
    result = classify(juce_plugin("Reverb", commits_by_90d=commits, readme="x" * readme_bytes), TAX, None)
    assert result.substantive is expected


def test_template_copy_is_never_substantive():
    rules = load_rules()
    rules["substantive"] = {"commits_by_90d_min": 1, "readme_bytes_min": 0}
    tax = load_taxonomy(rules)
    own = juce_plugin("Reverb", commits_by_90d=5, commit_count=5)
    copied = juce_plugin("Reverb", commits_by_90d=1, commit_count=1, template_source="someone/juce-template")
    assert classify(own, tax, None).substantive is True
    assert classify(copied, tax, None).substantive is False


def test_duplicate_rule_ids_are_refused():
    rules = load_rules()
    rules["gate"]["include"][1]["id"] = rules["gate"]["include"][0]["id"]
    with pytest.raises(ValueError, match="duplicate rule ids"):
        load_taxonomy(rules)


def test_merged_labels_must_be_taxonomy_labels():
    rules = load_rules()
    rules["merged"] = {"daw-or-tracker": ["daw", "tracker"]}
    with pytest.raises(ValueError, match=r"merged labels not in the taxonomy: \['tracker'\]"):
        load_taxonomy(rules)


def test_inputs_hash_follows_classifier_inputs():
    a = juce_plugin("Reverb", readme="# Reverb")
    assert a.digest() == juce_plugin("Reverb", readme="# Reverb").digest()
    assert a.digest() != juce_plugin("Reverb", readme="# Reverb v2").digest()


def _stored(store: Store, n: int, description: str) -> Repo:
    repo = Repo(id=f"R_{n}", full_name=f"someone/plugin{n}", html_url=f"https://github.com/someone/plugin{n}",
                created_at="2025-06-01T00:00:00Z", first_seen_at="2025-06-02T00:00:00Z", description=description,
                build_files=["CMakeLists.txt"], readme_path="README.md", blobs_at="2025-06-03T00:00:00Z")
    store.put(repo)
    store.put_blob(repo.id, "CMakeLists.txt", len(JUCE_CMAKE), JUCE_CMAKE)
    store.put_blob(repo.id, "README.md", 9, "# Plugin\n")
    return repo


ANSWERS = {"Spring reverb": verdict("plugin", main_class="reverb"), "Tape delay": verdict("plugin", main_class="delay"),
           "Speech engine": verdict(audio="n")}


def test_classify_store_sends_gated_repos_and_saves_verdicts():
    store = Store(":memory:")
    _stored(store, 1, "Spring reverb")
    _stored(store, 2, "Speech engine")
    plain = Repo(id="R_3", full_name="someone/ledger", html_url="https://github.com/someone/ledger",
                 created_at="2025-06-01T00:00:00Z", first_seen_at="2025-06-02T00:00:00Z", description="Ledger",
                 blobs_at="2025-06-03T00:00:00Z")
    store.put(plain)
    run = FakeClassifier(ANSWERS)
    tally = classify_store(store, TAX, run)
    assert sorted(run.sent) == ["R_1"] * RUNS + ["R_2"] * RUNS
    assert (tally.classified, tally.sent, tally.waiting, tally.input_tokens) == (3, 2 * RUNS, 0, 200 * RUNS)
    reverb, speech, ledger = (store.get(f"R_{n}") for n in (1, 2, 3))
    assert reverb.labels == [label("plugin", "reverb")] and reverb.tier == "basic"
    assert reverb.llm_model == TAX.classifier.model and reverb.llm_verdict["main_class"] == "reverb"
    assert len(reverb.llm_runs) == RUNS
    assert speech.labels == [] and speech.audio_evidence and speech.llm_verdict["audio"] == "n"
    assert ledger.labels == [] and ledger.llm_hash is None and ledger.rules_version == TAX.version


def test_classify_store_takes_only_repos_matching_the_filter():
    store = Store(":memory:")
    _stored(store, 1, "Spring reverb")
    _stored(store, 2, "Tape delay")
    store.update("R_2", rules_version=TAX.version - 1)
    run = FakeClassifier(ANSWERS)
    tally = classify_store(store, TAX, run, where="rules_version IS NULL")
    assert tally.classified == 1 and set(run.sent) == {"R_1"}
    assert store.get("R_2").rules_version == TAX.version - 1


def test_classify_store_skips_unchanged_and_resends_on_new_inputs():
    store = Store(":memory:")
    _stored(store, 1, "Spring reverb")
    _stored(store, 2, "Tape delay")
    classify_store(store, TAX, FakeClassifier(ANSWERS))
    run = FakeClassifier(ANSWERS)
    assert classify_store(store, TAX, run).unchanged == 2 and run.sent == []

    store.put_blob("R_1", "README.md", 20, "# Plugin\nNow longer")
    tally = classify_store(store, TAX, run)
    assert run.sent == ["R_1"] * RUNS and (tally.classified, tally.unchanged) == (1, 1)


def test_new_rules_version_keeps_verdicts_whose_request_is_unchanged():
    store = Store(":memory:")
    _stored(store, 1, "Spring reverb")
    classify_store(store, TAX, FakeClassifier(ANSWERS))
    rules = load_rules()
    rules["version"] = TAX.version + 1
    run = FakeClassifier(ANSWERS)
    assert classify_store(store, load_taxonomy(rules), run).classified == 1
    assert run.sent == [] and store.get("R_1").rules_version == TAX.version + 1

    rules["classifier"]["system"] += " Be brief."
    classify_store(store, load_taxonomy(rules), run)
    assert run.sent == ["R_1"] * RUNS


def test_without_a_runner_gated_repos_wait():
    store = Store(":memory:")
    _stored(store, 1, "Spring reverb")
    tally = classify_store(store, TAX, None)
    assert (tally.classified, tally.waiting) == (0, 1)
    assert store.get("R_1").rules_version is None


def test_limit_caps_requests_and_the_rest_wait():
    store = Store(":memory:")
    for n in range(3):
        _stored(store, n, "Spring reverb")
    run = FakeClassifier(ANSWERS)
    tally = classify_store(store, TAX, run, limit=2)
    assert sorted(set(run.sent)) == ["R_0", "R_1"] and tally.waiting == 1


def test_a_failed_request_is_reported_and_waits_for_the_next_run():
    store = Store(":memory:")
    _stored(store, 1, "Spring reverb")
    _stored(store, 2, "Unknown thing")
    tally = classify_store(store, TAX, FakeClassifier(ANSWERS))
    assert tally.failed == ["R_2: no answer"] * RUNS and store.get("R_2").rules_version is None
    run = FakeClassifier(ANSWERS)
    classify_store(store, TAX, run)
    assert run.sent == ["R_2"] * RUNS


def test_majority_answer_labels_the_repo():
    store = Store(":memory:")
    _stored(store, 1, "Spring reverb")
    answers = {"Spring reverb": [verdict("plugin", main_class="reverb"), verdict("plugin", "other-app",
                                                                                  main_class="delay"),
                                 verdict("plugin", main_class="reverb")]}
    classify_store(store, TAX, FakeClassifier(answers))
    repo = store.get("R_1")
    assert repo.labels == [label("plugin", "reverb")]
    assert [r["main_class"] for r in repo.llm_runs] == ["reverb", "delay", "reverb"]


def test_only_missing_runs_are_sent():
    store = Store(":memory:")
    _stored(store, 1, "Spring reverb")
    store.update("R_1", llm_hash=request_hash(TAX.classifier.request(inputs_for(store, store.get("R_1")))),
                 llm_runs=[verdict("plugin", main_class="reverb").model_dump()])
    run = FakeClassifier(ANSWERS)
    tally = classify_store(store, TAX, run)
    assert run.sent == ["R_1"] * (RUNS - 1) and tally.classified == 1
    assert len(store.get("R_1").llm_runs) == RUNS


def test_a_stopped_run_keeps_the_answers_it_got():
    store = Store(":memory:")
    _stored(store, 1, "Spring reverb")
    answers = {"Spring reverb": [verdict("plugin", main_class="reverb")] + [None] * (RUNS - 1)}
    classify_store(store, TAX, FakeClassifier(answers))
    assert len(store.get("R_1").llm_runs) == 1
    run = FakeClassifier(ANSWERS)
    classify_store(store, TAX, run)
    assert run.sent == ["R_1"] * (RUNS - 1) and len(store.get("R_1").llm_runs) == RUNS


def test_request_hash_follows_the_request():
    params = TAX.classifier.request(juce_plugin("Reverb"))
    assert request_hash(params) == request_hash(TAX.classifier.request(juce_plugin("Reverb")))
    assert request_hash(params) != request_hash({**params, "model": "another-model"})
    assert request_hash(params) != request_hash(TAX.classifier.request(juce_plugin("Delay")))


def test_classify_store_waits_for_files():
    store = Store(":memory:")
    _stored(store, 1, "Spring reverb")
    store.update("R_1", blobs_at=None)
    assert classify_store(store, TAX, FakeClassifier(ANSWERS)).classified == 0
    assert store.get("R_1").labels == []


def test_classify_store_keeps_labels_from_build_files_after_a_rebuild(tmp_path):
    store = Store(tmp_path / "before.db")
    repo = Repo(id="R_1", full_name="someone/plugin1", html_url="https://github.com/someone/plugin1",
                created_at="2025-06-01T00:00:00Z", first_seen_at="2025-06-02T00:00:00Z", description="Spring reverb",
                build_files=["CMakeLists.txt"], blobs_at="2025-06-03T00:00:00Z")
    store.put(repo)
    store.put_blob(repo.id, "CMakeLists.txt", len(JUCE_CMAKE), JUCE_CMAKE)
    classify_store(store, TAX, FakeClassifier(ANSWERS))
    before = store.get("R_1")
    assert before.audio_evidence
    store.export(tmp_path / "repos.jsonl.gz")
    rebuild(tmp_path / "repos.jsonl.gz", tmp_path / "after.db")
    rebuilt = Store(tmp_path / "after.db")
    run = FakeClassifier(ANSWERS)
    assert classify_store(rebuilt, TAX, run).classified == 0
    assert run.sent == [] and rebuilt.get("R_1") == before


def test_classify_store_waits_for_readme_text_after_a_rebuild():
    store = Store(":memory:")
    _stored(store, 1, "Spring reverb")
    store.db.execute("DELETE FROM blobs")
    assert classify_store(store, TAX, FakeClassifier(ANSWERS)).classified == 0
