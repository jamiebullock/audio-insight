# Part of audio-insight
#
# SPDX-FileCopyrightText: 2026 Jamie Bullock
# SPDX-License-Identifier: Zlib

import pytest

from audio_insight.classify import Inputs, classify, classify_store, load_taxonomy, readme_head, split_name
from audio_insight.rules import load_rules
from audio_insight.store import Repo, Store

TAX = load_taxonomy(load_rules())

JUCE_CMAKE = "juce_add_plugin(Plugin FORMATS VST3 AU Standalone)\ntarget_link_libraries(Plugin juce::juce_audio_utils)"


def inputs(full_name: str = "someone/project", description: str | None = None, topics: list[str] | None = None,
           readme: str | None = None, build: dict | None = None, **extra) -> Inputs:
    fields = dict(full_name=full_name, description=description, topics=topics or [], readme=readme, build=build or {},
                  readme_bytes=len(readme or ""), commits_by_90d=None, commit_count=None, template_source=None)
    return Inputs(**fields | extra)


def juce_plugin(description: str, **kw) -> Inputs:
    return inputs(description=description, build={"CMakeLists.txt": JUCE_CMAKE}, **kw)


def classes(result) -> set[str]:
    return {label["class"] for label in result.labels if label["class"]}


def types(result) -> set[str]:
    return {label["type"] for label in result.labels}


@pytest.mark.parametrize("description", [
    "Simple multiband compressor",
    "Fast feed-forward compressor with sidechain input",
])
def test_compressor_plugin(description):
    result = classify(juce_plugin(description), TAX)
    assert classes(result) == {"compressor"} and types(result) == {"plugin"}
    assert result.tier == "basic"


@pytest.mark.parametrize("description", [
    "Blazing-fast microfile compressor with integrity checks",
    "An app that compresses video",
    "Image compressor app",
])
def test_file_and_image_compressors_are_not_audio(description):
    result = classify(inputs("someone/compressor", description, readme="# Compressor\nZstd and gzip under the hood."),
                      TAX)
    assert result.labels == [] and result.audio_evidence == []


def test_zip_compressor_in_an_audio_plugin_is_not_a_compressor_class():
    result = classify(juce_plugin("Tape echo plugin; presets ship through a zip compressor"), TAX)
    assert classes(result) == {"delay"}


@pytest.mark.parametrize("description", [
    "OpenCV lens distortion correction for camera calibration",
    "Estimates radial distortion coefficients from checkerboard images",
])
def test_lens_distortion_is_not_audio(description):
    assert classify(inputs("someone/undistort", description, topics=["opencv"]), TAX).labels == []


def test_lens_distortion_in_a_gated_repo_is_not_the_distortion_class():
    result = classify(juce_plugin("Spectral blur plugin, ported from a lens distortion shader"), TAX)
    assert "distortion" not in classes(result)


@pytest.mark.parametrize("full_name, description, eq", [
    ("someone/Pult-EQ", "Pultec style tube EQ VST3 audio effect plugin", True),
    ("someone/myEQ", "3-Band Equalizer", True),
    ("someone/stepper", "Step sequencer with frequency and velocity lanes", False),
    ("someone/equal-temper", "Equal temperament tuning helper for a synth plugin", False),
])
def test_eq_only_as_a_standalone_token(full_name, description, eq):
    result = classify(juce_plugin(description, full_name=full_name), TAX)
    assert ("eq" in classes(result)) is eq


def test_rust_partial_eq_is_not_the_eq_class():
    readme = "# Gain\nA gain plugin built with nih-plug. Parameters derive `PartialEq` and `eq(` comparisons."
    result = classify(inputs("someone/gain", None, readme=readme, build={"Cargo.toml": 'nih_plug = { git = "x" }'}),
                      TAX)
    assert "eq" not in classes(result)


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
])
def test_cracked_software_spam_is_rejected(full_name, description, readme, rule):
    result = classify(inputs(full_name, description, readme=readme), TAX)
    assert result.labels == [] and rule in result.audio_evidence


@pytest.mark.parametrize("topics", [["vst", "download"], ["vst", "softube-download", "softube-collection"]])
def test_download_topics_are_spam(topics):
    result = classify(juce_plugin("Analog console emulation plugin", topics=topics), TAX)
    assert result.labels == [] and "x-spam-topic" in result.audio_evidence


@pytest.mark.parametrize("description, topics", [
    ("Spring reverb plugin, presets download from the release page", ["vst", "downloader-free"]),
    ("Sample browser plugin; the 2024 rewrite of our drum library", ["soundcloud-downloader"]),
    ("Code for the JUCE hands-on meet-up in June 2024", []),
])
def test_downloads_and_years_alone_are_not_spam(description, topics):
    result = classify(juce_plugin(description, topics=topics), TAX)
    assert result.labels and not any(e.startswith("x-") for e in result.audio_evidence)


def test_crack_as_a_sound_is_not_spam():
    readme = "# Spark\nPrimary source: the loud, impulsive crack of the main electrical discharge. Vinyl crackle too."
    result = classify(juce_plugin("Thermoacoustic synthesizer plugin", readme=readme), TAX)
    assert classes(result) == {"synth"} and not any(e.startswith("x-") for e in result.audio_evidence)


@pytest.mark.parametrize("full_name", ["someone/someone", "some-org/.github"])
def test_profile_repos_are_rejected(full_name):
    result = classify(inputs(full_name, "I build JUCE audio plugins", readme="Skills: JUCE, VST3, C++"), TAX)
    assert result.labels == [] and result.audio_evidence == ["x-profile"]


def test_text_to_speech_is_not_audio_software():
    result = classify(inputs("someone/tts", "Unified text-to-speech plugin with three engines"), TAX)
    assert result.labels == []


@pytest.mark.parametrize("full_name", ["someone/final_homework_Lv2", "someone/lv2-final-mission"])
def test_level_two_coursework_is_not_lv2(full_name):
    assert classify(inputs(full_name), TAX).labels == []


def test_channel_strip_carries_compressor_and_eq():
    result = classify(juce_plugin("Console channel strip: equalizer, compressor and gate"), TAX)
    assert classes(result) == {"compressor", "eq"}
    assert {label["rule_id"] for label in result.labels} == {"t-plugin-build+c-compressor", "t-plugin-build+c-eq"}


def test_readme_classes_apply_only_when_name_and_description_give_none():
    readme = "# Inharmonic\nA metallic synthesizer with built-in chorus, delay and reverb."
    with_description = classify(juce_plugin("A metallic-sound synthesizer", readme=readme), TAX)
    without = classify(juce_plugin("A piano inharmonicity model", readme=readme), TAX)
    assert classes(with_description) == {"synth"}
    assert classes(without) == {"synth", "modulation", "reverb"}


def test_most_complex_tier_wins():
    result = classify(juce_plugin("A tiny DAW with a built-in synthesizer"), TAX)
    assert "daw" in types(result) and "synth" in classes(result)
    assert result.tier == "complex"


def test_daw_mentioned_as_host_is_not_a_daw():
    result = classify(juce_plugin("Reverb plugin to load in your DAW of choice"), TAX)
    assert "daw" not in types(result) and classes(result) == {"reverb"}


@pytest.mark.parametrize("description, topics, expected", [
    ("Granular synthesizer plugin with grain clouds", [], {"granular"}),
    ("Experimental instrument", ["vst3", "granular-synthesis"], {"granular"}),
    ("Granular delay with pitch-shifted grains", [], {"granular", "delay"}),
    ("Wavetable synth with a granular engine", [], {"synth", "granular"}),
    ("A granulator for field recordings", [], {"granular"}),
    ("Plate reverb with granular control over decay", [], {"reverb"}),
])
def test_granular_is_its_own_class(description, topics, expected):
    result = classify(juce_plugin(description, topics=topics), TAX)
    assert classes(result) == expected
    assert result.tier == ("medium" if "granular" in expected else "basic")


def test_library_classes_have_no_tier():
    result = classify(inputs("someone/synth-dsp", "Wavetable synthesizer library for embedded DSP", topics=["dsp"]),
                      TAX)
    assert result.labels == [{"type": "library", "class": "synth", "rule_id": "c-synth"}]
    assert result.tier is None


def test_gated_repo_without_type_or_class_is_other_app():
    result = classify(inputs("someone/tool", "Batch tool for music producers built with JUCE"), TAX)
    assert result.labels == [{"type": "other-app", "class": None, "rule_id": "fallback"}]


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
    assert classify(juce_plugin("Reverb", commits_by_90d=40), load_taxonomy(rules)).substantive is None
    assert classify(juce_plugin("Reverb", readme="x" * 600), TAX).substantive is None


@pytest.mark.parametrize("commits, readme_bytes, expected", [(2, 500, True), (1, 5000, False), (40, 499, False)])
def test_substantive_thresholds(commits, readme_bytes, expected):
    result = classify(juce_plugin("Reverb", commits_by_90d=commits, readme="x" * readme_bytes), TAX)
    assert result.substantive is expected


def test_template_copy_is_never_substantive():
    rules = load_rules()
    rules["substantive"] = {"commits_by_90d_min": 1, "readme_bytes_min": 0}
    tax = load_taxonomy(rules)
    own = juce_plugin("Reverb", commits_by_90d=5, commit_count=5)
    copied = juce_plugin("Reverb", commits_by_90d=1, commit_count=1, template_source="someone/juce-template")
    assert classify(own, tax).substantive is True
    assert classify(copied, tax).substantive is False


def test_duplicate_rule_ids_are_refused():
    rules = load_rules()
    rules["classes"]["looper"]["include"][0]["id"] = "c-sequencer"
    with pytest.raises(ValueError, match="c-sequencer"):
        load_taxonomy(rules)


def test_inputs_hash_follows_classifier_inputs():
    a = juce_plugin("Reverb", readme="# Reverb")
    assert a.digest() == juce_plugin("Reverb", readme="# Reverb").digest()
    assert a.digest() != juce_plugin("Reverb", readme="# Reverb v2").digest()


def _stored(store: Store, n: int, description: str) -> Repo:
    repo = Repo(id=f"R_{n}", full_name=f"someone/plugin{n}", html_url="https://github.com/someone/plugin",
                created_at="2025-06-01T00:00:00Z", first_seen_at="2025-06-02T00:00:00Z", description=description,
                build_files=["CMakeLists.txt"], readme_path="README.md", blobs_at="2025-06-03T00:00:00Z")
    store.put(repo)
    store.put_blob(repo.id, "CMakeLists.txt", len(JUCE_CMAKE), JUCE_CMAKE)
    store.put_blob(repo.id, "README.md", 9, "# Plugin\n")
    return repo


def test_classify_store_skips_unchanged_and_redoes_on_new_inputs_or_rules():
    store = Store(":memory:")
    _stored(store, 1, "Spring reverb")
    _stored(store, 2, "Tape delay")
    assert classify_store(store, TAX) == (2, 0)
    assert store.get("R_1").labels[0]["class"] == "reverb" and store.get("R_1").rules_version == TAX.version
    assert classify_store(store, TAX) == (0, 2)

    store.put_blob("R_1", "README.md", 20, "# Plugin\nNow longer")
    assert classify_store(store, TAX) == (1, 1)

    rules = load_rules()
    rules["version"] = TAX.version + 1
    assert classify_store(store, load_taxonomy(rules)) == (2, 0)


def test_classify_store_waits_for_files():
    store = Store(":memory:")
    _stored(store, 1, "Spring reverb")
    store.update("R_1", blobs_at=None)
    assert classify_store(store, TAX) == (0, 0)
    assert store.get("R_1").labels == []


def test_classify_store_waits_for_readme_text_after_a_rebuild():
    store = Store(":memory:")
    _stored(store, 1, "Spring reverb")
    store.db.execute("DELETE FROM blobs")
    assert classify_store(store, TAX) == (0, 0)
