# Part of audio-insight
#
# SPDX-FileCopyrightText: 2026 Jamie Bullock
# SPDX-License-Identifier: Zlib

import pytest

from audio_insight.enrich import build_files, choose_readme, is_bot, truncate


@pytest.mark.parametrize("names, chosen", [
    (["README.md", "readme.md", "README.zh-CN.md"], "README.md"),
    (["readme.md", "README.txt"], "readme.md"),
    (["README.rst", "README.zh-CN.md"], "README.rst"),
    (["Readme"], "Readme"),
    (["README_zh.md", "README.en.md", "README.html"], "README.html"),
    (["README.md:Zone.Identifier", "README.markdown"], "README.markdown"),
    (["README_zh.md"], None),
    (["main.cpp", "CMakeLists.txt"], None),
])
def test_choose_readme(names, chosen):
    assert choose_readme(names) == chosen


def test_build_files_keeps_known_names_and_three_jucer_files():
    names = ["CMakeLists.txt", "cargo.toml", "package.json", "README.md", "a.jucer", "b.jucer", "c.jucer", "d.jucer"]
    assert build_files(names) == ["CMakeLists.txt", "a.jucer", "b.jucer", "c.jucer", "cargo.toml", "package.json"]


def test_build_files_keeps_make_meson_and_autotools_files():
    names = ["Makefile", "GNUmakefile", "meson.build", "meson_options.txt", "configure.ac", "configure.in",
             "configure", "Makefile.am", "Makefile.in", "main.c"]
    assert build_files(names) == ["Makefile", "Makefile.am", "Makefile.in", "configure.ac", "configure.in",
                                  "meson.build"]


@pytest.mark.parametrize("author, bot", [
    ({"name": "dependabot[bot]", "user": {"login": "dependabot[bot]"}}, True),
    ({"name": "GitHub Action", "user": {"login": "github-actions"}}, True),
    ({"name": "Renovate Bot", "user": {"login": "renovate"}}, True),
    ({"name": "github-actions[bot]", "user": None}, True),
    ({"name": "release-bot", "user": None}, True),
    ({"name": "Abbot Smith", "user": None}, False),
    ({"name": "Jamie", "user": {"login": "jamiebullock"}}, False),
    ({"name": "someone", "user": None}, False),
    (None, False),
])
def test_is_bot(author, bot):
    assert is_bot(author) is bot


def test_truncate_cuts_bytes_without_splitting_characters():
    text = "é" * 15_000
    cut = truncate(text)
    assert len(cut.encode()) <= 20_000 and cut == "é" * 10_000
    assert truncate("short") == "short"
