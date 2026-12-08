# Part of audio-insight
#
# SPDX-FileCopyrightText: 2026 Jamie Bullock
# SPDX-License-Identifier: Zlib

from pathlib import Path

import yaml

DEFAULT_RULES = Path(__file__).resolve().parents[1] / "rules" / "taxonomy.yaml"


def load_rules(path: Path = DEFAULT_RULES) -> dict:
    return yaml.safe_load(path.read_text())


def load_seeds(path: Path = DEFAULT_RULES) -> dict[str, str]:
    return load_rules(path)["seeds"]
