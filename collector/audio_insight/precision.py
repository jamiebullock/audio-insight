# Part of audio-insight
#
# SPDX-FileCopyrightText: 2026 Jamie Bullock
# SPDX-License-Identifier: Zlib

import math

from pydantic import BaseModel

from .classify import PLUGIN_TYPE, Taxonomy
from .label import Label
from .store import Store

AUDIO = "audio"
Z_95 = 1.959964
MIN_N = 30
MIN_LOW = 0.70


class Scored(BaseModel):
    html_url: str
    predicted: set[str]
    labelled: set[str]
    notes: str


class Precision(BaseModel):
    label: str
    n: int
    correct: int
    low: float
    high: float

    @property
    def meets_bar(self) -> bool:
        return self.n >= MIN_N and self.low >= MIN_LOW


def wilson(correct: int, n: int, z: float = Z_95) -> tuple[float, float]:
    if n == 0:
        return 0.0, 1.0
    p = correct / n
    scale = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / scale
    half = z / scale * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return max(0.0, centre - half), min(1.0, centre + half)


def predicted_labels(labels: list[dict]) -> set[str]:
    """Audio, the types and the plugin classes of a repo's stored labels; classes on other types carry no tier."""
    if not labels:
        return set()
    return ({AUDIO} | {l["type"] for l in labels}
            | {l["class"] for l in labels if l["class"] and l["type"] == PLUGIN_TYPE})


def labelled_labels(label: Label) -> set[str]:
    if label.audio != "y":
        return set()
    return {AUDIO, *label.types, *(label.classes if PLUGIN_TYPE in label.types else ())}


def with_merged(labels: set[str], tax: Taxonomy) -> set[str]:
    return labels | {name for name, members in tax.merged.items() if labels & set(members)}


def score(store: Store, tax: Taxonomy, labels: list[Label]) -> tuple[list[Scored], list[str]]:
    """Score the stored labels of every labelled repo, leaving out repos labelled unsure (?).

    Repos not yet classified with this rules version are returned apart, by URL.
    """
    scored, unclassified = [], []
    for label in labels:
        if label.audio == "?":
            continue
        repo = store.select("html_url = ?", (label.html_url,))[0]
        if repo.rules_version != tax.version:
            unclassified.append(label.html_url)
            continue
        scored.append(Scored(html_url=label.html_url, predicted=with_merged(predicted_labels(repo.labels), tax),
                             labelled=with_merged(labelled_labels(label), tax), notes=label.notes))
    return scored, unclassified


def precision(scored: list[Scored], order: list[str]) -> list[Precision]:
    table = []
    for name in order:
        hits = [s for s in scored if name in s.predicted]
        correct = sum(name in s.labelled for s in hits)
        low, high = wilson(correct, len(hits))
        table.append(Precision(label=name, n=len(hits), correct=correct, low=low, high=high))
    return table


def label_order(tax: Taxonomy) -> list[str]:
    return [AUDIO, *tax.types, *tax.classes, *tax.merged]


def report(table: list[Precision], tax: Taxonomy, sample: str, repos: int, unsure: int) -> dict:
    return {
        "rules_version": tax.version,
        "sample": sample,
        "labelled_repos": repos,
        "unsure_left_out": unsure,
        "bar": {"min_n": MIN_N, "min_low": MIN_LOW},
        "merged": {name: list(members) for name, members in tax.merged.items()},
        "labels": [{**p.model_dump(), "meets_bar": p.meets_bar} for p in table],
    }
