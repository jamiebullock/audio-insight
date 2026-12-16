# Part of audio-insight
#
# SPDX-FileCopyrightText: 2026 Jamie Bullock
# SPDX-License-Identifier: Zlib

import math

from pydantic import BaseModel

from .classify import FALLBACK_TYPE, Result, Taxonomy, classify, inputs_for
from .label import Label
from .store import Store

AUDIO = "audio"
Z_95 = 1.959964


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


def wilson(correct: int, n: int, z: float = Z_95) -> tuple[float, float]:
    if n == 0:
        return 0.0, 1.0
    p = correct / n
    scale = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / scale
    half = z / scale * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return max(0.0, centre - half), min(1.0, centre + half)


def predicted_labels(result: Result) -> set[str]:
    if not result.labels:
        return set()
    return {AUDIO} | {l["type"] for l in result.labels} | {l["class"] for l in result.labels if l["class"]}


def labelled_labels(label: Label) -> set[str]:
    return {AUDIO, *label.types, *label.classes} if label.audio == "y" else set()


def score(store: Store, tax: Taxonomy, labels: list[Label]) -> list[Scored]:
    """Classify every labelled repo with `tax`; repos labelled unsure (?) are left out."""
    scored = []
    for label in labels:
        if label.audio == "?":
            continue
        repo = store.select("html_url = ?", (label.html_url,))[0]
        result = classify(inputs_for(store, repo), tax)
        scored.append(Scored(html_url=label.html_url, predicted=predicted_labels(result),
                             labelled=labelled_labels(label), notes=label.notes))
    return scored


def precision(scored: list[Scored], order: list[str]) -> list[Precision]:
    table = []
    for name in order:
        hits = [s for s in scored if name in s.predicted]
        correct = sum(name in s.labelled for s in hits)
        if hits:
            low, high = wilson(correct, len(hits))
            table.append(Precision(label=name, n=len(hits), correct=correct, low=low, high=high))
    return table


def label_order(tax: Taxonomy) -> list[str]:
    return [AUDIO, *(g.name for g in tax.types), FALLBACK_TYPE, *(g.name for g in tax.classes)]
