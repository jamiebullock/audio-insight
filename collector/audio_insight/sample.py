# Part of audio-insight
#
# SPDX-FileCopyrightText: 2026 Jamie Bullock
# SPDX-License-Identifier: Zlib

import csv
import random
from collections import Counter
from pathlib import Path

from pydantic import BaseModel

from .classify import PLUGIN_TYPE, Taxonomy, inputs_for, passes, texts_of
from .store import Repo, Store

STRATUM_SIZE = 30
RANDOM_GATED = 100
NEAR_MISSES = 50
LABEL_COLUMNS = ("html_url", "audio", "types", "classes", "notes")
PREDICTION_COLUMNS = ("html_url", "full_name", "created_at", "drawn_as", "gate", "labels", "tier", "audio_evidence")


class Drawn(BaseModel):
    repo: Repo
    drawn_as: str


def strata(repo: Repo) -> set[str]:
    """The labels precision is measured on: every type, and classes on plugins."""
    return ({label["type"] for label in repo.labels}
            | {label["class"] for label in repo.labels if label["class"] and label["type"] == PLUGIN_TYPE})


def gate_result(repo: Repo) -> str:
    """pass: in the dataset; not-audio: passed the gate but the classifier says it is not audio software."""
    if repo.labels:
        return "pass"
    if passes(repo.audio_evidence):
        return "not-audio"
    return "reject" if repo.audio_evidence else "fail"


def is_near_miss(store: Store, repo: Repo, tax: Taxonomy) -> bool:
    texts = texts_of(inputs_for(store, repo))
    return tax.near_miss.matches(texts, {t.lower() for t in repo.topics})


def split_evenly(sizes: dict[str, int], total: int, rng: random.Random) -> dict[str, int]:
    """Share `total` across groups as evenly as their sizes allow; groups for the remainder are picked at random."""
    quota = dict.fromkeys(sizes, 0)
    left = min(total, sum(sizes.values()))
    while left:
        room = [k for k in sorted(sizes) if quota[k] < sizes[k]]
        share, extra = divmod(left, len(room))
        bonus = set(rng.sample(room, extra))
        for k in room:
            add = min(share + (k in bonus), sizes[k] - quota[k])
            quota[k] += add
            left -= add
    return quota


def draw_sample(store: Store, tax: Taxonomy, seed: int, exclude: set[str] = frozenset()) -> list[Drawn]:
    """Random gated repos spread evenly over creation years, then every predicted type and class topped up to
    STRATUM_SIZE, then near misses.

    The random part is split by year so that rule errors from every cohort are seen, whatever each year's size.
    A repo counts toward every stratum it carries, so strata are filled rarest first.
    """
    rng = random.Random(seed)
    classified = [r for r in store.select("rules_version = ?", (tax.version,)) if r.html_url not in exclude]
    gated = [r for r in classified if r.labels]
    by_year: dict[str, list[Repo]] = {}
    for repo in gated:
        by_year.setdefault(repo.created_at[:4], []).append(repo)
    quota = split_evenly({year: len(repos) for year, repos in by_year.items()}, RANDOM_GATED, rng)
    drawn = [Drawn(repo=r, drawn_as="random")
             for year in sorted(by_year) for r in rng.sample(by_year[year], quota[year])]
    taken = {d.repo.id for d in drawn}
    counts = Counter(s for d in drawn for s in strata(d.repo))
    available = Counter(s for r in gated for s in strata(r))
    for stratum in sorted(available, key=lambda s: (available[s], s)):
        pool = [r for r in gated if stratum in strata(r) and r.id not in taken]
        rng.shuffle(pool)
        while counts[stratum] < STRATUM_SIZE and pool:
            repo = pool.pop()
            drawn.append(Drawn(repo=repo, drawn_as=f"stratum:{stratum}"))
            taken.add(repo.id)
            counts.update(strata(repo))
    misses = [r for r in classified if gate_result(r) == "fail" and is_near_miss(store, r, tax)]
    drawn += [Drawn(repo=r, drawn_as="near-miss") for r in rng.sample(misses, min(NEAR_MISSES, len(misses)))]
    return drawn


def _labels(repo: Repo) -> str:
    return "; ".join(f"{label['type']}/{label['class'] or '-'} ({label['rule_id']})" for label in repo.labels)


def write_sample(drawn: list[Drawn], seed: int, labels_path: Path, predictions_path: Path) -> None:
    """Write the label sheet in shuffled order with empty label columns, and the predictions to a separate file."""
    order = sorted(drawn, key=lambda d: d.repo.id)
    random.Random(seed).shuffle(order)
    with labels_path.open("w", newline="") as f:
        out = csv.writer(f)
        out.writerow(LABEL_COLUMNS)
        out.writerows([d.repo.html_url, "", "", "", ""] for d in order)
    with predictions_path.open("w", newline="") as f:
        out = csv.writer(f)
        out.writerow(PREDICTION_COLUMNS)
        out.writerows([d.repo.html_url, d.repo.full_name, d.repo.created_at, d.drawn_as, gate_result(d.repo),
                       _labels(d.repo), d.repo.tier or "", " ".join(d.repo.audio_evidence)] for d in order)


def read_urls(path: Path) -> set[str]:
    with path.open(newline="") as f:
        return {row["html_url"] for row in csv.DictReader(f)}
