# Part of audio-insight
#
# SPDX-FileCopyrightText: 2026 Jamie Bullock
# SPDX-License-Identifier: Zlib

from pathlib import Path

import yaml
from pydantic import BaseModel

from .classify import Classifier, Runner, inputs_for
from .label import Label, write_sheet
from .llm import Reference
from .store import Store

DEFAULT_REVIEWER = Path(__file__).resolve().parents[1] / "rules" / "reference.yaml"


class Tally(BaseModel):
    labelled: int = 0
    kept: int = 0
    failed: list[str] = []
    input_tokens: int = 0
    output_tokens: int = 0


def load_reviewer(path: Path = DEFAULT_REVIEWER) -> Classifier:
    return Classifier(**yaml.safe_load(path.read_text()))


def label_of(html_url: str, reference: Reference) -> Label:
    return Label(html_url=html_url, audio=reference.audio, types=list(dict.fromkeys(reference.types)),
                 classes=list(dict.fromkeys(reference.classes)), notes=reference.reason)


def reference_sheet(store: Store, reviewer: Classifier, urls: list[str], out: Path, done: list[Label],
                    run: Runner) -> Tally:
    """Label each repo in `urls` with the reviewer model and write the sheet to `out` after every answer.

    Rows already in `done` with audio set are kept and not sent again.
    """
    tally = Tally()
    labels = {url: Label(html_url=url) for url in urls}
    for label in done:
        if label.html_url in labels and label.audio:
            labels[label.html_url] = label
            tally.kept += 1
    by_id = {}
    for url, label in labels.items():
        if not label.audio:
            repo = store.select("html_url = ?", (url,))[0]
            by_id[repo.id] = (url, reviewer.request(inputs_for(store, repo)))
    for outcome in run([(repo_id, params) for repo_id, (_, params) in by_id.items()]):
        tally.input_tokens += outcome.input_tokens
        tally.output_tokens += outcome.output_tokens
        url = by_id[outcome.repo_id][0]
        if outcome.verdict is None:
            tally.failed.append(f"{url}: {outcome.error or outcome.stop_reason}")
            continue
        labels[url] = label_of(url, outcome.verdict)
        tally.labelled += 1
        write_sheet(out, list(labels.values()))
    write_sheet(out, list(labels.values()))
    return tally
