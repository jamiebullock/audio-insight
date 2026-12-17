# Part of audio-insight
#
# SPDX-FileCopyrightText: 2026 Jamie Bullock
# SPDX-License-Identifier: Zlib

import hashlib
import json
from collections import Counter
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Literal

import anthropic
from pydantic import BaseModel

Type = Literal["plugin", "daw", "audio-editor", "plugin-host", "library", "other-app"]
Class = Literal["compressor", "eq", "distortion", "reverb", "delay", "modulation", "synth", "sampler",
                "pitch-time", "utility", "sequencer", "looper", "granular", "other"]
NO_CLASS = ("none", "other")

FATAL_ERRORS = (anthropic.AuthenticationError, anthropic.PermissionDeniedError, anthropic.BadRequestError,
                anthropic.NotFoundError)


class Verdict(BaseModel):
    reason: str
    audio: Literal["y", "n", "?"]
    types: list[Type]
    main_class: Class | Literal["none"]


class Reference(BaseModel):
    """A repo's labels in the form of the label sheet: every type it is and every main function."""
    reason: str
    audio: Literal["y", "n", "?"]
    types: list[Type]
    classes: list[Class]


class Outcome(BaseModel):
    repo_id: str
    verdict: Verdict | Reference | None
    stop_reason: str | None = None
    error: str | None = None
    input_tokens: int = 0
    output_tokens: int = 0


Schema = type[Verdict] | type[Reference]


def request_hash(params: dict) -> str:
    """Identifies a request by everything that can change its answer, the output schema included."""
    keyed = {**params, "output_schema": Verdict.model_json_schema()}
    return hashlib.sha256(json.dumps(keyed, sort_keys=True).encode()).hexdigest()


def classify_one(client: anthropic.Anthropic, repo_id: str, params: dict, schema: Schema = Verdict) -> Outcome:
    try:
        response = client.messages.parse(**params, output_format=schema)
    except FATAL_ERRORS:
        raise
    except (anthropic.APIError, ValueError) as e:
        return Outcome(repo_id=repo_id, verdict=None, error=f"{type(e).__name__}: {e}")
    usage = dict(input_tokens=response.usage.input_tokens, output_tokens=response.usage.output_tokens)
    verdict = response.parsed_output if response.stop_reason == "end_turn" else None
    return Outcome(repo_id=repo_id, verdict=verdict, stop_reason=response.stop_reason, **usage)


def combine(runs: list[Verdict]) -> Verdict:
    """The majority answer of several runs of one request, field by field.

    A value counts only when more than half the runs give it: audio is '?' without a majority, a type is kept when more
    than half the runs name it, and the main class is "other" without a majority. The reason is taken from a run that
    gives the majority answer in full, if there is one.
    """
    def majority(values: list) -> object | None:
        value, count = Counter(values).most_common(1)[0]
        return value if count * 2 > len(runs) else None

    type_votes = Counter(t for run in runs for t in dict.fromkeys(run.types))
    types = [t for t in dict.fromkeys(t for run in runs for t in run.types) if type_votes[t] * 2 > len(runs)]
    audio = majority([run.audio for run in runs]) or "?"
    main_class = majority([run.main_class for run in runs]) or "other"
    reasons = [run.reason for run in runs if (run.audio, sorted(run.types), run.main_class)
               == (audio, sorted(types), main_class)]
    return Verdict(reason=reasons[0] if reasons else "", audio=audio, types=types, main_class=main_class)


def run_messages(client: anthropic.Anthropic, requests: list[tuple[str, dict]], workers: int = 8,
                 schema: Schema = Verdict) -> Iterator[Outcome]:
    """Send each request, yielding outcomes as they finish.

    Rate limits and server errors are retried by the client; a request that still fails comes back without a
    verdict. An error that every request would hit, such as a bad key, stops the run.
    """
    with ThreadPoolExecutor(workers) as pool:
        futures = [pool.submit(classify_one, client, repo_id, params, schema) for repo_id, params in requests]
        try:
            for future in as_completed(futures):
                yield future.result()
        finally:
            pool.shutdown(cancel_futures=True)
