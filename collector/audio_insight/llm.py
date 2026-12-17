# Part of audio-insight
#
# SPDX-FileCopyrightText: 2026 Jamie Bullock
# SPDX-License-Identifier: Zlib

import hashlib
import json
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


class Outcome(BaseModel):
    repo_id: str
    verdict: Verdict | None
    stop_reason: str | None = None
    error: str | None = None
    input_tokens: int = 0
    output_tokens: int = 0


def request_hash(params: dict) -> str:
    """Identifies a request by everything that can change its answer, the output schema included."""
    keyed = {**params, "output_schema": Verdict.model_json_schema()}
    return hashlib.sha256(json.dumps(keyed, sort_keys=True).encode()).hexdigest()


def classify_one(client: anthropic.Anthropic, repo_id: str, params: dict) -> Outcome:
    try:
        response = client.messages.parse(**params, output_format=Verdict)
    except FATAL_ERRORS:
        raise
    except (anthropic.APIError, ValueError) as e:
        return Outcome(repo_id=repo_id, verdict=None, error=f"{type(e).__name__}: {e}")
    usage = dict(input_tokens=response.usage.input_tokens, output_tokens=response.usage.output_tokens)
    verdict = response.parsed_output if response.stop_reason == "end_turn" else None
    return Outcome(repo_id=repo_id, verdict=verdict, stop_reason=response.stop_reason, **usage)


def run_messages(client: anthropic.Anthropic, requests: dict[str, dict], workers: int = 8) -> Iterator[Outcome]:
    """Send each repo's request, yielding outcomes as they finish.

    Rate limits and server errors are retried by the client; a request that still fails comes back without a
    verdict. An error that every request would hit, such as a bad key, stops the run.
    """
    with ThreadPoolExecutor(workers) as pool:
        futures = [pool.submit(classify_one, client, repo_id, params) for repo_id, params in requests.items()]
        try:
            for future in as_completed(futures):
                yield future.result()
        finally:
            pool.shutdown(cancel_futures=True)
