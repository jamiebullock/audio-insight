# Part of audio-insight
#
# SPDX-FileCopyrightText: 2026 Jamie Bullock
# SPDX-License-Identifier: Zlib

import copy
import json
import typing

import anthropic
import httpx2
import pytest

from audio_insight.classify import Inputs, load_taxonomy
from audio_insight.llm import Class, Type, Verdict, combine, run_messages
from audio_insight.rules import load_rules

from conftest import FIXTURES

TAX = load_taxonomy(load_rules())
RECORDED = json.loads((FIXTURES / "classifier.json").read_text())
INPUTS = Inputs(**RECORDED["inputs"])


def client(handler) -> anthropic.Anthropic:
    transport = httpx2.MockTransport(handler)
    return anthropic.Anthropic(api_key="test-key", max_retries=0,
                               http_client=anthropic.DefaultHttpxClient(transport=transport))


def replying(body: dict, status: int = 200, sent: list | None = None):
    def handler(request: httpx2.Request) -> httpx2.Response:
        if sent is not None:
            sent.append(json.loads(request.content))
        return httpx2.Response(status, json=body)
    return handler


def run_one(handler) -> list:
    return list(run_messages(client(handler), [("R_1", TAX.classifier.request(INPUTS))], workers=1))


def test_recorded_response_gives_a_verdict():
    sent = []
    [outcome] = run_one(replying(RECORDED["response"], sent=sent))
    assert outcome.repo_id == "R_1" and outcome.stop_reason == "end_turn"
    assert (outcome.verdict.audio, outcome.verdict.types, outcome.verdict.main_class) == ("y", ["plugin"], "granular")
    assert (outcome.input_tokens, outcome.output_tokens) == (2790, 96)
    [body] = sent
    assert body["model"] == TAX.classifier.model and body["system"] == TAX.classifier.system
    assert body["output_config"] == {"format": body["output_config"]["format"]}
    assert body["output_config"]["format"]["type"] == "json_schema"
    assert body["messages"] == TAX.classifier.request(INPUTS)["messages"]


def test_request_carries_the_repo_with_readme_and_build_files_cut():
    long = INPUTS.model_copy(update={"readme": "r" * 7000, "build": {"CMakeLists.txt": "b" * 2000, "Makefile": None}})
    message = TAX.classifier.request(long)["messages"][0]["content"]
    assert message.startswith("<repository>\nname: MckinleyWood/GranularDelay\ndescription: \ntopics: \n<readme>\n")
    assert "r" * TAX.classifier.readme_chars + "\n</readme>" in message
    assert "--- CMakeLists.txt\n" + "b" * TAX.classifier.build_chars + "\n--- Makefile\n\n</build_files>" in message
    bare = TAX.classifier.request(INPUTS.model_copy(update={"build": {}}))["messages"][0]["content"]
    assert "<build_files>\n(none)\n</build_files>" in bare


def test_reply_cut_short_gives_no_verdict():
    response = copy.deepcopy(RECORDED["response"])
    response["stop_reason"] = "max_tokens"
    response["content"][0]["text"] = response["content"][0]["text"][:40]
    [outcome] = run_one(replying(response))
    assert outcome.verdict is None and outcome.error


def test_server_error_gives_no_verdict():
    [outcome] = run_one(replying({"type": "error", "error": {"type": "api_error", "message": "boom"}}, status=500))
    assert outcome.verdict is None and "InternalServerError" in outcome.error


def test_bad_key_stops_the_run():
    error = {"type": "error", "error": {"type": "authentication_error", "message": "invalid x-api-key"}}
    with pytest.raises(anthropic.AuthenticationError):
        run_one(replying(error, status=401))


def test_verdict_names_are_the_taxonomy_names():
    assert typing.get_args(Type) == TAX.types
    assert typing.get_args(Class) == (*TAX.classes, "other")
    assert all(f"- {name}:" in TAX.classifier.system for name in (*TAX.types, *TAX.classes, "other"))


def test_reason_comes_before_the_decisions():
    assert list(Verdict.model_json_schema()["properties"]) == ["reason", "audio", "types", "main_class"]


def _v(audio: str, types: list[str], main_class: str, reason: str = "r") -> Verdict:
    return Verdict(reason=reason, audio=audio, types=types, main_class=main_class)


def test_combine_takes_the_majority_of_each_field():
    runs = [_v("y", ["plugin"], "reverb", "a"), _v("y", ["plugin", "other-app"], "delay", "b"),
            _v("n", ["plugin"], "reverb", "c")]
    assert combine(runs) == _v("y", ["plugin"], "reverb", "a")


def test_combine_takes_the_reason_of_a_run_that_matches_the_majority():
    runs = [_v("y", ["plugin", "other-app"], "delay", "a"), _v("y", ["plugin"], "reverb", "b"),
            _v("y", ["plugin"], "reverb", "c")]
    assert combine(runs).reason == "b"


def test_combine_without_a_majority():
    runs = [_v("y", ["plugin"], "reverb"), _v("n", ["daw"], "delay"), _v("?", ["library"], "eq")]
    assert combine(runs) == _v("?", [], "other", "")


def test_combine_of_one_run_is_that_run():
    run = _v("y", ["plugin"], "reverb", "a")
    assert combine([run]) == run
