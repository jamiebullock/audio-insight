# Part of audio-insight
#
# SPDX-FileCopyrightText: 2026 Jamie Bullock
# SPDX-License-Identifier: Zlib

import httpx
import pytest

from audio_insight.github import SEARCH_INTERVAL, GitHubError
from conftest import FakeGitHub, page


def test_search_paces_requests():
    fake = FakeGitHub(lambda req: httpx.Response(200, json=page([])))
    fake.gh.search_repositories("a")
    fake.gh.search_repositories("b")
    assert fake.sleeps == [pytest.approx(SEARCH_INTERVAL)]
    assert fake.calls[0].headers["authorization"] == "Bearer test-token"
    assert fake.calls[1].url.params["q"] == "b"


def test_secondary_rate_limit_honours_retry_after():
    responses = iter([httpx.Response(403, headers={"retry-after": "30"}, text="secondary rate limit"),
                      httpx.Response(200, json=page([]))])
    fake = FakeGitHub(lambda req: next(responses))
    assert fake.gh.search_repositories("a")["total_count"] == 0
    assert 31 in fake.sleeps
    assert fake.gh.requests == 2


def test_primary_rate_limit_waits_for_reset():
    responses = iter([httpx.Response(403, headers={"x-ratelimit-remaining": "0", "x-ratelimit-reset": "1000045"}),
                      httpx.Response(200, json=page([]))])
    fake = FakeGitHub(lambda req: next(responses))
    fake.gh.search_repositories("a")
    assert fake.sleeps[0] == pytest.approx(46)


def test_server_errors_retry_then_fail():
    fake = FakeGitHub(lambda req: httpx.Response(502))
    with pytest.raises(GitHubError):
        fake.gh.search_repositories("a")
    assert len(fake.calls) == 6


def test_plain_forbidden_is_not_retried():
    fake = FakeGitHub(lambda req: httpx.Response(403, json={"message": "Resource not accessible"}))
    with pytest.raises(httpx.HTTPStatusError):
        fake.gh.search_repositories("a")
    assert len(fake.calls) == 1
