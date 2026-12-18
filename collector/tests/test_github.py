# Part of audio-insight
#
# SPDX-FileCopyrightText: 2026 Jamie Bullock
# SPDX-License-Identifier: Zlib

import httpx
import pytest

from audio_insight.github import (SEARCH_INTERVAL, SECONDARY_WAIT, STAR_HISTORY_VERSION, GitHubError,
                                 GraphQLTimeout)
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


def test_secondary_rate_limit_without_headers_waits_a_minute():
    responses = iter([httpx.Response(403, text="You have exceeded a secondary rate limit"),
                      httpx.Response(200, json=page([]))])
    fake = FakeGitHub(lambda req: next(responses))
    fake.gh.search_repositories("a")
    assert fake.sleeps[-1] == SECONDARY_WAIT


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


def test_graphql_timeout_is_raised_for_caller_to_split():
    fake = FakeGitHub(lambda req: httpx.Response(502, text="<html>timeout</html>"))
    with pytest.raises(GraphQLTimeout):
        fake.gh.graphql("query { viewer { login } }")
    assert len(fake.calls) == 1


def test_graphql_returns_partial_data_with_not_found():
    body = {"data": {"r0": {"id": "R_1"}, "r1": None},
            "errors": [{"type": "NOT_FOUND", "path": ["r1"], "message": "Could not resolve"}]}
    fake = FakeGitHub(lambda req: httpx.Response(200, json=body))
    assert fake.gh.graphql("query { x }") == body
    assert fake.gh.calls == {"graphql": 1}


def test_graphql_rate_limited_error_waits_and_retries():
    responses = iter([
        httpx.Response(200, headers={"x-ratelimit-remaining": "0", "x-ratelimit-reset": "1000100"},
                       json={"data": None, "errors": [{"type": "RATE_LIMITED", "message": "API rate limit exceeded"}]}),
        httpx.Response(200, json={"data": {"ok": True}}),
    ])
    fake = FakeGitHub(lambda req: next(responses))
    assert fake.gh.graphql("query { x }")["data"] == {"ok": True}
    assert fake.sleeps == [pytest.approx(101)]


def test_graphql_secondary_rate_limit_message_waits_and_retries():
    responses = iter([
        httpx.Response(200, json={"data": None, "errors": [{"message": "You have exceeded a secondary rate limit."}]}),
        httpx.Response(200, json={"data": {"ok": True}}),
    ])
    fake = FakeGitHub(lambda req: next(responses))
    assert fake.gh.graphql("query { x }")["data"] == {"ok": True}
    assert fake.sleeps == [SECONDARY_WAIT]


def test_graphql_without_data_fails():
    fake = FakeGitHub(lambda req: httpx.Response(200, json={"errors": [{"message": "Parse error"}]}))
    with pytest.raises(GitHubError):
        fake.gh.graphql("query {")


def test_star_history_sends_version_and_reads_last_page():
    link = ('<https://api.github.com/repositories/1/stargazers/history?per_page=30&page=2>; rel="next", '
            '<https://api.github.com/repositories/1/stargazers/history?per_page=30&page=14>; rel="last"')
    week = {"week": 1, "total": 0, "days": [0] * 7}
    fake = FakeGitHub(lambda req: httpx.Response(200, headers={"link": link}, json=[week]))
    weeks, last = fake.gh.star_history_page("a/b", 1)
    assert last == 14 and len(weeks) == 1
    req = fake.calls[0]
    assert req.headers["x-github-api-version"] == STAR_HISTORY_VERSION
    assert req.url.path == "/repos/a/b/stargazers/history"
    assert fake.gh.calls == {"core": 1}


def test_star_history_on_last_page_has_no_last_link():
    link = '<https://api.github.com/repositories/1/stargazers/history?per_page=30&page=13>; rel="prev"'
    fake = FakeGitHub(lambda req: httpx.Response(200, headers={"link": link}, json=[]))
    assert fake.gh.star_history_page("a/b", 14) == ([], None)


def test_star_history_of_a_renamed_repo_follows_the_redirect():
    def handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/repos/old/name/stargazers/history":
            return httpx.Response(301, headers={"location": "https://api.github.com/repositories/7/stargazers/history"
                                                            "?per_page=30&page=1"})
        return httpx.Response(200, json=[])
    fake = FakeGitHub(handler)
    assert fake.gh.star_history_page("old/name", 1) == ([], None)
    assert fake.calls[-1].url.path == "/repositories/7/stargazers/history"
    assert fake.calls[-1].headers["authorization"] == "Bearer test-token"


def test_rest_502_is_retried():
    responses = iter([httpx.Response(502), httpx.Response(200, json=[])])
    fake = FakeGitHub(lambda req: next(responses))
    assert fake.gh.star_history_page("a/b", 1) == ([], None)
    assert fake.gh.calls == {"core": 2}
