# Part of audio-insight
#
# SPDX-FileCopyrightText: 2026 Jamie Bullock
# SPDX-License-Identifier: Zlib

import re
import time
from collections import Counter
from collections.abc import Callable

import httpx

API_URL = "https://api.github.com"
# Search allows 30 requests/min per user; 2.1 s spacing leaves a margin.
SEARCH_INTERVAL = 2.1
MAX_ATTEMPTS = 6
# GitHub asks for at least a minute's wait on a secondary rate limit that gives no retry-after or reset time.
SECONDARY_WAIT = 60.0
STAR_HISTORY_VERSION = "2026-03-10"
_LINK = re.compile(r'<([^>]+)>;\s*rel="(\w+)"')


class GitHubError(RuntimeError):
    pass


class GraphQLTimeout(GitHubError):
    """GraphQL gave up on the query (HTTP 502/504 after about 10 s); a smaller batch may succeed."""


def _rate_limit_error(error: dict) -> bool:
    return error.get("type") == "RATE_LIMITED" or "rate limit" in (error.get("message") or "").lower()


class GitHub:
    def __init__(
        self,
        token: str,
        *,
        transport: httpx.BaseTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
        wall_clock: Callable[[], float] = time.time,
    ):
        self._http = httpx.Client(
            base_url=API_URL,
            transport=transport,
            timeout=60,
            follow_redirects=True,
            headers={
                "Authorization": f"Bearer {token}",
                "Accept": "application/vnd.github+json",
                "X-GitHub-Api-Version": "2022-11-28",
                "User-Agent": "audio-insight",
            },
        )
        self._sleep = sleep
        self._clock = clock
        self._wall_clock = wall_clock
        self._last_search = float("-inf")
        self.calls: Counter[str] = Counter()

    @property
    def requests(self) -> int:
        return self.calls.total()

    def pause(self, seconds: float) -> None:
        self._sleep(seconds)

    def search_repositories(self, q: str, *, page: int = 1, per_page: int = 100) -> dict:
        params = {"q": q, "page": page, "per_page": per_page}
        for attempt in range(MAX_ATTEMPTS):
            wait = SEARCH_INTERVAL - (self._clock() - self._last_search)
            if wait > 0:
                self._sleep(wait)
            self._last_search = self._clock()
            r = self._send("search", "GET", "/search/repositories", attempt, params=params)
            if r is None:
                continue
            r.raise_for_status()
            return r.json()
        raise GitHubError(f"search failed after {MAX_ATTEMPTS} attempts: {q!r} page {page}")

    def graphql(self, query: str) -> dict:
        """Return the whole response body, partial-data errors (such as NOT_FOUND) included."""
        for attempt in range(MAX_ATTEMPTS):
            r = self._send("graphql", "POST", "/graphql", attempt, json={"query": query})
            if r is None:
                continue
            if r.status_code in (502, 504):
                raise GraphQLTimeout(f"HTTP {r.status_code}")
            r.raise_for_status()
            body = r.json()
            errors = body.get("errors") or []
            if body.get("data") is None and any(_rate_limit_error(e) for e in errors):
                self._sleep(self._rate_limit_wait(r, attempt))
                continue
            if body.get("data") is None:
                raise GitHubError(f"GraphQL query failed: {errors}")
            return body
        raise GitHubError(f"GraphQL failed after {MAX_ATTEMPTS} attempts")

    def star_history_page(self, full_name: str, page: int, per_page: int = 30) -> tuple[list[dict], int | None]:
        """Return one page of weekly star buckets, newest first, and the last page number if Link gives it."""
        for attempt in range(MAX_ATTEMPTS):
            r = self._send(
                "core", "GET", f"/repos/{full_name}/stargazers/history", attempt,
                params={"per_page": per_page, "page": page},
                headers={"X-GitHub-Api-Version": STAR_HISTORY_VERSION},
            )
            if r is None:
                continue
            r.raise_for_status()
            last = None
            for url, rel in _LINK.findall(r.headers.get("link", "")):
                if rel == "last":
                    last = int(httpx.URL(url).params["page"])
            return r.json(), last
        raise GitHubError(f"star history failed after {MAX_ATTEMPTS} attempts: {full_name} page {page}")

    def _send(self, bucket: str, method: str, url: str, attempt: int, **kwargs) -> httpx.Response | None:
        """Send once; return None after sleeping when the caller should retry."""
        self.calls[bucket] += 1
        try:
            r = self._http.request(method, url, **kwargs)
        except httpx.TransportError:
            self._sleep(self._backoff(attempt))
            return None
        if self._rate_limited(r):
            self._sleep(self._rate_limit_wait(r, attempt))
            return None
        if r.status_code >= 500 and not (bucket == "graphql" and r.status_code in (502, 504)):
            self._sleep(self._backoff(attempt))
            return None
        return r

    @staticmethod
    def _rate_limited(r: httpx.Response) -> bool:
        if r.status_code == 429:
            return True
        return r.status_code == 403 and (
            "retry-after" in r.headers
            or r.headers.get("x-ratelimit-remaining") == "0"
            or "rate limit" in r.text.lower()
        )

    def _rate_limit_wait(self, r: httpx.Response, attempt: int) -> float:
        if "retry-after" in r.headers:
            return float(r.headers["retry-after"]) + 1
        if r.headers.get("x-ratelimit-remaining") == "0" and "x-ratelimit-reset" in r.headers:
            return max(1.0, float(r.headers["x-ratelimit-reset"]) - self._wall_clock()) + 1
        return max(SECONDARY_WAIT, self._backoff(attempt))

    @staticmethod
    def _backoff(attempt: int) -> float:
        return min(120.0, 5.0 * 2**attempt)
