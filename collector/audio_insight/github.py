# Part of audio-insight
#
# SPDX-FileCopyrightText: 2026 Jamie Bullock
# SPDX-License-Identifier: Zlib

import time
from collections.abc import Callable

import httpx

API_URL = "https://api.github.com"
# Search allows 30 requests/min per user; 2.1 s spacing leaves a margin.
SEARCH_INTERVAL = 2.1
MAX_ATTEMPTS = 6


class GitHubError(RuntimeError):
    pass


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
        self.requests = 0

    def pause(self, seconds: float) -> None:
        self._sleep(seconds)

    def search_repositories(self, q: str, *, page: int = 1, per_page: int = 100) -> dict:
        params = {"q": q, "page": page, "per_page": per_page}
        for attempt in range(MAX_ATTEMPTS):
            wait = SEARCH_INTERVAL - (self._clock() - self._last_search)
            if wait > 0:
                self._sleep(wait)
            self._last_search = self._clock()
            self.requests += 1
            try:
                r = self._http.get("/search/repositories", params=params)
            except httpx.TransportError:
                self._sleep(self._backoff(attempt))
                continue
            if self._rate_limited(r):
                self._sleep(self._rate_limit_wait(r, attempt))
                continue
            if r.status_code >= 500:
                self._sleep(self._backoff(attempt))
                continue
            r.raise_for_status()
            return r.json()
        raise GitHubError(f"search failed after {MAX_ATTEMPTS} attempts: {q!r} page {page}")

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
        return self._backoff(attempt)

    @staticmethod
    def _backoff(attempt: int) -> float:
        return min(120.0, 5.0 * 2**attempt)
