# Part of audio-insight
#
# SPDX-FileCopyrightText: 2026 Jamie Bullock
# SPDX-License-Identifier: Zlib

import copy
import json
from pathlib import Path

import httpx
import pytest

from audio_insight.github import GitHub

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def search_page() -> dict:
    recorded = json.loads((FIXTURES / "search_page.json").read_text())
    return page(recorded["items"])


def page(items: list[dict], total: int | None = None, incomplete: bool = False) -> dict:
    return {"total_count": len(items) if total is None else total, "incomplete_results": incomplete, "items": items}


def item(template: dict, n: int, created: str = "2026-12-05T10:00:00Z") -> dict:
    it = copy.deepcopy(template)
    it.update(id=n, node_id=f"R_{n}", full_name=f"owner/repo{n}", created_at=created)
    return it


class FakeGitHub:
    def __init__(self, handler):
        self.calls: list[httpx.Request] = []
        self.sleeps: list[float] = []
        self.now = 0.0

        def record(request: httpx.Request) -> httpx.Response:
            self.calls.append(request)
            return handler(request)

        def sleep(s: float) -> None:
            self.sleeps.append(s)
            self.now += s

        self.gh = GitHub(
            "test-token",
            transport=httpx.MockTransport(record),
            sleep=sleep,
            clock=lambda: self.now,
            wall_clock=lambda: 1_000_000.0 + self.now,
        )


class Replay:
    """Serve recorded exchanges by exact request; fail on any request that was not recorded."""

    def __init__(self, exchanges: list[dict]):
        self.exchanges = {self.key(e["method"], e["path"], e["params"], e["query"]): e for e in exchanges}
        self.served: list[str] = []

    @staticmethod
    def key(method: str, path: str, params: dict, query: str | None) -> str:
        return json.dumps([method, path, sorted(params.items()), query and " ".join(query.split())])

    def __call__(self, request: httpx.Request) -> httpx.Response:
        query = json.loads(request.content)["query"] if request.method == "POST" else None
        k = self.key(request.method, request.url.path, dict(request.url.params), query)
        if k not in self.exchanges:
            raise AssertionError(f"unrecorded request: {request.method} {request.url}\n{query}")
        e = self.exchanges[k]
        self.served.append(k)
        headers = {"link": e["link"]} if e["link"] else {}
        return httpx.Response(e["status"], headers=headers, json=e["body"])
