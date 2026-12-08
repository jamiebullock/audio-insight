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
