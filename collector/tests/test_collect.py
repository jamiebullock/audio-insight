# Part of audio-insight
#
# SPDX-FileCopyrightText: 2026 Jamie Bullock
# SPDX-License-Identifier: Zlib

import datetime as dt
import json
import time

import httpx

from audio_insight.collect import RETRIES, Round, Stage, Worker, backfill_workers, incremental_workers, run_workers
from audio_insight.classify import load_taxonomy
from audio_insight.rules import DEFAULT_RULES, load_rules
from audio_insight.store import Repo, Store
from conftest import FakeClassifier, FakeGitHub, Replay, page, verdict
from test_enrich import FLOWEQ, FLUTTER_PI, FORMANT, NOW, RECORDED, light_node

TAX = load_taxonomy(load_rules(DEFAULT_RULES))


def run(tmp_path, workers: list[Worker], open_github=lambda: None) -> tuple[dict[str, str], list[str]]:
    lines = []
    outcome = run_workers(workers, lambda: Store(tmp_path / "c.db"), open_github, lines.append,
                          sleep=lambda s: time.sleep(0.001))
    return outcome, lines


def test_a_stage_finishes_only_after_its_upstream_and_takes_all_it_made(tmp_path):
    made, taken = [], []

    def make(store, gh):
        if len(made) < 3:
            made.append(len(made))
            return Round(1)
        return Round(0)

    def take(store, gh):
        new = made[len(taken):]
        taken.extend(new)
        return Round(len(new))

    outcome, _ = run(tmp_path, [Worker("a", [Stage("make", make)]), Worker("b", [Stage("take", take, ("make",))])])
    assert outcome == {"make": "done", "take": "done"}
    assert taken == [0, 1, 2]


def test_last_step_runs_once_when_the_stage_is_finishing(tmp_path):
    calls = []
    stage = Stage("s", lambda store, gh: Round(0), last=lambda store, gh: calls.append(1) or Round(5))
    outcome, _ = run(tmp_path, [Worker("w", [stage])])
    assert outcome == {"s": "done"} and calls == [1]


def test_a_failing_stage_is_retried(tmp_path):
    attempts = []

    def flaky(store, gh):
        attempts.append(1)
        if len(attempts) < 3:
            raise RuntimeError("network down")
        return Round(0)

    outcome, lines = run(tmp_path, [Worker("w", [Stage("s", flaky)])])
    assert outcome == {"s": "done"} and len(attempts) == 3
    assert lines[0].startswith(f"s: failed (1 of {RETRIES})") and "network down" in lines[0]


def test_a_stage_that_keeps_failing_is_given_up_and_its_downstream_still_finishes(tmp_path):
    def broken(store, gh):
        raise RuntimeError("bad key")

    outcome, _ = run(tmp_path, [Worker("a", [Stage("broken", broken)]),
                                Worker("b", [Stage("next", lambda store, gh: Round(0), ("broken",))])])
    assert outcome == {"broken": "failed", "next": "done"}


def test_a_worker_that_cannot_start_fails_its_stages(tmp_path):
    def no_client():
        raise RuntimeError("no token")

    outcome, lines = run(tmp_path, [Worker("w", [Stage("s", lambda store, gh: Round(0))])], open_github=no_client)
    assert outcome == {"s": "failed"}
    assert lines[0].startswith("w: stopped") and "no token" in lines[0]


def test_backfill_fetches_forks_and_stars_only_for_repos_in_the_dataset(tmp_path):
    store = Store(tmp_path / "c.db")
    for r in RECORDED["initial"]:
        store.put(Repo(**r))
    store.db.execute("INSERT INTO baseline_new_repos VALUES ('2019-06', 1, 0, 'x')")
    store.close()
    replay = Replay(RECORDED["exchanges"])
    answers = {r["description"]: verdict(audio="n") for r in RECORDED["initial"]}
    eq_description = next(r["description"] for r in RECORDED["initial"] if r["full_name"] == FLOWEQ)
    answers[eq_description] = verdict("plugin", main_class="eq")
    workers = backfill_workers({}, "2019-06", "2019-06", TAX, FakeClassifier(answers), lambda: NOW)

    outcome, lines = run(tmp_path, workers, open_github=lambda: FakeGitHub(replay).gh)

    assert set(outcome.values()) == {"done"}, lines
    repos = {r.full_name: r for r in Store(tmp_path / "c.db").select()}
    flow_eq = repos[FLOWEQ]
    assert flow_eq.labels and (flow_eq.stars_at_90d, flow_eq.stars_at_365d, flow_eq.forks_at_365d) == (5, 23, 4)
    for name in (FORMANT, FLUTTER_PI):
        assert repos[name].stars_at_90d is None and repos[name].forks_at_90d is None
    asked = " ".join(replay.served)
    assert FLOWEQ in asked and FORMANT not in asked and FLUTTER_PI not in asked


def test_incremental_refreshes_known_repos_and_records_missing_baselines(tmp_path):
    store = Store(tmp_path / "c.db")
    for r in RECORDED["initial"]:
        store.put(Repo(**r))
    store.close()
    answers = {r["description"]: verdict(audio="n") for r in RECORDED["initial"]}
    backfill = backfill_workers({}, "2026-12", "2026-12", TAX, FakeClassifier(answers), lambda: NOW)
    run(tmp_path, backfill, open_github=lambda: FakeGitHub(Replay(RECORDED["exchanges"])).gh)
    later = NOW + dt.timedelta(days=7)
    searched, refreshed = [], []

    def handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/search/repositories":
            searched.append(req.url.params["q"])
            return httpx.Response(200, json=page([], total=1000))
        query = json.loads(req.content)["query"]
        assert "pushedAt" in query and "history" not in query, "only the light query is expected"
        repos = Store(tmp_path / "c.db").select("gone_at IS NULL", order="created_at, id")
        data = {f"r{i}": light_node(r.full_name) for i, r in enumerate(repos) if r.id in query}
        refreshed.extend(data)
        return httpx.Response(200, json={"data": data})

    workers = incremental_workers({"t": "topic:x"}, TAX, FakeClassifier(answers), lambda: later, days=14,
                                  resweep=False)
    outcome, lines = run(tmp_path, workers, open_github=lambda: FakeGitHub(handler).gh)

    assert set(outcome.values()) == {"done"}, lines
    assert searched[0] == "topic:x created:2026-12-01..2026-12-15"
    baselines = Store(tmp_path / "c.db").db.execute("SELECT min(month), max(month), count(*) FROM baseline_new_repos")
    assert tuple(baselines.fetchone()) == ("2018-01", "2026-11", 107)
    assert len(refreshed) == len(RECORDED["initial"]) - 1
