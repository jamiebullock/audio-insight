# Part of audio-insight
#
# SPDX-FileCopyrightText: 2026 Jamie Bullock
# SPDX-License-Identifier: Zlib

import copy
import datetime as dt
import json

import httpx
import pytest

from audio_insight import enrich
from audio_insight.store import IN_DATASET, Repo, Store
from conftest import FIXTURES, FakeGitHub, Replay

RECORDED = json.loads((FIXTURES / "enrich.json").read_text())
NOW = dt.datetime.fromisoformat(RECORDED["now"])
STAGES = (enrich.heavy, enrich.blobs, enrich.forks, enrich.stars)
FLOWEQ = "csteinmetz1/flowEQ"
FLUTTER_PI = "ardera/flutter-pi"
FORMANT = "ABowlOfEleven/Formant"
EMPTY = "aarya150108/Simple-Gain-Plugin-"
TECHBOT = "EMC23/Music001"


def recorded_store() -> Store:
    store = Store(":memory:")
    for r in RECORDED["initial"]:
        store.put(Repo(**r))
    return store


def by_name(store: Store) -> dict[str, Repo]:
    return {r.full_name: r for r in store.select()}


@pytest.fixture(scope="module")
def enriched() -> tuple[Store, Replay]:
    store, replay = recorded_store(), Replay(RECORDED["exchanges"])
    gh = FakeGitHub(replay).gh
    for stage in STAGES:
        stage(store, gh, NOW)
    return store, replay


def test_every_recorded_request_is_replayed(enriched):
    _, replay = enriched
    assert len(replay.served) == len(RECORDED["exchanges"])


def test_fixed_age_values_match_values_checked_by_hand(enriched):
    repos = by_name(enriched[0])
    got = {n: (r.stars_at_90d, r.stars_at_365d, r.forks_at_90d, r.forks_at_365d, r.active_at_6m, r.active_at_12m)
           for n, r in repos.items() if n != "missing/repo"}
    assert got == {
        FLOWEQ: (5, 23, 0, 4, True, False),
        FLUTTER_PI: (2, 190, 0, 14, True, True),
        FORMANT: (3, None, 0, None, None, None),
        EMPTY: (0, None, 0, None, None, None),
        TECHBOT: (0, 0, 0, 0, False, False),
    }


def test_heavy_metadata(enriched):
    repos = by_name(enriched[0])
    flow = repos[FLOWEQ]
    assert (flow.commit_count, flow.commits_by_90d) == (204, 163)
    assert (flow.readme_path, flow.readme_bytes) == ("README.md", 17612)
    assert flow.last_commit_at == "2021-10-17T18:26:38Z" and flow.lifespan_days == 863 and not flow.lifespan_clamped
    assert repos[FORMANT].build_files == ["Cargo.toml"] and "vst3" in repos[FORMANT].topics
    assert repos[FLUTTER_PI].forks_now == 212


def test_commit_dated_before_creation_is_clamped(enriched):
    repo = by_name(enriched[0])[TECHBOT]
    assert repo.last_commit_at < repo.created_at
    assert repo.lifespan_days == 0 and repo.lifespan_clamped


def test_empty_repository(enriched):
    repo = by_name(enriched[0])[EMPTY]
    assert (repo.commit_count, repo.commits_by_90d, repo.last_commit_at, repo.readme_path) == (0, 0, None, None)
    assert repo.blobs_at is not None


def test_missing_repository_is_marked_gone(enriched):
    repo = by_name(enriched[0])["missing/repo"]
    assert repo.gone_at == enrich.iso(NOW) and repo.heavy_at is None


def test_readme_text_is_stored(enriched):
    store = enriched[0]
    text = store.blob_text(by_name(store)[FLOWEQ].id, "README.md")
    assert text and "flowEQ" in text


def test_second_run_makes_no_requests(enriched):
    store = enriched[0]
    fake = FakeGitHub(lambda req: pytest.fail(f"unexpected request {req.url}"))
    for stage in STAGES:
        stage(store, fake.gh, NOW)
    assert fake.calls == []


def test_windows_closing_later_are_fetched_then():
    store, replay = recorded_store(), Replay(RECORDED["exchanges"])
    for stage in STAGES:
        stage(store, FakeGitHub(replay).gh, NOW)
    formant = by_name(store)[FORMANT]
    later = NOW + dt.timedelta(days=250)
    assert enrich.needs_heavy(formant, later)
    query = enrich.heavy_query([formant], later)
    assert "c90:" not in query and "a6:" in query and "a12:" not in query


def heavy_node(name: str) -> dict:
    for e in RECORDED["exchanges"]:
        if e["query"] and "nameWithOwner" in e["query"]:
            for node in e["body"]["data"].values():
                if node and node["nameWithOwner"] == name:
                    return copy.deepcopy(node)
    raise KeyError(name)


def test_bot_only_page_fetches_the_next_page():
    store = recorded_store()
    repo = by_name(store)[FLOWEQ]
    node = heavy_node(FLOWEQ)
    target = node["defaultBranchRef"]["target"]
    human = target["a6"]["nodes"][0]
    dependabot = {"name": "dependabot[bot]", "user": {"login": "dependabot[bot]"}}
    bot = {"committedDate": human["committedDate"], "author": dependabot}
    target["a6"] = {"pageInfo": {"hasNextPage": True, "endCursor": "c1"}, "nodes": [bot] * 10}
    more = {"data": {"node": {"defaultBranchRef": {"target": {"history": {
        "pageInfo": {"hasNextPage": False, "endCursor": None}, "nodes": [bot, human]}}}}}}
    fake = FakeGitHub(lambda req: httpx.Response(200, json=more))
    fields = enrich.parse_heavy(fake.gh, repo, node, NOW)
    assert fields["active_at_6m"] is True
    sent = json.loads(fake.calls[0].content)["query"]
    assert 'after: "c1"' in sent and f'since: "{enrich.iso(enrich.at_age(repo, 182))}"' in sent


def test_only_bots_in_window_is_inactive():
    store = recorded_store()
    repo = by_name(store)[FLOWEQ]
    node = heavy_node(FLOWEQ)
    bot = {"committedDate": "2020-01-01T00:00:00Z", "author": {"name": "github-actions[bot]", "user": None}}
    node["defaultBranchRef"]["target"]["a6"] = {"pageInfo": {"hasNextPage": False, "endCursor": None}, "nodes": [bot]}
    gh = FakeGitHub(lambda req: pytest.fail("no paging expected")).gh
    assert enrich.parse_heavy(gh, repo, node, NOW)["active_at_6m"] is False


def test_timed_out_batch_is_halved():
    store = recorded_store()
    sizes = []

    def handler(req: httpx.Request) -> httpx.Response:
        n = json.loads(req.content)["query"].count(": node(id:")
        sizes.append(n)
        if n > 2:
            return httpx.Response(502)
        return httpx.Response(200, json={"data": {f"r{i}": None for i in range(n)},
                                          "errors": [{"type": "NOT_FOUND", "path": [f"r{i}"]} for i in range(n)]})

    stats = enrich.heavy(store, FakeGitHub(handler).gh, NOW, batch=6)
    assert sizes == [6, 3, 1, 2, 3, 1, 2]
    assert stats.splits == 3 and stats.gone == 6


def test_single_repo_timeout_is_skipped_and_left_pending():
    store = recorded_store()
    stats = enrich.heavy(store, FakeGitHub(lambda req: httpx.Response(502)).gh, NOW, batch=1)
    assert len(stats.failed) == 6
    assert all(r.heavy_at is None for r in store.select())


def test_star_pages_found_from_link_when_guess_is_short():
    repo = Repo(id="R_1", full_name="a/b", html_url="", created_at="2019-06-07T01:46:44Z", first_seen_at="x")
    weeks = {k: [{"week": 0, "total": 0, "days": [0] * 7}] for k in range(1, 21)}
    created_week = int(dt.datetime(2019, 6, 2, tzinfo=dt.UTC).timestamp())
    friday_star = [0, 0, 0, 0, 0, 1, 0]
    weeks[20] = [{"week": created_week + 7 * 86400 * (29 - k), "total": 1, "days": friday_star} for k in range(30)]
    weeks[19] = [{"week": created_week + 7 * 86400 * (59 - k), "total": 1, "days": friday_star} for k in range(30)]
    asked = []

    def handler(req: httpx.Request) -> httpx.Response:
        page = int(req.url.params["page"])
        asked.append(page)
        link = '<https://api.github.com/x?per_page=30&page=20>; rel="last"' if page < 20 else ""
        return httpx.Response(200, headers={"link": link}, json=weeks[page])

    now = dt.datetime(2026, 12, 8, tzinfo=dt.UTC)
    got = enrich.fetch_early_weeks(FakeGitHub(handler).gh, repo, enrich.at_age(repo, 365), now)
    assert asked[-2:] == [20, 19]
    assert enrich.stars_by_window(got, repo, enrich.STAR_WINDOWS) == {"stars_at_90d": 13, "stars_at_365d": 53}


def test_star_history_error_skips_the_repo_and_leaves_it_pending():
    store = recorded_store()
    for stage in STAGES[:2]:
        stage(store, FakeGitHub(Replay(RECORDED["exchanges"])).gh, NOW)
    fake = FakeGitHub(lambda req: httpx.Response(451, json={"message": "Repository access blocked"}))
    stats = enrich.stars(store, fake.gh, NOW)
    starred = store.select("stars_now > 0")
    assert len(stats.errors) == len(starred) == len(fake.calls)
    assert "HTTP 451" in stats.errors[0]
    assert all(r.stars_at_90d is None for r in starred)


def test_stars_and_forks_take_only_repos_matching_the_filter():
    store = recorded_store()
    gh = FakeGitHub(Replay(RECORDED["exchanges"])).gh
    for stage in STAGES[:2]:
        stage(store, gh, NOW)
    store.update(by_name(store)[TECHBOT].id, labels=[{"type": "plugin", "class": None, "rule_id": "llm"}])
    nothing = FakeGitHub(lambda req: pytest.fail(f"unexpected request {req.url}")).gh
    assert enrich.stars(store, nothing, NOW, where=IN_DATASET).processed == 1
    assert enrich.forks(store, nothing, NOW, where=IN_DATASET).processed == 1
    got = {n: (r.stars_at_90d, r.forks_at_90d) for n, r in by_name(store).items()}
    assert got[TECHBOT] == (0, 0) and got[FLOWEQ] == (None, None)


def light_node(name: str, **changes: object) -> dict:
    node = heavy_node(name)
    fields = {k: node[k] for k in ("nameWithOwner", "pushedAt", "isArchived", "archivedAt", "stargazerCount",
                                   "forkCount")}
    return {**fields, **changes}


def test_light_refresh_updates_counts_finds_gone_repos_and_refetches_pushed_ones():
    store = recorded_store()
    gh = FakeGitHub(Replay(RECORDED["exchanges"])).gh
    for stage in STAGES:
        stage(store, gh, NOW)
    repos = store.select("gone_at IS NULL")
    answers = {FLOWEQ: light_node(FLOWEQ, stargazerCount=99, pushedAt="2026-12-15T00:00:00Z"), FORMANT: None}
    later = NOW + dt.timedelta(days=7)

    def handler(req: httpx.Request) -> httpx.Response:
        query = json.loads(req.content)["query"]
        data, errors = {}, []
        for i, repo in enumerate(repos):
            if repo.id in query:
                data[f"r{i}"] = answers.get(repo.full_name, light_node(repo.full_name))
                if data[f"r{i}"] is None:
                    errors.append({"type": "NOT_FOUND", "path": [f"r{i}"]})
        return httpx.Response(200, json={"data": data, "errors": errors})

    since = enrich.iso(later)
    stats = enrich.light(store, FakeGitHub(handler).gh, later, since=since)
    assert (stats.processed, stats.gone) == (len(repos) - 1, 1)
    got = by_name(store)
    assert got[FORMANT].gone_at == since
    assert got[FLOWEQ].stars_now == 99 and got[FLOWEQ].heavy_at is None and got[FLOWEQ].blobs_at is None
    assert got[FLOWEQ].stars_at_365d == 23
    assert got[FLUTTER_PI].heavy_at == enrich.iso(NOW) and got[FLUTTER_PI].last_checked_at == since
    nothing = FakeGitHub(lambda req: pytest.fail("refreshed already"))
    assert enrich.light(store, nothing.gh, later, since=since).processed == 0
