# Part of audio-insight
#
# SPDX-FileCopyrightText: 2026 Jamie Bullock
# SPDX-License-Identifier: Zlib

import datetime as dt
import threading
import time
import traceback
from collections.abc import Callable
from dataclasses import dataclass

from .classify import Runner, Tally, Taxonomy, classify_store
from .discover import FIRST_MONTH, discover, discover_ranges, month_range, record_baselines
from .enrich import StageStats, blobs, forks, heavy, light, stars
from .github import GitHub
from .store import IN_DATASET, Store

IDLE_WAIT = 60.0
RETRY_WAIT = 300.0
RETRIES = 6


@dataclass
class Round:
    processed: int
    note: str = ""


Step = Callable[[Store, GitHub], Round]


@dataclass
class Stage:
    """A step repeated in rounds; it finishes after a round with nothing to do once every stage in `after` is done."""
    name: str
    step: Step
    after: tuple[str, ...] = ()
    last: Step | None = None


@dataclass
class Worker:
    """Stages run in turn in one thread, with their own database connection and API client."""
    name: str
    stages: list[Stage]


def run_workers(
    workers: list[Worker], open_store: Callable[[], Store], open_github: Callable[[], GitHub],
    log: Callable[[str], None], sleep: Callable[[float], None] = time.sleep,
) -> dict[str, str]:
    """Run each worker in its own thread until all its stages finish; returns each stage's outcome."""
    names = [s.name for w in workers for s in w.stages]
    finished = {name: threading.Event() for name in names}
    outcome = dict.fromkeys(names, "not run")

    def attempt(stage: Stage, step: Step, store: Store, gh: GitHub, failures: dict[str, int]) -> Round | None:
        try:
            result = step(store, gh)
        except Exception:
            failures[stage.name] += 1
            log(f"{stage.name}: failed ({failures[stage.name]} of {RETRIES})\n{traceback.format_exc().rstrip()}")
            return None
        failures[stage.name] = 0
        if result.processed or result.note:
            log(f"{stage.name}: {result.processed} done{'; ' if result.note else ''}{result.note}")
        return result

    def work(worker: Worker) -> None:
        active = list(worker.stages)
        failures = dict.fromkeys(names, 0)

        def finish(stage: Stage, how: str) -> None:
            outcome[stage.name] = how
            finished[stage.name].set()
            active.remove(stage)

        try:
            store, gh = open_store(), open_github()
            while active:
                busy = False
                for stage in list(active):
                    ready = all(finished[name].is_set() for name in stage.after)
                    result = attempt(stage, stage.step, store, gh, failures)
                    if result is not None and not result.processed and ready and stage.last:
                        result = None if attempt(stage, stage.last, store, gh, failures) is None else Round(0)
                    if result is None:
                        busy = True
                        if failures[stage.name] >= RETRIES:
                            finish(stage, "failed")
                        else:
                            sleep(RETRY_WAIT)
                    elif result.processed:
                        busy = True
                    elif ready:
                        finish(stage, "done")
                if active and not busy:
                    sleep(IDLE_WAIT)
            store.close()
        except Exception:
            log(f"{worker.name}: stopped\n{traceback.format_exc().rstrip()}")
        for stage in list(active):
            finish(stage, "failed")

    # Setting WAL mode on a new database ignores the busy timeout, so the threads must not be the first to open it.
    open_store().close()
    threads = [threading.Thread(target=work, args=(w,), name=w.name, daemon=True) for w in workers]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return outcome


def _note(stats: StageStats, requests: int) -> str:
    counts = [f"{name} {n}" for name, n in (("gone", stats.gone), ("splits", stats.splits),
                                            ("failed", len(stats.failed)), ("errors", len(stats.errors))) if n]
    return "; ".join([*counts, f"{requests} requests"]) + "".join(f"\n  {e}" for e in stats.errors[:5])


@dataclass
class _Steps:
    files: Step
    classify_new: Step
    classify_all: Step
    forks: Step
    stars: Step


def _steps(tax: Taxonomy, run: Runner, now: Callable[[], dt.datetime]) -> _Steps:
    def files(store: Store, gh: GitHub) -> Round:
        before = gh.requests
        h = heavy(store, gh, now())
        b = blobs(store, gh, now())
        h.gone += b.gone
        h.errors += b.errors
        requests = gh.requests - before
        return Round(h.processed + b.processed + b.gone, _note(h, requests) if requests else "")

    def classified(tally: Tally) -> Round:
        note = (f"{tally.sent} requests, {tally.input_tokens} input and {tally.output_tokens} output tokens"
                + "".join(f"\n  no verdict: {f}" for f in tally.failed[:5]))
        return Round(tally.classified, note if tally.sent or tally.failed else "")

    def classify_new(store: Store, gh: GitHub) -> Round:
        return classified(classify_store(store, tax, run, where="rules_version IS NULL"))

    def classify_all(store: Store, gh: GitHub) -> Round:
        return classified(classify_store(store, tax, run))

    def fork_counts(store: Store, gh: GitHub) -> Round:
        before = gh.requests
        f = forks(store, gh, now(), where=IN_DATASET)
        return Round(f.processed + f.gone, _note(f, gh.requests - before) if f.processed else "")

    def star_counts(store: Store, gh: GitHub) -> Round:
        before = gh.requests
        s = stars(store, gh, now(), where=IN_DATASET)
        return Round(s.processed, _note(s, gh.requests - before) if s.processed or s.errors else "")

    return _Steps(files, classify_new, classify_all, fork_counts, star_counts)


def _workers(search: Step, graphql: list[Stage], steps: _Steps) -> list[Worker]:
    """Search, GraphQL and star history use separate rate limits, so each has its own worker. The GraphQL stages share
    one worker because GitHub caps GraphQL compute time per minute and estimates it from response time."""
    return [
        Worker("search", [Stage("search", search)]),
        Worker("graphql", [*graphql, Stage("files", steps.files, after=("search", *(s.name for s in graphql))),
                           Stage("forks", steps.forks, after=("classify",))]),
        Worker("classify", [Stage("classify", steps.classify_new, after=("files",), last=steps.classify_all)]),
        Worker("stars", [Stage("stars", steps.stars, after=("classify",))]),
    ]


def backfill_workers(
    seeds: dict[str, str], first: str, last: str, tax: Taxonomy, run: Runner, now: Callable[[], dt.datetime],
) -> list[Worker]:
    """Discovery, files, classification, forks and star history for a range of creation months."""
    months = [f"{start:%Y-%m}" for start, _ in month_range(first, last)]

    def search(store: Store, gh: GitHub) -> Round:
        for month in months:
            before = gh.requests
            searched = discover(store, gh, seeds, month, month, now())
            if searched:
                return Round(searched, f"{month}, {gh.requests - before} requests")
        return Round(0)

    return _workers(search, [], _steps(tax, run, now))


def incremental_workers(
    seeds: dict[str, str], tax: Taxonomy, run: Runner, now: Callable[[], dt.datetime], *, days: int, resweep: bool,
) -> list[Worker]:
    """Collection for repos created in the last `days` days, and upkeep of every known repo.

    Every known repo is refreshed once and gone repos are found; a repo pushed to since its files were fetched is
    fetched and classified again. With `resweep`, every seed is searched again over the last 12 months as well.
    """
    started = now()
    since = started.strftime("%Y-%m-%dT%H:%M:%SZ")
    today = started.date()
    current = f"{today:%Y-%m}"
    ranges = [(today - dt.timedelta(days=days), today)]
    year_ago = f"{today.year - 1}-{today.month:02d}"

    def search(store: Store, gh: GitHub) -> Round:
        before = gh.requests
        searched = discover_ranges(store, gh, seeds, ranges, now(), done_since=since)
        if resweep:
            searched += discover(store, gh, seeds, year_ago, current, now(), done_since=since)
        record_baselines(store, gh, FIRST_MONTH, current, now())
        requests = gh.requests - before
        return Round(searched, f"{requests} requests" if requests else "")

    def refresh(store: Store, gh: GitHub) -> Round:
        before = gh.requests
        stats = light(store, gh, now(), since=since)
        requests = gh.requests - before
        return Round(stats.processed + stats.gone, _note(stats, requests) if requests else "")

    return _workers(search, [Stage("light", refresh)], _steps(tax, run, now))
