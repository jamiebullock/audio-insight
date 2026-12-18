# Part of audio-insight
#
# SPDX-FileCopyrightText: 2026 Jamie Bullock
# SPDX-License-Identifier: Zlib

import argparse
import datetime as dt
import json
import os
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path

import anthropic

from . import daylog, enrich, ossinsight
from .collect import Worker, backfill_workers, incremental_workers, run_workers
from .classify import Runner, Taxonomy, classify_store, load_taxonomy
from .sample import draw_sample, read_urls, write_sample
from .discover import discover
from .label import Session, make_server, read_sheet, vocabulary
from .github import GitHub
from .llm import Reference, Schema, Verdict, run_messages
from .precision import label_order, precision, report, score
from .reference import DEFAULT_REVIEWER, load_reviewer, reference_sheet
from .rules import DEFAULT_RULES, load_rules
from .store import Store, rebuild

STAGES = {"heavy": enrich.heavy, "blobs": enrich.blobs, "forks": enrich.forks, "stars": enrich.stars}
_LOG_LOCK = threading.Lock()


def _github() -> GitHub:
    token = os.environ.get("GH_TOKEN")
    if not token:
        sys.exit("GH_TOKEN is not set")
    return GitHub(token)


def _now() -> dt.datetime:
    return dt.datetime.now(dt.UTC).replace(microsecond=0)


def cmd_daylog(args: argparse.Namespace) -> int:
    now = _now()
    day = args.date or now.date()
    path = daylog.run(_github(), load_rules(args.rules), args.out, day, now)
    if path is None:
        print(f"{daylog.log_path(args.out, day)} already exists; nothing to do")
    else:
        print(f"wrote {path}")
    return 0


def _report(name: str, gh: GitHub, started: float, detail: str = "") -> None:
    calls = ", ".join(f"{k} {v}" for k, v in sorted(gh.calls.items())) or "none"
    print(f"{name}: {detail}{'; ' if detail else ''}requests {calls}; {time.monotonic() - started:.0f} s", flush=True)


def _discover(args: argparse.Namespace, store: Store, gh: GitHub) -> None:
    started = time.monotonic()
    discover(store, gh, load_rules(args.rules)["seeds"], args.first, args.last, _now())
    _report("discover", gh, started)


def _enrich(args: argparse.Namespace, store: Store, gh: GitHub) -> None:
    for name in args.stages:
        before = gh.calls.copy()
        started = time.monotonic()
        stats = STAGES[name](store, gh, _now())
        used = gh.calls - before
        print(f"{name}: processed {stats.processed}, gone {stats.gone}, splits {stats.splits}, "
              f"failed {len(stats.failed)}, errors {len(stats.errors)}; requests {used.total()}; "
              f"{time.monotonic() - started:.0f} s", flush=True)
        for line in stats.errors[:20]:
            print(f"  {line}")


def cmd_discover(args: argparse.Namespace) -> int:
    _discover(args, Store(args.db), _github())
    return 0


def cmd_enrich(args: argparse.Namespace) -> int:
    _enrich(args, Store(args.db), _github())
    return 0


def _log(line: str) -> None:
    with _LOG_LOCK:
        print(f"{_now():%Y-%m-%d %H:%M:%S} {line}", flush=True)


def _collect(args: argparse.Namespace, label: str,
             make: Callable[[dict, Taxonomy, Runner], list[Worker]]) -> int:
    run = _runner(args.workers)
    if run is None:
        sys.exit("ANTHROPIC_API_KEY is not set: new repos that pass the gate need the classifier")
    _github()
    rules = load_rules(args.rules)
    started = time.monotonic()
    outcome = run_workers(make(rules, load_taxonomy(rules), run), lambda: Store(args.db), _github, _log)
    _log(f"{label}: " + ", ".join(f"{k} {v}" for k, v in outcome.items())
         + f"; {(time.monotonic() - started) / 3600:.1f} h")
    return 0 if all(v == "done" for v in outcome.values()) else 1


def cmd_backfill(args: argparse.Namespace) -> int:
    return _collect(args, f"backfill {args.first} to {args.last}",
                    lambda rules, tax, run: backfill_workers(rules["seeds"], args.first, args.last, tax, run, _now))


def cmd_incremental(args: argparse.Namespace) -> int:
    return _collect(args, "incremental" + (" with resweep" if args.resweep else ""),
                    lambda rules, tax, run: incremental_workers(rules["seeds"], tax, run, _now, days=args.days,
                                                                resweep=args.resweep))


def _runner(workers: int, schema: Schema = Verdict) -> Runner | None:
    if not os.environ.get("ANTHROPIC_API_KEY"):
        return None
    client = anthropic.Anthropic(max_retries=6)
    return lambda requests: run_messages(client, requests, workers, schema)


def cmd_classify(args: argparse.Namespace) -> int:
    tax = load_taxonomy(load_rules(args.rules))
    run = _runner(args.workers)
    tally = classify_store(Store(args.db), tax, run, args.limit)
    print(f"classified {tally.classified} repos with rules version {tax.version} ({tally.sent} requests to "
          f"{tax.classifier.model}, {tally.input_tokens} input and {tally.output_tokens} output tokens); "
          f"{tally.unchanged} unchanged; {tally.waiting} waiting for the classifier")
    for failure in tally.failed:
        print(f"no verdict: {failure}")
    if tally.waiting and run is None:
        print("ANTHROPIC_API_KEY is not set: repos that pass the gate wait for the classifier")
    return 1 if tally.failed else 0


def cmd_sample(args: argparse.Namespace) -> int:
    exclude = set().union(*(read_urls(p) for p in args.exclude))
    drawn = draw_sample(Store(args.db), load_taxonomy(load_rules(args.rules)), args.seed, exclude)
    write_sample(drawn, args.seed, args.out, args.predictions)
    print(f"drew {len(drawn)} repos; label sheet {args.out}, predictions {args.predictions}")
    return 0


def cmd_label(args: argparse.Namespace) -> int:
    session = Session(Store(args.db), args.sheet, vocabulary(load_taxonomy(load_rules(args.rules))))
    server = make_server(session, port=args.port)
    print(f"labelling {len(session.labels)} repos in {args.sheet}: http://127.0.0.1:{server.server_port}/", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


def cmd_precision(args: argparse.Namespace) -> int:
    tax = load_taxonomy(load_rules(args.rules))
    labels = read_sheet(args.sheet)
    scored, unclassified = score(Store(args.db), tax, labels)
    print(f"rules version {tax.version}; {len(scored)} labelled repos; {len(unclassified)} not yet classified "
          "with these rules")
    table = precision(scored, label_order(tax))
    print(f"{'label':<20}{'n':>5}{'correct':>9}{'precision':>11}  95% interval")
    for p in table:
        share = f"{p.correct / p.n:.1%}" if p.n else "-"
        print(f"{p.label:<20}{p.n:>5}{p.correct:>9}{share:>11}  {p.low:.1%} to {p.high:.1%}")
    if args.rows:
        for s in scored:
            extra, missing = s.predicted - s.labelled, s.labelled - s.predicted
            if extra or missing:
                print(f"{s.html_url}  predicted only: {', '.join(sorted(extra)) or '-'}; "
                      f"labelled only: {', '.join(sorted(missing)) or '-'}; notes: {s.notes or '-'}")
    if args.out:
        if unclassified:
            print(f"not writing {args.out}: classify every labelled repo with rules version {tax.version} first")
            return 1
        unsure = sum(label.audio == "?" for label in labels)
        args.out.write_text(json.dumps(report(table, tax, args.sheet.name, len(scored), unsure), indent=2) + "\n")
        print(f"wrote {args.out}")
    return 0


def cmd_reference(args: argparse.Namespace) -> int:
    run = _runner(args.workers, Reference)
    if run is None:
        print("ANTHROPIC_API_KEY is not set")
        return 1
    reviewer = load_reviewer(args.reviewer)
    urls = [label.html_url for label in read_sheet(args.sheet)]
    done = read_sheet(args.out) if args.out.exists() else []
    tally = reference_sheet(Store(args.db), reviewer, urls, args.out, done, run)
    print(f"labelled {tally.labelled} repos with {reviewer.model}, kept {tally.kept} already labelled "
          f"({tally.input_tokens} input and {tally.output_tokens} output tokens)")
    for failure in tally.failed:
        print(f"no labels: {failure}")
    return 1 if tally.failed else 0


def cmd_ossinsight(args: argparse.Namespace) -> int:
    store = Store(args.db)
    started = time.monotonic()
    ossinsight.scan(store, args.data, args.first, args.last, load_rules(args.rules), args.workers, _log)
    if not os.environ.get("GH_TOKEN"):
        _log("GH_TOKEN is not set: candidates wait for the lookup by legacy id")
        return 0
    gh = _github()
    checked, unclear = ossinsight.check(store, gh, _now())
    _log(f"checked {checked} repos by legacy id ({gh.requests} GraphQL requests), {unclear} left unchecked after "
         f"errors; {time.monotonic() - started:.0f} s")
    table = ossinsight.cohorts(store, args.first, args.last)
    print(f"{'':<9}{'gated on name':^37}{'gated on name, description and topics':^54}")
    print(f"{'month':<9}{'n':>7}{'by id':>7}{'gone':>6}  95% interval    {'n':>7}{'gone':>6}  95% interval    "
          f"{'present':>8}{'found':>7}{'found gone':>11}")
    for c in table:
        print(f"{c.month:<9}{c.name_gated:>7}{c.by_id:>7}{c.name_gone:>6}  {c.name_low:5.1%} to {c.name_high:5.1%}  "
              f"{c.gated:>7}{c.gone:>6}  {c.gone_low:5.1%} to {c.gone_high:5.1%}  {c.present:>8}{c.found:>7}"
              f"{c.found_gone:>11}")
    if args.out:
        args.out.write_text(json.dumps([c.model_dump() for c in table], indent=1) + "\n")
        _log(f"wrote {args.out}")
    return 1 if unclear else 0


def cmd_import_daylog(args: argparse.Namespace) -> int:
    files, added = daylog.import_logs(Store(args.db), args.dir)
    print(f"imported {files} files; {added} new repos")
    return 0


def cmd_export(args: argparse.Namespace) -> int:
    print(f"exported {Store(args.db).export(args.out)} repos to {args.out}")
    return 0


def cmd_rebuild_db(args: argparse.Namespace) -> int:
    print(f"rebuilt {args.db} with {rebuild(args.export, args.db)} repos")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="collector")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("daylog", help="log repos created in the previous two UTC days")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--date", type=dt.date.fromisoformat, help="run date (UTC); default today")
    p.add_argument("--rules", type=Path, default=DEFAULT_RULES)
    p.set_defaults(func=cmd_daylog)

    def months(p: argparse.ArgumentParser) -> None:
        p.add_argument("--from", dest="first", required=True, help="first creation month, YYYY-MM")
        p.add_argument("--to", dest="last", required=True, help="last creation month, YYYY-MM")
        p.add_argument("--rules", type=Path, default=DEFAULT_RULES)

    def stages(p: argparse.ArgumentParser) -> None:
        p.add_argument("--stage", dest="stages", action="append", choices=list(STAGES),
                       help="run only this stage (repeatable); default all, in order heavy, blobs, forks, stars")

    p = sub.add_parser("discover", help="search every seed over a range of creation months")
    p.add_argument("--db", type=Path, required=True)
    months(p)
    p.set_defaults(func=cmd_discover)

    p = sub.add_parser("enrich", help="fetch metadata, files, forks and star history for discovered repos")
    p.add_argument("--db", type=Path, required=True)
    stages(p)
    p.set_defaults(func=cmd_enrich)

    p = sub.add_parser("backfill", help="discover, fetch and classify a range of creation months, then fetch forks "
                                        "and star history for repos in the dataset; search, GraphQL, the classifier "
                                        "and star history run at once (needs GH_TOKEN and ANTHROPIC_API_KEY)")
    p.add_argument("--db", type=Path, required=True)
    months(p)
    p.add_argument("--workers", type=int, default=12, help="requests to the classifier model at once")
    p.set_defaults(func=cmd_backfill)

    p = sub.add_parser("incremental", help="discover repos created in the last days, refresh every known repo, fetch "
                                           "and classify new and changed repos, then fetch forks and star history "
                                           "for repos in the dataset (needs GH_TOKEN and ANTHROPIC_API_KEY)")
    p.add_argument("--db", type=Path, required=True)
    p.add_argument("--days", type=int, default=14, help="creation days searched, ending today")
    p.add_argument("--resweep", action="store_true", help="also search every seed again over the last 12 months")
    p.add_argument("--workers", type=int, default=12, help="requests to the classifier model at once")
    p.add_argument("--rules", type=Path, default=DEFAULT_RULES)
    p.set_defaults(func=cmd_incremental)

    p = sub.add_parser("classify", help="label repos whose files are fetched: the gate rules, then the classifier "
                                        "model for repos that pass (needs ANTHROPIC_API_KEY)")
    p.add_argument("--db", type=Path, required=True)
    p.add_argument("--rules", type=Path, default=DEFAULT_RULES)
    p.add_argument("--limit", type=int, help="send at most this many repos to the classifier model")
    p.add_argument("--workers", type=int, default=8, help="requests to the classifier model at once")
    p.set_defaults(func=cmd_classify)

    p = sub.add_parser("sample", help="draw a labelling sample, with predictions in a separate file")
    p.add_argument("--db", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True, help="label sheet CSV")
    p.add_argument("--predictions", type=Path, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--exclude", type=Path, action="append", default=[], help="label sheet whose repos are left out")
    p.add_argument("--rules", type=Path, default=DEFAULT_RULES)
    p.set_defaults(func=cmd_sample)

    p = sub.add_parser("label", help="serve a local page for labelling a sample sheet, saving each label to it")
    p.add_argument("--db", type=Path, required=True)
    p.add_argument("--sheet", type=Path, required=True, help="label sheet CSV, updated in place")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--rules", type=Path, default=DEFAULT_RULES)
    p.set_defaults(func=cmd_label)

    p = sub.add_parser("precision", help="report precision per label of the stored labels on a labelled sample")
    p.add_argument("--db", type=Path, required=True)
    p.add_argument("--sheet", type=Path, required=True, help="labelled sample CSV")
    p.add_argument("--rows", action="store_true", help="also list every repo where predictions and labels differ")
    p.add_argument("--out", type=Path, help="also write the table as JSON for the site")
    p.add_argument("--rules", type=Path, default=DEFAULT_RULES)
    p.set_defaults(func=cmd_precision)

    p = sub.add_parser("reference", help="label a sample sheet's repos with the reviewer model, for checking the "
                                         "classifier (needs ANTHROPIC_API_KEY)")
    p.add_argument("--db", type=Path, required=True)
    p.add_argument("--sheet", type=Path, required=True, help="sample sheet whose repos are labelled")
    p.add_argument("--out", type=Path, required=True, help="label sheet CSV written; rows already in it are kept")
    p.add_argument("--reviewer", type=Path, default=DEFAULT_REVIEWER)
    p.add_argument("--workers", type=int, default=4, help="requests to the reviewer model at once")
    p.set_defaults(func=cmd_reference)

    p = sub.add_parser("ossinsight", help="estimate deleted repos per creation month from the OSSInsight repos "
                                          "release: gate on name, description and topics, then look each up by "
                                          "legacy id (the lookup needs GH_TOKEN)")
    p.add_argument("--db", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True, help="directory holding github_repos/ and github_repo_topics/")
    p.add_argument("--from", dest="first", default=ossinsight.FIRST_MONTH, help="first creation month, YYYY-MM")
    p.add_argument("--to", dest="last", default=ossinsight.LAST_MONTH, help="last creation month, YYYY-MM")
    p.add_argument("--workers", type=int, default=6, help="files scanned at once")
    p.add_argument("--out", type=Path, help="also write the table per creation month as JSON")
    p.add_argument("--rules", type=Path, default=DEFAULT_RULES)
    p.set_defaults(func=cmd_ossinsight)

    p = sub.add_parser("import-daylog", help="read a discovery-log checkout into the database")
    p.add_argument("--db", type=Path, required=True)
    p.add_argument("--dir", type=Path, required=True)
    p.set_defaults(func=cmd_import_daylog)

    p = sub.add_parser("export", help="write every repo as gzipped JSON lines")
    p.add_argument("--db", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.set_defaults(func=cmd_export)

    p = sub.add_parser("rebuild-db", help="create a database from an export")
    p.add_argument("--export", type=Path, required=True)
    p.add_argument("--db", type=Path, required=True)
    p.set_defaults(func=cmd_rebuild_db)

    args = parser.parse_args(argv)
    if getattr(args, "stages", "unset") is None:
        args.stages = list(STAGES)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
