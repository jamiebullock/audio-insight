# Part of audio-insight
#
# SPDX-FileCopyrightText: 2026 Jamie Bullock
# SPDX-License-Identifier: Zlib

import argparse
import datetime as dt
import os
import sys
from pathlib import Path

from . import daylog
from .github import GitHub
from .rules import DEFAULT_RULES, load_rules


def cmd_daylog(args: argparse.Namespace) -> int:
    token = os.environ.get("GH_TOKEN")
    if not token:
        print("GH_TOKEN is not set", file=sys.stderr)
        return 2
    now = dt.datetime.now(dt.UTC)
    day = args.date or now.date()
    path = daylog.run(GitHub(token), load_rules(args.rules), args.out, day, now)
    if path is None:
        print(f"{daylog.log_path(args.out, day)} already exists; nothing to do")
    else:
        print(f"wrote {path}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="collector")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("daylog", help="log repos created in the previous two UTC days")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--date", type=dt.date.fromisoformat, help="run date (UTC); default today")
    p.add_argument("--rules", type=Path, default=DEFAULT_RULES)
    p.set_defaults(func=cmd_daylog)
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
