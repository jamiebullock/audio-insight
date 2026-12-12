# Part of audio-insight
#
# SPDX-FileCopyrightText: 2026 Jamie Bullock
# SPDX-License-Identifier: Zlib

import csv
import json
import os
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ValidationError

from .classify import FALLBACK_TYPE, PLUGIN_TYPE, Taxonomy
from .sample import LABEL_COLUMNS
from .store import Store

PAGE = Path(__file__).with_name("label.html")
README_CHARS = 6000
BUILD_FILE_CHARS = 1500
NOTE_KEYWORDS = ("spam", "template", "tutorial", "coursework", "empty", "fork", "not-music", "unsure:", "other:")
OTHER_CLASS = "other"


class Vocabulary(BaseModel):
    types: list[str]
    classes: list[str]


class Label(BaseModel):
    html_url: str
    audio: Literal["", "y", "n", "?"] = ""
    types: list[str] = []
    classes: list[str] = []
    notes: str = ""


class Context(BaseModel):
    """What the labeller sees of a repo: its own content, never the classifier's output."""
    full_name: str
    html_url: str
    description: str | None
    topics: list[str]
    language: str | None
    commit_count: int | None
    template_source: str | None
    readme: str | None
    build: dict[str, str | None]


def vocabulary(tax: Taxonomy) -> Vocabulary:
    """The taxonomy's names, plus a labelling-only class for plugins that none of the taxonomy's classes fit."""
    return Vocabulary(types=[g.name for g in tax.types] + [FALLBACK_TYPE],
                      classes=[g.name for g in tax.classes] + [OTHER_CLASS])


def problems(label: Label, vocab: Vocabulary) -> list[str]:
    found = [f"unknown type {t}" for t in label.types if t not in vocab.types]
    found += [f"unknown class {c}" for c in label.classes if c not in vocab.classes]
    if label.audio == "":
        found.append("audio is not set")
    if label.audio == "n" and (label.types or label.classes):
        found.append("a repo that is not audio software has no types or classes")
    if label.audio == "y" and not label.types:
        found.append("audio software needs at least one type")
    if label.audio == "y" and PLUGIN_TYPE in label.types and not label.classes:
        found.append(f"a plugin needs at least one class ({OTHER_CLASS} if none fits)")
    return found


def _split(cell: str) -> list[str]:
    return [part for part in (p.strip() for p in cell.split(";")) if part]


def read_sheet(path: Path) -> list[Label]:
    with path.open(newline="") as f:
        return [Label(html_url=row["html_url"], audio=row["audio"], types=_split(row["types"]),
                      classes=_split(row["classes"]), notes=row["notes"]) for row in csv.DictReader(f)]


def write_sheet(path: Path, labels: list[Label]) -> None:
    partial = path.with_name(path.name + ".partial")
    with partial.open("w", newline="") as f:
        out = csv.writer(f)
        out.writerow(LABEL_COLUMNS)
        out.writerows([l.html_url, l.audio, ";".join(l.types), ";".join(l.classes), l.notes] for l in labels)
    os.replace(partial, path)


def context(store: Store, html_url: str) -> Context:
    repo = store.select("html_url = ?", (html_url,))[0]
    readme = store.blob_text(repo.id, repo.readme_path) if repo.readme_path else None
    build = {p: (text[:BUILD_FILE_CHARS] if text else text)
             for p in repo.build_files for text in [store.blob_text(repo.id, p)]}
    return Context(full_name=repo.full_name, html_url=repo.html_url, description=repo.description,
                   topics=repo.topics, language=repo.language, commit_count=repo.commit_count,
                   template_source=repo.template_source, readme=readme[:README_CHARS] if readme else readme,
                   build=build)


class Session:
    """The label sheet being edited, saved to disk after every change."""

    def __init__(self, store: Store, sheet: Path, vocab: Vocabulary):
        self.sheet = sheet
        self.vocab = vocab
        self.labels = read_sheet(sheet)
        self.contexts = [context(store, label.html_url) for label in self.labels]
        self._lock = threading.Lock()

    def items(self) -> dict:
        return {"vocabulary": self.vocab.model_dump(), "note_keywords": list(NOTE_KEYWORDS),
                "items": [{"label": l.model_dump(), "context": c.model_dump()}
                          for l, c in zip(self.labels, self.contexts)]}

    def save(self, label: Label) -> list[str]:
        label = label.model_copy(update={"notes": " ".join(label.notes.split()),
                                         "types": [t for t in self.vocab.types if t in label.types],
                                         "classes": [c for c in self.vocab.classes if c in label.classes]})
        found = problems(label, self.vocab)
        if found:
            return found
        with self._lock:
            index = next((i for i, l in enumerate(self.labels) if l.html_url == label.html_url), None)
            if index is None:
                return [f"{label.html_url} is not in the sheet"]
            self.labels[index] = label
            write_sheet(self.sheet, self.labels)
        return []


def make_server(session: Session, host: str = "127.0.0.1", port: int = 8000) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        def _send(self, status: HTTPStatus, body: bytes, content_type: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, status: HTTPStatus, data: object) -> None:
            self._send(status, json.dumps(data).encode(), "application/json")

        def do_GET(self) -> None:
            if self.path == "/":
                self._send(HTTPStatus.OK, PAGE.read_bytes(), "text/html; charset=utf-8")
            elif self.path == "/api/items":
                self._json(HTTPStatus.OK, session.items())
            else:
                self._json(HTTPStatus.NOT_FOUND, {"problems": ["not found"]})

        def do_POST(self) -> None:
            if self.path != "/api/label":
                self._json(HTTPStatus.NOT_FOUND, {"problems": ["not found"]})
                return
            try:
                label = Label.model_validate_json(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            except ValidationError as e:
                self._json(HTTPStatus.BAD_REQUEST, {"problems": [err["msg"] for err in e.errors()]})
                return
            found = session.save(label)
            self._json(HTTPStatus.BAD_REQUEST if found else HTTPStatus.OK, {"problems": found})

        def log_message(self, format: str, *args: object) -> None:
            pass

    return ThreadingHTTPServer((host, port), Handler)
