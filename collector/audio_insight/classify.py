# Part of audio-insight
#
# SPDX-FileCopyrightText: 2026 Jamie Bullock
# SPDX-License-Identifier: Zlib

import hashlib
import re
from collections.abc import Callable, Iterator
from dataclasses import dataclass

from pydantic import BaseModel

from .llm import NO_CLASS, Outcome, Verdict, combine, request_hash
from .store import Repo, Store

README_HEAD_CHARS = 800
TEXT_FIELDS = ("full_name", "name", "description", "topics", "readme_head", "readme", "build", "files")
PLUGIN_TYPE = "plugin"
LIBRARY_TYPE = "library"
FALLBACK_TYPE = "other-app"
NO_TIER_TYPES = frozenset({LIBRARY_TYPE, FALLBACK_TYPE})
TIER_ORDER = ("basic", "medium", "complex")
CLASSIFIER_RULE_ID = "llm"

_CODE_BLOCK = re.compile(r"```.*?```|~~~.*?~~~", re.DOTALL)
_HTML_COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)
_IMAGE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
_LINK = re.compile(r"\[([^\]]*)\]\([^)]*\)")
_TAG = re.compile(r"<[^>]+>")
_URL = re.compile(r"https?://\S+")
_MARKUP = re.compile(r"[#*_>|`=]+")
_SPACE = re.compile(r"\s+")
_CAMEL = re.compile(r"(?<=[a-z])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")

Runner = Callable[[list[tuple[str, dict]]], Iterator[Outcome]]


class Inputs(BaseModel):
    full_name: str
    description: str | None
    topics: list[str]
    readme: str | None
    build: dict[str, str | None]
    readme_bytes: int | None
    commits_by_90d: int | None
    commit_count: int | None
    template_source: str | None

    def digest(self) -> str:
        return hashlib.sha256(self.model_dump_json().encode()).hexdigest()


class Result(BaseModel):
    labels: list[dict]
    tier: str | None
    audio_evidence: list[str]
    substantive: bool | None


@dataclass(frozen=True)
class Rule:
    id: str
    fields: tuple[str, ...]
    pattern: re.Pattern | None
    topics: frozenset[str]

    def matches(self, texts: dict[str, str], topics: set[str]) -> bool:
        if self.topics & topics:
            return True
        if self.pattern is None:
            return False
        return any(self.pattern.search(texts[f]) for f in self.fields)


@dataclass(frozen=True)
class Group:
    """Include rules for the gate; exclude patterns blank out the text they match first."""
    name: str
    include: tuple[Rule, ...]
    exclude: tuple[re.Pattern, ...]

    def matching(self, texts: dict[str, str], topics: set[str]) -> list[str]:
        masked = {f: _mask(t, self.exclude) for f, t in texts.items()}
        return [r.id for r in self.include if r.matches(masked, topics)]


@dataclass(frozen=True)
class Classifier:
    model: str
    max_tokens: int
    readme_chars: int
    build_chars: int
    system: str
    runs: int = 1
    effort: str | None = None

    def request(self, inputs: Inputs) -> dict:
        build = "\n".join(f"--- {name}\n{(text or '')[:self.build_chars]}" for name, text in inputs.build.items())
        message = (f"<repository>\nname: {inputs.full_name}\ndescription: {inputs.description or ''}\n"
                   f"topics: {', '.join(inputs.topics)}\n<readme>\n{(inputs.readme or '')[:self.readme_chars]}\n"
                   f"</readme>\n<build_files>\n{build or '(none)'}\n</build_files>\n</repository>")
        params = {"model": self.model, "max_tokens": self.max_tokens, "system": self.system,
                  "messages": [{"role": "user", "content": message}]}
        if self.effort:
            params["output_config"] = {"effort": self.effort}
        return params


@dataclass(frozen=True)
class Taxonomy:
    version: int
    reject: tuple[Rule, ...]
    gate: Group
    types: tuple[str, ...]
    classes: tuple[str, ...]
    classifier: Classifier
    tiers: dict[str, str]
    merged: dict[str, tuple[str, ...]]
    near_miss: Rule
    commits_min: int | None
    readme_min: int | None


def _compile(pattern: str, case: bool) -> re.Pattern:
    return re.compile(pattern, 0 if case else re.IGNORECASE)


def _rule(spec: dict) -> Rule:
    case = spec.get("case", False)
    fields = tuple(spec.get("fields", ()))
    unknown = set(fields) - set(TEXT_FIELDS)
    if unknown:
        raise ValueError(f"rule {spec['id']}: unknown fields {sorted(unknown)}")
    pattern = _compile(spec["pattern"], case) if "pattern" in spec else None
    return Rule(spec["id"], fields, pattern, frozenset(spec.get("topics", ())))


def _group(name: str, spec: dict) -> Group:
    exclude = tuple(_compile(e, False) for e in spec.get("exclude", ()))
    return Group(name, tuple(_rule(r) for r in spec["include"]), exclude)


def load_taxonomy(rules: dict) -> Taxonomy:
    ids = [r["id"] for r in rules["reject"]] + [r["id"] for r in rules["gate"]["include"]]
    dupes = sorted({i for i in ids if ids.count(i) > 1})
    if dupes:
        raise ValueError(f"duplicate rule ids: {dupes}")
    tiers = {name: tier for tier, names in rules["tiers"].items() for name in names}
    merged = {name: tuple(labels) for name, labels in (rules.get("merged") or {}).items()}
    unknown = sorted({l for labels in merged.values() for l in labels} - {*rules["types"], *rules["classes"]})
    if unknown:
        raise ValueError(f"merged labels not in the taxonomy: {unknown}")
    substantive = rules.get("substantive") or {}
    return Taxonomy(
        version=rules["version"],
        reject=tuple(_rule(r) for r in rules["reject"]),
        gate=_group("gate", rules["gate"]),
        types=tuple(rules["types"]),
        classes=tuple(rules["classes"]),
        classifier=Classifier(**rules["classifier"]),
        tiers=tiers,
        merged=merged,
        near_miss=_rule({"id": "near-miss", **rules["near_miss"]}),
        commits_min=substantive.get("commits_by_90d_min"),
        readme_min=substantive.get("readme_bytes_min"),
    )


def _mask(text: str, patterns: tuple[re.Pattern, ...]) -> str:
    for p in patterns:
        text = p.sub(lambda m: " " * len(m.group()), text)
    return text


def readme_head(readme: str | None, limit: int = README_HEAD_CHARS) -> str:
    if not readme:
        return ""
    text = _HTML_COMMENT.sub(" ", _CODE_BLOCK.sub(" ", readme))
    text = _LINK.sub(r"\1", _IMAGE.sub(" ", text))
    text = _URL.sub(" ", _TAG.sub(" ", text))
    return _SPACE.sub(" ", _MARKUP.sub(" ", text)).strip()[:limit]


def split_name(name: str) -> str:
    return _SPACE.sub(" ", _CAMEL.sub(" ", re.sub(r"[-_.]+", " ", name))).strip()


def texts_of(inputs: Inputs) -> dict[str, str]:
    files = sorted(inputs.build)
    return {
        "full_name": inputs.full_name,
        "name": split_name(inputs.full_name.split("/", 1)[1]),
        "description": inputs.description or "",
        "topics": " | ".join(inputs.topics),
        "readme_head": readme_head(inputs.readme),
        "readme": inputs.readme or "",
        "build": "\n".join(inputs.build[f] or "" for f in files),
        "files": "\n".join(files),
    }


def is_substantive(inputs: Inputs, commits_min: int | None, readme_min: int | None) -> bool | None:
    if commits_min is None or readme_min is None or inputs.commits_by_90d is None:
        return None
    if inputs.template_source and (inputs.commit_count or 0) <= 1:
        return False
    return inputs.commits_by_90d >= commits_min and (inputs.readme_bytes or 0) >= readme_min


def gate(inputs: Inputs, tax: Taxonomy) -> list[str]:
    """Ids of the reject rules that match, else of the gate rules that match; empty when the gate fails."""
    texts = texts_of(inputs)
    topics = {t.lower() for t in inputs.topics}
    rejected = [r.id for r in tax.reject if r.matches(texts, topics)]
    return rejected or tax.gate.matching(texts, topics)


def passes(evidence: list[str]) -> bool:
    return bool(evidence) and not evidence[0].startswith("x-")


def labels_of(verdict: Verdict) -> list[dict]:
    """One label per type; the main class goes on the plugin type, else the library type, else the first type."""
    if verdict.audio != "y":
        return []
    types = list(dict.fromkeys(verdict.types)) or [FALLBACK_TYPE]
    main_class = None if verdict.main_class in NO_CLASS else verdict.main_class
    carrier = next((t for t in (PLUGIN_TYPE, LIBRARY_TYPE) if t in types), types[0])
    return [{"type": t, "class": main_class if t == carrier else None, "rule_id": CLASSIFIER_RULE_ID} for t in types]


def classify(inputs: Inputs, tax: Taxonomy, verdict: Verdict | None) -> Result:
    """Labels for a repo from the gate and, when it passes, the classifier's verdict."""
    evidence = gate(inputs, tax)
    substantive = is_substantive(inputs, tax.commits_min, tax.readme_min)
    if not passes(evidence) or verdict is None:
        return Result(labels=[], tier=None, audio_evidence=evidence, substantive=substantive)
    labels = labels_of(verdict)
    return Result(labels=labels, tier=tier_of(labels, tax), audio_evidence=evidence, substantive=substantive)


def tier_of(labels: list[dict], tax: Taxonomy) -> str | None:
    tiers = set()
    for label in labels:
        if label["type"] in NO_TIER_TYPES:
            continue
        key = label["class"] if label["type"] == PLUGIN_TYPE else label["type"]
        if key in tax.tiers:
            tiers.add(tax.tiers[key])
    return max(tiers, key=TIER_ORDER.index, default=None)


def inputs_for(store: Store, repo: Repo) -> Inputs:
    return Inputs(
        full_name=repo.full_name,
        description=repo.description,
        topics=repo.topics,
        readme=store.blob_text(repo.id, repo.readme_path) if repo.readme_path else None,
        build={p: store.blob_text(repo.id, p) for p in repo.build_files},
        readme_bytes=repo.readme_bytes,
        commits_by_90d=repo.commits_by_90d,
        commit_count=repo.commit_count,
        template_source=repo.template_source,
    )


class Tally(BaseModel):
    classified: int = 0
    unchanged: int = 0
    sent: int = 0
    waiting: int = 0
    failed: list[str] = []
    input_tokens: int = 0
    output_tokens: int = 0


@dataclass
class _Pending:
    inputs: Inputs
    digest: str
    params: dict
    key: str
    runs: list[Verdict]


def classify_store(
    store: Store, tax: Taxonomy, run: Runner | None, limit: int | None = None, where: str = "1"
) -> Tally:
    """Classify repos whose files are fetched, skipping those already done with the same rules and inputs.

    A repo that passes the gate is sent to the classifier `runs` times and labelled from the majority answer. Its
    answers are kept while its request is unchanged, so a new rules version sends only the requests that differ, and
    a repo with fewer answers than `runs` is sent only the missing ones. Without `run`, repos that need answers wait.
    Each answer is saved as it arrives, so a stopped run loses none. A database rebuilt from an export has no README or
    build file text; those repos wait until their files are fetched again.
    """
    tally = Tally()
    pending: dict[str, _Pending] = {}
    complete: list[tuple[str, Inputs, str, list[Verdict], str | None]] = []
    for repo in store.select(f"gone_at IS NULL AND blobs_at IS NOT NULL AND ({where})"):
        if not all(store.has_blob(repo.id, path) for path in [*filter(None, [repo.readme_path]), *repo.build_files]):
            continue
        inputs = inputs_for(store, repo)
        digest = inputs.digest()
        params = tax.classifier.request(inputs) if passes(gate(inputs, tax)) else None
        key = request_hash(params) if params else None
        runs = [Verdict(**v) for v in repo.llm_runs or []] if key and repo.llm_hash == key else []
        answered = params is None or len(runs) >= tax.classifier.runs
        if repo.rules_version == tax.version and repo.inputs_hash == digest and repo.llm_hash == key and answered:
            tally.unchanged += 1
        elif answered:
            complete.append((repo.id, inputs, digest, runs[:tax.classifier.runs], key))
        else:
            pending[repo.id] = _Pending(inputs, digest, params, key, runs)
    with store.transaction():
        for repo_id, inputs, digest, runs, key in complete:
            _save(store, tax, repo_id, inputs, digest, runs, key)
    tally.classified += len(complete)
    to_send = dict(list(pending.items())[:limit])
    tally.waiting = len(pending) - (len(to_send) if run else 0)
    if not run or not to_send:
        return tally
    requests = [(repo_id, p.params) for repo_id, p in to_send.items() for _ in range(tax.classifier.runs - len(p.runs))]
    for outcome in run(requests):
        tally.sent += 1
        tally.input_tokens += outcome.input_tokens
        tally.output_tokens += outcome.output_tokens
        if outcome.verdict is None:
            tally.failed.append(f"{outcome.repo_id}: {outcome.error or outcome.stop_reason}")
            continue
        p = to_send[outcome.repo_id]
        p.runs.append(outcome.verdict)
        _save(store, tax, outcome.repo_id, p.inputs, p.digest, p.runs, p.key)
        if len(p.runs) == tax.classifier.runs:
            tally.classified += 1
    return tally


def _save(store: Store, tax: Taxonomy, repo_id: str, inputs: Inputs, digest: str, runs: list[Verdict],
          key: str | None) -> None:
    verdict = combine(runs) if runs else None
    result = classify(inputs, tax, verdict)
    store.update(repo_id, **result.model_dump(), rules_version=tax.version, inputs_hash=digest, llm_hash=key,
                 llm_model=tax.classifier.model if runs else None,
                 llm_verdict=verdict.model_dump() if verdict else None,
                 llm_runs=[r.model_dump() for r in runs] if runs else None)
