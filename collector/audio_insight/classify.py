# Part of audio-insight
#
# SPDX-FileCopyrightText: 2026 Jamie Bullock
# SPDX-License-Identifier: Zlib

import hashlib
import re
from dataclasses import dataclass

from pydantic import BaseModel

from .store import Repo, Store

README_HEAD_CHARS = 800
TEXT_FIELDS = ("full_name", "name", "description", "topics", "readme_head", "readme", "build", "files")
PLUGIN_TYPE = "plugin"
LIBRARY_TYPE = "library"
FALLBACK_TYPE = "other-app"
NO_TIER_TYPES = frozenset({LIBRARY_TYPE, FALLBACK_TYPE})
TIER_ORDER = ("basic", "medium", "complex")

_CODE_BLOCK = re.compile(r"```.*?```|~~~.*?~~~", re.DOTALL)
_HTML_COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)
_IMAGE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
_LINK = re.compile(r"\[([^\]]*)\]\([^)]*\)")
_TAG = re.compile(r"<[^>]+>")
_URL = re.compile(r"https?://\S+")
_MARKUP = re.compile(r"[#*_>|`=]+")
_SPACE = re.compile(r"\s+")
_CAMEL = re.compile(r"(?<=[a-z])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")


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
    fallback: bool = False

    def matches(self, texts: dict[str, str], topics: set[str]) -> bool:
        if self.topics & topics:
            return True
        if self.pattern is None:
            return False
        return any(self.pattern.search(texts[f]) for f in self.fields)


@dataclass(frozen=True)
class Group:
    """Include rules for one gate, type or class; exclude patterns blank out the text they match first."""
    name: str
    include: tuple[Rule, ...]
    exclude: tuple[re.Pattern, ...]

    def matching(self, texts: dict[str, str], topics: set[str], *, fallback: bool = False) -> list[str]:
        masked = {f: _mask(t, self.exclude) for f, t in texts.items()}
        return [r.id for r in self.include if r.fallback == fallback and r.matches(masked, topics)]


@dataclass(frozen=True)
class Taxonomy:
    version: int
    reject: tuple[Rule, ...]
    gate: Group
    types: tuple[Group, ...]
    classes: tuple[Group, ...]
    tiers: dict[str, str]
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
    return Rule(spec["id"], fields, pattern, frozenset(spec.get("topics", ())),
                spec.get("fallback", False))


def _group(name: str, spec: dict) -> Group:
    exclude = tuple(_compile(e, False) for e in spec.get("exclude", ()))
    return Group(name, tuple(_rule(r) for r in spec["include"]), exclude)


def load_taxonomy(rules: dict) -> Taxonomy:
    ids = [r["id"] for r in rules["reject"]]
    ids += [r["id"] for r in rules["gate"]["include"]]
    ids += [r["id"] for section in ("types", "classes") for g in rules[section].values() for r in g["include"]]
    dupes = sorted({i for i in ids if ids.count(i) > 1})
    if dupes:
        raise ValueError(f"duplicate rule ids: {dupes}")
    tiers = {name: tier for tier, names in rules["tiers"].items() for name in names}
    substantive = rules.get("substantive") or {}
    return Taxonomy(
        version=rules["version"],
        reject=tuple(_rule(r) for r in rules["reject"]),
        gate=_group("gate", rules["gate"]),
        types=tuple(_group(n, g) for n, g in rules["types"].items()),
        classes=tuple(_group(n, g) for n, g in rules["classes"].items()),
        tiers=tiers,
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


def classify(inputs: Inputs, tax: Taxonomy) -> Result:
    texts = texts_of(inputs)
    topics = {t.lower() for t in inputs.topics}
    substantive = is_substantive(inputs, tax.commits_min, tax.readme_min)
    rejected = [r.id for r in tax.reject if r.matches(texts, topics)]
    if rejected:
        return Result(labels=[], tier=None, audio_evidence=rejected, substantive=substantive)
    evidence = tax.gate.matching(texts, topics)
    if not evidence:
        return Result(labels=[], tier=None, audio_evidence=[], substantive=substantive)

    types = {g.name: ids for g in tax.types if (ids := g.matching(texts, topics))}
    classes = {g.name: ids for g in tax.classes if (ids := g.matching(texts, topics))}
    if not classes:
        classes = {g.name: ids for g in tax.classes if (ids := g.matching(texts, topics, fallback=True))}
    class_type = next((t for t in (PLUGIN_TYPE, LIBRARY_TYPE) if t in types), FALLBACK_TYPE)
    labels = [{"type": name, "class": None, "rule_id": ids[0]}
              for name, ids in types.items() if not (classes and name == class_type)]
    for name, ids in classes.items():
        rule_id = f"{types[PLUGIN_TYPE][0]}+{ids[0]}" if class_type == PLUGIN_TYPE else ids[0]
        labels.append({"type": class_type, "class": name, "rule_id": rule_id})
    if not labels:
        labels.append({"type": FALLBACK_TYPE, "class": None, "rule_id": "fallback"})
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


def classify_store(store: Store, tax: Taxonomy) -> tuple[int, int]:
    """Classify repos whose files are fetched, skipping those already done with the same rules and inputs.

    A database rebuilt from an export has no README text; those repos wait until their files are fetched again.
    """
    done = skipped = 0
    with store.transaction():
        for repo in store.select("gone_at IS NULL AND blobs_at IS NOT NULL"):
            if repo.readme_path and not store.has_blob(repo.id, repo.readme_path):
                continue
            inputs = inputs_for(store, repo)
            digest = inputs.digest()
            if repo.rules_version == tax.version and repo.inputs_hash == digest:
                skipped += 1
                continue
            result = classify(inputs, tax)
            store.update(repo.id, **result.model_dump(), rules_version=tax.version, inputs_hash=digest)
            done += 1
    return done, skipped
