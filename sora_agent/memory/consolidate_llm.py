"""LLM-driven consolidation of a day's transcript into long-term memory.

The dream feeds a day's redacted daily transcript to the configured model and
expects a strict JSON document with memories, typed entities, and typed
relations.  A deterministic heuristic fallback covers offline/mock setups.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from typing import Any, Protocol

from ..providers import Message
from .config import MemoryConfig
from .entities import ENTITY_TYPES, clean_entity_name, valid_entity_name

MEMORY_KINDS = ("fact", "preference", "decision", "task", "event")
ALLOWED_MEMORY_KINDS = (*MEMORY_KINDS, "note")
SUGGESTED_RELATION_TYPES = (
    "studies_at",
    "considering",
    "located_in",
    "prefers",
    "uses",
    "works_on",
    "owns",
    "attended",
    "deadline",
    "related_to",
)
_RELATION_TYPE_RE = re.compile(r"^[a-z][a-z0-9_]{1,39}$")
_WORD_RE = re.compile(r"[A-Za-z0-9\u0080-\uffff']+")
_PLACEHOLDER_RE = re.compile(
    r"\[(?:profile(?: details withheld)?|secret)\]", re.IGNORECASE
)
_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)

_ACK_PHRASES = frozenset(
    {
        "hi",
        "hi there",
        "hello",
        "hello there",
        "hey",
        "ok",
        "okay",
        "k",
        "thanks",
        "thank you",
        "thx",
        "ty",
        "yes",
        "yeah",
        "yep",
        "yup",
        "no",
        "nope",
        "nah",
        "sure",
        "cool",
        "nice",
        "great",
        "good",
        "got it",
        "alright",
        "hmm",
        "hmmm",
        "lol",
        "lmao",
        "haha",
        "hahaha",
        "oh",
        "ah",
        "ahh",
        "ahhh",
        "huh",
        "wow",
        "whoa",
        "oof",
        "bruh",
        "yo",
        "indeed",
        "noted",
        "fine",
        "please",
        "sorry",
        "no worries",
        "no problem",
        "you're welcome",
        "welcome",
        "good morning",
        "good night",
        "good evening",
        "good afternoon",
    }
)

CONSOLIDATION_SYSTEM_PROMPT = """You consolidate one day of an assistant's chat log into durable long-term memory and a knowledge graph.

Return ONLY a JSON object with this exact shape:
{
  "memories": [
    {
      "kind": "fact|preference|decision|task|event",
      "content": "one or two self-contained sentences",
      "importance": 0.0,
      "quote": "short supporting fragment from the transcript (optional)",
      "observed_at": "ISO timestamp from the transcript",
      "source_ids": [1, 2],
      "entities": ["Entity Name"],
      "topics": ["short-topic-tag"]
    }
  ],
  "entities": [
    {"name": "Canonical Name", "type": "person|organization|place|project|tool|topic|event", "aliases": ["..."]}
  ],
  "relations": [
    {"from": "Entity A", "to": "Entity B", "type": "snake_case_predicate", "confidence": 0.0, "quote": "..."}
  ]
}

Rules:
- Extract only durable, self-contained knowledge worth remembering for weeks: stable facts about the user, preferences, decisions, open tasks, and notable events.
- Ignore greetings, small talk, jokes, emotional banter, transient feelings, tool chatter, and meta-discussion.
- If the day contains nothing worth remembering long-term, return {"memories": [], "entities": [], "relations": []}.
- Each memory content must make sense on its own without the transcript; use names instead of pronouns when possible and keep it under 600 characters.
- importance is 0.1-1.0: 0.9+ for explicit "remember this" preferences/decisions, 0.6-0.8 for durable facts/tasks, 0.3-0.5 for minor events.
- source_ids lists the transcript turn numbers that support the memory or relation.
- entities are real named entities (people, organizations, places, projects, tools, topics, events) with a canonical name and type. Never use stopwords or interjections such as "Hey", "Whenever", "Want", "Sorry", "Oh", or "Wait". Reuse existing entity names when they refer to the same thing.
- relations are typed links between entities using short snake_case predicates (for example studies_at, considering, located_in, prefers, uses, works_on, owns, attended, deadline, related_to). Never use co_occurs. Only include relations explicitly supported by the transcript, with confidence 0.0-1.0 and a supporting quote.
- Every entity referenced by a memory or relation must appear in the entities list.
- Never include placeholder markers like [profile] or [secret]; never speculate.
- Return JSON only, with no prose or code fences."""

REPAIR_SUFFIX = (
    "\n\nYour previous reply was not valid JSON ({error}). "
    "Reply with only the JSON object containing memories, entities, and relations."
)

INSIGHT_SYSTEM_PROMPT = """You review pairs of related long-term memories for genuinely implied insights.

Return ONLY a JSON object with this exact shape:
{
  "insights": [
    {
      "content": "one self-contained sentence",
      "source_ids": ["mem:0000000000000000"],
      "entity_names": ["Entity Name"],
      "confidence": 0.0
    }
  ]
}

Rules:
- An insight must follow from combining two memories; never restate one memory, never speculate beyond them.
- Only include insights you are confident about (confidence 0.6-1.0); return {"insights": []} when nothing is genuinely implied.
- source_ids lists the ids of the memories the insight comes from (only ids shown in the pairs).
- entity_names lists real entities mentioned by the insight; no stopwords or placeholders.
- Keep content under 600 characters; return JSON only, with no prose or code fences."""

INSIGHT_REPAIR_SUFFIX = (
    "\n\nYour previous reply was not valid JSON ({error}). "
    "Reply with only the JSON object containing insights."
)
INSIGHT_MIN_CONFIDENCE = 0.6


@dataclass(frozen=True)
class TranscriptTurn:
    id: int
    ts: str
    role: str
    content: str


@dataclass
class EntityCandidate:
    name: str
    type: str = "topic"
    aliases: list[str] = field(default_factory=list)


@dataclass
class RelationCandidate:
    source: str
    target: str
    type: str
    confidence: float = 0.6
    quote: str = ""


@dataclass
class MemoryCandidate:
    kind: str
    content: str
    importance: float = 0.5
    observed_at: str = ""
    source_ids: list[int] = field(default_factory=list)
    quote: str = ""
    entities: list[str] = field(default_factory=list)
    topics: list[str] = field(default_factory=list)
    relations: list[RelationCandidate] = field(default_factory=list)
    profile_redacted: bool = False


@dataclass
class ConsolidationResult:
    memories: list[MemoryCandidate] = field(default_factory=list)
    entities: list[EntityCandidate] = field(default_factory=list)
    relations: list[RelationCandidate] = field(default_factory=list)
    chunks: int = 0
    warnings: list[str] = field(default_factory=list)


class ConsolidationError(RuntimeError):
    """Raised when consolidation cannot produce usable output."""


@dataclass
class InsightCandidate:
    content: str
    source_ids: list[str] = field(default_factory=list)
    entity_names: list[str] = field(default_factory=list)
    confidence: float = 0.0


@dataclass
class InsightResult:
    insights: list[InsightCandidate] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


class Consolidator(Protocol):
    def __call__(
        self,
        day: date,
        turns: Sequence[TranscriptTurn],
        known_entities: Sequence[Mapping[str, str]] = (),
    ) -> ConsolidationResult: ...


def normalize_content(text: str) -> str:
    return " ".join(re.findall(r"\w+", str(text).lower()))


def content_hash(text: str) -> str:
    normalized = normalize_content(text)
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:16]


def memory_id_for(content: str) -> str:
    return "mem:" + content_hash(content)


def is_placeholder(text: str) -> bool:
    value = str(text or "").strip()
    if not value:
        return True
    stripped = _PLACEHOLDER_RE.sub(" ", value)
    return re.search(r"[A-Za-z0-9\u0080-\uffff]", stripped) is None


def is_trivial_message(text: str) -> bool:
    value = " ".join(str(text or "").split())
    if is_placeholder(value):
        return True
    words = _WORD_RE.findall(value)
    if not words:
        return True
    phrase = " ".join(word.casefold() for word in words)
    if phrase in _ACK_PHRASES:
        return True
    return len(words) <= 2 and "?" not in value


def prefilter_turns(
    rows: Sequence[Mapping[str, Any]],
    *,
    max_rows: int = 200,
    row_max_chars: int = 4000,
) -> tuple[list[TranscriptTurn], int]:
    """Convert daily rows into transcript turns, dropping trivial rows."""

    selected = list(rows)
    if max_rows > 0 and len(selected) > max_rows:
        selected = selected[-max_rows:]
    turns: list[TranscriptTurn] = []
    filtered = 0
    for row in selected:
        content = str(row.get("content") or "").strip()
        if is_trivial_message(content):
            filtered += 1
            continue
        if row_max_chars > 0:
            content = content[:row_max_chars].strip()
        if not content:
            filtered += 1
            continue
        turns.append(
            TranscriptTurn(
                id=int(row.get("id") or 0),
                ts=str(row.get("ts") or ""),
                role=str(row.get("role") or ""),
                content=content,
            )
        )
    return turns, filtered


def normalize_timestamp(value: Any, day: date) -> str:
    text = str(value or "").strip()
    if text:
        if text.endswith("Z"):
            text = text[:-1] + "+00:00"
        try:
            parsed = datetime.fromisoformat(text)
        except ValueError:
            parsed = None
        if parsed is not None:
            if parsed.tzinfo is None:
                parsed = parsed.replace(tzinfo=UTC)
            return parsed.astimezone(UTC).isoformat()
    return datetime(day.year, day.month, day.day, tzinfo=UTC).isoformat()


def batch_turns(
    turns: Sequence[TranscriptTurn], max_chars: int
) -> list[list[TranscriptTurn]]:
    limit = max(1000, int(max_chars))
    batches: list[list[TranscriptTurn]] = []
    current: list[TranscriptTurn] = []
    size = 0
    for turn in turns:
        line_size = len(turn.content) + 48
        if current and size + line_size > limit:
            batches.append(current)
            current = []
            size = 0
        current.append(turn)
        size += line_size
    if current:
        batches.append(current)
    return batches


def build_user_prompt(
    day: date,
    turns: Sequence[TranscriptTurn],
    known_entities: Sequence[Mapping[str, str]] = (),
) -> str:
    parts: list[str] = []
    if known_entities:
        listed = ", ".join(
            f"{entity.get('name')} ({entity.get('type')})"
            for entity in list(known_entities)[:60]
        )
        parts.append("Known entities (reuse canonical names when they match): " + listed)
    lines = [f"Date: {day.isoformat()}", "Transcript:"]
    for turn in turns:
        content = " ".join(turn.content.split())
        lines.append(f"[{turn.id}] {turn.ts} {turn.role}: {content}")
    parts.append("\n".join(lines))
    return "\n\n".join(parts)


def parse_json_object(text: str) -> dict[str, Any]:
    raw = str(text or "").strip()
    if not raw:
        raise ConsolidationError("empty model response")
    match = _JSON_FENCE_RE.search(raw)
    if match:
        raw = match.group(1).strip()
    if not raw.startswith("{"):
        start = raw.find("{")
        end = raw.rfind("}")
        if start >= 0 and end > start:
            raw = raw[start : end + 1]
    try:
        payload = json.loads(raw)
    except ValueError as exc:
        raise ConsolidationError(f"model returned invalid JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise ConsolidationError("model JSON must be an object")
    return payload


def _clamp_float(value: Any, default: float, minimum: float, maximum: float) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        number = default
    if math.isnan(number):
        number = default
    return max(minimum, min(maximum, number))


def _entity_type(value: Any) -> str:
    text = str(value or "").strip().lower()
    return text if text in ENTITY_TYPES else "topic"


def _relation_type(value: Any) -> str:
    text = str(value or "").strip().lower().replace(" ", "_").replace("-", "_")
    text = re.sub(r"[^a-z0-9_]", "", text)
    if text == "co_occurs" or not _RELATION_TYPE_RE.fullmatch(text):
        return ""
    return text


def _clean_topics(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    out: list[str] = []
    seen: set[str] = set()
    for item in value:
        text = " ".join(str(item or "").split()).strip(" #,;")
        if not text or len(text) > 40 or is_placeholder(text):
            continue
        key = text.casefold()
        if key in seen:
            continue
        seen.add(key)
        out.append(text)
        if len(out) >= 8:
            break
    return out


def validate_payload(
    payload: Mapping[str, Any],
    *,
    day: date,
    turns: Sequence[TranscriptTurn],
    known_entities: Sequence[Mapping[str, str]] = (),
    max_items: int = 12,
    max_item_chars: int = 600,
    max_entities: int = 30,
    max_relations: int = 20,
) -> ConsolidationResult:
    """Validate and clamp one extracted JSON document."""

    warnings: list[str] = []
    turn_by_id = {turn.id: turn for turn in turns}
    known_types: dict[str, str] = {}
    for item in known_entities:
        if not isinstance(item, Mapping):
            continue
        name = clean_entity_name(str(item.get("name") or ""))
        if valid_entity_name(name):
            known_types.setdefault(name.casefold(), _entity_type(item.get("type")))

    entity_by_key: dict[str, EntityCandidate] = {}
    alias_to_key: dict[str, str] = {}
    entities_out: list[EntityCandidate] = []
    declared = 0

    def add_alias(target: EntityCandidate, raw_alias: Any) -> None:
        alias = clean_entity_name(str(raw_alias or ""))
        if not valid_entity_name(alias):
            return
        key = alias.casefold()
        if key == target.name.casefold():
            return
        if key in entity_by_key or key in alias_to_key:
            return
        if alias not in target.aliases:
            target.aliases.append(alias)
        alias_to_key[key] = target.name.casefold()

    def resolve(raw_name: Any) -> EntityCandidate | None:
        cleaned = clean_entity_name(str(raw_name or ""))
        if not valid_entity_name(cleaned):
            return None
        key = cleaned.casefold()
        canonical = alias_to_key.get(key)
        if canonical is not None and canonical in entity_by_key:
            return entity_by_key[canonical]
        if key in known_types:
            candidate = EntityCandidate(name=cleaned, type=known_types[key])
            entity_by_key[key] = candidate
            alias_to_key[key] = key
            entities_out.append(candidate)
            return candidate
        return None

    raw_entities = payload.get("entities")
    if isinstance(raw_entities, list):
        for entry in raw_entities:
            if isinstance(entry, Mapping):
                name = entry.get("name")
                etype = entry.get("type")
                aliases = entry.get("aliases")
            elif isinstance(entry, str):
                name, etype, aliases = entry, "topic", []
            else:
                continue
            cleaned = clean_entity_name(str(name or ""))
            if not valid_entity_name(cleaned):
                continue
            key = cleaned.casefold()
            existing = entity_by_key.get(key)
            if existing is not None:
                if isinstance(aliases, list):
                    for alias in aliases:
                        add_alias(existing, alias)
                continue
            if declared >= max(0, max_entities):
                warnings.append(f"entity cap reached at {cleaned}")
                continue
            candidate = EntityCandidate(name=cleaned, type=_entity_type(etype))
            declared += 1
            entity_by_key[key] = candidate
            alias_to_key[key] = key
            entities_out.append(candidate)
            if isinstance(aliases, list):
                for alias in aliases:
                    add_alias(candidate, alias)

    memories_out: list[MemoryCandidate] = []
    seen_memories: set[str] = set()
    raw_memories = payload.get("memories")
    if isinstance(raw_memories, list):
        for entry in raw_memories:
            if len(memories_out) >= max(0, max_items):
                warnings.append("memory cap reached")
                break
            if not isinstance(entry, Mapping):
                continue
            content = " ".join(str(entry.get("content") or "").split())
            if not content or is_placeholder(content):
                continue
            if max_item_chars > 0:
                content = content[:max_item_chars].strip()
            if not content:
                continue
            digest = content_hash(content)
            if digest in seen_memories:
                continue
            kind = str(entry.get("kind") or "fact").strip().lower()
            if kind not in ALLOWED_MEMORY_KINDS:
                kind = "fact"
            source_ids: list[int] = []
            raw_ids = entry.get("source_ids")
            if isinstance(raw_ids, list):
                for value in raw_ids:
                    try:
                        number = int(value)
                    except (TypeError, ValueError):
                        continue
                    if number in turn_by_id and number not in source_ids:
                        source_ids.append(number)
            source_ids.sort()
            default_ts = turn_by_id[source_ids[0]].ts if source_ids else ""
            observed_at = normalize_timestamp(
                entry.get("observed_at") or default_ts, day
            )
            entity_names: list[str] = []
            raw_names = entry.get("entities")
            if isinstance(raw_names, list):
                for raw_name in raw_names:
                    resolved = resolve(raw_name)
                    if resolved is None:
                        continue
                    if resolved.name not in entity_names:
                        entity_names.append(resolved.name)
            candidate = MemoryCandidate(
                kind=kind,
                content=content,
                importance=_clamp_float(entry.get("importance"), 0.5, 0.1, 1.0),
                observed_at=observed_at,
                source_ids=source_ids,
                quote=" ".join(str(entry.get("quote") or "").split())[:240],
                entities=entity_names[:8],
                topics=_clean_topics(entry.get("topics")),
            )
            memories_out.append(candidate)
            seen_memories.add(digest)

    relations_out: list[RelationCandidate] = []
    seen_relations: set[tuple[str, str, str]] = set()
    raw_relations = payload.get("relations")
    if isinstance(raw_relations, list):
        for entry in raw_relations:
            if len(relations_out) >= max(0, max_relations):
                warnings.append("relation cap reached")
                break
            if not isinstance(entry, Mapping):
                continue
            raw_source = entry.get("from")
            if raw_source is None:
                raw_source = entry.get("source")
            raw_target = entry.get("to")
            if raw_target is None:
                raw_target = entry.get("target")
            source = resolve(raw_source)
            target = resolve(raw_target)
            if source is None or target is None:
                warnings.append(
                    f"relation dropped: unknown entity ({raw_source} -> {raw_target})"
                )
                continue
            if source.name.casefold() == target.name.casefold():
                continue
            relation_type = _relation_type(entry.get("type"))
            if not relation_type:
                continue
            confidence = _clamp_float(entry.get("confidence"), 0.6, 0.0, 1.0)
            if confidence < 0.5:
                continue
            key = (
                source.name.casefold(),
                target.name.casefold(),
                relation_type,
            )
            if key in seen_relations:
                continue
            relation = RelationCandidate(
                source=source.name,
                target=target.name,
                type=relation_type,
                confidence=confidence,
                quote=" ".join(str(entry.get("quote") or "").split())[:240],
            )
            relations_out.append(relation)
            seen_relations.add(key)

    kept_relations: list[RelationCandidate] = []
    for relation in relations_out:
        endpoints = {relation.source.casefold(), relation.target.casefold()}
        attached: MemoryCandidate | None = None
        for memory in memories_out:
            names = {name.casefold() for name in memory.entities}
            if endpoints <= names:
                attached = memory
                break
        if attached is None:
            for memory in memories_out:
                names = {name.casefold() for name in memory.entities}
                if names & endpoints:
                    attached = memory
                    break
        if attached is None:
            warnings.append(
                f"relation {relation.source} -> {relation.target} dropped: "
                "no memory mentions its entities"
            )
            continue
        for endpoint in (relation.source, relation.target):
            if endpoint not in attached.entities:
                attached.entities.append(endpoint)
        attached.relations.append(relation)
        kept_relations.append(relation)

    return ConsolidationResult(
        memories=memories_out,
        entities=entities_out,
        relations=kept_relations,
        warnings=warnings,
    )


def merge_results(target: ConsolidationResult, chunk: ConsolidationResult) -> None:
    existing = {entity.name.casefold(): entity for entity in target.entities}
    for entity in chunk.entities:
        key = entity.name.casefold()
        current = existing.get(key)
        if current is not None:
            for alias in entity.aliases:
                if alias not in current.aliases:
                    current.aliases.append(alias)
        else:
            target.entities.append(entity)
            existing[key] = entity
    target.memories.extend(chunk.memories)
    target.relations.extend(chunk.relations)
    target.warnings.extend(chunk.warnings)


def redact_result(
    result: ConsolidationResult,
    redactor: Callable[[str], str] | None,
) -> ConsolidationResult:
    """Apply the identity firewall to extracted memories, entities, topics."""

    if redactor is None:
        return result
    dropped_entities: set[str] = set()
    kept_entities: list[EntityCandidate] = []
    for entity in result.entities:
        redacted = redactor(entity.name)
        if (
            redacted != entity.name
            or is_placeholder(redacted)
            or not valid_entity_name(redacted)
        ):
            dropped_entities.add(entity.name.casefold())
            continue
        aliases: list[str] = []
        for alias in entity.aliases:
            redacted_alias = redactor(alias)
            if redacted_alias == alias and valid_entity_name(redacted_alias):
                aliases.append(alias)
        entity.aliases = aliases
        kept_entities.append(entity)

    kept_memories: list[MemoryCandidate] = []
    for memory in result.memories:
        original = memory.content
        content = redactor(original)
        if content != original:
            memory.profile_redacted = True
        content = " ".join(str(content or "").split())
        if not content or is_placeholder(content):
            continue
        memory.content = content
        memory.entities = [
            name for name in memory.entities if name.casefold() not in dropped_entities
        ]
        topics: list[str] = []
        for topic in memory.topics:
            redacted_topic = redactor(topic)
            if redacted_topic == topic and not is_placeholder(topic):
                topics.append(topic)
        memory.topics = topics
        memory.relations = [
            relation
            for relation in memory.relations
            if relation.source.casefold() not in dropped_entities
            and relation.target.casefold() not in dropped_entities
        ]
        kept_memories.append(memory)

    relations = [
        relation
        for relation in result.relations
        if relation.source.casefold() not in dropped_entities
        and relation.target.casefold() not in dropped_entities
    ]
    return ConsolidationResult(
        memories=kept_memories,
        entities=kept_entities,
        relations=relations,
        chunks=result.chunks,
        warnings=list(result.warnings),
    )


def validate_insights(
    payload: Mapping[str, Any],
    *,
    allowed_ids: Sequence[str],
    max_insights: int = 5,
    max_item_chars: int = 600,
    min_confidence: float = INSIGHT_MIN_CONFIDENCE,
) -> InsightResult:
    """Validate an insight-judging JSON document against candidate sources."""

    warnings: list[str] = []
    insights: list[InsightCandidate] = []
    seen: set[str] = set()
    allowed = {str(item) for item in allowed_ids if str(item)}
    raw = payload.get("insights")
    if isinstance(raw, list):
        for entry in raw:
            if len(insights) >= max(0, max_insights):
                warnings.append("insight cap reached")
                break
            if not isinstance(entry, Mapping):
                continue
            content = " ".join(str(entry.get("content") or "").split())
            if not content or is_placeholder(content):
                continue
            if max_item_chars > 0:
                content = content[:max_item_chars].strip()
            if not content:
                continue
            confidence = _clamp_float(entry.get("confidence"), 0.0, 0.0, 1.0)
            if confidence < min_confidence:
                continue
            digest = content_hash(content)
            if digest in seen:
                continue
            seen.add(digest)
            source_ids: list[str] = []
            raw_ids = entry.get("source_ids")
            if isinstance(raw_ids, list):
                for value in raw_ids:
                    source = str(value or "").strip()
                    if source in allowed and source not in source_ids:
                        source_ids.append(source)
            if not source_ids:
                continue
            entity_names: list[str] = []
            raw_names = entry.get("entity_names")
            if isinstance(raw_names, list):
                for value in raw_names:
                    name = clean_entity_name(str(value or ""))
                    if valid_entity_name(name) and name not in entity_names:
                        entity_names.append(name)
            insights.append(
                InsightCandidate(
                    content=content,
                    source_ids=source_ids,
                    entity_names=entity_names[:8],
                    confidence=round(confidence, 3),
                )
            )
    return InsightResult(insights=insights, warnings=warnings)


class ProviderConsolidator:
    """Consolidate through the configured turn provider with strict JSON."""

    def __init__(self, provider: Any, config: MemoryConfig) -> None:
        self.provider = provider
        self.config = config

    def __call__(
        self,
        day: date,
        turns: Sequence[TranscriptTurn],
        known_entities: Sequence[Mapping[str, str]] = (),
    ) -> ConsolidationResult:
        if not turns:
            return ConsolidationResult()
        max_chars = max(1000, int(self.config.dream_max_input_chars))
        result = ConsolidationResult()
        for batch in batch_turns(turns, max_chars):
            prompt = build_user_prompt(day, batch, known_entities)
            messages = [
                Message("system", CONSOLIDATION_SYSTEM_PROMPT),
                Message("user", prompt),
            ]
            text = self._complete(messages)
            try:
                payload = parse_json_object(text)
            except ConsolidationError as exc:
                repair_messages = [
                    Message("system", CONSOLIDATION_SYSTEM_PROMPT),
                    Message(
                        "user",
                        prompt + REPAIR_SUFFIX.format(error=str(exc)),
                    ),
                ]
                payload = parse_json_object(self._complete(repair_messages))
            chunk = validate_payload(
                payload,
                day=day,
                turns=batch,
                known_entities=known_entities,
                max_items=max(0, self.config.dream_max_items - len(result.memories)),
                max_item_chars=self.config.dream_max_item_chars,
                max_entities=max(
                    0, self.config.dream_max_entities - len(result.entities)
                ),
                max_relations=max(
                    0, self.config.dream_max_relations - len(result.relations)
                ),
            )
            merge_results(result, chunk)
            result.chunks += 1
        return result

    def _complete(self, messages: list[Any]) -> str:
        try:
            turn = self.provider.complete_turn(messages, [])
        except Exception as exc:
            raise ConsolidationError(f"model call failed: {exc}") from exc
        text = getattr(turn, "text", None)
        return str(text or "")

    def judge_insights(
        self,
        candidates: Sequence[Mapping[str, Any]],
        known_entities: Sequence[Mapping[str, str]] = (),
    ) -> InsightResult:
        """Ask the model for implied insights across candidate memory pairs."""

        if not candidates:
            return InsightResult()
        allowed_ids: list[str] = []
        lines: list[str] = []
        for index, candidate in enumerate(candidates, 1):
            community = candidate.get("community")
            lines.append(f"{index}. community {community if community is not None else 'none'}")
            memories = candidate.get("memories") or []
            for memory in memories:
                if not isinstance(memory, Mapping):
                    continue
                memory_id = str(memory.get("id") or "")
                if memory_id and memory_id not in allowed_ids:
                    allowed_ids.append(memory_id)
                entities = ", ".join(
                    str(name) for name in memory.get("entities") or []
                )
                observed = str(memory.get("observed_at") or "")
                suffix = f" | entities: {entities}" if entities else ""
                lines.append(
                    f"   [{memory_id}] ({observed}) {memory.get('content', '')}{suffix}"
                )
        parts = [f"Candidate memory pairs ({len(candidates)}):", "\n".join(lines)]
        known = [
            str(item.get("name") or "")
            for item in known_entities
            if isinstance(item, Mapping) and str(item.get("name") or "").strip()
        ]
        if known:
            parts.append("Known entities (reuse canonical names): " + ", ".join(known))
        prompt = "\n\n".join(parts)
        messages = [
            Message("system", INSIGHT_SYSTEM_PROMPT),
            Message("user", prompt),
        ]
        text = self._complete(messages)
        try:
            payload = parse_json_object(text)
        except ConsolidationError as exc:
            repair_messages = [
                Message("system", INSIGHT_SYSTEM_PROMPT),
                Message(
                    "user",
                    prompt + INSIGHT_REPAIR_SUFFIX.format(error=str(exc)),
                ),
            ]
            payload = parse_json_object(self._complete(repair_messages))
        return validate_insights(
            payload,
            allowed_ids=allowed_ids,
            max_insights=max(0, int(self.config.dream_max_insights)),
            max_item_chars=self.config.dream_max_item_chars,
        )


class HeuristicConsolidator:
    """Deterministic fallback: filtered notes with no graph extraction."""

    _DECLARATIVE_RE = re.compile(
        r"\b(decided|decide|remember|remembers|prefer|prefers|will|todo|"
        r"deadline|must|needs? to|plans? to)\b",
        re.IGNORECASE,
    )

    def __init__(self, config: MemoryConfig) -> None:
        self.config = config

    def __call__(
        self,
        day: date,
        turns: Sequence[TranscriptTurn],
        known_entities: Sequence[Mapping[str, str]] = (),
    ) -> ConsolidationResult:
        result = ConsolidationResult()
        seen: set[str] = set()
        for turn in turns:
            if len(result.memories) >= self.config.dream_max_items:
                result.warnings.append("memory cap reached")
                break
            content = " ".join(turn.content.split())
            if not content or is_placeholder(content):
                continue
            words = _WORD_RE.findall(content)
            if len(words) < 6:
                continue
            if turn.role == "assistant" and not self._DECLARATIVE_RE.search(content):
                continue
            if self.config.dream_max_item_chars > 0:
                content = content[: self.config.dream_max_item_chars].strip()
            if not content:
                continue
            digest = content_hash(content)
            if digest in seen:
                continue
            seen.add(digest)
            result.memories.append(
                MemoryCandidate(
                    kind="note",
                    content=content,
                    importance=0.35,
                    observed_at=normalize_timestamp(turn.ts, day),
                    source_ids=[turn.id],
                )
            )
        return result
