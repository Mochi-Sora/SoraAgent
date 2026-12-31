from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Any

import pytest  # pyright: ignore[reportMissingImports]

from sora_agent.memory.config import MemoryConfig
from sora_agent.memory.consolidate_llm import (
    ConsolidationError,
    ConsolidationResult,
    EntityCandidate,
    HeuristicConsolidator,
    MemoryCandidate,
    ProviderConsolidator,
    RelationCandidate,
    TranscriptTurn,
    batch_turns,
    build_user_prompt,
    content_hash,
    is_placeholder,
    is_trivial_message,
    memory_id_for,
    parse_json_object,
    prefilter_turns,
    redact_result,
    validate_insights,
    validate_payload,
)
from sora_agent.providers import ModelTurn

DAY = date(2026, 10, 26)
TS = "2026-10-26T10:00:00+00:00"


class FakeProvider:
    def __init__(self, responses: list[str]) -> None:
        self.responses = list(responses)
        self.calls: list[list[Any]] = []

    def complete_turn(self, messages: list[Any], tools: list[Any]) -> ModelTurn:
        self.calls.append(list(messages))
        return ModelTurn(text=self.responses.pop(0))


def _config(tmp_path: Path, **kwargs: Any) -> MemoryConfig:
    values = {"root": tmp_path, "auto_download": False, "dream_auto": False}
    values.update(kwargs)
    return MemoryConfig(**values)


def _response(
    content: str,
    *,
    entities: list[dict[str, Any]] | None = None,
    relations: list[dict[str, Any]] | None = None,
    source_ids: list[int] | None = None,
) -> str:
    return json.dumps(
        {
            "memories": [
                {
                    "kind": "fact",
                    "content": content,
                    "importance": 0.7,
                    "source_ids": source_ids or [1],
                    "entities": [item["name"] for item in (entities or [])],
                    "topics": ["project"],
                }
            ],
            "entities": entities or [],
            "relations": relations or [],
        }
    )


def test_content_hash_and_memory_id_are_deterministic() -> None:
    assert content_hash("The deploy is on Friday.") == content_hash(
        "the deploy is on friday"
    )
    assert memory_id_for("The deploy is on Friday.").startswith("mem:")
    assert len(content_hash("The deploy is on Friday.")) == 16


def test_trivial_messages_and_placeholders() -> None:
    for text in (
        "hi",
        "hello?",
        "ok",
        "thanks!",
        "😂😂😂",
        "[profile details withheld]",
        "[profile] [secret]",
        "",
        "good morning",
    ):
        assert is_trivial_message(text), text
    for text in (
        "Please deploy the release on Friday.",
        "What is the deadline?",
        "[profile details withheld] plus the real deploy plan for Friday.",
    ):
        assert not is_trivial_message(text), text
    assert is_placeholder("[profile details withheld]")
    assert is_placeholder("[profile] [secret]")
    assert is_placeholder("   ")
    assert not is_placeholder("The deploy is on Friday [profile]")


def test_prefilter_turns_filters_truncates_and_caps() -> None:
    rows = [
        {"id": 1, "ts": TS, "role": "user", "content": "hi"},
        {
            "id": 2,
            "ts": TS,
            "role": "user",
            "content": "The deploy is on Friday morning at nine UTC.",
        },
        {
            "id": 3,
            "ts": TS,
            "role": "assistant",
            "content": "Long assistant reply that discusses the deployment plan in detail.",
        },
        {"id": 4, "ts": TS, "role": "user", "content": "[profile details withheld]"},
    ]
    turns, filtered = prefilter_turns(rows, max_rows=10, row_max_chars=50)
    assert filtered == 2
    assert [turn.id for turn in turns] == [2, 3]
    assert len(turns[1].content) == 50
    assert turns[1].content.startswith("Long assistant reply")

    capped, capped_filtered = prefilter_turns(rows, max_rows=3, row_max_chars=50)
    assert [turn.id for turn in capped] == [2, 3]
    assert capped_filtered == 1


def test_parse_json_object_handles_fences_and_rejects_garbage() -> None:
    assert parse_json_object('{"memories": []}') == {"memories": []}
    assert parse_json_object(
        '```json\n{"memories": [], "entities": []}\n```'
    ) == {"memories": [], "entities": []}
    assert parse_json_object('Result: {"memories": []} done') == {"memories": []}
    with pytest.raises(ConsolidationError):
        parse_json_object("not json")
    with pytest.raises(ConsolidationError):
        parse_json_object("[1, 2, 3]")
    with pytest.raises(ConsolidationError):
        parse_json_object("")


def test_validate_payload_builds_typed_entities_relations_and_clamps() -> None:
    turns = [
        TranscriptTurn(
            id=1,
            ts="2026-10-26T10:00:00+00:00",
            role="user",
            content="Marco is considering UNBC and Lakehead for a CS degree.",
        ),
        TranscriptTurn(
            id=2,
            ts="2026-10-26T10:05:00+00:00",
            role="assistant",
            content="Noted, you prefer snowy small cities.",
        ),
    ]
    payload: dict[str, Any] = {
        "memories": [
            {
                "kind": "preference",
                "content": "Marco prefers snowy, small-city Canadian universities.",
                "importance": 2.5,
                "source_ids": [2, 99],
                "entities": ["UNBC", "Lakehead"],
                "topics": ["university-search", "university-search"],
            },
            {
                "kind": "fact",
                "content": "Marco prefers snowy, small-city Canadian universities.",
                "importance": 0.5,
            },
            {"kind": "bogus", "content": "", "importance": 0.5},
            {
                "kind": "bogus",
                "content": "[profile details withheld]",
                "importance": 0.5,
            },
        ],
        "entities": [
            {
                "name": "UNBC",
                "type": "organization",
                "aliases": ["University of Northern British Columbia"],
            },
            {"name": "Lakehead", "type": "organization"},
            {"name": "Marco", "type": "person"},
            {"name": "Hey", "type": "person"},
            {"name": "Whenever", "type": "topic"},
        ],
        "relations": [
            {
                "from": "Marco",
                "to": "UNBC",
                "type": "considering",
                "confidence": 0.9,
                "quote": "considering UNBC",
            },
            {"from": "Marco", "to": "UNBC", "type": "co_occurs", "confidence": 0.9},
            {"from": "Marco", "to": "Unknown", "type": "uses", "confidence": 0.9},
            {"from": "Marco", "to": "Lakehead", "type": "considering", "confidence": 0.2},
        ],
    }

    result = validate_payload(payload, day=DAY, turns=turns)

    assert len(result.memories) == 1
    memory = result.memories[0]
    assert memory.kind == "preference"
    assert memory.importance == 1.0
    assert memory.source_ids == [2]
    assert memory.observed_at == "2026-10-26T10:05:00+00:00"
    assert memory.topics == ["university-search"]
    assert memory.entities == ["UNBC", "Lakehead", "Marco"]
    assert [
        (relation.source, relation.target, relation.type)
        for relation in memory.relations
    ] == [("Marco", "UNBC", "considering")]

    entity_types = {entity.name: entity.type for entity in result.entities}
    assert entity_types["UNBC"] == "organization"
    assert entity_types["Lakehead"] == "organization"
    assert entity_types["Marco"] == "person"
    assert "Hey" not in entity_types
    assert "Whenever" not in entity_types
    assert [relation.type for relation in result.relations] == ["considering"]
    assert any("unknown entity" in warning for warning in result.warnings)


def test_validate_payload_enforces_caps_and_uses_known_entities() -> None:
    turns = [
        TranscriptTurn(id=1, ts=TS, role="user", content="Status update.")
    ]
    payload: dict[str, Any] = {
        "memories": [
            {"content": f"Project fact number {index} is true.", "kind": "fact"}
            for index in range(5)
        ],
        "entities": [
            {"name": f"Project{index}", "type": "project"} for index in range(5)
        ],
        "relations": [
            {
                "from": "Project0",
                "to": "Project1",
                "type": "related_to",
                "confidence": 0.8,
            }
        ],
    }
    result = validate_payload(
        payload,
        day=DAY,
        turns=turns,
        max_items=2,
        max_entities=2,
        max_relations=0,
    )
    assert len(result.memories) == 2
    assert len(result.entities) == 2
    assert result.relations == []
    assert any("cap reached" in warning for warning in result.warnings)

    known = validate_payload(
        {
            "memories": [
                {
                    "content": "Existing project update is ready.",
                    "entities": ["Existing"],
                }
            ]
        },
        day=DAY,
        turns=turns,
        known_entities=[{"name": "Existing", "type": "project"}],
    )
    assert known.memories[0].entities == ["Existing"]
    assert {entity.name: entity.type for entity in known.entities} == {
        "Existing": "project"
    }


def test_validate_payload_derives_timestamps_and_kinds() -> None:
    turns = [
        TranscriptTurn(
            id=7,
            ts="2026-10-26T08:00:00+00:00",
            role="user",
            content="Remember the ORCHID launch.",
        )
    ]
    result = validate_payload(
        {
            "memories": [
                {
                    "kind": "bogus",
                    "content": "The ORCHID launch is scheduled.",
                    "importance": -2,
                    "source_ids": [7],
                }
            ]
        },
        day=DAY,
        turns=turns,
    )
    memory = result.memories[0]
    assert memory.kind == "fact"
    assert memory.importance == 0.1
    assert memory.observed_at == "2026-10-26T08:00:00+00:00"


def test_redact_result_applies_identity_firewall() -> None:
    def redactor(text: str) -> str:
        return text.replace("Jaden", "[profile]").replace(
            "SecretProject", "[secret]"
        )

    result = ConsolidationResult(
        memories=[
            MemoryCandidate(
                kind="fact",
                content="Jaden likes tea.",
                entities=["Jaden", "Tea"],
                relations=[
                    RelationCandidate(source="Jaden", target="Tea", type="likes")
                ],
            ),
            MemoryCandidate(kind="fact", content="[profile details withheld]"),
        ],
        entities=[
            EntityCandidate(name="Jaden", type="person"),
            EntityCandidate(name="Tea", type="topic"),
            EntityCandidate(name="SecretProject", type="project"),
        ],
        relations=[RelationCandidate(source="Jaden", target="Tea", type="likes")],
    )

    cleaned = redact_result(result, redactor)

    assert len(cleaned.memories) == 1
    memory = cleaned.memories[0]
    assert "Jaden" not in memory.content
    assert memory.profile_redacted is True
    assert memory.entities == ["Tea"]
    assert memory.relations == []
    assert [entity.name for entity in cleaned.entities] == ["Tea"]
    assert cleaned.relations == []


def test_batch_turns_and_prompt_include_known_entities() -> None:
    turns = [
        TranscriptTurn(id=index, ts=TS, role="user", content="x" * 600)
        for index in range(1, 4)
    ]
    batches = batch_turns(turns, 1000)
    assert [len(batch) for batch in batches] == [1, 1, 1]
    prompt = build_user_prompt(
        DAY, turns[:1], [{"name": "UNBC", "type": "organization"}]
    )
    assert "Known entities" in prompt
    assert "UNBC (organization)" in prompt
    assert "[1] 2026-10-26T10:00:00+00:00 user:" in prompt


def test_provider_consolidator_repairs_invalid_json(tmp_path: Path) -> None:
    config = _config(tmp_path)
    provider = FakeProvider(
        [
            "not json",
            "```json\n"
            + _response(
                "The user is considering UNBC.",
                entities=[{"name": "UNBC", "type": "organization"}],
            )
            + "\n```",
        ]
    )
    turns = [
        TranscriptTurn(
            id=1,
            ts=TS,
            role="user",
            content="I am considering UNBC for my CS degree.",
        )
    ]
    result = ProviderConsolidator(provider, config)(DAY, turns)

    assert len(provider.calls) == 2
    assert "not valid JSON" in provider.calls[1][1].content
    assert result.memories[0].content == "The user is considering UNBC."
    assert result.entities[0].name == "UNBC"
    assert result.chunks == 1


def test_provider_consolidator_raises_after_failed_repair(
    tmp_path: Path,
) -> None:
    config = _config(tmp_path)
    provider = FakeProvider(["bad", "still bad"])
    turns = [
        TranscriptTurn(id=1, ts=TS, role="user", content="Some substantive text.")
    ]
    with pytest.raises(ConsolidationError):
        ProviderConsolidator(provider, config)(DAY, turns)


def test_provider_consolidator_chunks_and_caps(tmp_path: Path) -> None:
    config = _config(
        tmp_path,
        dream_max_input_chars=1000,
        dream_max_items=2,
        dream_max_entities=5,
    )
    provider = FakeProvider(
        [
            _response(
                "The first project fact is durable.",
                entities=[{"name": "Apollo", "type": "project"}],
            ),
            _response(
                "The second project fact is durable.",
                entities=[{"name": "Hermes", "type": "project"}],
                source_ids=[2],
            ),
            _response(
                "The third project fact is durable.",
                entities=[{"name": "Atlas", "type": "project"}],
                source_ids=[3],
            ),
        ]
    )
    turns = [
        TranscriptTurn(id=index, ts=TS, role="user", content="y" * 600)
        for index in range(1, 4)
    ]
    result = ProviderConsolidator(provider, config)(DAY, turns)

    assert result.chunks == 3
    assert len(result.memories) == 2
    assert [memory.content for memory in result.memories] == [
        "The first project fact is durable.",
        "The second project fact is durable.",
    ]
    assert any("memory cap reached" in warning for warning in result.warnings)
    assert len(result.entities) == 3


def test_provider_consolidator_passes_known_entities_and_timestamps(
    tmp_path: Path,
) -> None:
    config = _config(tmp_path)
    provider = FakeProvider(
        [
            _response(
                "The user is considering UNBC.",
                entities=[{"name": "UNBC", "type": "organization"}],
            )
        ]
    )
    turns = [
        TranscriptTurn(id=1, ts=TS, role="user", content="I like UNBC.")
    ]
    ProviderConsolidator(provider, config)(
        DAY, turns, [{"name": "UNBC", "type": "organization"}]
    )
    prompt = provider.calls[0][1].content
    assert "Known entities" in prompt
    assert "UNBC (organization)" in prompt
    assert "Date: 2026-10-26" in prompt


def test_heuristic_consolidator_filters_and_dedupes(tmp_path: Path) -> None:
    config = _config(tmp_path, dream_max_items=5)
    turns = [
        TranscriptTurn(id=1, ts=TS, role="user", content="hi there"),
        TranscriptTurn(
            id=2,
            ts=TS,
            role="user",
            content="The release is on Friday and the owner is Alice.",
        ),
        TranscriptTurn(id=3, ts=TS, role="assistant", content="Understood, Friday it is."),
        TranscriptTurn(
            id=4,
            ts=TS,
            role="assistant",
            content="We will deploy the service on Friday and update the owner.",
        ),
        TranscriptTurn(
            id=5,
            ts=TS,
            role="user",
            content="The release is on Friday and the owner is Alice.",
        ),
    ]
    result = HeuristicConsolidator(config)(DAY, turns)

    assert [memory.content for memory in result.memories] == [
        "The release is on Friday and the owner is Alice.",
        "We will deploy the service on Friday and update the owner.",
    ]
    assert all(memory.kind == "note" for memory in result.memories)
    assert all(memory.importance == 0.35 for memory in result.memories)
    assert [memory.source_ids for memory in result.memories] == [[2], [4]]
    assert result.entities == []
    assert result.relations == []


def test_heuristic_consolidator_respects_caps(tmp_path: Path) -> None:
    config = _config(tmp_path, dream_max_items=1, dream_max_item_chars=100)
    turns = [
        TranscriptTurn(
            id=index,
            ts=TS,
            role="user",
            content=f"The important release number {index} happens on Friday morning.",
        )
        for index in range(1, 4)
    ]
    result = HeuristicConsolidator(config)(DAY, turns)
    assert len(result.memories) == 1
    assert result.memories[0].content.endswith(".")
    assert any("cap reached" in warning for warning in result.warnings)


def test_validate_payload_defaults_observed_at_to_day_midnight() -> None:
    turns = [
        TranscriptTurn(id=1, ts="bad timestamp", role="user", content="A real message.")
    ]
    result = validate_payload(
        {"memories": [{"content": "A real memory without source ids."}]},
        day=date(2026, 10, 26),
        turns=turns,
    )
    assert result.memories[0].observed_at == "2026-10-26T00:00:00+00:00"


def test_provider_consolidator_handles_empty_day(tmp_path: Path) -> None:
    config = _config(tmp_path)
    provider = FakeProvider([])
    result = ProviderConsolidator(provider, config)(
        DAY, [], []
    )
    assert result.memories == []
    assert provider.calls == []


def test_validate_payload_drops_hermes_relation_without_memory_match() -> None:
    turns = [
        TranscriptTurn(id=1, ts=TS, role="user", content="A chat about nothing in particular.")
    ]
    result = validate_payload(
        {
            "memories": [
                {"content": "A memory about Tea.", "entities": ["Tea"]}
            ],
            "entities": [
                {"name": "Tea", "type": "topic"},
                {"name": "Apollo", "type": "project"},
                {"name": "Hermes", "type": "project"},
            ],
            "relations": [
                {"from": "Apollo", "to": "Hermes", "type": "uses", "confidence": 0.8}
            ],
        },
        day=DAY,
        turns=turns,
    )
    assert result.relations == []
    assert result.memories[0].relations == []
    assert any("no memory mentions" in warning for warning in result.warnings)


def test_validate_payload_preserves_aliases_and_case_insensitive_relations() -> None:
    turns = [TranscriptTurn(id=1, ts=TS, role="user", content="Notes on UNBC.")]
    result = validate_payload(
        {
            "memories": [
                {
                    "content": "UNBC is a university.",
                    "entities": ["unbc"],
                }
            ],
            "entities": [
                {
                    "name": "UNBC",
                    "type": "organization",
                    "aliases": ["University of Northern British Columbia"],
                }
            ],
            "relations": [
                {
                    "from": "unbc",
                    "to": "University of Northern British Columbia",
                    "type": "related_to",
                    "confidence": 0.8,
                }
            ],
        },
        day=DAY,
        turns=turns,
    )
    # Alias resolves to the canonical entity, so the relation is a self-loop.
    assert result.memories[0].entities == ["UNBC"]
    assert result.relations == []
    assert any(
        entity.name == "UNBC"
        and "University of Northern British Columbia" in entity.aliases
        for entity in result.entities
    )


def test_provider_consolidator_raises_on_provider_exception(
    tmp_path: Path,
) -> None:
    class BrokenProvider:
        def complete_turn(self, messages: list[Any], tools: list[Any]) -> ModelTurn:
            raise RuntimeError("boom")

    config = _config(tmp_path)
    turns = [TranscriptTurn(id=1, ts=TS, role="user", content="Real content.")]
    with pytest.raises(ConsolidationError):
        ProviderConsolidator(BrokenProvider(), config)(DAY, turns)


def test_validate_insights_filters_confidence_sources_and_caps() -> None:
    payload = {
        "insights": [
            {
                "content": "Combined insight one.",
                "source_ids": ["m1", "unknown"],
                "entity_names": ["Alpha", "Hey"],
                "confidence": 0.8,
            },
            {
                "content": "Too unsure.",
                "source_ids": ["m1"],
                "entity_names": ["Alpha"],
                "confidence": 0.5,
            },
            {
                "content": "No source.",
                "source_ids": ["unknown"],
                "entity_names": ["Alpha"],
                "confidence": 0.9,
            },
            {
                "content": "Combined insight one.",
                "source_ids": ["m1"],
                "entity_names": [],
                "confidence": 0.9,
            },
            {
                "content": "Second insight.",
                "source_ids": ["m2"],
                "entity_names": [],
                "confidence": 0.7,
            },
            {
                "content": "Third insight.",
                "source_ids": ["m2"],
                "entity_names": [],
                "confidence": 0.7,
            },
        ]
    }
    result = validate_insights(payload, allowed_ids=["m1", "m2"], max_insights=2)

    assert [item.content for item in result.insights] == [
        "Combined insight one.",
        "Second insight.",
    ]
    assert result.insights[0].source_ids == ["m1"]
    assert result.insights[0].entity_names == ["Alpha"]
    assert result.insights[0].confidence == 0.8
    assert result.warnings == ["insight cap reached"]


def test_provider_consolidator_judges_insights(tmp_path: Path) -> None:
    provider = FakeProvider(
        [
            json.dumps(
                {
                    "insights": [
                        {
                            "content": "Alpha connects Beta and Gamma.",
                            "source_ids": ["m1", "m2"],
                            "entity_names": ["Alpha"],
                            "confidence": 0.8,
                        }
                    ]
                }
            )
        ]
    )
    consolidator = ProviderConsolidator(provider, _config(tmp_path))
    result = consolidator.judge_insights(
        [
            {
                "community": 0,
                "memories": [
                    {
                        "id": "m1",
                        "content": "Alpha is Beta.",
                        "entities": ["Alpha", "Beta"],
                        "observed_at": TS,
                    },
                    {
                        "id": "m2",
                        "content": "Beta is Gamma.",
                        "entities": ["Beta", "Gamma"],
                        "observed_at": TS,
                    },
                ],
            }
        ],
        [{"name": "Alpha", "type": "topic"}],
    )

    assert [item.content for item in result.insights] == [
        "Alpha connects Beta and Gamma."
    ]
    assert result.insights[0].source_ids == ["m1", "m2"]
    assert result.insights[0].confidence == 0.8
    prompt = provider.calls[0][1].content
    assert "[m1]" in prompt
    assert "[m2]" in prompt
    assert "Known entities" in prompt
