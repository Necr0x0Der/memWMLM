import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any


EXPECTED_SCHEMA_VERSION = "content-supervision-v2"


def iter_records(path: str | Path) -> Iterator[dict[str, Any]]:
    """Последовательно читать истории из JSONL-файла."""
    path = Path(path)

    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                raise ValueError(
                    f"{path}:{line_number}: обнаружена пустая строка"
                )

            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"{path}:{line_number}: некорректный JSON"
                ) from error

            if not isinstance(record, dict):
                raise ValueError(
                    f"{path}:{line_number}: запись должна быть JSON-объектом"
                )

            schema_version = record.get("schema_version")
            if schema_version != EXPECTED_SCHEMA_VERSION:
                raise ValueError(
                    f"{path}:{line_number}: ожидалась схема "
                    f"{EXPECTED_SCHEMA_VERSION!r}, получена {schema_version!r}"
                )

            yield record

def validate_record(
    record: dict[str, Any],
    source: str = "<record>",
) -> None:
    """Проверить основную структуру одной истории."""

    required_fields = {
        "schema_version",
        "family_id",
        "story_id",
        "split",
        "text",
        "entities",
        "steps",
    }

    missing_fields = required_fields - record.keys()
    if missing_fields:
        raise ValueError(
            f"{source}: отсутствуют поля {sorted(missing_fields)}"
        )

    text = record["text"]
    if not isinstance(text, str) or not text:
        raise ValueError(
            f"{source}: поле 'text' должно быть непустой строкой"
        )

    entities = record["entities"]
    if not isinstance(entities, list):
        raise ValueError(
            f"{source}: поле 'entities' должно быть списком"
        )

    steps = record["steps"]
    if not isinstance(steps, list) or not steps:
        raise ValueError(
            f"{source}: поле 'steps' должно быть непустым списком"
        )

    previous_end = None

    for step_index, step in enumerate(steps):
        step_source = f"{source}:steps[{step_index}]"

        if not isinstance(step, dict):
            raise ValueError(
                f"{step_source}: шаг должен быть JSON-объектом"
            )

        required_step_fields = {
            "sentence",
            "char_start",
            "char_end",
            "entity_slots",
            "unknown_entity_refs",
            "event_slot",
        }

        missing_step_fields = required_step_fields - step.keys()
        if missing_step_fields:
            raise ValueError(
                f"{step_source}: отсутствуют поля "
                f"{sorted(missing_step_fields)}"
            )

        sentence = step["sentence"]
        char_start = step["char_start"]
        char_end = step["char_end"]

        if not isinstance(sentence, str) or not sentence:
            raise ValueError(
                f"{step_source}: 'sentence' должна быть непустой строкой"
            )

        if not isinstance(char_start, int) or not isinstance(char_end, int):
            raise ValueError(
                f"{step_source}: offsets должны быть целыми числами"
            )

        if not 0 <= char_start < char_end <= len(text):
            raise ValueError(
                f"{step_source}: некорректные offsets "
                f"[{char_start}, {char_end})"
            )

        actual_sentence = text[char_start:char_end]
        if actual_sentence != sentence:
            raise ValueError(
                f"{step_source}: offsets указывают на "
                f"{actual_sentence!r}, ожидалось {sentence!r}"
            )

        expected_start = 0 if previous_end is None else previous_end + 1
        if char_start != expected_start:
            raise ValueError(
                f"{step_source}: ожидалось начало {expected_start}, "
                f"получено {char_start}"
            )

        previous_end = char_end

    if previous_end != len(text):
        raise ValueError(
            f"{source}: последнее предложение заканчивается на "
            f"{previous_end}, а длина текста равна {len(text)}"
        )
TARGET_STATUSES = {
    "value",
    "known_none",
    "not_applicable",
}

STATE_PROVENANCES = {
    "explicit_current",
    "contextual_event",
    "implicit_update",
    "carried_forward",
}

EVENT_SOURCES = {
    "explicit",
    "context",
}

def validate_target(
    target: dict[str, Any],
    valid_refs: set[int],
    source: str,
) -> None:
    """Проверить одно поле state/event target."""

    if not isinstance(target, dict):
        raise ValueError(
            f"{source}: target должен быть JSON-объектом"
        )

    status = target.get("status")
    if status not in TARGET_STATUSES:
        raise ValueError(
            f"{source}: неизвестный status {status!r}"
        )

    if status == "value":
        if "value_ref" not in target:
            raise ValueError(
                f"{source}: status='value' требует value_ref"
            )

        value_ref = target["value_ref"]

        if not isinstance(value_ref, int):
            raise ValueError(
                f"{source}: value_ref должен быть целым числом"
            )

        if value_ref not in valid_refs:
            raise ValueError(
                f"{source}: value_ref={value_ref} "
                f"отсутствует в таблице entities"
            )

    elif "value_ref" in target:
        raise ValueError(
            f"{source}: status={status!r} не должен иметь value_ref"
        )

    if "provenance" in target:
        provenance = target["provenance"]

        if provenance not in STATE_PROVENANCES:
            raise ValueError(
                f"{source}: неизвестный provenance {provenance!r}"
            )

    if "source" in target:
        event_source = target["source"]

        if event_source not in EVENT_SOURCES:
            raise ValueError(
                f"{source}: неизвестный event source "
                f"{event_source!r}"
            )
ENTITY_KINDS = {
    "person",
    "object",
    "room",
    "container",
}

STATE_ENTITY_KINDS = {
    "person",
    "object",
}

STATE_FIELDS = {
    "room",
    "holder",
    "container",
}

EVENT_TYPES = {
    "person_location",
    "object_location",
    "move",
    "pickup",
    "put",
    "give",
}

EVENT_FIELDS = {
    "actor",
    "object",
    "recipient",
    "source_room",
    "destination_room",
    "location",
    "source_container",
    "destination_container",
}

def validate_slot_targets(
    record: dict[str, Any],
    source: str = "<record>",
) -> None:
    """Проверить entities, state slots и event slots."""

    validate_record(record, source=source)

    entity_kind_by_ref: dict[int, str] = {}

    for entity_index, entity in enumerate(record["entities"]):
        entity_source = f"{source}:entities[{entity_index}]"

        if not isinstance(entity, dict):
            raise ValueError(
                f"{entity_source}: entity должна быть JSON-объектом"
            )

        entity_ref = entity.get("ref")
        entity_kind = entity.get("kind")
        surface = entity.get("surface")

        if not isinstance(entity_ref, int):
            raise ValueError(
                f"{entity_source}: ref должен быть целым числом"
            )

        if entity_ref in entity_kind_by_ref:
            raise ValueError(
                f"{entity_source}: повторяющийся ref={entity_ref}"
            )

        if entity_kind not in ENTITY_KINDS:
            raise ValueError(
                f"{entity_source}: неизвестный kind={entity_kind!r}"
            )

        if not isinstance(surface, str) or not surface:
            raise ValueError(
                f"{entity_source}: surface должна быть непустой строкой"
            )

        entity_kind_by_ref[entity_ref] = entity_kind

    valid_refs = set(entity_kind_by_ref)

    expected_refs = set(range(len(record["entities"])))
    if valid_refs != expected_refs:
        raise ValueError(
            f"{source}: refs должны идти подряд от 0 до "
            f"{len(record['entities']) - 1}; получено {sorted(valid_refs)}"
        )

    state_entity_refs = {
        entity_ref
        for entity_ref, entity_kind in entity_kind_by_ref.items()
        if entity_kind in STATE_ENTITY_KINDS
    }

    for step_index, step in enumerate(record["steps"]):
        step_source = f"{source}:steps[{step_index}]"

        entity_slots = step["entity_slots"]
        if not isinstance(entity_slots, list):
            raise ValueError(
                f"{step_source}: entity_slots должен быть списком"
            )

        unknown_refs = step["unknown_entity_refs"]
        if not isinstance(unknown_refs, list):
            raise ValueError(
                f"{step_source}: unknown_entity_refs должен быть списком"
            )

        if len(unknown_refs) != len(set(unknown_refs)):
            raise ValueError(
                f"{step_source}: unknown_entity_refs содержит повторения"
            )

        for unknown_ref in unknown_refs:
            if unknown_ref not in state_entity_refs:
                raise ValueError(
                    f"{step_source}: неизвестный или не-state "
                    f"unknown ref={unknown_ref}"
                )

        slot_refs: set[int] = set()

        for slot_index, slot in enumerate(entity_slots):
            slot_source = (
                f"{step_source}:entity_slots[{slot_index}]"
            )

            if not isinstance(slot, dict):
                raise ValueError(
                    f"{slot_source}: slot должен быть JSON-объектом"
                )

            identity_ref = slot.get("identity_ref")
            slot_kind = slot.get("kind")
            fields = slot.get("fields")

            if identity_ref not in state_entity_refs:
                raise ValueError(
                    f"{slot_source}: некорректный "
                    f"identity_ref={identity_ref!r}"
                )

            if identity_ref in slot_refs:
                raise ValueError(
                    f"{slot_source}: повторяющийся "
                    f"identity_ref={identity_ref}"
                )

            expected_kind = entity_kind_by_ref[identity_ref]
            if slot_kind != expected_kind:
                raise ValueError(
                    f"{slot_source}: kind={slot_kind!r}, "
                    f"но entities сообщает {expected_kind!r}"
                )

            if not isinstance(fields, dict):
                raise ValueError(
                    f"{slot_source}: fields должен быть JSON-объектом"
                )

            if set(fields) != STATE_FIELDS:
                raise ValueError(
                    f"{slot_source}: ожидались state fields "
                    f"{sorted(STATE_FIELDS)}, получены {sorted(fields)}"
                )

            for field_name, target in fields.items():
                target_source = f"{slot_source}.{field_name}"

                validate_target(
                    target,
                    valid_refs=valid_refs,
                    source=target_source,
                )

                status = target["status"]

                if status in {"value", "known_none"}:
                    if "provenance" not in target:
                        raise ValueError(
                            f"{target_source}: status={status!r} "
                            "требует provenance"
                        )

                if status == "not_applicable":
                    if "provenance" in target:
                        raise ValueError(
                            f"{target_source}: not_applicable "
                            "не должен иметь provenance"
                        )

            slot_refs.add(identity_ref)

        unknown_ref_set = set(unknown_refs)

        if slot_refs & unknown_ref_set:
            raise ValueError(
                f"{step_source}: сущность одновременно присутствует "
                "в entity_slots и unknown_entity_refs"
            )

        if slot_refs | unknown_ref_set != state_entity_refs:
            missing_refs = (
                state_entity_refs
                - slot_refs
                - unknown_ref_set
            )
            raise ValueError(
                f"{step_source}: потеряны state refs "
                f"{sorted(missing_refs)}"
            )

        event_slot = step["event_slot"]
        if not isinstance(event_slot, dict):
            raise ValueError(
                f"{step_source}: event_slot должен быть JSON-объектом"
            )

        event_type = event_slot.get("type")
        if event_type not in EVENT_TYPES:
            raise ValueError(
                f"{step_source}: неизвестный event type "
                f"{event_type!r}"
            )

        event_fields = event_slot.get("fields")
        if not isinstance(event_fields, dict):
            raise ValueError(
                f"{step_source}: event fields должны быть JSON-объектом"
            )

        if set(event_fields) != EVENT_FIELDS:
            raise ValueError(
                f"{step_source}: ожидались event fields "
                f"{sorted(EVENT_FIELDS)}, "
                f"получены {sorted(event_fields)}"
            )

        for field_name, target in event_fields.items():
            target_source = (
                f"{step_source}:event_slot.{field_name}"
            )

            validate_target(
                target,
                valid_refs=valid_refs,
                source=target_source,
            )
from collections.abc import Iterator, Sequence

def find_sentence_end_token_indices(
    offset_mapping: Sequence[tuple[int, int]],
    steps: list[dict[str, Any]],
    source: str = "<record>",
) -> list[int]:
    """Найти индекс последнего токена каждого предложения."""

    sentence_end_indices: list[int] = []
    previous_token_index = -1

    for step_index, step in enumerate(steps):
        step_source = f"{source}:steps[{step_index}]"

        char_start = step["char_start"]
        char_end = step["char_end"]

        matching_tokens = []

        for token_index, token_offsets in enumerate(offset_mapping):
            token_start, token_end = token_offsets

            # У специальных токенов часто offsets равны (0, 0).
            if token_start == token_end:
                continue

            # Ищем токен, заканчивающийся точно там же,
            # где заканчивается предложение.
            if token_end == char_end:
                matching_tokens.append(token_index)

        if not matching_tokens:
            raise ValueError(
                f"{step_source}: не найден токен, заканчивающийся "
                f"на char_end={char_end}"
            )

        token_index = matching_tokens[-1]
        token_start, token_end = offset_mapping[token_index]

        if token_start < char_start:
            raise ValueError(
                f"{step_source}: найденный токен "
                f"[{token_start}, {token_end}) начинается "
                "до начала предложения"
            )

        if token_index <= previous_token_index:
            raise ValueError(
                f"{step_source}: token indices должны возрастать; "
                f"предыдущий={previous_token_index}, "
                f"текущий={token_index}"
            )

        sentence_end_indices.append(token_index)
        previous_token_index = token_index

    return sentence_end_indices

def tokenize_record(
    record: dict[str, Any],
    tokenizer: Any,
    source: str = "<record>",
) -> dict[str, Any]:
    """Токенизировать text и найти границы предложений в токенах."""

    validate_slot_targets(
        record,
        source=source,
    )

    if not tokenizer.is_fast:
        raise ValueError(
            f"{source}: tokenizer должен быть fast tokenizer, "
            "иначе offset_mapping недоступен"
        )

    text = record["text"]

    encoded = tokenizer(
        text,
        add_special_tokens=True,
        return_attention_mask=True,
        return_offsets_mapping=True,
        truncation=False,
    )

    input_ids = encoded["input_ids"]
    attention_mask = encoded["attention_mask"]
    raw_offset_mapping = encoded["offset_mapping"]

    offset_mapping = [
        (int(char_start), int(char_end))
        for char_start, char_end in raw_offset_mapping
    ]

    if len(input_ids) != len(attention_mask):
        raise ValueError(
            f"{source}: input_ids и attention_mask "
            "имеют разную длину"
        )

    if len(input_ids) != len(offset_mapping):
        raise ValueError(
            f"{source}: input_ids и offset_mapping "
            "имеют разную длину"
        )

    sentence_end_indices = find_sentence_end_token_indices(
        offset_mapping=offset_mapping,
        steps=record["steps"],
        source=source,
    )

    if len(sentence_end_indices) != len(record["steps"]):
        raise ValueError(
            f"{source}: количество token boundaries "
            "не совпадает с количеством предложений"
        )

    return {
        "id": record["id"],
        "family_id": record["family_id"],
        "split": record["split"],
        "text": text,
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "offset_mapping": offset_mapping,
        "sentence_end_indices": sentence_end_indices,
        "entities": record["entities"],
        "steps": record["steps"],
    }

def build_jsonl_offsets(
    path: str | Path,
) -> list[int]:
    """Вернуть byte offset начала каждой JSONL-записи."""

    path = Path(path)
    offsets: list[int] = []

    with path.open("rb") as handle:
        while True:
            line_offset = handle.tell()
            line = handle.readline()

            if not line:
                break

            if not line.strip():
                line_number = len(offsets) + 1
                raise ValueError(
                    f"{path}:{line_number}: обнаружена пустая строка"
                )

            offsets.append(line_offset)

    if not offsets:
        raise ValueError(
            f"{path}: JSONL-файл не содержит записей"
        )

    return offsets


from torch.utils.data import Dataset

class StoryDataset(Dataset):
    """JSONL-датасет с произвольным доступом к историям."""

    def __init__(
        self,
        path: str | Path,
        tokenizer: Any,
    ) -> None:
        super().__init__()

        self.path = Path(path)
        self.tokenizer = tokenizer
        self.offsets = build_jsonl_offsets(self.path)

    def __len__(self) -> int:
        return len(self.offsets)

    def __getitem__(
        self,
        index: int,
    ) -> dict[str, Any]:
        if index < 0:
            index += len(self)

        if index < 0 or index >= len(self):
            raise IndexError(
                f"Story index {index} выходит за границы "
                f"[0, {len(self)})"
            )

        line_offset = self.offsets[index]

        with self.path.open("rb") as handle:
            handle.seek(line_offset)
            raw_line = handle.readline()

        try:
            line = raw_line.decode("utf-8")
        except UnicodeDecodeError as error:
            raise ValueError(
                f"{self.path}:{index + 1}: некорректный UTF-8"
            ) from error

        try:
            record = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(
                f"{self.path}:{index + 1}: некорректный JSON"
            ) from error

        return tokenize_record(
            record,
            tokenizer=self.tokenizer,
            source=f"{self.path}:{index + 1}",
        )

import torch
def collate_story_batch(
    examples: list[dict[str, Any]],
    pad_token_id: int,
) -> dict[str, Any]:
    """Объединить несколько токенизированных историй в batch."""

    if not examples:
        raise ValueError("Нельзя собрать пустой batch")

    if pad_token_id is None:
        raise ValueError("Tokenizer не определяет pad_token_id")

    batch_size = len(examples)

    max_token_count = max(
        len(example["input_ids"])
        for example in examples
    )

    max_sentence_count = max(
        len(example["sentence_end_indices"])
        for example in examples
    )

    input_ids = torch.full(
        size=(batch_size, max_token_count),
        fill_value=pad_token_id,
        dtype=torch.long,
    )

    attention_mask = torch.zeros(
        size=(batch_size, max_token_count),
        dtype=torch.bool,
    )

    sentence_end_indices = torch.zeros(
        size=(batch_size, max_sentence_count),
        dtype=torch.long,
    )

    sentence_mask = torch.zeros(
        size=(batch_size, max_sentence_count),
        dtype=torch.bool,
    )

    token_lengths = torch.zeros(
        size=(batch_size,),
        dtype=torch.long,
    )

    sentence_counts = torch.zeros(
        size=(batch_size,),
        dtype=torch.long,
    )

    for batch_index, example in enumerate(examples):
        example_input_ids = example["input_ids"]
        example_attention_mask = example["attention_mask"]
        example_sentence_indices = example["sentence_end_indices"]

        token_count = len(example_input_ids)
        sentence_count = len(example_sentence_indices)

        if len(example_attention_mask) != token_count:
            raise ValueError(
                f"Example {batch_index}: input_ids и attention_mask "
                "имеют разные длины"
            )

        if any(
            token_index < 0 or token_index >= token_count
            for token_index in example_sentence_indices
        ):
            raise ValueError(
                f"Example {batch_index}: sentence token index "
                "выходит за границы input_ids"
            )

        input_ids[
            batch_index,
            :token_count,
        ] = torch.tensor(
            example_input_ids,
            dtype=torch.long,
        )

        attention_mask[
            batch_index,
            :token_count,
        ] = torch.tensor(
            example_attention_mask,
            dtype=torch.bool,
        )

        sentence_end_indices[
            batch_index,
            :sentence_count,
        ] = torch.tensor(
            example_sentence_indices,
            dtype=torch.long,
        )

        sentence_mask[
            batch_index,
            :sentence_count,
        ] = True

        token_lengths[batch_index] = token_count
        sentence_counts[batch_index] = sentence_count

    entity_targets = collate_entity_targets(examples, max_sentence_count)
    event_targets = collate_event_targets(examples, max_sentence_count)

    return {
        "ids": [
            example["id"]
            for example in examples
        ],
        "family_ids": [
            example["family_id"]
            for example in examples
        ],
        "texts": [
            example["text"]
            for example in examples
        ],
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "sentence_end_indices": sentence_end_indices,
        "sentence_mask": sentence_mask,
        "token_lengths": token_lengths,
        "sentence_counts": sentence_counts,
        **entity_targets,
        **event_targets,

        # Исходные targets оставляем для проверки соответствия с tensors.
        "steps": [
            example["steps"]
            for example in examples
        ],
        "entities": [
            example["entities"]
            for example in examples
        ],
    }
def gather_sentence_hidden(
    hidden_states: torch.Tensor,
    sentence_end_indices: torch.Tensor,
    sentence_mask: torch.Tensor,
) -> torch.Tensor:
    """Собрать hidden vectors последних токенов предложений."""

    if hidden_states.ndim != 3:
        raise ValueError(
            "hidden_states должен иметь форму "
            "[batch, tokens, hidden_size]"
        )

    if sentence_end_indices.ndim != 2:
        raise ValueError(
            "sentence_end_indices должен иметь форму "
            "[batch, sentences]"
        )

    if sentence_mask.ndim != 2:
        raise ValueError(
            "sentence_mask должен иметь форму "
            "[batch, sentences]"
        )

    batch_size, token_count, hidden_size = hidden_states.shape

    if sentence_end_indices.shape != sentence_mask.shape:
        raise ValueError(
            "sentence_end_indices и sentence_mask "
            "должны иметь одинаковую форму"
        )

    if sentence_end_indices.shape[0] != batch_size:
        raise ValueError(
            "Размер batch в hidden_states и sentence indices "
            "не совпадает"
        )

    sentence_end_indices = sentence_end_indices.to(
        device=hidden_states.device,
        dtype=torch.long,
    )

    sentence_mask = sentence_mask.to(
        device=hidden_states.device,
        dtype=torch.bool,
    )

    if sentence_end_indices.numel() > 0:
        minimum_index = sentence_end_indices.min().item()
        maximum_index = sentence_end_indices.max().item()

        if minimum_index < 0 or maximum_index >= token_count:
            raise ValueError(
                "Sentence token index выходит за границы "
                f"[0, {token_count})"
            )

    gather_indices = sentence_end_indices.unsqueeze(-1).expand(
        -1,
        -1,
        hidden_size,
    )

    sentence_hidden = hidden_states.gather(
        dim=1,
        index=gather_indices,
    )

    sentence_hidden = sentence_hidden.masked_fill(
        ~sentence_mask.unsqueeze(-1),
        0.0,
    )

    return sentence_hidden

STATE_FIELD_NAMES = ("room", "holder", "container")

STATUS_TO_ID = {
    "value": 0,
    "known_none": 1,
    "not_applicable": 2,
}

KIND_TO_ID = {
    "person": 0,
    "object": 1,
}
def encode_entity_slots(
    entity_slots: list[dict[str, Any]],
) -> dict[str, torch.Tensor]:
    """Преобразовать state slots одного предложения в tensors."""

    identity_refs = []
    kinds = []
    field_statuses = []
    field_values = []

    for slot in entity_slots:
        identity_refs.append(slot["identity_ref"])
        kinds.append(KIND_TO_ID[slot["kind"]])

        statuses_for_slot = []
        values_for_slot = []

        for field_name in STATE_FIELD_NAMES:
            target = slot["fields"][field_name]
            status = target["status"]

            statuses_for_slot.append(STATUS_TO_ID[status])

            if status == "value":
                values_for_slot.append(target["value_ref"])
            else:
                values_for_slot.append(-1)

        field_statuses.append(statuses_for_slot)
        field_values.append(values_for_slot)

    slot_count = len(entity_slots)

    return {
        "identity_refs": torch.tensor(
            identity_refs, dtype=torch.long
        ),
        "kinds": torch.tensor(
            kinds, dtype=torch.long
        ),
        "field_statuses": torch.tensor(
            field_statuses, dtype=torch.long
        ).reshape(slot_count, 3),
        "field_values": torch.tensor(
            field_values, dtype=torch.long
        ).reshape(slot_count, 3),
    }
def pad_entity_slots(
    encoded: dict[str, torch.Tensor],
    max_slots: int,
) -> dict[str, torch.Tensor]:
    """Дополнить слоты одного предложения до max_slots."""

    slot_count = encoded["identity_refs"].numel()

    if slot_count > max_slots:
        raise ValueError(
            f"В предложении {slot_count} слотов, "
            f"а max_slots={max_slots}"
        )

    identity_refs = torch.full(
        (max_slots,), -1, dtype=torch.long
    )
    kinds = torch.full(
        (max_slots,), -1, dtype=torch.long
    )
    field_statuses = torch.full(
        (max_slots, 3), -1, dtype=torch.long
    )
    field_values = torch.full(
        (max_slots, 3), -1, dtype=torch.long
    )
    slot_mask = torch.zeros(
        (max_slots,), dtype=torch.bool
    )

    identity_refs[:slot_count] = encoded["identity_refs"]
    kinds[:slot_count] = encoded["kinds"]
    field_statuses[:slot_count] = encoded["field_statuses"]
    field_values[:slot_count] = encoded["field_values"]
    slot_mask[:slot_count] = True

    return {
        "identity_refs": identity_refs,
        "kinds": kinds,
        "field_statuses": field_statuses,
        "field_values": field_values,
        "slot_mask": slot_mask,
    }


def collate_entity_targets(
    examples: list[dict[str, Any]],
    max_sentence_count: int,
    max_slots: int = 4,
) -> dict[str, torch.Tensor]:
    """Собрать state targets в tensors одинаковой формы."""

    batch_size = len(examples)

    identity_refs = torch.full(
        (batch_size, max_sentence_count, max_slots),
        -1,
        dtype=torch.long,
    )
    kinds = torch.full_like(identity_refs, -1)

    field_statuses = torch.full(
        (batch_size, max_sentence_count, max_slots, 3),
        -1,
        dtype=torch.long,
    )
    field_values = torch.full_like(field_statuses, -1)

    slot_mask = torch.zeros(
        (batch_size, max_sentence_count, max_slots),
        dtype=torch.bool,
    )

    for story_index, example in enumerate(examples):
        for step_index, step in enumerate(example["steps"]):
            encoded = encode_entity_slots(step["entity_slots"])
            padded = pad_entity_slots(encoded, max_slots=max_slots)

            identity_refs[story_index, step_index] = padded["identity_refs"]
            kinds[story_index, step_index] = padded["kinds"]
            field_statuses[story_index, step_index] = padded["field_statuses"]
            field_values[story_index, step_index] = padded["field_values"]
            slot_mask[story_index, step_index] = padded["slot_mask"]

    return {
        "entity_identity_refs": identity_refs,
        "entity_kinds": kinds,
        "entity_field_statuses": field_statuses,
        "entity_field_values": field_values,
        "entity_slot_mask": slot_mask,
    }

EVENT_TYPE_TO_ID = {
    "person_location": 0,
    "object_location": 1,
    "move": 2,
    "pickup": 3,
    "put": 4,
    "give": 5,
}

EVENT_FIELD_NAMES = (
    "actor",
    "object",
    "recipient",
    "source_room",
    "destination_room",
    "location",
    "source_container",
    "destination_container",
)

EVENT_SOURCE_TO_ID = {
    "explicit": 0,
    "context": 1,
}
def encode_event_slot(
    event_slot: dict[str, Any],
) -> dict[str, torch.Tensor]:
    """Преобразовать событие одного предложения в tensors."""

    event_type = EVENT_TYPE_TO_ID[event_slot["type"]]

    statuses = []
    values = []
    sources = []

    for field_name in EVENT_FIELD_NAMES:
        target = event_slot["fields"][field_name]
        status = target["status"]

        statuses.append(STATUS_TO_ID[status])

        if status == "value":
            values.append(target["value_ref"])
            sources.append(EVENT_SOURCE_TO_ID[target["source"]])
        else:
            values.append(-1)
            sources.append(-1)

    return {
        "event_type": torch.tensor(event_type, dtype=torch.long),
        "event_field_statuses": torch.tensor(
            statuses, dtype=torch.long
        ),
        "event_field_values": torch.tensor(
            values, dtype=torch.long
        ),
        "event_field_sources": torch.tensor(
            sources, dtype=torch.long
        ),
    }

def collate_event_targets(
    examples: list[dict[str, Any]],
    max_sentence_count: int,
) -> dict[str, torch.Tensor]:
    """Собрать event targets всех историй в один batch."""

    batch_size = len(examples)
    field_count = len(EVENT_FIELD_NAMES)

    event_types = torch.full(
        (batch_size, max_sentence_count),
        -1,
        dtype=torch.long,
    )
    field_statuses = torch.full(
        (batch_size, max_sentence_count, field_count),
        -1,
        dtype=torch.long,
    )
    field_values = torch.full_like(field_statuses, -1)
    field_sources = torch.full_like(field_statuses, -1)

    for story_index, example in enumerate(examples):
        for step_index, step in enumerate(example["steps"]):
            encoded = encode_event_slot(step["event_slot"])

            event_types[story_index, step_index] = encoded["event_type"]
            field_statuses[story_index, step_index] = encoded["event_field_statuses"]
            field_values[story_index, step_index] = encoded["event_field_values"]
            field_sources[story_index, step_index] = encoded["event_field_sources"]

    return {
        "event_types": event_types,
        "event_field_statuses": field_statuses,
        "event_field_values": field_values,
        "event_field_sources": field_sources,
    }
