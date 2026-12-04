import torch
from torch import nn
class ContentDecoder(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        decoder_size: int = 256,
        max_slots: int = 4,
        max_refs: int = 10,
    ) -> None:
        super().__init__()

        self.max_slots = max_slots
        self.max_refs = max_refs

        # Сжимаем большой вектор Qwen до размера decoder.
        self.input_proj = nn.Linear(hidden_size, decoder_size)

        # Четыре обучаемых запроса: каждый создаёт один возможный slot.
        self.slot_queries = nn.Parameter(
            torch.randn(max_slots, decoder_size) * 0.02
        )

        self.slot_mlp = nn.Sequential(
            nn.Linear(decoder_size, decoder_size),
            nn.GELU(),
        )

        # Предсказания для каждого entity slot.
        self.slot_exists_head = nn.Linear(decoder_size, 2)
        self.identity_head = nn.Linear(decoder_size, max_refs)
        self.kind_head = nn.Linear(decoder_size, 2)

        # Три поля: room, holder, container.
        # Для каждого поля предсказываем status и ссылку на сущность.
        self.state_status_head = nn.Linear(decoder_size, 3 * 3)
        self.state_value_head = nn.Linear(decoder_size, 3 * max_refs)

        # Одно событие на предложение, восемь возможных полей.
        self.event_type_head = nn.Linear(decoder_size, 6)
        self.event_status_head = nn.Linear(decoder_size, 8 * 3)
        self.event_value_head = nn.Linear(decoder_size, 8 * max_refs)

    def forward(
            self,
            sentence_hidden: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        if sentence_hidden.ndim != 3:
            raise ValueError(
                "Ожидается [batch, sentences, hidden_size]"
            )

        batch_size, sentence_count, _ = sentence_hidden.shape

        # Вход Qwen может быть bfloat16, а decoder — float32.
        x = self.input_proj(
            sentence_hidden.to(self.input_proj.weight.dtype)
        )
        # x: [batch, sentences, decoder_size]

        # Один и тот же x соединяем с каждым из четырёх slot queries.
        slots = x.unsqueeze(2) + self.slot_queries
        # slots: [batch, sentences, max_slots, decoder_size]

        slots = self.slot_mlp(slots)

        return {
            "slot_exists": self.slot_exists_head(slots),
            # [batch, sentences, max_slots, 2]

            "identity": self.identity_head(slots),
            # [batch, sentences, max_slots, max_refs]

            "kind": self.kind_head(slots),
            # [batch, sentences, max_slots, 2]

            "state_status": self.state_status_head(slots).reshape(
                batch_size, sentence_count, self.max_slots, 3, 3
            ),
            # [batch, sentences, max_slots, 3 fields, 3 statuses]

            "state_value": self.state_value_head(slots).reshape(
                batch_size, sentence_count, self.max_slots, 3, self.max_refs
            ),
            # [batch, sentences, max_slots, 3 fields, max_refs]

            "event_type": self.event_type_head(x),
            # [batch, sentences, 6]

            "event_status": self.event_status_head(x).reshape(
                batch_size, sentence_count, 8, 3
            ),
            # [batch, sentences, 8 fields, 3 statuses]

            "event_value": self.event_value_head(x).reshape(
                batch_size, sentence_count, 8, self.max_refs
            ),
            # [batch, sentences, 8 fields, max_refs]
        }
from itertools import permutations
from torch.nn import functional as F


def match_entity_slots(
    predictions: dict[str, torch.Tensor],
    batch: dict,
    story_index: int,
    step_index: int,
) -> list[tuple[int, int]]:
    """Вернуть пары (predicted_slot, gold_slot)."""

    gold_mask = batch["entity_slot_mask"][story_index, step_index]
    gold_indices = gold_mask.nonzero(as_tuple=True)[0].tolist()
    slot_count = predictions["identity"].shape[2]

    if len(gold_indices) > slot_count:
        raise ValueError("Правильных slots больше, чем выходов decoder")

    # Эти оценки нужны только для выбора соответствия.
    # Градиент через сам перебор назначений не проходит.
    with torch.no_grad():
        identity_log_probs = F.log_softmax(
            predictions["identity"][story_index, step_index], dim=-1,
        ).cpu()
        kind_log_probs = F.log_softmax(
            predictions["kind"][story_index, step_index], dim=-1,
        ).cpu()

        best_assignment = None
        best_cost = float("inf")

        for predicted_indices in permutations(
            range(slot_count),
            len(gold_indices),
        ):
            cost = 0.0

            for predicted_index, gold_index in zip(
                predicted_indices,
                gold_indices,
            ):
                identity_ref = int(
                    batch["entity_identity_refs"][
                        story_index, step_index, gold_index
                    ]
                )
                kind = int(
                    batch["entity_kinds"][
                        story_index, step_index, gold_index
                    ]
                )

                cost -= float(
                    identity_log_probs[predicted_index, identity_ref]
                    + kind_log_probs[predicted_index, kind]
                )

            if cost < best_cost:
                best_cost = cost
                best_assignment = predicted_indices

    return list(zip(best_assignment, gold_indices))


def entity_slot_loss(
    predictions: dict[str, torch.Tensor],
    batch: dict,
) -> dict[str, torch.Tensor]:
    """Посчитать ошибки существования, identity, kind и state fields."""

    device = predictions["identity"].device
    batch_size, sentence_count, max_slots, _ = (
        predictions["identity"].shape
    )

    losses = {
        "exists": [],
        "identity": [],
        "kind": [],
        "status": [],
        "value": [],
    }
    for story_index in range(batch_size):
        for step_index in range(sentence_count):
            if not bool(batch["sentence_mask"][story_index, step_index]):
                continue

            matches = match_entity_slots(
                predictions,
                batch,
                story_index,
                step_index,
            )

            # Каждый из четырёх predicted slots: существует или пустой.
            exists_targets = torch.zeros(
                max_slots,
                dtype=torch.long,
                device=device,
            )

            for predicted_index, _ in matches:
                exists_targets[predicted_index] = 1

            losses["exists"].append(F.cross_entropy(
                predictions["slot_exists"][story_index, step_index],
                exists_targets,
            ))

            for predicted_index, gold_index in matches:
                identity_ref = batch["entity_identity_refs"][
                    story_index, step_index, gold_index
                ].to(device)

                kind = batch["entity_kinds"][
                    story_index, step_index, gold_index
                ].to(device)

                losses["identity"].append(F.cross_entropy(
                    predictions["identity"][
                        story_index, step_index, predicted_index
                    ].unsqueeze(0),
                    identity_ref.unsqueeze(0),
                ))

                losses["kind"].append(F.cross_entropy(
                    predictions["kind"][
                        story_index, step_index, predicted_index
                    ].unsqueeze(0),
                    kind.unsqueeze(0),
                ))

                for field_index in range(3):
                    status_cpu = batch["entity_field_statuses"][
                        story_index, step_index, gold_index, field_index
                    ]
                    status = status_cpu.to(device)

                    losses["status"].append(F.cross_entropy(
                        predictions["state_status"][
                            story_index,
                            step_index,
                            predicted_index,
                            field_index,
                        ].unsqueeze(0),
                        status.unsqueeze(0),
                    ))

                    # value_ref существует только при status == "value".
                    if int(status_cpu) == 0:
                        value_ref = batch["entity_field_values"][
                            story_index,
                            step_index,
                            gold_index,
                            field_index,
                        ].to(device)

                        losses["value"].append(F.cross_entropy(
                            predictions["state_value"][
                                story_index,
                                step_index,
                                predicted_index,
                                field_index,
                            ].unsqueeze(0),
                            value_ref.unsqueeze(0),
                        ))

    # Если для компонента нет допустимых targets, его loss равен нулю.
    zero = predictions["identity"].sum() * 0.0
    result = {
        name: torch.stack(items).mean() if items else zero
        for name, items in losses.items()
    }
    result["total"] = sum(result.values())

    return result

def smoke_test_entity_loss() -> None:
    """Проверить shapes, сопоставление slots и градиенты."""

    decoder = ContentDecoder(
        hidden_size=8,
        decoder_size=16,
        max_slots=4,
        max_refs=10,
    )

    # Одна история, одно предложение, вектор Qwen заменён случайным.
    sentence_hidden = torch.randn(1, 1, 8)
    predictions = decoder(sentence_hidden)

    # После предложения известен один человек: identity_ref=2.
    batch = {
        "sentence_mask": torch.tensor([[True]]),
        "entity_slot_mask": torch.tensor(
            [[[True, False, False, False]]]
        ),
        "entity_identity_refs": torch.tensor(
            [[[2, -1, -1, -1]]]
        ),
        "entity_kinds": torch.tensor(
            [[[0, -1, -1, -1]]]  # 0 = person
        ),
        "entity_field_statuses": torch.tensor(
            [[[
                [0, 2, 2],       # room=value, остальные неприменимы
                [-1, -1, -1],
                [-1, -1, -1],
                [-1, -1, -1],
            ]]]
        ),
        "entity_field_values": torch.tensor(
            [[[
                [3, -1, -1],     # room → ref 3
                [-1, -1, -1],
                [-1, -1, -1],
                [-1, -1, -1],
            ]]]
        ),
    }

    losses = entity_slot_loss(predictions, batch)
    losses["total"].backward()

    for name, value in losses.items():
        print(name, float(value.detach()))

    print(
        "Градиент дошёл до decoder:",
        decoder.input_proj.weight.grad is not None,
    )

def event_fields_loss(
    predictions: dict[str, torch.Tensor],
    batch: dict,
) -> dict[str, torch.Tensor]:
    """Отдельно посчитать explicit и context части события."""

    device = predictions["event_type"].device

    sentence_mask = batch["sentence_mask"].to(device)
    event_types = batch["event_types"].to(device)
    statuses = batch["event_field_statuses"].to(device)
    values = batch["event_field_values"].to(device)
    sources = batch["event_field_sources"].to(device)

    if not sentence_mask.any():
        raise ValueError("В batch нет настоящих предложений")

    # Тип события: move, pickup, give и т. д.
    type_loss = F.cross_entropy(
        predictions["event_type"][sentence_mask],
        event_types[sentence_mask],
    )

    # Для каждого поля: есть значение или поле неприменимо.
    field_mask = sentence_mask.unsqueeze(-1).expand_as(statuses)

    status_loss = F.cross_entropy(
        predictions["event_status"][field_mask],
        statuses[field_mask],
    )

    # Значения считаем только там, где status == value.
    value_mask = field_mask & (statuses == 0)

    explicit_mask = value_mask & (sources == 0)
    context_mask = value_mask & (sources == 1)

    zero = predictions["event_value"].sum() * 0.0

    explicit_value_loss = (
        F.cross_entropy(
            predictions["event_value"][explicit_mask],
            values[explicit_mask],
        )
        if explicit_mask.any()
        else zero
    )

    context_value_loss = (
        F.cross_entropy(
            predictions["event_value"][context_mask],
            values[context_mask],
        )
        if context_mask.any()
        else zero
    )

    return {
        "explicit": type_loss + status_loss + explicit_value_loss,
        "context": context_value_loss,
        "type": type_loss,
        "status": status_loss,
        "explicit_value": explicit_value_loss,
        "context_value": context_value_loss,
    }
