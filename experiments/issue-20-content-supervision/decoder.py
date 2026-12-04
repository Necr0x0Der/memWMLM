import torch
from torch import nn


class EventTypeDecoder(nn.Module):
    def __init__(self, hidden_size: int, event_type_count: int = 6):
        super().__init__()

        self.event_head = nn.Linear(
            in_features=hidden_size,
            out_features=event_type_count,
        )

    def forward(self, sentence_hidden: torch.Tensor) -> torch.Tensor:
        """Получить оценки типов событий для каждого предложения."""
        return self.event_head(sentence_hidden)

from torch.nn import functional as F

def event_type_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    sentence_mask: torch.Tensor,
) -> torch.Tensor:
    """Считать ошибку только для настоящих предложений."""

    if logits.shape[:2] != targets.shape:
        raise ValueError("Размеры logits и targets не совпадают")

    if targets.shape != sentence_mask.shape:
        raise ValueError("Размеры targets и sentence_mask не совпадают")

    valid_logits = logits[sentence_mask]
    valid_targets = targets[sentence_mask]

    if valid_targets.numel() == 0:
        raise ValueError("В batch нет настоящих предложений")

    return F.cross_entropy(
        valid_logits.float(),
        valid_targets,
    )

def smoke_test_event_decoder() -> None:
    """Проверить формы tensors и прохождение градиента."""

    decoder = EventTypeDecoder(
        hidden_size=4,
        event_type_count=6,
    )

    # Две истории, по три позиции для предложений, вектор длиной 4.
    sentence_hidden = torch.randn(
        2, 3, 4,
        requires_grad=True,
    )

    targets = torch.tensor([
        [0, 3, -1],  # история 1: два предложения
        [2, 4, 5],   # история 2: три предложения
    ])

    sentence_mask = torch.tensor([
        [True, True, False],
        [True, True, True],
    ])

    logits = decoder(sentence_hidden)
    loss = event_type_loss(logits, targets, sentence_mask)

    loss.backward()

    print("Форма предсказаний:", tuple(logits.shape))
    print("Loss:", loss.item())
    print(
        "Есть градиент у decoder:",
        decoder.event_head.weight.grad is not None,
    )
    print(
        "Есть градиент у входных векторов:",
        sentence_hidden.grad is not None,
    )
