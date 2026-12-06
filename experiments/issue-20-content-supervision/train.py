from torch import nn

from memwmlm.models.lora import replace_qwen_projection


def attach_content_lora(
    model: nn.Module,
    rank: int = 8,
    alpha: float = 16.0,
) -> list[nn.Module]:
    """Заморозить Qwen и подключить LoRA к q/v всех attention-блоков."""

    for parameter in model.parameters():
        parameter.requires_grad_(False)

    adapters = []

    for block in model.model.layers:
        for projection_name in ("q_proj", "v_proj"):
            adapter = replace_qwen_projection(
                attention=block.self_attn,
                name=projection_name,
                application_rank=rank,
                application_alpha=alpha,
                application_dropout=0.0,
            )
            adapter.mode = "application"
            adapters.append(adapter)

    return adapters



import torch

from data import gather_sentence_hidden
from content_decoder import entity_slot_loss, event_fields_loss


def select_aux_hidden(hidden_states: tuple[torch.Tensor, ...], block_index: int) -> torch.Tensor:
    """Return output of a non-final, zero-based decoder block."""
    if not 0 <= block_index < len(hidden_states) - 2:
        raise ValueError("Aux requires a non-final decoder block index")
    # hidden_states[0] is the embedding; [i+1] is output of block i.
    return hidden_states[block_index + 1]


def compute_batch_loss(
    model,
    decoder,
    batch: dict,
    lambda_state: float = 1.0,
    lambda_explicit_event: float = 1.0,
    lambda_context_event: float = 1.0,
    decoder_layer_index: int | None = None,
) -> dict[str, torch.Tensor]:
    """Compute the matched LM objective, with optional content supervision."""

    device = next(model.parameters()).device

    input_ids = batch["input_ids"].to(device)
    attention_mask = batch["attention_mask"].to(device)

    # Qwen не должна учиться предсказывать padding-токены.
    labels = input_ids.masked_fill(~attention_mask, -100)

    outputs = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        labels=labels,
        output_hidden_states=decoder is not None,
        use_cache=False,
    )

    lm_loss = outputs.loss
    if decoder is None:
        return {"total": lm_loss, "lm": lm_loss}
    if decoder_layer_index is None:
        raise ValueError("Aux requires a decoder block index")

    sentence_hidden = gather_sentence_hidden(
        hidden_states=select_aux_hidden(outputs.hidden_states, decoder_layer_index),
        sentence_end_indices=batch["sentence_end_indices"],
        sentence_mask=batch["sentence_mask"],
    )

    predictions = decoder(sentence_hidden)
    state = entity_slot_loss(predictions, batch)
    event = event_fields_loss(predictions, batch)
    total_loss = (lm_loss + lambda_state * state["total"]
                  + lambda_explicit_event * event["explicit"]
                  + lambda_context_event * event["context"])

    return {
        "total": total_loss,
        "lm": lm_loss,
        "state": state["total"],
        "state_exists": state["exists"],
        "state_identity": state["identity"],
        "state_kind": state["kind"],
        "state_status": state["status"],
        "state_value": state["value"],
        "explicit_event": event["explicit"],
        "context_event": event["context"],
        "event_type": event["type"],
        "event_status": event["status"],
        "event_explicit_value": event["explicit_value"],
        "event_context_value": event["context_value"],
    }

def train_one_step(
    model,
    decoder,
    batch: dict,
    optimizer: torch.optim.Optimizer,
    lambda_state: float = 1.0,
    lambda_explicit_event: float = 1.0,
    lambda_context_event: float = 1.0,
    decoder_layer_index: int | None = None,
) -> dict[str, float]:
    """Посчитать loss и один раз обновить LoRA и decoder."""

    optimizer.zero_grad(set_to_none=True)

    losses = compute_batch_loss(
        model=model,
        decoder=decoder,
        batch=batch,
        lambda_state=lambda_state,
        lambda_explicit_event=lambda_explicit_event,
        lambda_context_event=lambda_context_event,
        decoder_layer_index=decoder_layer_index,
    )

    losses["total"].backward()
    optimizer.step()

    return {
        name: float(value.detach())
        for name, value in losses.items()
    }
def build_optimizer(
    model,
    decoder,
    lora_lr: float = 1e-4,
    decoder_lr: float = 1e-3,
) -> torch.optim.Optimizer:
    """Создать optimizer с отдельной скоростью для LoRA и decoder."""

    lora_parameters = [
        parameter
        for parameter in model.parameters()
        if parameter.requires_grad
    ]

    decoder_parameters = list(decoder.parameters())

    if not lora_parameters:
        raise ValueError("У модели нет обучаемых LoRA-параметров")

    return torch.optim.AdamW([
        {
            "params": lora_parameters,
            "lr": lora_lr,
        },
        {
            "params": decoder_parameters,
            "lr": decoder_lr,
        },
    ])
def inspect_gradients(model, decoder) -> None:
    """Показать, какие обучаемые параметры получили градиент."""

    lora_with_grad = [
        name
        for name, parameter in model.named_parameters()
        if parameter.requires_grad and parameter.grad is not None
    ]

    decoder_with_grad = [
        name
        for name, parameter in decoder.named_parameters()
        if parameter.grad is not None
    ]

    print("LoRA-параметров с градиентом:", len(lora_with_grad))
    print("Decoder-параметров с градиентом:", len(decoder_with_grad))
    print("Примеры LoRA:", lora_with_grad[:4])

    if not lora_with_grad:
        raise RuntimeError("Loss не передал градиент в LoRA")

    if not decoder_with_grad:
        raise RuntimeError("Loss не передал градиент в decoder")

def check_one_update(model, decoder, batch, optimizer) -> dict[str, float]:
    """Выполнить один шаг и проверить изменение весов."""

    lora_parameter = next(
        parameter
        for parameter in model.parameters()
        if parameter.requires_grad
    )
    decoder_parameter = next(decoder.parameters())

    lora_before = lora_parameter.detach().clone()
    decoder_before = decoder_parameter.detach().clone()

    metrics = train_one_step(
        model=model,
        decoder=decoder,
        batch=batch,
        optimizer=optimizer,
    )

    lora_changed = not torch.equal(
        lora_before, lora_parameter.detach()
    )
    decoder_changed = not torch.equal(
        decoder_before, decoder_parameter.detach()
    )

    print("LoRA изменилась:", lora_changed)
    print("Decoder изменился:", decoder_changed)

    return metrics
