def inspect_batch(batch: dict) -> None:
    """Показать размеры batch и targets последнего предложения."""

    input_ids = batch["input_ids"]
    sentence_mask = batch["sentence_mask"]
    slot_mask = batch["entity_slot_mask"]

    batch_size, token_count = input_ids.shape
    _, sentence_count = sentence_mask.shape

    assert batch["sentence_end_indices"].shape == (
        batch_size, sentence_count
    )
    assert slot_mask.shape[:2] == (
        batch_size, sentence_count
    )
    assert batch["event_types"].shape == (
        batch_size, sentence_count
    )

    print(f"Историй: {batch_size}")
    print(f"Токенов после padding: {token_count}")
    print(f"Позиций для предложений: {sentence_count}")

    for story_index in range(batch_size):
        real_steps = int(sentence_mask[story_index].sum())
        last_step_index = real_steps - 1

        print()
        print("История:", batch["ids"][story_index])
        print("Настоящих предложений:", real_steps)
        print(
            "Последнее предложение:",
            batch["steps"][story_index][last_step_index]["sentence"],
        )
        print(
            "Индекс его последнего токена:",
            batch["sentence_end_indices"][
                story_index, last_step_index
            ].item(),
        )
        print(
            "Количество известных entity slots:",
            slot_mask[story_index, last_step_index].sum().item(),
        )
        print(
            "Код последнего события:",
            batch["event_types"][
                story_index, last_step_index
            ].item(),
        )
import torch

from data import gather_sentence_hidden
from state_layers import primary_layer
from train import select_aux_hidden


@torch.inference_mode()
def inspect_sentence_hidden(model, batch: dict) -> None:
    """Проверить извлечение hidden-векторов без обучения."""

    model.eval()
    device = next(model.parameters()).device

    outputs = model(
        input_ids=batch["input_ids"].to(device),
        attention_mask=batch["attention_mask"].to(device),
        output_hidden_states=True,
        use_cache=False,
    )

    layer_index = primary_layer(len(model.model.layers))
    supervised_hidden = select_aux_hidden(outputs.hidden_states, layer_index)

    sentence_hidden = gather_sentence_hidden(
        hidden_states=supervised_hidden,
        sentence_end_indices=batch["sentence_end_indices"],
        sentence_mask=batch["sentence_mask"],
    )

    print(f"Все токены после блока {layer_index + 1}:", tuple(supervised_hidden.shape))
    print("Концы предложений:", tuple(sentence_hidden.shape))

    for story_index in range(sentence_hidden.shape[0]):
        real_steps = int(batch["sentence_mask"][story_index].sum())
        print(
            f"История {story_index}: "
            f"{real_steps} настоящих векторов"
        )
import argparse
from functools import partial
from pathlib import Path

from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer

from data import StoryDataset, collate_story_batch


MODEL_NAME = "Qwen/Qwen3-4B"
MODEL_REVISION = "1cfa9a7208912126459214e8b04321603b3df60c"
DATASET_PATH = Path(__file__).parent / "data" / "adapter_train.jsonl"


def main() -> None:
    parser = argparse.ArgumentParser(description="Check story batches and Qwen sentence states")
    parser.add_argument("--model", default=MODEL_NAME, help="Hugging Face model ID or local model folder")
    parser.add_argument("--allow-download", action="store_true", help="Download the pinned model if absent")
    parser.add_argument("--data-only", action="store_true", help="Check the batch without loading Qwen")
    args = parser.parse_args()

    model_path = Path(args.model).expanduser()
    local_model = model_path.is_dir()
    model_id = str(model_path) if local_model else args.model
    model_kwargs = {"local_files_only": not args.allow_download}
    if not local_model and args.model == MODEL_NAME:
        model_kwargs["revision"] = MODEL_REVISION

    if args.data_only:
        from data import iter_records

        record = next(iter_records(DATASET_PATH))
        print("История:", record["text"])
        print("Предложений:", len(record["steps"]))
        print("Для проверки токенов и hidden states нужна модель Qwen3-4B.")
        return

    try:
        tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=True, **model_kwargs)
    except OSError as error:
        raise SystemExit(
            f"Не удалось загрузить tokenizer из {model_id!r}. "
            "Укажи папку с моделью через --model ПУТЬ или добавь --allow-download "
            "при доступе к Hugging Face."
        ) from error

    dataset = StoryDataset(DATASET_PATH, tokenizer)

    loader = DataLoader(
        dataset,
        batch_size=1,  # для первой проверки достаточно одной истории
        shuffle=False,
        num_workers=0,
        collate_fn=partial(
            collate_story_batch,
            pad_token_id=tokenizer.pad_token_id,
        ),
    )

    batch = next(iter(loader))
    inspect_batch(batch)

    if not torch.cuda.is_available():
        raise SystemExit("Для smoke test Qwen3-4B требуется доступная CUDA GPU")
    try:
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            dtype=torch.bfloat16,
            **model_kwargs,
        ).to("cuda")
    except OSError as error:
        raise SystemExit(
            f"Не удалось загрузить веса из {model_id!r}. "
            "Укажи полную папку модели через --model ПУТЬ или добавь "
            "--allow-download при доступе к Hugging Face."
        ) from error

    inspect_sentence_hidden(model, batch)


if __name__ == "__main__":
    main()
