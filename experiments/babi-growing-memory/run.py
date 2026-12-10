"""Train and evaluate the QA1 sentence-memory pilot."""

import argparse
import hashlib
import json
import math
import random
import re
import subprocess
from collections import defaultdict
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from model import SentenceMemoryQwen, answer_loss, episode_questions, generate_answer, supporting_memory


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_split(directory, split):
    manifest = json.loads((directory / "manifest.json").read_text())
    path = directory / f"{split}.jsonl"
    if digest(path) != manifest["outputs"][split]["sha256"]:
        raise ValueError(f"Dataset hash mismatch: {path}")
    episodes = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if not episodes or any(item["task"] != 1 for item in episodes):
        raise ValueError("This pilot requires a QA1-only prepared dataset")
    return episodes


def validate_config(config):
    vectors = config.get("vectors_per_sentence", 1)
    subset = config.get("train_episodes", 0)
    if not isinstance(vectors, int) or vectors < 1:
        raise ValueError("vectors_per_sentence must be a positive integer")
    if not isinstance(subset, int) or subset < 0:
        raise ValueError("train_episodes must be a nonnegative integer (0 means all)")
    for key in ("steps", "episodes_per_step", "validation_every", "validation_episodes",
                "memory_width", "heads", "source_window", "max_new_tokens"):
        if config[key] <= 0:
            raise ValueError(f"{key} must be positive")
    if config["memory_width"] % config["heads"] or config["memory_width"] % 2:
        raise ValueError("memory_width must be even and divisible by heads")
    if config["learning_rate"] <= 0 or config["clip_norm"] <= 0 or config["weight_decay"] < 0:
        raise ValueError("Invalid optimizer configuration")
    if config["dtype"] not in ("float32", "bfloat16"):
        raise ValueError("Supported dtypes are float32 and bfloat16")


def load_model(config, device):
    qwen = AutoModelForCausalLM.from_pretrained(
        config["model"], revision=config["revision"],
        torch_dtype=getattr(torch, config["dtype"]), attn_implementation="sdpa",
    ).to(device)
    revision = getattr(qwen.config, "_commit_hash", None) or config["revision"]
    tokenizer = AutoTokenizer.from_pretrained(config["model"], revision=revision)
    if tokenizer.eos_token_id is None:
        raise ValueError("Tokenizer must supply EOS")
    window = int(qwen.config.max_position_embeddings)
    if config["source_window"] > window:
        raise ValueError("source_window exceeds backbone context capacity")
    model = SentenceMemoryQwen(
        qwen, config["memory_width"], config["heads"],
        config["injection_indices"], config["gate_bias"],
        vectors_per_sentence=config.get("vectors_per_sentence", 1),
    )
    return model, tokenizer


def save_checkpoint(path, payload):
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def training_subset(episodes, count, seed):
    if count == 0:
        return episodes
    if count > len(episodes):
        raise ValueError(f"Requested {count} training episodes, dataset contains {len(episodes)}")
    # Match the seeded permutation used by evaluate --split train --limit.
    return random.Random(seed).sample(episodes, len(episodes))[:count]


def checkpoint_training_subset(episodes, checkpoint):
    ids = checkpoint.get("provenance", {}).get("training_episode_ids")
    if ids is None:
        return episodes
    by_id = {episode["episode_id"]: episode for episode in episodes}
    return [by_id[episode_id] for episode_id in ids]


@torch.no_grad()
def validation_loss(model, tokenizer, episodes, config):
    model.eval()
    losses = []
    for episode in episodes:
        for event, memory, _ in episode_questions(model, tokenizer, episode, config["source_window"]):
            losses.append(float(answer_loss(model, tokenizer, event["question"], event["answer"], memory)))
    model.train()
    return sum(losses) / len(losses)


def train(args):
    checkpoint = torch.load(args.resume, map_location="cpu", weights_only=False) if args.resume else None
    config = checkpoint["config"] if checkpoint else json.loads(args.config.read_text())
    validate_config(config)
    data_dir = args.data_dir.resolve()
    train_data = read_split(data_dir, "train")
    train_data = training_subset(train_data, config.get("train_episodes", 0), config["seed"])
    if checkpoint:
        saved_ids = checkpoint.get("provenance", {}).get("training_episode_ids")
        if saved_ids is not None and saved_ids != [episode["episode_id"] for episode in train_data]:
            raise ValueError("Resume training subset differs from the checkpoint")
    validation = read_split(data_dir, "validation")
    validation = random.Random(config["seed"]).sample(validation, min(len(validation), config["validation_episodes"]))
    manifest_hash = digest(data_dir / "manifest.json")
    if checkpoint and checkpoint["manifest_sha256"] != manifest_hash:
        raise ValueError("Resume requires the original dataset manifest")
    if checkpoint and args.output.resolve() != Path(checkpoint["output_dir"]):
        raise ValueError("Resume must target the original run directory")
    if not checkpoint:
        args.output.mkdir(parents=True, exist_ok=False)
    random.seed(config["seed"])
    torch.manual_seed(config["seed"])
    model, tokenizer = load_model(config, args.device)
    # Pin a hub revision for later evaluation and resume.
    config["revision"] = getattr(model.qwen.config, "_commit_hash", None) or config["revision"]
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=config["learning_rate"], weight_decay=config["weight_decay"])
    step, best = 0, float("inf")
    if checkpoint:
        model.load_trainable_state_dict(checkpoint["model_state"])
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        random.setstate(checkpoint["python_rng"])
        torch.set_rng_state(checkpoint["torch_rng"])
        if args.device.startswith("cuda") and checkpoint["cuda_rng"] is not None:
            torch.cuda.set_rng_state_all(checkpoint["cuda_rng"])
        step, best = checkpoint["step"], checkpoint["best_validation_ce"]
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        commit = "unknown"
    provenance = {
        "config": config, "git_commit": commit, "manifest_sha256": manifest_hash,
        "trainable_parameters": sum(parameter.numel() for parameter in parameters),
        "torch_version": torch.__version__, "device": args.device,
        "source_hashes": {name: digest(Path(__file__).parent / name) for name in ("run.py", "model.py")},
        "validation_episode_ids": [item["episode_id"] for item in validation],
        "training_episode_ids": [item["episode_id"] for item in train_data],
    }
    provenance_path = args.output / (f"resume-{step}.json" if checkpoint else "run.json")
    provenance_path.write_text(json.dumps(provenance, indent=2) + "\n")
    print(json.dumps({"event": "model_initialized", "config": config,
                      "trainable_parameters": provenance["trainable_parameters"],
                      "training_episodes": len(train_data), "validation_episodes": len(validation)}), flush=True)
    model.train()
    with (args.output / "train.jsonl").open("a") as log:
        for step in range(step + 1, config["steps"] + 1):
            optimizer.zero_grad(set_to_none=True)
            mean_loss = 0.0
            for episode in random.choices(train_data, k=config["episodes_per_step"]):
                losses = [answer_loss(model, tokenizer, event["question"], event["answer"], memory)
                          for event, memory, _ in episode_questions(model, tokenizer, episode, config["source_window"])]
                loss = torch.stack(losses).mean() / config["episodes_per_step"]
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Non-finite training loss at step {step}")
                loss.backward()
                mean_loss += float(loss.detach())
                del losses, loss
            grad_norm = torch.nn.utils.clip_grad_norm_(parameters, config["clip_norm"], error_if_nonfinite=True)
            optimizer.step()
            row = {"step": step, "train_ce": mean_loss, "grad_norm": float(grad_norm)}
            if step % config["validation_every"] == 0 or step == config["steps"]:
                score = validation_loss(model, tokenizer, validation, config)
                if not math.isfinite(score):
                    raise FloatingPointError("Non-finite validation loss")
                improved = score < best
                best = min(best, score)
                row["validation_ce"] = score
                payload = {
                    "format_version": 1, "config": config, "step": step,
                    "model_state": model.trainable_state_dict(), "optimizer_state": optimizer.state_dict(),
                    "manifest_sha256": manifest_hash, "output_dir": str(args.output.resolve()),
                    "best_validation_ce": best, "python_rng": random.getstate(),
                    "torch_rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state_all() if args.device.startswith("cuda") else None,
                    "provenance": provenance,
                }
                save_checkpoint(args.output / "last.pt", payload)
                if improved:
                    save_checkpoint(args.output / "best.pt", payload)
            log.write(json.dumps(row) + "\n")
            log.flush()
            print(json.dumps(row), flush=True)
    model.close()


LOCATIONS = ("bathroom", "bedroom", "garden", "hallway", "kitchen", "office")


def counterfactual(episode):
    # A bijection preserves all QA1 movement semantics and changes every answer.
    mapping = dict(zip(LOCATIONS, LOCATIONS[1:] + LOCATIONS[:1]))
    pattern = re.compile(r"\b(" + "|".join(LOCATIONS) + r")\b")
    changed = json.loads(json.dumps(episode))
    for event in changed["events"]:
        for field in ("text", "question", "answer"):
            if field in event:
                event[field] = pattern.sub(lambda match: mapping[match[0]], event[field])
        if event["type"] == "question" and event["answer"] not in LOCATIONS:
            raise ValueError("Counterfactual control requires the standard QA1 location vocabulary")
    return changed


def normalized(text):
    return text.strip().lower().rstrip(".?!")


@torch.no_grad()
def evaluate(args):
    oracle = getattr(args, "oracle_support", False)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    config = checkpoint["config"]
    if digest(args.data_dir / "manifest.json") != checkpoint["manifest_sha256"]:
        raise ValueError("Evaluation requires the training dataset manifest")
    episodes = read_split(args.data_dir, args.split)
    if args.split == "train":
        episodes = checkpoint_training_subset(episodes, checkpoint)
    episodes = random.Random(config["seed"]).sample(episodes, len(episodes))
    if args.limit:
        episodes = episodes[:args.limit]
    model, tokenizer = load_model(config, args.device)
    model.load_trainable_state_dict(checkpoint["model_state"])
    model.eval()
    args.output.mkdir(parents=True, exist_ok=False)
    # Select a foreign episode with exactly the same visible record count.
    donors = defaultdict(list)
    for episode in episodes:
        for event in episode["events"]:
            if event["type"] == "question":
                donors[event["visible_record_count"]].append((episode, event["event_id"]))
    totals = defaultdict(lambda: {"count": 0, "correct": 0})
    skipped_shuffles = 0
    with (args.output / "predictions.jsonl").open("w") as stream:
        for episode in episodes:
            original_answers = {event["event_id"]: event["answer"] for event in episode["events"] if event["type"] == "question"}
            variants = (("original", episode),) if oracle else (("original", episode), ("counterfactual", counterfactual(episode)))
            for variant, data in variants:
                for event, memory, story in episode_questions(model, tokenizer, data, config["source_window"]):
                    conditions = [(variant + "_memory", memory, None, None),
                                  (variant + "_full_context", None, story, None)]
                    if oracle:
                        selected = supporting_memory(memory, event["supporting_record_indices"],
                                                     config.get("vectors_per_sentence", 1))
                        conditions = [("original_memory", memory, None, None),
                                      ("oracle_support_memory", selected, None, None)]
                    elif variant == "original":
                        conditions.append(("null_memory", None, None, None))
                        donor = next(((item, event_id) for item, event_id in donors[event["visible_record_count"]]
                                      if item["episode_id"] != episode["episode_id"]), None)
                        if donor:
                            for donor_event, donor_memory, _ in episode_questions(model, tokenizer, donor[0], config["source_window"]):
                                if donor_event["event_id"] == donor[1]:
                                    conditions.append(("shuffled_memory", donor_memory, None, donor[0]["episode_id"]))
                                    break
                        else:
                            skipped_shuffles += 1
                    for condition, state, source, donor_id in conditions:
                        prediction = generate_answer(model, tokenizer, event["question"], state, config["max_new_tokens"], source)
                        correct = normalized(prediction) == normalized(event["answer"])
                        totals[condition]["count"] += 1
                        totals[condition]["correct"] += int(correct)
                        row = {"episode_id": episode["episode_id"], "event_id": event["event_id"],
                               "condition": condition, "question": event["question"], "answer": event["answer"],
                               "original_answer": original_answers[event["event_id"]],
                               "prediction": prediction, "correct": correct, "donor_episode_id": donor_id,
                               "records": event["visible_record_count"],
                               "memory_vectors": memory.keys.shape[1],
                               "memory_bytes": memory.keys.numel() * memory.keys.element_size() + memory.values.numel() * memory.values.element_size()}
                        if oracle:
                            row["supporting_record_indices"] = event["supporting_record_indices"]
                            row["memory_vectors"] = state.keys.shape[1]
                            row["memory_bytes"] = (state.keys.numel() * state.keys.element_size()
                                                   + state.values.numel() * state.values.element_size())
                            row["read_records"] = state.keys.shape[1] // config.get("vectors_per_sentence", 1)
                        stream.write(json.dumps(row) + "\n")
                stream.flush()
            print(json.dumps({"evaluated_episode": episode["episode_id"]}), flush=True)
    for value in totals.values():
        value["exact_match"] = value["correct"] / value["count"]
    report = {"metrics": dict(totals), "skipped_shuffles": skipped_shuffles,
              "checkpoint_sha256": digest(args.checkpoint), "checkpoint_step": checkpoint["step"],
              "split": args.split, "episodes": len(episodes), "seed": config["seed"],
              "manifest_sha256": checkpoint["manifest_sha256"], "config": config,
              "shuffle_protocol": "first foreign episode in seeded order, matched visible record count; answer marginal not guaranteed"}
    if oracle:
        report["shuffle_protocol"] = None
        report["diagnostic"] = "oracle_support: gold supporting records only versus full original memory; identical encoding and stored positions; privileged retrieval, not deployable accuracy"
        report["source_hashes"] = {name: digest(Path(__file__).with_name(name)) for name in ("run.py", "model.py")}
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    model.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    for name in ("train", "evaluate"):
        command = subparsers.add_parser(name)
        command.add_argument("--data-dir", type=Path, required=True)
        command.add_argument("--output", type=Path, required=True)
        command.add_argument("--device", default="cuda")
        if name == "train":
            command.add_argument("--config", type=Path, default=Path(__file__).with_name("qa1.json"))
            command.add_argument("--resume", type=Path)
        else:
            command.add_argument("--checkpoint", type=Path, required=True)
            command.add_argument("--split", choices=("train", "validation", "test"), default="validation")
            command.add_argument("--limit", type=int, default=0, help="0 evaluates the entire split")
            command.add_argument("--oracle-support", action="store_true",
                                 help="Diagnostic only: compare full memory with gold supporting records; two conditions")
    args = parser.parse_args()
    if args.command == "evaluate" and args.limit < 0:
        parser.error("--limit must be nonnegative")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        parser.error("CUDA unavailable; CPU is intended for tiny smoke tests")
    (train if args.command == "train" else evaluate)(args)


if __name__ == "__main__":
    main()
