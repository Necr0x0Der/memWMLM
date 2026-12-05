#!/usr/bin/env python3
"""Fit separate fixed-question linear probes on disjoint story families."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


def load(path: Path, field: str, control: str, seed: int):
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if payload["provenance"].get("pooling") != "final_layer_last_sentence_token":
        raise ValueError(f"Features do not use the final story vector: {path}")
    selected = [index for index, row in enumerate(payload["rows"]) if row["field"] == field]
    if not selected:
        raise ValueError(f"No {field} targets in {path}")
    rows = [payload["rows"][i] for i in selected]
    vectors = payload["features"][selected].float()
    if control == "null":
        vectors.zero_()
    elif control == "shuffled":
        permutation = torch.randperm(len(vectors), generator=torch.Generator().manual_seed(seed))
        vectors = vectors[permutation]
    labels = torch.tensor([row["target"] for row in rows], dtype=torch.long)
    classes = 11 if field == "previous_distinct_holder" else 10
    if int(labels.max()) >= classes or int(labels.min()) < 0:
        raise ValueError("Label exceeds the probe class contract")
    if any("question" not in row for row in rows):
        raise ValueError("Features lack fixed-question labels; rerun extraction")
    if any(row["step"] != row["last_step"] for row in rows):
        raise ValueError("Features contain a nonfinal target")
    return vectors, labels, rows, payload["provenance"]


def evaluate(model, features, labels, rows, device):
    with torch.inference_mode():
        logits = model(features.to(device))
        predicted = logits.argmax(-1).cpu().tolist()
        nll = float(F.cross_entropy(logits, labels.to(device)))
    implicit = [i for i, row in enumerate(rows) if row["provenance"] == "implicit_update"]
    return {"accuracy": sum(p == y for p, y in zip(predicted, labels.tolist())) / len(rows),
            "implicit_accuracy": (sum(predicted[i] == int(labels[i]) for i in implicit) / len(implicit)
                                  if implicit else None), "implicit_count": len(implicit),
            "nll": nll}, predicted


def fit(features, labels, l2, seed, epochs, device, classes=10):
    torch.manual_seed(seed)
    model = nn.Linear(features.shape[-1], classes).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=l2)
    rng = torch.Generator().manual_seed(seed + 50000)
    model.train()
    for _ in range(epochs):
        for indices in torch.randperm(len(features), generator=rng).split(512):
            optimizer.zero_grad(set_to_none=True)
            logits = model(features[indices].to(device))
            loss = F.cross_entropy(logits, labels[indices].to(device))
            loss.backward()
            optimizer.step()
    model.eval()
    return model


def question_indices(rows: list[dict], question: str) -> list[int]:
    return [index for index, row in enumerate(rows) if row["question"] == question]


def same_model_features(left: dict, right: dict) -> bool:
    keys = ("variant", "checkpoint_sha256", "manifest_sha256", "model", "revision", "pooling")
    return all(left.get(key) == right.get(key) for key in keys)


def score_predictions(predictions, labels, rows, nll=None):
    implicit = [i for i, row in enumerate(rows) if row["provenance"] == "implicit_update"]
    return {"accuracy": sum(p == int(y) for p, y in zip(predictions, labels)) / len(rows),
            "implicit_accuracy": (sum(predictions[i] == int(labels[i]) for i in implicit) / len(implicit)
                                  if implicit else None),
            "implicit_count": len(implicit), "nll": nll}


def evaluate_bank(models, scalers, features, labels, rows, device):
    predictions = [None] * len(rows)
    weighted_nll = 0.0
    per_question = {}
    for question, model in models.items():
        indices = question_indices(rows, question)
        if not indices:
            raise ValueError(f"Missing question {question} in evaluation split")
        mean, scale = scalers[question]
        normalized = (features[indices] - mean) / scale
        scores, answers = evaluate(model, normalized, labels[indices],
                                   [rows[i] for i in indices], device)
        per_question[question] = scores
        weighted_nll += scores["nll"] * len(indices)
        for index, answer in zip(indices, answers):
            predictions[index] = answer
    if any(answer is None for answer in predictions):
        raise ValueError("An evaluation question has no fitted probe")
    scores = score_predictions(predictions, labels, rows, weighted_nll / len(rows))
    scores["per_question"] = per_question
    return scores, predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-features", type=Path, required=True)
    parser.add_argument("--validation-features", type=Path, required=True)
    parser.add_argument("--test-features", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--field", choices=("person_room", "object_room", "previous_distinct_room", "previous_distinct_holder"),
                        default="object_room")
    parser.add_argument("--control", choices=("real", "null", "shuffled", "lexical"), default="real")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=25)
    args = parser.parse_args()
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        parser.error("Output directory is not empty")
    if args.epochs < 1:
        parser.error("Epochs must be positive")
    train_x, train_y, train_rows, train_prov = load(args.train_features, args.field, args.control, args.seed)
    val_x, val_y, val_rows, val_prov = load(args.validation_features, args.field, args.control, args.seed + 1)
    if train_prov["split"] != "probe_train" or val_prov["split"] != "validation":
        parser.error("Expected probe_train and validation feature splits")
    if {r["family_id"] for r in train_rows} & {r["family_id"] for r in val_rows}:
        parser.error("Probe training and validation families overlap")
    if not same_model_features(train_prov, val_prov) or train_x.shape[1] != val_x.shape[1]:
        parser.error("Feature model, dataset or width mismatch")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    questions = sorted({row["question"] for row in train_rows})
    if {row["question"] for row in val_rows} != set(questions):
        parser.error("Fixed-question sets differ between probe training and validation")
    trials = {}
    selected_l2 = {}
    models = {}
    scalers = {}
    if args.control == "lexical":
        if args.field not in ("person_room", "object_room"):
            parser.error("Lexical room baseline only applies to current-room questions")
        majority = {question: Counter(train_y[question_indices(train_rows, question)].tolist()).most_common(1)[0][0]
                    for question in questions}
        def predict(rows):
            return [row["room_mentions"][-1] if row["room_mentions"] else majority[row["question"]]
                    for row in rows]
        val_pred = predict(val_rows)
        val_scores = score_predictions(val_pred, val_y, val_rows)
    else:
        for question in questions:
            train_indices = question_indices(train_rows, question)
            val_indices = question_indices(val_rows, question)
            mean = train_x[train_indices].mean(dim=0)
            scale = train_x[train_indices].std(dim=0, unbiased=False).clamp_min(1e-6)
            scalers[question] = (mean, scale)
            normalized_train = (train_x[train_indices] - mean) / scale
            normalized_val = (val_x[val_indices] - mean) / scale
            best = None
            trials[question] = []
            for l2 in (0.0, 0.01, 0.1):
                candidate = fit(normalized_train, train_y[train_indices], l2,
                                args.seed, args.epochs, device,
                                11 if args.field == "previous_distinct_holder" else 10)
                scores, _ = evaluate(candidate, normalized_val, val_y[val_indices],
                                     [val_rows[i] for i in val_indices], device)
                trials[question].append({"l2": l2, **scores})
                metric = scores["implicit_accuracy"] if scores["implicit_accuracy"] is not None else scores["accuracy"]
                key = (metric, -scores["nll"], l2)
                if best is None or key > best[0]:
                    best = (key, l2, candidate)
            _, selected_l2[question], models[question] = best
        val_scores, val_pred = evaluate_bank(models, scalers, val_x, val_y, val_rows, device)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    report = {"field": args.field, "control": args.control,
              "seed": args.seed, "epochs": args.epochs,
              "questions": questions, "selected_l2": selected_l2, "validation": val_scores, "trials": trials,
              "train_provenance": train_prov, "validation_provenance": val_prov,
              "selection_metric": "implicit_accuracy_if_available_else_accuracy",
              "normalization": "per_question_train_only_mean_std"}
    if models:
        torch.save({"state_dicts": {question: model.cpu().state_dict() for question, model in models.items()},
                    "scalers": {question: {"mean": mean, "scale": scale}
                                for question, (mean, scale) in scalers.items()},
                    "input_size": train_x.shape[1],
                    "architecture": "one_linear_probe_per_fixed_question_no_query_input",
                    "report": report}, args.output_dir / "probe.pt")
    if args.test_features:
        test_x, test_y, test_rows, test_prov = load(args.test_features, args.field, args.control, args.seed + 2)
        if not same_model_features(train_prov, test_prov) or train_x.shape[1] != test_x.shape[1]:
            parser.error("Test feature model, dataset or width mismatch")
        if {r["family_id"] for r in test_rows} & ({r["family_id"] for r in val_rows} | {r["family_id"] for r in train_rows}):
            parser.error("Test families overlap training or validation")
        if {row["question"] for row in test_rows} != set(questions):
            parser.error("Fixed-question sets differ in test features")
        if not models:
            test_pred = predict(test_rows)
            test_scores = score_predictions(test_pred, test_y, test_rows)
        else:
            for model in models.values():
                model.to(device)
            test_scores, test_pred = evaluate_bank(models, scalers, test_x, test_y, test_rows, device)
        report["test"] = test_scores
        report["test_provenance"] = test_prov
        with (args.output_dir / "predictions.jsonl").open("w") as handle:
            for row, gold, predicted in zip(test_rows, test_y.tolist(), test_pred):
                handle.write(json.dumps({**row, "gold": gold, "predicted": predicted,
                                         "correct": int(gold == predicted),
                                         "variant": test_prov["variant"],
                                         "checkpoint_seed": test_prov.get("checkpoint_seed"),
                                         "split": test_prov["split"]}) + "\n")
    (args.output_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"output": str(args.output_dir), "validation": val_scores,
                      "test": report.get("test")}))


if __name__ == "__main__":
    main()
