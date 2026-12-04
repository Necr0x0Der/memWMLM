#!/usr/bin/env python3
"""Fit a fresh linear query-conditioned probe on disjoint families."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


class EntityLinearProbe(nn.Module):
    """One independent linear readout per first-mention entity reference."""

    def __init__(self, hidden_size: int, classes: int, max_refs: int = 10):
        super().__init__()
        self.classes = classes
        self.max_refs = max_refs
        self.readout = nn.Linear(hidden_size, max_refs * classes)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        hidden = features[:, :-self.max_refs]
        refs = features[:, -self.max_refs:].argmax(dim=-1)
        logits = self.readout(hidden).reshape(-1, self.max_refs, self.classes)
        return logits[torch.arange(len(refs), device=refs.device), refs]


def load(path: Path, field: str, control: str, seed: int):
    payload = torch.load(path, map_location="cpu", weights_only=False)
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
    refs = torch.tensor([row["entity_ref"] for row in rows], dtype=torch.long)
    labels = torch.tensor([row["target"] for row in rows], dtype=torch.long)
    classes = 11 if field == "previous_distinct_holder" else 10
    if int(refs.max()) >= 10 or int(labels.max()) >= classes:
        raise ValueError("Reference exceeds the probe class contract")
    features = torch.cat((vectors, F.one_hot(refs, 10).float()), dim=-1)
    return features, labels, rows, payload["provenance"]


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
    model = EntityLinearProbe(features.shape[-1] - 10, classes).to(device)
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
    if train_prov["variant"] != val_prov["variant"] or train_prov["checkpoint_sha256"] != val_prov["checkpoint_sha256"]:
        parser.error("Feature checkpoint mismatch")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    trials = []
    if args.control == "lexical":
        majority = Counter(train_y.tolist()).most_common(1)[0][0]
        predict = lambda rows: [row["room_mentions"][-1] if row["room_mentions"] else majority for row in rows]
        val_pred = predict(val_rows)
        val_scores = {"accuracy": sum(p == y for p, y in zip(val_pred, val_y.tolist())) / len(val_y),
                      "implicit_accuracy": None, "implicit_count": 0, "nll": None}
        implicit = [i for i, row in enumerate(val_rows) if row["provenance"] == "implicit_update"]
        val_scores["implicit_count"] = len(implicit)
        val_scores["implicit_accuracy"] = (sum(val_pred[i] == int(val_y[i]) for i in implicit) / len(implicit)
                                            if implicit else None)
        model = None
        selected_l2 = None
    else:
        best = None
        for l2 in (0.0, 0.01, 0.1):
            candidate = fit(train_x, train_y, l2, args.seed, args.epochs, device,
                            11 if args.field == "previous_distinct_holder" else 10)
            scores, preds = evaluate(candidate, val_x, val_y, val_rows, device)
            trials.append({"l2": l2, **scores})
            metric = scores["implicit_accuracy"] if scores["implicit_accuracy"] is not None else scores["accuracy"]
            key = (metric, -scores["nll"], l2)
            if best is None or key > best[0]:
                best = (key, l2, candidate, scores, preds)
        _, selected_l2, model, val_scores, val_pred = best

    args.output_dir.mkdir(parents=True, exist_ok=True)
    report = {"field": args.field, "control": args.control, "seed": args.seed, "epochs": args.epochs,
              "selected_l2": selected_l2, "validation": val_scores, "trials": trials,
              "train_provenance": train_prov, "validation_provenance": val_prov,
              "selection_metric": "implicit_accuracy_if_available_else_accuracy"}
    if model is not None:
        torch.save({"state_dict": model.cpu().state_dict(), "input_size": train_x.shape[1],
                    "architecture": "independent_linear_readout_per_entity_ref",
                    "report": report}, args.output_dir / "probe.pt")
    if args.test_features:
        test_x, test_y, test_rows, test_prov = load(args.test_features, args.field, args.control, args.seed + 2)
        if test_prov["variant"] != train_prov["variant"] or test_prov["checkpoint_sha256"] != train_prov["checkpoint_sha256"]:
            parser.error("Test feature checkpoint mismatch")
        if {r["family_id"] for r in test_rows} & ({r["family_id"] for r in val_rows} | {r["family_id"] for r in train_rows}):
            parser.error("Test families overlap training or validation")
        if model is None:
            test_pred = predict(test_rows)
            implicit = [i for i, row in enumerate(test_rows) if row["provenance"] == "implicit_update"]
            test_scores = {"accuracy": sum(p == y for p, y in zip(test_pred, test_y.tolist())) / len(test_y),
                           "implicit_accuracy": (sum(test_pred[i] == int(test_y[i]) for i in implicit) / len(implicit)
                                                 if implicit else None), "implicit_count": len(implicit)}
        else:
            model.to(device)
            test_scores, test_pred = evaluate(model, test_x, test_y, test_rows, device)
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
