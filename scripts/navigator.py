"""Offline Navigator replay and paired retraining on the authors' public table."""

import argparse
import configparser
import csv
import json
import math
from collections import OrderedDict
from pathlib import Path
from statistics import fmean, pstdev

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

FLAGS = ("lObjDetected", "p1Detected", "fObjDetected", "p5Detected", "rObjDetected")
FEEDBACK = ("none", "left", "right", "both")
ACTIONS = ("forward", "yaw_left", "yaw_right")
BATCH_SIZE = 32
LR = 0.001


def encode(row, tolerance):
    angle = float(row["angle"])
    return [
        int(angle >= 0), int(abs(angle) >= tolerance),
        *(int(row[k]) for k in FLAGS),
        *(int(row["vlm_feedback"] == k) for k in FEEDBACK),
        *(int(int(row["prev_action"]) == k) for k in range(3)),
    ]


def rule_based(row, tolerance):
    """Equivalent to selectActionRuleBased, with recorded feedback replacing the API."""
    angle = float(row["angle"])
    left, p1, front, p5, right = [int(row[k]) for k in FLAGS]
    towards_target = 1 if angle < 0 else 2
    if front:
        action = {"left": 1, "right": 2}.get(row["vlm_feedback"], towards_target)
    elif (angle < 0 and (left or p1)) or (angle > 0 and (right or p5)):
        action = 0
    else:
        # Upstream rule uses >, while the learned model's input uses >=.
        action = towards_target if abs(angle) > tolerance else 0
    if (int(row["prev_action"]), action) in ((1, 2), (2, 1)):
        return 0
    return action


def read_rows(upstream):
    with (upstream / "vlm_nav/dataset/train_data.csv").open(newline="") as f:
        return list(csv.DictReader(f))


def load_table(upstream):
    config = configparser.ConfigParser()
    config.read(upstream / "config.ini")
    yaw = config.getfloat("Settings", "YAW_ANGLE")
    rows = read_rows(upstream)
    x = torch.tensor([encode(row, math.radians(yaw)) for row in rows], dtype=torch.float32)
    y = torch.tensor([int(row["action"]) for row in rows])
    return x, y, yaw


def navigator():
    # Parameter names match the upstream state_dict without importing AirSim.
    return nn.Sequential(OrderedDict([
        ("fc1", nn.Linear(14, 16)), ("relu1", nn.ReLU()),
        ("fc2", nn.Linear(16, 16)), ("relu2", nn.ReLU()),
        ("fc3", nn.Linear(16, 3)),
    ]))


def state_ids(x):
    """One integer per binary feature vector, independent of the action label."""
    return x.long() @ (1 << torch.arange(x.shape[1]))


def split(ids, mode, seed):
    if mode == "state10":
        # Clear the four feedback bits before grouping either arm of the ablation.
        ids = ids & ~(0b1111 << 7)
    groups = torch.arange(len(ids)) if mode == "row" else ids.unique()
    # Like random_split with lengths [floor(0.8*n), n-floor(0.8*n)].
    order = torch.randperm(len(groups), generator=torch.Generator().manual_seed(seed))
    cut = int(0.8 * len(groups))
    if mode == "row":
        return order[:cut], order[cut:]
    in_train = torch.isin(ids, groups[order[:cut]])
    return torch.where(in_train)[0], torch.where(~in_train)[0]


def overlap(ids, train, val):
    seen = torch.isin(ids[val], ids[train].unique())
    return {
        "train_states": ids[train].unique().numel(),
        "val_states": ids[val].unique().numel(),
        "shared_states": ids[val][seen].unique().numel(),
        "seen_val_rows": int(seen.sum()),
        "seen_val_fraction": int(seen.sum()) / len(val),
    }


def metrics(y, pred):
    matrix = torch.bincount(3 * y + pred, minlength=9).reshape(3, 3)
    # Rows are true actions, columns predicted actions. An absent class gets F1 = 0.
    f1 = 2 * matrix.diag().double() / (matrix.sum(0) + matrix.sum(1)).clamp_min(1)
    correct = int(matrix.diag().sum())
    return {
        "correct": correct,
        "accuracy": correct / len(y),
        "macro_f1": f1.mean().item(),
        "confusion": matrix.tolist(),
    }


def load_checkpoint(upstream):
    model = navigator()
    path = upstream / "vlm_nav/checkpoints/navigator_model.pth"
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.eval()


@torch.no_grad()
def replay(upstream, x, y, rule_predictions):
    model = load_checkpoint(upstream)
    pred = model(x).argmax(1)
    # Restrict the direction swap to observed features; keep the original labels.
    swapped = x.clone()
    swapped[:, [8, 9]] = x[:, [9, 8]]
    directional = x[:, 8:10].sum(1).bool()
    paired = directional & torch.isin(state_ids(swapped), state_ids(x).unique())
    swapped_pred = model(swapped[paired]).argmax(1)
    return {
        "parameters": sum(p.numel() for p in model.parameters()),
        "all_rows": metrics(y, pred),
        "disagreement_row_indices": torch.where(y != pred)[0].tolist(),
        "disagreements_with_rule": int((pred != rule_predictions).sum()),
        "swap_left_right": {
            "directional_rows": int(directional.sum()),
            "paired_rows": int(paired.sum()),
            "original_correct": int((pred[paired] == y[paired]).sum()),
            "swapped_correct_vs_original_labels": int((swapped_pred == y[paired]).sum()),
            "prediction_changes": int((swapped_pred != pred[paired]).sum()),
        },
    }


def fit(x, y, train, val, seed, epochs):
    torch.manual_seed(seed)
    model = navigator()
    optim = torch.optim.Adam(model.parameters(), lr=LR)
    target = F.one_hot(y, num_classes=3).float()
    loader = DataLoader(
        TensorDataset(x[train], target[train]), batch_size=BATCH_SIZE, shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    val_batches = list(zip(x[val].split(BATCH_SIZE), target[val].split(BATCH_SIZE)))
    best = None
    for epoch in range(1, epochs + 1):
        model.train()
        for features, labels in loader:
            optim.zero_grad()
            F.cross_entropy(model(features), labels).backward()
            optim.step()

        model.eval()
        with torch.no_grad():
            logits = [model(batch) for batch, _ in val_batches]
            # Preserve the upstream checkpoint criterion, including the short final batch.
            loss = fmean(F.cross_entropy(z, t).item() for z, (_, t) in zip(logits, val_batches))
            if best is None or loss < best["loss"] or epoch == epochs:
                # Count individual rows, not batches times 32 as in the upstream printout.
                scores = metrics(y[val], torch.cat(logits).argmax(1))
                current = {"epoch": epoch, "loss": loss, **scores}
                if best is None or loss < best["loss"]:
                    best = current
    return {"best": best, "final": current}


def summarize(runs):
    def stats(values):
        return {"mean": fmean(values), "std": pstdev(values)}

    return {
        phase: {
            key: stats([run[phase][key] for run in runs])
            for key in ("accuracy", "macro_f1")
        }
        for phase in ("best", "final")
    }


def label_summary(ids, y):
    """Count within-table conflicts. Per-state majority votes bound deterministic fits."""
    states, index = ids.unique(return_inverse=True)
    counts = torch.bincount(index * 3 + y, minlength=len(states) * 3).reshape(-1, 3)
    conflicts = states[(counts > 0).sum(1) > 1]
    return len(states), conflicts, int(counts.amax(1).sum())


def describe_inputs(x, y):
    masked = x.clone()
    masked[:, 7:11] = 0
    n, conflicts, ceiling = label_summary(state_ids(x), y)
    n10, conflicts10, ceiling10 = label_summary(state_ids(masked), y)
    data = {
        "rows": len(y), "states": n,
        "states_with_conflicting_labels": len(conflicts),
        "max_correct_for_deterministic_14_bit_mapping": ceiling,
        "states_without_feedback": n10,
        "states_with_conflicting_labels_without_feedback": len(conflicts10),
        "max_correct_for_deterministic_10_bit_mapping": ceiling10,
        "action_counts": torch.bincount(y).tolist(),
        "feedback_counts": dict(zip(FEEDBACK, x[:, 7:11].sum(0).long().tolist())),
    }
    return data, masked, conflicts


def experiment(upstream, seeds, epochs):
    x, y, yaw = load_table(upstream)
    ids = state_ids(x)
    data, masked, conflicts = describe_inputs(x, y)
    rule = torch.tensor([rule_based(row, math.radians(yaw)) for row in read_rows(upstream)])
    report = {
        "settings": {
            "seeds": seeds, "epochs": epochs, "batch_size": BATCH_SIZE,
            "optimizer": "Adam", "learning_rate": LR, "yaw_threshold_degrees": yaw,
            "actions": ACTIONS, "std": "population",
            "grouping": {"row": "random rows", "state": "14 bits", "state10": "10 non-feedback bits"},
            "best": "minimum mean of validation batch losses; first epoch on ties",
        },
        "data": data,
        "rule_with_recorded_feedback": metrics(y, rule),
        "checkpoint": replay(upstream, x, y, rule),
        "experiments": {},
    }
    for mode in ("row", "state", "state10"):
        splits = [(seed, *split(ids, mode, seed)) for seed in seeds]
        for condition, features in (("full", x), ("no_feedback", masked)):
            runs = []
            effective_ids = state_ids(features)
            for seed, train, val in splits:
                result = fit(features, y, train, val, seed, epochs)
                runs.append({
                    "seed": seed, "train_rows": len(train), "val_rows": len(val),
                    "conflicting_states_in_val": int(torch.isin(conflicts, ids[val]).sum()),
                    "overlap_original": overlap(ids, train, val),
                    "overlap_effective": overlap(effective_ids, train, val),
                    **result,
                })
                print(f"{mode}/{condition} seed={seed} best={result['best']['accuracy']:.4%} "
                      f"final={result['final']['accuracy']:.4%}", flush=True)
            report["experiments"][f"{mode}/{condition}"] = {
                "summary": summarize(runs), "runs": runs,
            }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, default=Path(".cache/upstream"))
    parser.add_argument("--output", type=Path, default=Path("results/navigator.json"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--epochs", type=int, default=100)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    torch.set_num_threads(1)
    report = experiment(args.upstream, args.seeds, args.epochs)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
