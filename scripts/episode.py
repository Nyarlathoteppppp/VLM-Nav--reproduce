"""Join the recomputed depth windows to logged telemetry. Never move a vehicle."""

import argparse
import configparser
import csv
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from scripts.navigator import ACTIONS, FLAGS, encode, load_checkpoint, load_table, state_ids


def point(field):
    x, y = field.strip("[] ").split()
    return [float(x), float(y)]


def observations(rows, frames, tau, side_limit):
    # Step IDs come from the image names, not a lexicographic sort or a short zip.
    if [f["frame"] for f in frames] != list(range(len(rows))):
        raise ValueError("Need exactly one depth frame per log row in step order")
    for row, frame in zip(rows, frames):
        a, b, c, d, e = frame["patch_means"]
        flags = [float(row["left_distance"]) < side_limit, a > tau,
                 max(b, c, d) > tau, e > tau, float(row["right_distance"]) < side_limit]
        position, target = point(row["position"]), point(row["target"])
        yield {
            "frame": frame["frame"], "position": position, "target": target,
            "distance_m": math.dist(position, target),
            "angle": float(np.round(float(row["angle"]), 2)),
            "flags": dict(zip(FLAGS, flags)),
            "logged_collision": row["collided"] == "True",
        }


def features(step, previous, feedback, tolerance):
    row = dict(step["flags"], angle=step["angle"], prev_action=previous, vlm_feedback=feedback)
    return torch.tensor([encode(row, tolerance)], dtype=torch.float32)


@torch.inference_mode()
def predict_sequence(steps, model, tolerance, feedback=None):
    # Only the previous *predicted action* feeds back. Future observations stay fixed.
    previous = 0
    for step in steps:
        step["prev_action"] = ACTIONS[previous]
        direction = "none"
        if step["flags"]["fObjDetected"]:
            if not feedback or step["frame"] not in feedback:
                return step["frame"]
            direction = feedback[step["frame"]]
        x = features(step, previous, direction, tolerance)
        previous = int(model(x).argmax(1).item())
        step["prediction"] = ACTIONS[previous]
    return None


@torch.inference_mode()
def compare_actions(upstream, flight, comparison):
    """One-step interventions. Hold heading, sides and previous action fixed for both models."""
    x, _, yaw = load_table(upstream)
    observed = set(state_ids(x).tolist())
    model = load_checkpoint(upstream)
    results = []
    for step in flight["steps"]:
        forced = dict(step, flags=dict(step["flags"], fObjDetected=True))
        frame = step["frame"]
        row = {"frame": frame, "prev_action": step["prev_action"], "normal": step["prediction"]}
        previous = ACTIONS.index(step["prev_action"])
        for name, answer in comparison["responses"][f"log/{frame}"].items():
            direction = answer["direction"]
            vector = features(forced, previous, direction, math.radians(yaw))
            row[name] = {
                "feedback": direction, "action": ACTIONS[model(vector).argmax(1).item()],
                "input_in_training_table": state_ids(vector).item() in observed,
            }
        results.append(row)
    return {
        "scope": "Force front flag on each logged frame separately. No propagation of forced actions.",
        "changed_between_models": [r["frame"] for r in results if r["jev"]["action"] != r["deepseek"]["action"]],
        "steps": results,
    }


def analyze(upstream, depth):
    config = configparser.ConfigParser()
    config.read(upstream / "config.ini")
    settings = config["Settings"]
    tau = settings.getfloat("TAU")
    side = settings.getfloat("TAU_D")
    tolerance = math.radians(settings.getfloat("YAW_ANGLE"))
    path = upstream / "vlm_nav/flight_log" / depth["episode"] / "flight_log.csv"
    with path.open(newline="") as log:
        rows = list(csv.DictReader(log))
    steps = list(observations(rows, depth["frames"], tau, side))
    stop = predict_sequence(steps, load_checkpoint(upstream), tolerance)
    distances = [s["distance_m"] for s in steps]
    return {
        "episode": depth["episode"], "frames": len(steps),
        "scope": "Fixed observations, predicted previous action initialized to forward. No simulator or action labels.",
        "thresholds": {"front_raw_gt": tau, "side_m_lt": side, "goal_m_lt": 3},
        "initial_distance_m": distances[0], "last_distance_m": distances[-1],
        "min_distance_m": min(distances), "frames_inside_goal": sum(d < 3 for d in distances),
        "logged_collision_rows": sum(s["logged_collision"] for s in steps),
        "max_front_patch_mean": max(max(f["patch_means"][1:4]) for f in depth["frames"]),
        "vlm_trigger_frames": [s["frame"] for s in steps if s["flags"]["fObjDetected"]],
        "stopped_for_missing_feedback_at": stop,
        "predicted_counts": dict(Counter(s["prediction"] for s in steps if "prediction" in s)),
        "steps": steps,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, default=Path(".cache/upstream"))
    parser.add_argument("--depth", type=Path, default=Path("results/depth.json"))
    parser.add_argument("--output", type=Path, default=Path("results/episode.json"))
    args = parser.parse_args()
    report = analyze(args.upstream, json.loads(args.depth.read_text()))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"{report['frames']} frames; VLM triggers {report['vlm_trigger_frames']} -> {args.output}")
