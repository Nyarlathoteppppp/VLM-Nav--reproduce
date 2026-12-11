"""Replace the action FCN with a Jev Choice question on the same 14 binary inputs."""

import argparse
import json
import math
import os
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import fmean, median, pstdev

import torch

from scripts import navigator as nav
from scripts.compare import MODELS, post_openrouter

SETUP = {
    "model": MODELS["jev"],
    "instructions": (
        "Choose the next discrete action for a simulated drone navigating to a goal. "
        "Make progress toward the goal while avoiding obstacles and unnecessary "
        "left-right oscillation. Use the current observation and the previous action."
    ),
    "criteria": {
        "forward": "Move straight ahead.",
        "yaw_left": "Turn left in place.",
        "yaw_right": "Turn right in place.",
    },
    "fields": ["goal_side", "absolute_heading_error", "left_sensor", "front_left",
               "front_center", "front_right", "right_sensor",
               "visual_avoidance_advice", "previous_action"],
}


# Translate selectActionRuleBased into one fixed question for every state.
# The CSV has no angle exactly at 25 degrees, so its >= bit also represents >.
RULES = {
    **SETUP,
    "instructions": (
        "Choose the next simulated drone action by following this exact decision policy. "
        "Treat goal_side 'right or straight ahead' as right. Only front_center determines "
        "which branch to use.\n"
        "1. If front_center is obstacle, ignore all side sensors and heading magnitude. "
        "Use visual_avoidance_advice: left means yaw_left, right means yaw_right, "
        "both sides possible means turn toward goal_side.\n"
        "2. If front_center is clear, ignore visual advice. If absolute_heading_error is "
        "less than 25 degrees, choose forward. Otherwise turn toward goal_side ONLY if "
        "both sensors on the goal side are clear (left_sensor and front_left for left, "
        "right_sensor and front_right for right). If either is blocked, choose forward.\n"
        "3. FINAL OVERRIDE for both branches: if the proposed turn is opposite to "
        "previous_action, replace it with forward. Consecutive same-direction turns are allowed."
    ),
    "criteria": {
        "forward": (
            "Go straight if the rule proposes reversing the previous turn, OR if front_center "
            "is clear AND (the heading error is below 25 degrees OR the goal side is blocked). "
            "Always use forward if neither turn qualifies."
        ),
        "yaw_left": (
            "Allowed only if previous_action is NOT yaw_right AND one condition holds: "
            "(A) front_center is obstacle AND (advice is left OR advice is both with a left goal), "
            "OR (B) front_center is clear, goal is left, error is at least 25 degrees, "
            "left_sensor and front_left are both clear."
        ),
        "yaw_right": (
            "Allowed only if previous_action is NOT yaw_left AND one condition holds: "
            "(A) front_center is obstacle AND (advice is right OR advice is both with a right goal), "
            "OR (B) front_center is clear, goal is right, error is at least 25 degrees, "
            "right_sensor and front_right are both clear."
        ),
    },
}


def describe(bits):
    """Expand the one-hot and Boolean features into words, without the raw angle or label."""
    advice = ("no advice", "left", "right", "both sides possible")
    values = [
        "right or straight ahead" if bits[0] else "left",
        "at least 25 degrees" if bits[1] else "less than 25 degrees",
        *("obstacle" if flag else "clear" for flag in bits[2:7]),
        advice[bits[7:11].index(1)], nav.ACTIONS[bits[11:14].index(1)],
    ]
    return dict(zip(SETUP["fields"], values, strict=True))


def payload(bits, setup=SETUP):
    return {
        "model": setup["model"],
        "state": json.dumps(describe(bits)),
        "questions": {"action": {"type": "choice", "instructions": setup["instructions"],
                                 "criteria": setup["criteria"]}},
    }


def ask(bits, key, setup=SETUP):
    data, elapsed = post_openrouter("alpha/decisions", payload(bits, setup), key)
    answer = data["answers"]["action"]
    return {
        "model": data["model"], "choice": answer["choice"],
        "probabilities": answer["probabilities"], "confidence": answer["confidence"],
        "seconds": elapsed, "cost_usd": data["usage"].get("cost"),
    }


def state_keys(x):
    # Bit order matches navigator.encode, including all four feedback bits.
    return ["".join(map(str, row)) for row in x.int().tolist()]


def collect(keys, dest, key, workers, setup=SETUP):
    """Cache successful responses. A stopped run can continue with the same experiment."""
    states = sorted(set(keys))
    dest.parent.mkdir(exist_ok=True, parents=True)
    report = (json.loads(dest.read_text()) if dest.exists()
              else {"setup": setup, "responses": {}})
    if report["setup"] != setup:
        raise ValueError("Pick a new output file for a different experiment")
    answers = report["responses"]
    pending = [s for s in states if s not in answers]
    print(f"{len(states)} states, {len(pending)} requests remaining", flush=True)

    def query(state):
        return ask([int(b) for b in state], key, setup)

    def save():
        temp = dest.with_suffix(".tmp")
        temp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        temp.replace(dest)

    # Check credentials and response format before launching the concurrent requests.
    if pending:
        first = pending.pop(0)
        answers[first] = query(first)
        save()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        jobs = [(s, pool.submit(query, s)) for s in pending]
        for state, job in jobs:
            try:
                answers[state] = job.result()
            except (RuntimeError, ValueError, KeyError) as error:
                print(f"Missing state {state}: {error}", flush=True)
                continue
            if len(answers) % 25 == 0:
                save()
                print(f"{len(answers)}/{len(states)} received", flush=True)
    save()
    if set(answers) != set(states):
        raise RuntimeError("Incomplete or mismatched response set. Re-run --live to fill gaps.")
    return report


def score(x, y, report):
    """Evaluate each row, even where identical features have conflicting labels."""
    answers = report["responses"]
    keys = state_keys(x)
    pred = torch.tensor([nav.ACTIONS.index(answers[s]["choice"]) for s in keys])
    baseline = torch.zeros_like(y)
    feedback = {}
    for index, name in enumerate(nav.FEEDBACK):
        mask = x[:, 7 + index] == 1
        feedback[name] = {"rows": int(mask.sum()), "correct": int((pred[mask] == y[mask]).sum())}

    # Use the same validation indices as the state10 experiments in navigator.py.
    ids = nav.state_ids(x)
    splits = []
    for seed in (42, 43, 44):
        _, val = nav.split(ids, "state10", seed)
        splits.append({"seed": seed, "rows": len(val), **nav.metrics(y[val], pred[val])})
    scores = [s["accuracy"] for s in splits]
    costs = [v["cost_usd"] for v in answers.values()]
    return {
        "scope": "Zero-shot action classification on the public training table, recorded VLM feedback retained.",
        "models": dict(Counter(v["model"] for v in answers.values())),
        "rows": len(y), "distinct_inputs": len(set(keys)),
        "action_order": list(nav.ACTIONS),
        "confusion_layout": "rows = recorded action, columns = predicted action",
        "recorded_counts": y.bincount(minlength=3).tolist(),
        "predicted_counts": pred.bincount(minlength=3).tolist(),
        "jev": nav.metrics(y, pred), "always_forward": nav.metrics(y, baseline),
        "by_recorded_feedback": feedback,
        "state10_validation": {"runs": splits, "mean_accuracy": fmean(scores), "std": pstdev(scores)},
        "median_request_seconds": median(v["seconds"] for v in answers.values()),
        "reported_cost_usd": round(sum(costs), 10) if None not in costs else None,
    }


def paired_results(keys, y, baseline, guided, rows, tolerance):
    """Only after inference, compare the two cached choices and the executable rules."""
    counts = Counter()
    deviations = Counter()
    for key, label, row in zip(keys, y.tolist(), rows, strict=True):
        before = baseline["responses"][key]["choice"]
        after = guided["responses"][key]["choice"]
        truth = nav.ACTIONS[label]
        expected = nav.ACTIONS[nav.rule_based(row, tolerance)]
        counts[before == truth, after == truth] += 1
        counts["rule_hits"] += expected == truth
        if after != expected:
            deviations[key] += 1
            previous = nav.ACTIONS[int(row["prev_action"])]
            counts["immediate_reversals"] += (previous, after) in (
                ("yaw_right", "yaw_left"), ("yaw_left", "yaw_right"))
    return {
        "baseline": "Published goal-only Jev responses, same states and row weights",
        "wrong_to_correct": counts[False, True], "correct_to_wrong": counts[True, False],
        "both_correct": counts[True, True], "both_wrong": counts[False, False],
        "rule_matches_labels": counts["rule_hits"],
        "disagreements_with_executable_rule": sum(deviations.values()),
        "immediate_reversals": counts["immediate_reversals"],
        "disagreement_rows_by_state": dict(deviations.most_common()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, default=Path(".cache/upstream"))
    parser.add_argument("--live", action="store_true", help="Bill OpenRouter once per uncached state")
    parser.add_argument("--answers", type=Path, help="Cached answers or resumable live output")
    parser.add_argument("--rules", action="store_true", help="Give Jev the upstream decision policy")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--output", type=Path, help="Write the score report as JSON")
    args = parser.parse_args()
    torch.set_num_threads(1)
    x, y, yaw = nav.load_table(args.upstream)
    if yaw != 25:
        raise ValueError("The prompt describes the upstream 25-degree heading threshold")
    keys = state_keys(x)
    setup = RULES if args.rules else SETUP
    filename = "jev_rules_answers.json" if args.rules else "jev_answers.json"
    if args.live:
        key = os.environ.get("OPENROUTER_API_KEY")
        if not key:
            parser.error("Set OPENROUTER_API_KEY for live inference")
        report = collect(keys, args.answers or (Path(".cache") / filename), key, args.workers, setup)
    else:
        report = json.loads((args.answers or (Path("results") / filename)).read_text())
    if report["setup"] != setup:
        parser.error("Saved answers do not match the selected prompt. Check --rules and --answers.")
    metrics = score(x, y, report)
    if args.rules:
        metrics["scope"] = "Zero-shot Jev with explicit policy, original visual feedback retained."
        previous = json.loads(Path("results/jev_answers.json").read_text())
        metrics["paired"] = paired_results(
            keys, y, previous, report, nav.read_rows(args.upstream), math.radians(yaw))
    result = json.dumps(metrics, indent=2, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(result + "\n")
    print(result)


if __name__ == "__main__":
    main()
