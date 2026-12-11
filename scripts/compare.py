"""Opt-in OpenRouter probe. With no --live flag this only evaluates saved answers."""

import argparse
import base64
import json
import os
import subprocess
import tempfile
import time
from collections import Counter
from pathlib import Path
from statistics import median

import cv2
import numpy as np

MODELS = {"jev": "typesafe/jev-1.14", "deepseek": "deepseek/deepseek-v4.1-flash-1017"}
QUESTION = ("This is a front-facing grayscale depth map. Darker means nearer. "
            "Compare open space on the left and right at mid-height. "
            "Which side offers more clearance around nearby obstacles?")
OPTIONS = {"left": "The left side is clearer.",
           "right": "The right side is clearer.",
           "both": "Both sides have roughly equal clearance."}
FLIP = {"left": "right", "right": "left", "both": "both"}


def stimulus(image):
    ok, buf = cv2.imencode(".png", image)
    if not ok:
        raise ValueError("Could not encode depth image")
    return "data:image/png;base64," + base64.b64encode(buf).decode("ascii")


def cases(upstream):
    folder = upstream / "vlm_nav/flight_log/episode_1/depth"
    for i in range(12):
        image = cv2.imread(str(folder / f"{i}.jpg"), cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise ValueError(f"Missing depth frame {i}")
        # Send exactly the same pixels to both APIs, with no metadata or labels.
        image = cv2.resize(image, (512, 288), interpolation=cv2.INTER_LINEAR)
        yield f"log/{i}", image
        yield f"mirror/{i}", cv2.flip(image, 1)
    # Two widths, three placements. A dark rectangle is nearer than the background.
    for half_width in (48, 88):
        for center, answer in [(128, "right"), (384, "left"), (256, "both")]:
            image = np.full((288, 512), 225, dtype=np.uint8)
            image[30:258, center-half_width:center+half_width] = 30
            yield f"control/{half_width}/{answer}", image


def request(name, image):
    part = {"type": "image_url", "image_url": {"url": stimulus(image)}}
    if name == "jev":
        return "alpha/decisions", {
            "model": MODELS[name],
            "state": [part],
            "questions": {"direction": {"type": "choice", "instructions": QUESTION, "criteria": OPTIONS}},
        }
    prompt = QUESTION + "\n" + "\n".join(f"{k}: {v}" for k, v in OPTIONS.items())
    prompt += '\nReturn only a JSON object with key "direction" and value "left", "right" or "both".'
    return "v1/chat/completions", {
        "model": MODELS[name], "temperature": 0, "max_tokens": 96,
        "reasoning": {"enabled": False}, "response_format": {"type": "json_object"},
        "messages": [{"role": "user", "content": [{"type": "text", "text": prompt}, part]}],
    }


def post_openrouter(endpoint, payload, key):
    # Keep credentials off the command line and exclude request IDs from exported results.
    with tempfile.TemporaryDirectory() as tmp:
        body = Path(tmp) / "body.json"
        body.write_text(json.dumps(payload))
        start = time.perf_counter()
        response = subprocess.run(
            ["curl", "-sS", "--fail-with-body", "--max-time", "90",
             f"https://openrouter.ai/api/{endpoint}", "-H", "@-", "-H", "Content-Type: application/json",
             "--data-binary", f"@{body}"],
            input=f"Authorization: Bearer {key}\n", capture_output=True, text=True,
        )
        elapsed = round(time.perf_counter() - start, 3)
    if response.returncode:
        error = response.stderr.strip()
        if response.stdout.startswith("{"):
            error = json.loads(response.stdout).get("error", {}).get("message", error)
        raise RuntimeError(f"{payload['model']} request failed: {error}")
    data = json.loads(response.stdout)
    if "error" in data:
        raise RuntimeError(data["error"]["message"])
    return data, elapsed


def ask(name, image, key):
    endpoint, payload = request(name, image)
    data, elapsed = post_openrouter(endpoint, payload, key)
    usage = data["usage"]
    result = {"model": data["model"], "seconds": elapsed, "cost_usd": usage.get("cost")}
    if name == "jev":
        answer = data["answers"]["direction"]
        result.update(direction=answer["choice"], probabilities=answer["probabilities"],
                      confidence=answer["confidence"])
    else:
        result["direction"] = json.loads(data["choices"][0]["message"]["content"])["direction"]
    if result["direction"] not in OPTIONS:
        raise ValueError(f"Unexpected {name} answer: {result['direction']}")
    return result


def summarize(responses):
    metrics = {}
    for name in MODELS:
        orig = [responses[f"log/{i}"][name]["direction"] for i in range(12)]
        mirror = [responses[f"mirror/{i}"][name]["direction"] for i in range(12)]
        controls = {k: v[name]["direction"] for k, v in responses.items() if k.startswith("control/")}
        directional = [i for i, label in enumerate(orig) if label != "both"]
        calls = [v[name] for v in responses.values()]
        costs = [c["cost_usd"] for c in calls]
        metrics[name] = {
            "directions_original": dict(Counter(orig)),
            "mirror_consistent": sum(FLIP[a] == b for a, b in zip(orig, mirror)),
            "directional_originals": len(directional),
            "directional_flips": sum(FLIP[orig[i]] == mirror[i] for i in directional),
            "controls_correct": sum(k.split("/")[-1] == v for k, v in controls.items()),
            "calls": len(calls), "median_wall_seconds": median(c["seconds"] for c in calls),
            "reported_cost_usd": round(sum(costs), 10) if None not in costs else None,
        }
    metrics["agreement_on_originals"] = sum(
        responses[f"log/{i}"]["jev"]["direction"] == responses[f"log/{i}"]["deepseek"]["direction"]
        for i in range(12)
    )
    return metrics


def collect(upstream, output, key):
    # Resume interrupted calls from the same probe. Start a separate output for a new run.
    setup = {"requested_models": MODELS, "question": QUESTION, "options": OPTIONS,
             "input": "12 logged grayscale JPEGs at 2x bilinear scale, their mirrors, 6 synthetic controls"}
    report = json.loads(output.read_text()) if output.exists() else {"setup": setup, "responses": {}}
    if report["setup"] != setup:
        raise ValueError("Use a fresh --output path for a different model or prompt")
    responses = report["responses"]
    output.parent.mkdir(parents=True, exist_ok=True)
    for index, (case, image) in enumerate(cases(upstream)):
        answers = responses.setdefault(case, {})
        # Alternate which provider goes first.
        for name in list(MODELS)[::1 if index % 2 == 0 else -1]:
            if name not in answers:
                answers[name] = ask(name, image, key)
                output.write_text(json.dumps(report, indent=2) + "\n")
                print(case, name, answers[name]["direction"], flush=True)
    report["summary"] = summarize(responses)
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="Bill OpenRouter for up to 60 requests")
    parser.add_argument("--upstream", type=Path, default=Path(".cache/upstream"))
    parser.add_argument("--output", type=Path, help="Live run output (resumable) or saved file to re-score")
    args = parser.parse_args()
    if args.live:
        key = os.environ.get("OPENROUTER_API_KEY")
        if not key:
            parser.error("Set OPENROUTER_API_KEY to use --live")
        report = collect(args.upstream, args.output or Path(".cache/comparison.json"), key)
    else:
        report = json.loads((args.output or Path("results/comparison.json")).read_text())
    print(json.dumps(summarize(report["responses"]), indent=2))


if __name__ == "__main__":
    main()
