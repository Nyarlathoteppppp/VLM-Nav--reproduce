"""Run all offline experiments on CPU. Never makes inference API calls."""

import argparse
import json
from pathlib import Path

import torch

from scripts import compare, depth, episode, fetch, inspect_frames, navigator


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path(".cache"))
    parser.add_argument("--output-dir", type=Path, help="Default: .cache/run or .cache/quick")
    parser.add_argument("--answers", type=Path, default=Path("results/comparison.json"),
                        help="Saved OpenRouter probe to feed into the action model")
    parser.add_argument("--quick", action="store_true", help="Use one epoch and one seed for a smoke test")
    args = parser.parse_args()
    output = args.output_dir or args.cache / ("quick" if args.quick else "run")
    output.mkdir(parents=True, exist_ok=True)

    def save(name, result):
        path = output / f"{name}.json"
        path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(f"Wrote {path}", flush=True)

    upstream, weights = fetch.prepare(args.cache)
    torch.set_num_threads(2)
    frames = depth.replay(upstream, weights, "episode_1", output / "preview")
    save("depth", frames)
    flight = episode.analyze(upstream, frames)
    save("episode", flight)
    torch.set_num_threads(1)
    saved = json.loads(args.answers.read_text())
    save("comparison_summary", compare.summarize(saved["responses"]))
    actions = episode.compare_actions(upstream, flight, saved)
    save("actions", actions)
    inspect_frames.build(upstream, flight, actions, saved, output / "inspection.html")
    print(f"Frame viewer: {output / 'inspection.html'}", flush=True)
    seeds, epochs = ([42], 1) if args.quick else ([42, 43, 44], 100)
    table = navigator.experiment(upstream, seeds, epochs)
    save("navigator", table)
    print(f"Checkpoint {table['checkpoint']['all_rows']['correct']}/{table['data']['rows']}; "
          f"Pearson {frames['mean_pearson']:.4f}; VLM triggers {flight['vlm_trigger_frames']}")
    if args.quick:
        print("Smoke test only. Omit --quick to reproduce training results.")


if __name__ == "__main__":
    main()
