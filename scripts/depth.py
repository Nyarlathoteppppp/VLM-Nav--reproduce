"""Replay the logged scene JPEGs through the authors' Depth Anything V2 pipeline."""

import argparse
import json
import sys
from pathlib import Path
from statistics import fmean

import cv2
import numpy as np
import torch
from torch.nn import functional as F
from torchvision.transforms import Compose


def pair_frames(episode):
    """Pair exact file names, then sort numerically (2.jpg precedes 10.jpg)."""
    scenes = {p.name for p in (episode / "scene").glob("*.jpg")}
    depths = {p.name for p in (episode / "depth").glob("*.jpg")}
    if not scenes or scenes != depths:
        raise ValueError(f"Expected paired scene/depth JPEGs in {episode}, unmatched: {scenes ^ depths}")
    return sorted(scenes, key=lambda name: int(Path(name).stem))


def patch_means(raw):
    """The five 40x50 windows used by vlm_navigation.py, before log scaling."""
    h, w = raw.shape
    top = (h - 40) // 2
    centers = (25, w // 3, w // 2, 2 * (w // 3), w - 25)
    return [float(raw[top:top + 40, x - 25:x + 25].mean()) for x in centers]


def log_gray(raw):
    """Recreate playground.py's per-frame inverted grayscale, before JPEG encoding."""
    spread = raw.max() - raw.min()
    if spread == 0:
        raise ValueError("Constant depth has no min-max scale")
    return 255 - ((raw - raw.min()) / spread) * 255


def compare(predicted, reference):
    if predicted.shape != reference.shape:
        raise ValueError(f"Shape mismatch: {predicted.shape} vs {reference.shape}")
    a, b = predicted.astype(np.float64).ravel(), reference.astype(np.float64).ravel()
    # Correlation is undefined for a constant image. MAE still has meaning.
    corr = float(np.corrcoef(a, b)[0, 1]) if np.ptp(a) and np.ptp(b) else None
    return {"pearson": corr, "mae_gray": float(np.abs(a - b).mean())}


def load_model(upstream, weights):
    # Import only the pinned model package. The AirSim controller is never started.
    sys.path.insert(0, str(upstream.resolve()))
    try:
        from depth_anything_v2.dpt import DepthAnythingV2
        from depth_anything_v2.util.transform import NormalizeImage, PrepareForNet, Resize
    finally:
        sys.path.pop(0)

    model = DepthAnythingV2(encoder="vits", features=64, out_channels=[48, 96, 192, 384])
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    transform = Compose([
        Resize(width=252, height=140, resize_target=False, keep_aspect_ratio=True,
               ensure_multiple_of=14, resize_method="lower_bound",
               image_interpolation_method=cv2.INTER_CUBIC),
        NormalizeImage(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        PrepareForNet(),
    ])
    return model.eval(), transform


@torch.inference_mode()
def predict(scene, model, transform):
    # The log writer passes the same scene array to estimate_depthmap and imwrite.
    # Keep the imread channel order. Generic infer_image() swaps it and resizes to 518.
    image = transform({"image": scene / 255})["image"]
    depth = model(torch.from_numpy(image).unsqueeze(0))
    return F.interpolate(depth[:, None], (144, 256), mode="bilinear", align_corners=False)[0, 0].numpy()


def replay(upstream, weights, episode, preview=None):
    folder = upstream / "vlm_nav" / "flight_log" / episode
    names = pair_frames(folder)
    model, transform = load_model(upstream, weights)
    frames = []
    if preview:
        preview.mkdir(parents=True, exist_ok=True)
    for name in names:
        scene = cv2.imread(str(folder / "scene" / name), cv2.IMREAD_COLOR)
        reference = cv2.imread(str(folder / "depth" / name), cv2.IMREAD_GRAYSCALE)
        if scene is None or reference is None:
            raise ValueError(f"Could not decode pair {name} in {folder}")
        raw = predict(scene, model, transform)
        gray = log_gray(raw)
        frames.append({"frame": int(Path(name).stem), "patch_means": patch_means(raw),
                       **compare(gray, reference)})
        if preview:
            panels = [reference, np.rint(gray).astype(np.uint8)]
            strip = np.hstack([scene, *(cv2.cvtColor(a, cv2.COLOR_GRAY2BGR) for a in panels)])
            cv2.imwrite(str(preview / (Path(name).stem + ".png")), strip)
    correlations = [f["pearson"] for f in frames if f["pearson"] is not None]
    return {
        "model": "Depth Anything V2 Small (ViT-S)",
        "episode": episode,
        "comparison": "Per-frame normalized, inverted prediction vs logged depth JPEG (0-255), not meters",
        "patch_means_units": "raw relative depth, left to right, before normalization",
        "frame_count": len(frames),
        "pearson_count": len(correlations),
        "mean_pearson": fmean(correlations) if correlations else None,
        "mean_mae_gray": fmean(f["mae_gray"] for f in frames),
        "frames": frames,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, default=Path(".cache/upstream"))
    parser.add_argument("--weights", type=Path, default=Path(".cache/depth_anything_v2_vits.pth"))
    parser.add_argument("--episode", default="episode_1")
    parser.add_argument("--output", type=Path, default=Path("results/depth.json"))
    parser.add_argument("--preview", type=Path, help="Write scene | logged depth | predicted depth PNG strips")
    args = parser.parse_args()
    torch.set_num_threads(2)
    report = replay(args.upstream, args.weights, args.episode, args.preview)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"{report['frame_count']} frames, mean Pearson {report['mean_pearson']}, "
          f"mean gray MAE {report['mean_mae_gray']:.4f} -> {args.output}")


if __name__ == "__main__":
    main()
