"""Generate from a recursive MMDiT checkpoint, encoding each prompt batch once."""

import argparse
import hashlib
import json
from pathlib import Path

import torch

from t2i.vendor.looped_dit.pipeline import TextEncoder, to_pil

from .config import RecursiveConfig
from .model import RecursiveMMDiT
from .objective import euler_sample


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--prompts", type=Path, required=True, help="One prompt per line")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument(
        "--T",
        "--diffusion-steps",
        "--steps",
        dest="steps",
        type=int,
        default=100,
        help="Number of Euler updates",
    )
    parser.add_argument("--cfg-scale", type=float, default=6.0)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.batch_size < 1 or args.steps < 1:
        parser.error("Batch size and T must be positive")
    device = torch.device(args.device)
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError("Refusing to overwrite generated samples")
    prompts = [s.strip() for s in args.prompts.read_text().splitlines() if s.strip()]
    if not prompts:
        raise ValueError("No prompts provided")
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    cfg = RecursiveConfig.from_dict(ckpt["config"])
    model = RecursiveMMDiT(**cfg.model_kwargs())
    model.load_state_dict(ckpt["ema"])
    model = model.to(device).eval().requires_grad_(False)
    encoder = TextEncoder(cfg.text_encoder, cfg.prompt_length, device)
    torch.manual_seed(args.seed)
    args.output.mkdir(parents=True, exist_ok=True)
    for start in range(0, len(prompts), args.batch_size):
        ids, mask = encoder.tokenize(prompts[start : start + args.batch_size])
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            text = encoder.encode(ids, mask).to(torch.bfloat16 if device.type == "cuda" else torch.float32)
        pixels = euler_sample(model, text, mask, cfg, args.steps, args.cfg_scale)
        for i, image in enumerate(to_pil(pixels), start):
            image.save(args.output / f"{i:06d}.png")
    depths = cfg.schedule(args.steps).depths.tolist()
    manifest = {
        "checkpoint": str(args.checkpoint),
        "checkpoint_step": ckpt["step"],
        "weights": "ema",
        "prompts": str(args.prompts),
        "prompts_sha256": hashlib.sha256(args.prompts.read_bytes()).hexdigest(),
        "seed": args.seed,
        "count": len(prompts),
        "steps": args.steps,
        "unique_multimodal_blocks": cfg.num_blocks,
        "average_inference_depth": cfg.average_depth,
        "cfg_scale": args.cfg_scale,
        "depths": depths,
        "total_passes_per_cfg_branch": sum(depths),
        "text_encoded_once_per_prompt_batch": True,
        "training_schedule": ckpt["schedule"],
        "quality_metrics_computed": False,
    }
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
