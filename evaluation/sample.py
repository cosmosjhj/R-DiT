"""Sample ImageNet EMA checkpoints with Euler, DDIM or DDPM."""

import argparse
import json
import math
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path
from datetime import timedelta
from PIL import Image
import torch
import torch.distributed as dist

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "runtime"))
from flow_model import RecursiveDiT
from recipes import SD_VAE, SD_SCALE, SD_REVISION, load_recipe
from diffusion import DiscreteSchedule, DiscreteSampler
from sdvae import load_sdvae
from recursion_schedule import RecursionSchedule, euler_grid
from recursion_guidance import RecursionGuidance
from budget_schedule import MatchedEulerCFG
from transport import create_transport, Sampler
from autoencoder import load_vavae
from sample_archive import pack_images


def checkpoint_settings(config):
    """Read the released format or the one-layer adaptive R16 experiment format."""
    if config.get("recipe") == "sdvae":
        blocks = config["num_blocks"]
        if (
            config["model_type"] != f"rdit-{blocks}l-sdvae"
            or config["encoder_revision"] != SD_REVISION
            or config["latent_multiplier"] != SD_SCALE
        ):
            raise ValueError("Inconsistent SD-VAE checkpoint")
        return (
            blocks,
            config["recursion_capacity"],
            DiscreteSchedule.from_dict(config["recursion_schedule"]),
        )
    if config["model_type"] == "rdit-1l-adaptive-r16":
        saved = config["depth_schedule"]
        schedule = RecursionSchedule(num_time_points=config["canonical_points"], average=16)
        if (
            config["depth_mode"] != "dynamic"
            or config["average_depth"] != 16
            or config["distinct_layers"] != 1
            or saved["embedding_capacity"] != 24
            or saved["depths"] != schedule.inference_depths.tolist()
            or saved["exact_grid"] != euler_grid(schedule.num_time_points, 0.3).tolist()
        ):
            raise ValueError("Inconsistent one-layer adaptive R16 checkpoint")
        return 1, 24, schedule
    num_blocks = config.get("num_blocks", 7)
    if config["model_type"] != f"rdit-{num_blocks}l-dynamic":
        raise ValueError("Checkpoint architecture does not match its block count")
    schedule = RecursionSchedule.from_dict(config["recursion_schedule"])
    return num_blocks, config["recursion_capacity"], schedule


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--config", choices=("vavae", "sdvae"), default="vavae")
    p.add_argument("--sampler", choices=("ddim", "ddpm"), help="SD-VAE sampler (default ddim)")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--num-samples", type=int, default=50000)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--decoder", default=str(ROOT / "assets/decoder.pt"))
    steps = p.add_mutually_exclusive_group()
    steps.add_argument("--T", "--diffusion-steps", type=int, help="Number of sampling updates")
    steps.add_argument("--steps", type=int, help="Legacy grid point count (T + 1)")
    p.add_argument(
        "--cfg-scale", type=float, help="CFG scale (SD-VAE defaults to unguided class conditioning)"
    )
    p.add_argument("--expected-checkpoint-step", type=int, default=80000)
    p.add_argument(
        "--self-guidance",
        action="store_true",
        help="Use all-channel CFG and the previous recursion at the same flow time",
    )
    p.add_argument(
        "--sg-scale", type=float, help="Self-guidance scale (default 2, 1 disables the correction)"
    )
    p.add_argument("--sg-start", type=float, help="Inclusive start in flow time (default 0)")
    p.add_argument("--sg-end", type=float, help="Exclusive end in flow time (default 0.05)")
    a = p.parse_args(argv)
    if a.config == "sdvae":
        if a.self_guidance or a.steps is not None:
            p.error("Self-guidance and --steps are VA-VAE options. Use --T for SD-VAE.")
        a.sampler = a.sampler or "ddim"
        a.T = 250 if a.T is None else a.T
        if not 1 <= a.T <= 1000:
            p.error("SD-VAE requires 1 <= T <= 1000")
        if a.cfg_scale is None:
            a.cfg_scale = 0
        if 0 < a.cfg_scale < 1:
            p.error("For SD-VAE use scale 0 for class conditioning or a CFG scale >= 1")
    elif a.sampler:
        p.error("DDIM and DDPM require SD-VAE")
    elif a.T is not None:
        a.steps = a.T + 1
    elif a.steps is None:
        a.steps = 100 if a.self_guidance else 50
    if a.cfg_scale is None:
        a.cfg_scale = 2.0 if a.self_guidance else 10.0
    if not math.isfinite(a.cfg_scale) or a.cfg_scale < 0:
        p.error("CFG scale must be finite and nonnegative")
    if a.expected_checkpoint_step < 1:
        p.error("Checkpoint step must be positive")
    if a.expected_checkpoint_step == 160 and a.num_samples > 64:
        p.error("The 160-step probe is limited to 64 images")
    overrides = {
        key: value
        for key, value in (("scale", a.sg_scale), ("start", a.sg_start), ("end", a.sg_end))
        if value is not None
    }
    if overrides and not a.self_guidance:
        p.error("Use --self-guidance with --sg-scale, --sg-start or --sg-end")
    try:
        a.guidance = RecursionGuidance(**overrides) if a.self_guidance else None
    except ValueError as error:
        p.error(str(error))
    if a.steps is not None and a.steps < 2:
        p.error("T must be positive")
    if min(a.num_samples, a.batch_size) <= 0:
        p.error("Sample and batch sizes must be positive")
    return a


def build_sd_sampler(a, model, schedule, device, stats):
    if stats is not None:
        raise ValueError("SD-VAE checkpoints must use scaled, unnormalized latents")
    sampler = DiscreteSampler(a.T, schedule, a.sampler, device)
    decoder = load_sdvae(device, SD_VAE, SD_REVISION)

    def generate(z, y, batch_seed):
        # A separate stream per batch makes DDPM resume independent of skipped PNGs.
        generator = torch.Generator(device=device).manual_seed(2**31 + batch_seed)
        samples = sampler.sample(model, z, y, a.cfg_scale, generator)
        return decoder.decode(samples / SD_SCALE).sample

    return generate, dict(
        sampler=a.sampler,
        sampling_steps=a.T,
        timesteps=sampler.timesteps[::-1],
        depths=sampler.depths[::-1],
        cfg_channels=4 if a.cfg_scale > 1 else 0,
        decoder=SD_VAE,
        revision=SD_REVISION,
        latent_multiplier=SD_SCALE,
    )


def build_flow_sampler(a, model, schedule, device, stats):
    mean = stats["mean"].to(device)
    std = stats["std"].to(device)
    transport = create_transport(
        "Linear", "velocity", None, None, None, use_cosine_loss=True, use_lognorm=True
    )
    sample_fn = Sampler(transport).sample_ode(
        sampling_method="euler",
        num_steps=a.steps,
        atol=1e-6,
        rtol=1e-3,
        reverse=False,
        timestep_shift=0.3,
    )
    # The bound sampler exposes its original CPU grid, including the 0.3 shift.
    model_fn = MatchedEulerCFG(model, schedule, sample_fn.__self__.t, self_guidance=a.guidance)
    decoder = load_vavae(a.decoder, device)
    manifest = dict(
        ode="euler",
        num_time_points=a.steps,
        timestep_shift=0.3,
        cfg_interval_start=0.11,
        cfg_channels=32 if a.self_guidance else 3,
        decoder=str(Path(a.decoder).resolve()),
        normalization="checkpoint latent_stats: samples * std + mean",
        evaluation_depth_plan=model_fn.plan,
        depths_per_euler_evaluation=model_fn.depths,
        average_sampling_depth=sum(model_fn.depths) / len(model_fn.depths),
    )
    if a.guidance is not None:
        manifest["self_guidance"] = dict(**asdict(a.guidance), depth_gap=1)
        manifest["cfg_interval_end"] = 1.0

    def generate(z, y, batch_seed):
        z = torch.cat([z, z])
        y = torch.cat([y, torch.full_like(y, 1000)])
        model_fn.reset()
        samples = sample_fn(
            z, model_fn, y=y, cfg_scale=a.cfg_scale, cfg_interval=True, cfg_interval_start=0.11
        )[-1]
        model_fn.check_complete()
        samples = samples.chunk(2)[0] * std + mean
        decoded = decoder.decode(samples)
        return decoded

    return generate, manifest


def main():
    a = parse_args()
    rank = int(os.environ.get("RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    local = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local)
    device = torch.device("cuda", local)
    if world > 1:
        dist.init_process_group("nccl", timeout=timedelta(minutes=30), device_id=device)
    torch.set_grad_enabled(False)
    torch.manual_seed(rank)
    torch.backends.cuda.matmul.allow_tf32 = True
    checkpoint = torch.load(a.checkpoint, map_location="cpu", weights_only=False, mmap=True)
    config = checkpoint["config"]
    if checkpoint["step"] != a.expected_checkpoint_step:
        raise ValueError(
            f"Expected checkpoint step {a.expected_checkpoint_step}, got {checkpoint['step']}"
        )
    if config.get("recipe", "vavae") != a.config:
        raise ValueError("Select the same CONFIG used to train the checkpoint")
    recipe = load_recipe(a.config)
    num_blocks, capacity, schedule = checkpoint_settings(config)
    if capacity < max(schedule.depths):
        raise ValueError("Checkpoint capacity cannot cover its recursion schedule")
    model = (
        RecursiveDiT(
            config=a.config, qknorm=config["qknorm"], max_recursion_steps=capacity, num_blocks=num_blocks
        )
        .to(device)
        .eval()
    )
    model.load_state_dict(checkpoint["ema"], strict=True)
    stats = checkpoint["latent_stats"]
    step = checkpoint["step"]
    del checkpoint
    builder = build_sd_sampler if a.config == "sdvae" else build_flow_sampler
    generate, settings = builder(a, model, schedule, device, stats)
    out = Path(a.output)
    images = out / "images"
    images.mkdir(parents=True, exist_ok=True)
    manifest = dict(
        checkpoint=str(Path(a.checkpoint).resolve()),
        checkpoint_step=step,
        weight_source="ema",
        num_samples=a.num_samples,
        world_size=world,
        batch_size=a.batch_size,
        precision="float32 with TF32 matmul",
        seed_per_rank="rank",
        cfg_scale=a.cfg_scale,
        recursion=schedule.as_dict(),
        **settings,
    )
    manifest_path = out / "sampling-config.json"
    if rank == 0:
        if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
            raise ValueError("Existing sample directory has a different configuration")
        if not manifest_path.exists() and any(images.glob("*.png")):
            raise ValueError("Existing images have no sampling configuration")
        tmp = manifest_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(manifest, indent=2) + "\n")
        tmp.replace(manifest_path)
    if world > 1:
        dist.barrier()
    total_batch = a.batch_size * world
    iterations = math.ceil(a.num_samples / total_batch)
    started = time.monotonic()
    for iteration in range(iterations):
        indices = [iteration * total_batch + i * world + rank for i in range(a.batch_size)]
        z = torch.randn(a.batch_size, *recipe.latent_shape, device=device)
        y = torch.randint(0, 1000, (a.batch_size,), device=device)
        # Draw RNG for completed batches too, so an interrupted run can resume exactly.
        pending = [
            index
            for index in indices
            if index < a.num_samples and not (images / f"{index:06d}.png").exists()
        ]
        if pending:
            decoded = generate(z, y, iteration * world + rank)
            if not torch.isfinite(decoded).all():
                raise FloatingPointError("Nonfinite decoded samples")
            pixels = (
                torch.clamp(127.5 * decoded + 128.0, 0, 255)
                .permute(0, 2, 3, 1)
                .to("cpu", dtype=torch.uint8)
                .numpy()
            )
            for index, pixel in zip(indices, pixels):
                if index < a.num_samples:
                    path = images / f"{index:06d}.png"
                    tmp = path.with_suffix(".tmp")
                    Image.fromarray(pixel).save(tmp, format="PNG")
                    tmp.replace(path)
        if rank == 0 and ((iteration + 1) % 20 == 0 or iteration + 1 == iterations):
            elapsed = time.monotonic() - started
            print(f"Batch {iteration + 1:,}/{iterations:,}  {elapsed:.0f}s elapsed", flush=True)
    if world > 1:
        dist.barrier()
    if rank == 0:
        # Stream the identical uint8 pixels into NPZ without a second 9.2 GiB NPY file.
        target = out / f"samples-{a.num_samples}.npz"
        pack_images(images, target, a.num_samples)
        print(f"Saved {a.num_samples:,} images to {target}", flush=True)
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
