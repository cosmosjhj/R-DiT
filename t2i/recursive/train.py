"""Train or benchmark a recursive MMDiT with a frozen text encoder."""

import argparse
import contextlib
import copy
import hashlib
import json
import math
import os
import random
import signal
import statistics
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from t2i.vendor.looped_dit.data import make_loader
from t2i.vendor.looped_dit.pipeline import TextEncoder
from t2i.vendor.looped_dit.utils import (
    atomic_save,
    init_distributed,
    learning_rate,
    rank,
    seed_everything,
    update_ema,
    world_size,
)

from .config import RecursiveConfig
from .model import RecursiveMMDiT
from .objective import training_loss


def parameter_digest(model):
    digest = hashlib.sha256()
    for name, value in model.state_dict().items():
        digest.update(name.encode())
        digest.update(str(value.shape).encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def rng_state(device):
    state = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": (state[0], state[1].tolist(), state[2], state[3], state[4]),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state() if device.type == "cuda" else None,
    }


def restore_rng(state):
    random.setstate(state["python"])
    n = state["numpy"]
    np.random.set_state((n[0], np.asarray(n[1], dtype=np.uint32), n[2], n[3], n[4]))
    torch.set_rng_state(state["torch"])
    if state["cuda"] is not None:
        torch.cuda.set_rng_state(state["cuda"])


def save_checkpoint(out, step, model, ema, optimizer, cfg, schedule):
    states = [None] * world_size()
    dist.all_gather_object(states, rng_state(next(model.parameters()).device))
    path = out / "checkpoints" / f"checkpoint_{step:07d}.pt"
    if rank() == 0:
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic_save(
            {
                "step": step,
                "model": model.state_dict(),
                "ema": ema.state_dict(),
                "optimizer": optimizer.state_dict(),
                "config": cfg.to_dict(),
                "schedule": schedule.manifest(),
                "rng_by_rank": states,
                "data_resume": "Fresh deterministic loader epoch seeded by saved update; not exact data replay",
            },
            path,
        )
        if cfg.keep_last > 0:
            for old in sorted(path.parent.glob("checkpoint_*.pt"))[: -cfg.keep_last]:
                saved_step = int(old.stem.split("_")[-1])
                if cfg.ckpt_keep_every <= 0 or saved_step % cfg.ckpt_keep_every:
                    old.unlink()
    dist.barrier()
    return path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--micro-batch", type=int)
    parser.add_argument("--L", "--num-blocks", dest="num_blocks", type=int, help="Shared MMDiT blocks")
    parser.add_argument(
        "--R",
        "--recursion-steps",
        dest="recursion_steps",
        type=int,
        help="Passes per prediction (mean for adaptive mode)",
    )
    parser.add_argument("--depth-mode", choices=("fixed", "adaptive"))
    parser.add_argument("--depth-span", type=int, help="Adaptive ramp from R - span to R + span")
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument("--execute-training", action="store_true")
    parser.add_argument("--steps", type=int, default=65)
    parser.add_argument("--warmup-steps", type=int, default=5)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument(
        "--dry-run", action="store_true", help="Check configuration and show the planned budget offline"
    )
    restart = parser.add_mutually_exclusive_group()
    restart.add_argument("--resume", type=Path)
    restart.add_argument(
        "--finetune-from",
        type=Path,
        help="Continue a pretrained model on a new dataset in a fresh directory",
    )
    args = parser.parse_args()
    if sum([args.dry_run, args.benchmark, args.execute_training]) != 1:
        parser.error("Choose --dry-run, --benchmark or --execute-training explicitly")
    if args.benchmark and (args.resume or args.finetune_from or not 0 < args.warmup_steps < args.steps):
        parser.error("Benchmark needs fresh weights and warmup followed by measured steps")
    cfg = RecursiveConfig.from_yaml(
        args.config, {"micro_batch_size": args.micro_batch} if args.micro_batch is not None else {}
    )
    cfg.configure(args.num_blocks, args.recursion_steps, args.depth_mode, args.depth_span)
    schedule = cfg.schedule()
    can_skip_controllers = int(schedule.depths.min()) < 3
    size = int(os.getenv("WORLD_SIZE", "1"))
    accum, remainder = divmod(cfg.batch_size, cfg.micro_batch_size * size)
    if remainder or accum < 1:
        parser.error("Global batch must be divisible by microbatch times world size")
    if args.dry_run:
        print(
            json.dumps(
                {
                    "patch_size": cfg.patch_size,
                    "unique_multimodal_blocks": cfg.num_blocks,
                    "average_inference_depth": cfg.average_depth,
                    "updates": cfg.num_steps,
                    "batch_size": cfg.batch_size,
                    "world_size": size,
                    "accumulation": accum,
                    "depth_mode": cfg.depth_mode,
                    "passes": [int(schedule.depths.min()), int(schedule.depths.max())],
                    "passes_per_cfg_branch": int(schedule.depths.sum()),
                    "euler_steps": cfg.canonical_steps,
                },
                indent=2,
            )
        )
        return
    if "RANK" not in os.environ:
        parser.error("Launch training with torchrun, including for a single process")
    cuda = args.device == "cuda"
    if cuda:
        device = init_distributed()
    else:
        dist.init_process_group("gloo")
        device = torch.device("cpu")
    if args.output.exists() and any(args.output.iterdir()) and not args.resume:
        raise FileExistsError(f"Refusing to overwrite {args.output}")
    args.output.mkdir(parents=True, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(cfg.seed)
    model = RecursiveMMDiT(**cfg.model_kwargs())
    initial_hash = parameter_digest(model)
    parameters = sum(p.numel() for p in model.parameters())
    model = model.to(device)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.learning_rate,
        betas=(0.9, cfg.adam_beta2),
        weight_decay=cfg.weight_decay,
        fused=cuda,
    )
    step = 0
    saved_rng = None
    if args.resume or args.finetune_from:
        ckpt = torch.load(args.resume or args.finetune_from, map_location="cpu", weights_only=True)
        mutable = {"num_steps", "log_every", "ckpt_every", "sample_every"}
        if args.finetune_from:
            mutable.update(
                {
                    "dataset",
                    "chunk_dirs",
                    "index_manifest",
                    "webdataset_sources",
                    "shuffle_buffer",
                    "num_workers",
                    "prefetch_factor",
                    "micro_batch_size",
                    "warmup_steps",
                }
            )
        for key, value in cfg.to_dict().items():
            if key not in mutable and ckpt["config"].get(key, None) != value:
                raise ValueError(f"Resume configuration differs at {key}")
        if len(ckpt["rng_by_rank"]) != world_size():
            raise ValueError("Resume requires unchanged world size")
        model.load_state_dict(ckpt["model"])
        ema.load_state_dict(ckpt["ema"])
        optimizer.load_state_dict(ckpt["optimizer"])
        step = ckpt["step"]
        if step >= cfg.num_steps:
            raise ValueError("Target update count must exceed the saved step")
        saved_rng = ckpt["rng_by_rank"][rank()]
        del ckpt
    if cfg.compile_blocks:
        model.enable_compile()
    # R1 skips recurrence. The text controller first influences image loss on pass 3.
    net = DDP(
        model,
        device_ids=[device.index] if cuda else None,
        gradient_as_bucket_view=True,
        bucket_cap_mb=100,
        find_unused_parameters=can_skip_controllers,
    )
    encoder = TextEncoder(cfg.text_encoder, cfg.prompt_length, device)
    optimizer_ids = {id(p) for group in optimizer.param_groups for p in group["params"]}
    assert all(not p.requires_grad and id(p) not in optimizer_ids for p in encoder.model.parameters())
    seed_everything(cfg.seed + rank())
    batches = iter(make_loader(cfg, seed_offset=step))
    if saved_rng is not None:
        restore_rng(saved_rng)
    if rank() == 0:
        (args.output / "config.json").write_text(json.dumps(cfg.to_dict(), indent=2) + "\n")
        (args.output / "depth-schedule.json").write_text(json.dumps(schedule.manifest(), indent=2) + "\n")
        print(
            f"R-DiT  patch={cfg.patch_size}  L={cfg.num_blocks}  R={cfg.average_depth} ({cfg.depth_mode})  "
            f"parameters={parameters:,}  batch={cfg.batch_size}  output={args.output}",
            flush=True,
        )
    stop_requested = False

    def stop(signum, frame):
        nonlocal stop_requested
        stop_requested = True

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    total = args.steps if args.benchmark else cfg.num_steps
    times, losses, histogram, gradient_checks = [], [], {}, {}
    net.train()
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    while step < total:
        if cuda:
            torch.cuda.synchronize()
        dist.barrier()
        start = time.perf_counter()
        loss_sum = torch.zeros((), device=device)
        local_depths = torch.zeros(cfg.max_recursion_steps + 1, dtype=torch.long, device=device)
        for micro in range(accum):
            batch = next(batches)
            images = batch["pixel_values"].to(device, non_blocking=True).float().mul_(1 / 127.5).add_(-1)
            ids = batch["input_ids"].to(device, non_blocking=True)
            mask = batch["attention_mask"].to(device, non_blocking=True)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=cuda):
                text = encoder.encode(ids, mask).to(torch.bfloat16 if cuda else torch.float32)
            assert not text.requires_grad and text.grad_fn is None
            with net.no_sync() if micro < accum - 1 else contextlib.nullcontext():
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=cuda):
                    loss, details = training_loss(net, images, text, mask, cfg, schedule)
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite loss")
                (loss / accum).backward()
            loss_sum += loss.detach() / accum
            local_depths += torch.bincount(
                torch.tensor(details["depths"], device=device), minlength=len(local_depths)
            )
        lr = learning_rate(step, cfg.learning_rate, cfg.warmup_steps)
        for group in optimizer.param_groups:
            group["lr"] = lr
        grad_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), cfg.max_grad_norm or math.inf, error_if_nonfinite=True
        )
        if step == total - 1:
            assert all(p.grad is None for p in encoder.model.parameters())
            for name in (
                "txt_embed.weight",
                "block.img_qkv.weight",
                "block.txt_qkv.weight",
                "recur_k_embed.weight",
                "img_recur_gate.1.weight",
                "txt_recur_gate.1.weight",
            ):
                p = dict(model.named_parameters())[name]
                gradient_checks[name] = p.grad is not None and bool(torch.count_nonzero(p.grad))
            if args.benchmark and not can_skip_controllers and args.steps >= 5:
                assert all(gradient_checks.values()), gradient_checks
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        update_ema(ema, model, cfg.ema_decay)
        if cuda:
            torch.cuda.synchronize()
        dist.barrier()
        elapsed = torch.tensor(time.perf_counter() - start, device=device, dtype=torch.float64)
        dist.all_reduce(elapsed, op=dist.ReduceOp.MAX)
        dist.all_reduce(loss_sum)
        loss_sum /= world_size()
        dist.all_reduce(local_depths)
        times.append(elapsed.item())
        losses.append(loss_sum.item())
        counts = local_depths.cpu().tolist()
        for k, count in enumerate(counts):
            if count:
                histogram[k] = histogram.get(k, 0) + count
        step += 1
        if rank() == 0 and (args.benchmark or step % cfg.log_every == 0):
            record = {
                "step": step,
                "seconds": times[-1],
                "loss": losses[-1],
                "grad_norm": grad_norm.item(),
                "mean_depth": sum(k * n for k, n in enumerate(counts)) / cfg.batch_size,
                "depth_counts": counts,
                "micro_batch": cfg.micro_batch_size,
                "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30 if cuda else 0,
            }
            print(
                f"Step {step:,}/{total:,}  loss={losses[-1]:.4f}  "
                f"mean R={record['mean_depth']:.2f}  {cfg.batch_size / times[-1]:.1f} images/s",
                flush=True,
            )
            with (args.output / "throughput.jsonl").open("a") as f:
                f.write(json.dumps(record) + "\n")
        stopping = torch.tensor(int(stop_requested), device=device)
        dist.all_reduce(stopping, op=dist.ReduceOp.MAX)
        if (
            step == total
            or bool(stopping)
            or (not args.benchmark and (step == 100 or step % cfg.ckpt_every == 0))
        ):
            checkpoint = save_checkpoint(args.output, step, model, ema, optimizer, cfg, schedule)
        if bool(stopping):
            break
    assert all(bool(torch.isfinite(p).all()) for p in model.parameters())
    # Compare every parameter across ranks, not only a prefix of the output head.
    final_hash = parameter_digest(model)
    hashes = [None] * world_size()
    dist.all_gather_object(hashes, final_hash)
    assert len(set(hashes)) == 1
    memory = torch.tensor(
        [torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved()] if cuda else [0, 0],
        device=device,
        dtype=torch.float64,
    )
    dist.all_reduce(memory, op=dist.ReduceOp.MAX)
    if rank() == 0:
        saved = torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=True)
        restored = RecursiveMMDiT(**cfg.model_kwargs())
        restored.load_state_dict(saved["model"], strict=True)
        assert parameter_digest(restored) == final_hash
        assert saved["step"] == step and len(saved["rng_by_rank"]) == world_size()
        assert all(torch.isfinite(x).all() for x in saved["ema"].values())
        # AdamW skips unused parameters when every image exits early.
        optimizer_steps = [int(x["step"]) for x in saved["optimizer"]["state"].values()]
        assert max(optimizer_steps) == step
        if not can_skip_controllers:
            assert min(optimizer_steps) == step
        measured = times[args.warmup_steps :] if args.benchmark else times
        if not measured:
            raise RuntimeError("No measured steps completed")
        mean = statistics.mean(measured)
        report = {
            "status": "PASS",
            "mode": "benchmark" if args.benchmark else "train",
            "steps": step,
            "measured_steps": len(measured),
            "warmup_steps": args.warmup_steps if args.benchmark else 0,
            "patch_size": cfg.patch_size,
            "unique_multimodal_blocks": cfg.num_blocks,
            "text_preamble_blocks": cfg.text_preamble_depth,
            "hidden_size": cfg.hidden_size,
            "depth_mode": cfg.depth_mode,
            "average_inference_depth": cfg.average_depth,
            "expected_training_depth": schedule.manifest()["expected_training_depth"]
            if cfg.depth_mode == "adaptive"
            else cfg.average_depth,
            "observed_training_depth": sum(k * n for k, n in histogram.items()) / sum(histogram.values()),
            "depth_histogram": histogram,
            "compile_blocks": cfg.compile_blocks,
            "model_parameters": parameters,
            "text_encoder_parameters": sum(p.numel() for p in encoder.model.parameters()),
            "global_batch": cfg.batch_size,
            "micro_batch": cfg.micro_batch_size,
            "world_size": world_size(),
            "accumulation": accum,
            "steady_step_seconds": mean,
            "median_step_seconds": statistics.median(measured),
            "stdev_step_seconds": statistics.stdev(measured) if len(measured) > 1 else 0,
            "images_per_second": cfg.batch_size / mean,
            "peak_allocated_gib": memory[0].item() / 2**30,
            "peak_reserved_gib": memory[1].item() / 2**30,
            "step_seconds": times if args.benchmark else None,
            "losses": losses if args.benchmark else None,
            "gradients_nonzero": gradient_checks,
            "text_encoder_frozen": True,
            "text_encoder_gradients_absent": True,
            "text_encoder_excluded_from_optimizer": True,
            "checkpoint_reload_passed": True,
            "ddp_all_parameters_identical": True,
            "checkpoint": str(checkpoint),
            "initialization_sha256": initial_hash,
        }
        (args.output / "benchmark.json").write_text(json.dumps(report, indent=2) + "\n")
        print(f"Saved {checkpoint} after {step:,} updates ({mean:.2f} s/update)", flush=True)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
