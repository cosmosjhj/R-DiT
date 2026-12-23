"""Train class-conditional R-DiT on cached ImageNet latents."""

import argparse
import contextlib
import hashlib
import json
import os
import random
import time
from copy import deepcopy
from datetime import timedelta
from pathlib import Path
import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler
from flow_model import RecursiveDiT
from recipes import load_recipe, SD_REVISION
from diffusion import LEVELS, DiscreteSchedule, NoisePrediction
from recursion_schedule import add_depth_arguments, schedule_from_args
from active_batch import RecursionPlan
from checkpointing import save_checkpoint
from latent_data import Latents
from transport import create_transport


def seed(value):
    random.seed(value)
    np.random.seed(value)
    torch.manual_seed(value)
    torch.cuda.manual_seed_all(value)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--config", dest="recipe", choices=["vavae", "sdvae"], default="vavae")
    parser.add_argument("--stats")
    parser.add_argument("--output", required=True)
    parser.add_argument("--max-steps", type=int, default=80000)
    parser.add_argument(
        "--stop-after",
        type=int,
        default=0,
        help="Stop after this many updates without changing the training budget",
    )
    parser.add_argument("--global-batch", type=int)
    parser.add_argument("--micro-batch", type=int, default=32)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--log-every", type=int, default=20)
    parser.add_argument("--ckpt-every", type=int, default=20000)
    parser.add_argument(
        "--recovery-every",
        type=int,
        default=1000,
        help="Overwrite latest.pt every N updates; zero disables recovery saves",
    )
    parser.add_argument("--resume")
    parser.add_argument(
        "--save-final", action="store_true", help="Also checkpoint the end of a bounded test"
    )
    parser.add_argument("--model-type", choices=["rdit-7l-dynamic"], help=argparse.SUPPRESS)
    parser.add_argument("--L", "--num-blocks", dest="num_blocks", type=int)
    add_depth_arguments(parser)
    parser.add_argument("--recursion-sampling-points", type=int, choices=(50,), default=50)
    parser.add_argument("--benchmark-fixed-depth", type=int, choices=(4, 6), default=None)
    parser.add_argument(
        "--max-recursion-steps",
        type=int,
        default=0,
        help="Embedding capacity; zero infers it from the schedule",
    )
    parser.add_argument("--qk-norm", action=argparse.BooleanOptionalAction)
    parser.add_argument(
        "--activation-checkpoint",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=argparse.SUPPRESS,
    )
    parser.add_argument("--checkpoint-blocks", type=int, default=28, help=argparse.SUPPRESS)
    parser.add_argument(
        "--gradient-as-bucket-view", action=argparse.BooleanOptionalAction, default=False
    )
    args = parser.parse_args()
    recipe = load_recipe(args.recipe)
    sd = args.recipe == "sdvae"
    if args.global_batch is None:
        args.global_batch = 256 if sd else 1024
    if args.num_blocks is None:
        args.num_blocks = 3 if sd else 7
    if args.qk_norm is None:
        args.qk_norm = recipe.qknorm
    if sd:
        if args.model_type or args.stats or args.benchmark_fixed_depth:
            parser.error("Legacy flow settings and channel statistics only apply to VA-VAE")
        if args.recursion_steps is None:
            args.recursion_steps = 4
    elif not args.stats:
        parser.error("--stats is required for VA-VAE")
    if args.recovery_every < 0:
        raise ValueError("Recovery interval must be nonnegative")
    if args.num_blocks < 1:
        parser.error("L must be positive")
    if args.model_type and args.num_blocks != 7:
        parser.error("The legacy rdit-7l-dynamic model has seven blocks")
    if sd:
        args.model_type = f"rdit-{args.num_blocks}l-sdvae"
        if args.depth_mode != "adaptive" and args.depth_span not in (None, 0):
            parser.error("A depth span requires adaptive mode")
        span = args.recursion_steps // 2 if args.depth_span is None else args.depth_span
        schedule = DiscreteSchedule(args.recursion_steps, span if args.depth_mode == "adaptive" else 0)
    else:
        args.model_type = f"rdit-{args.num_blocks}l-dynamic"
        schedule = schedule_from_args(args, args.recursion_sampling_points)
    if args.benchmark_fixed_depth and not args.stop_after:
        raise ValueError("Fixed-depth controls are restricted to bounded tests")
    if args.benchmark_fixed_depth and (
        args.recursion_steps is not None or args.depth_mode or args.depth_span is not None
    ):
        parser.error("Choose either a benchmark control or a training schedule")
    minimum_capacity = max(schedule.depths) if sd else max(4, max(schedule.depths))
    capacity = args.max_recursion_steps or minimum_capacity
    if capacity < minimum_capacity:
        parser.error(f"Recursion capacity must be at least {minimum_capacity}")
    if args.activation_checkpoint:
        raise ValueError("Activation checkpointing is unsupported by this trainer")
    rank, world, local = (
        int(os.environ["RANK"]),
        int(os.environ["WORLD_SIZE"]),
        int(os.environ["LOCAL_RANK"]),
    )
    if min(args.global_batch, args.micro_batch, args.max_steps, args.log_every, args.ckpt_every) < 1:
        parser.error("Batch sizes and step intervals must be positive")
    if args.stop_after < 0:
        parser.error("--stop-after must be nonnegative")
    if args.global_batch % (world * args.micro_batch):
        raise ValueError("Global batch must be divisible by GPUs times microbatch")
    accumulation = args.global_batch // (world * args.micro_batch)
    batching = dict(
        mode="iid_per_example_active_compaction",
        sorting="stable descending depth",
        dropout="one Bernoulli(0.1) per sample, shared across all passes",
        loss_normalization="original microbatch mean; equal accumulation weights",
    )
    if sd:
        batching["dropout"] = "independent class dropout on each pass"
    dataset = Latents(args.data, args.stats, config=args.recipe)
    if len(dataset) < world * args.micro_batch:
        parser.error("The cache is smaller than one distributed microbatch")
    torch.cuda.set_device(local)
    device = torch.device("cuda", local)
    dist.init_process_group("nccl", timeout=timedelta(minutes=30), device_id=device)
    seed(0)
    model = RecursiveDiT(
        config=args.recipe, qknorm=args.qk_norm, max_recursion_steps=capacity, num_blocks=args.num_blocks
    ).to(device)
    ema = deepcopy(model).requires_grad_(False).eval()
    opt = torch.optim.AdamW(model.parameters(), lr=recipe.lr, betas=tuple(recipe.betas), weight_decay=0)
    start_step, epoch, batch_offset = 0, 0, 0
    checkpoint = None
    if args.resume:
        checkpoint = torch.load(args.resume, map_location="cpu", weights_only=False)
        if checkpoint["config"].get("recipe", "vavae") != args.recipe:
            raise ValueError("Resume requires the original autoencoder and training objective")
        if sd and (
            checkpoint["config"].get("encoder_revision") != SD_REVISION
            or checkpoint["config"].get("latent_multiplier") != recipe.multiplier
        ):
            raise ValueError("Resume requires the original SD-VAE encoder")
        if checkpoint["config"].get("qknorm") != args.qk_norm:
            raise ValueError(
                "QK normalization must match the checkpoint; use a new run after changing it"
            )
        if (
            checkpoint["config"].get("model_type") != args.model_type
            or checkpoint["config"].get("num_blocks", 7) != args.num_blocks
        ):
            raise ValueError("Model architecture differs from the checkpoint")
        if checkpoint["config"].get("recursion_schedule") != schedule.as_dict():
            raise ValueError("Resume requires the original recursion schedule")
        if checkpoint["config"].get("depth_batching") != batching:
            raise ValueError("Resume requires the original IID batching and dropout policy")
        if checkpoint["config"].get("recursion_capacity") != capacity:
            raise ValueError("Resume requires the original recursion embedding capacity")
        if checkpoint["config"].get("benchmark_fixed_depth") != args.benchmark_fixed_depth:
            raise ValueError("Cannot resume a fixed-depth control as scheduled training")
        if checkpoint["config"]["micro_batch"] != args.micro_batch:
            raise ValueError("Resume requires the original microbatch to preserve the sampler position")
        if (
            checkpoint["config"]["global_batch"] != args.global_batch
            or checkpoint["config"]["world_size"] != world
        ):
            raise ValueError("Resume requires the original global batch and GPU count")
        model.load_state_dict(checkpoint["model"])
        ema.load_state_dict(checkpoint["ema"])
        opt.load_state_dict(checkpoint["opt"])
        start_step, epoch, batch_offset = (
            checkpoint["step"],
            checkpoint["epoch"],
            checkpoint["batch_offset"],
        )
    # Existing Blackwell workaround: avoid coalesced initial broadcasts, and verify
    # every rank has identical parameters before constructing DDP.
    digest = hashlib.sha256()
    for value in model.state_dict().values():
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    hashes = [None] * world
    dist.all_gather_object(hashes, digest.hexdigest())
    if len(set(hashes)) != 1:
        raise RuntimeError("Model initialization differs between ranks")
    ddp = DDP(
        model,
        device_ids=[local],
        broadcast_buffers=False,
        init_sync=False,
        gradient_as_bucket_view=args.gradient_as_bucket_view,
        find_unused_parameters=1 in schedule.depths,
        static_graph=False,
    )
    if sd:
        diffusion = NoisePrediction(device)
    else:
        transport = create_transport(
            "Linear", "velocity", None, None, None, use_cosine_loss=True, use_lognorm=True
        )
    sampler = DistributedSampler(dataset, num_replicas=world, rank=rank, seed=0, drop_last=True)
    loader = DataLoader(
        dataset,
        batch_size=args.micro_batch,
        sampler=sampler,
        num_workers=args.workers,
        pin_memory=True,
        drop_last=True,
        persistent_workers=args.workers > 0,
        generator=torch.Generator().manual_seed(rank),
    )
    sampler.set_epoch(epoch)
    iterator = iter(loader)
    for _ in range(batch_offset):
        next(iterator)
    seed(rank)
    initialization_sha256 = checkpoint["config"]["initialization_sha256"] if checkpoint else hashes[0]
    if checkpoint:
        state = checkpoint["rng"][rank]
        torch.set_rng_state(state["torch"])
        torch.cuda.set_rng_state(state["cuda"])
        np.random.set_state(state["numpy"])
        random.setstate(state["python"])
        del checkpoint
    output = Path(args.output)
    config = dict(
        vars(args),
        world_size=world,
        accumulation=accumulation,
        model=f"rDiT depth{args.num_blocks} width{recipe.width} heads{recipe.heads} patch{recipe.patch_size} scheduled discrete_all",
        recursion_schedule=schedule.as_dict(),
        recursion_capacity=capacity,
        phase_stratified_batches=False,
        phase_sampling_unit="iid_per_example",
        depth_batching=batching,
        kv_memory="none",
        outer_rollout=False,
        objective="epsilon MSE" if sd else "official Linear velocity MSE + cosine",
        timestep_distribution="uniform integer [0,999]" if sd else "sigmoid(N(0,1))",
        precision="bf16",
        lr=recipe.lr,
        betas=recipe.betas,
        weight_decay=0,
        grad_clip=recipe.grad_clip,
        ema_decay=0.9999,
        latent_shape=recipe.latent_shape,
        latent_multiplier=recipe.multiplier,
        latent_norm=not sd,
        rope=recipe.rope,
        rmsnorm=recipe.rmsnorm,
        swiglu=True,
        qknorm=args.qk_norm,
        class_dropout=0.1,
        num_parameters=sum(p.numel() for p in model.parameters()),
        initialization_sha256=initialization_sha256,
        dataset_samples=len(dataset),
    )
    if sd:
        config.pop("recursion_sampling_points")
        config["encoder_revision"] = SD_REVISION
    if rank == 0:
        output.mkdir(parents=True, exist_ok=True)
        if (output / "config.json").exists() and not args.resume:
            raise FileExistsError(f"Refusing to overwrite experiment {output}")
        (output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
        passes = args.benchmark_fixed_depth or schedule.average
        mode = "fixed"
        if not args.benchmark_fixed_depth and len(schedule.depths) > 1:
            mode = f"adaptive, {min(schedule.depths)}–{max(schedule.depths)} passes"
        print(
            f"R-DiT  {args.recipe}  L={args.num_blocks}  R={passes} ({mode})  "
            f"batch={args.global_batch}  GPUs={world}  output={output}",
            flush=True,
        )
    dist.barrier()
    model.train()
    ema_params = list(ema.parameters())
    model_params = list(model.parameters())
    running = torch.zeros(2, device=device)
    torch.cuda.synchronize()
    started = time.perf_counter()
    window_steps = 0
    update_timings = []
    depth_counts = np.zeros(capacity, dtype=np.int64)

    def checkpoint_step(step, milestone=False):
        rng = dict(
            torch=torch.get_rng_state(),
            cuda=torch.cuda.get_rng_state(),
            numpy=np.random.get_state(),
            python=random.getstate(),
        )
        states = [None] * world
        dist.all_gather_object(states, rng)
        if rank == 0:
            state = dict(
                model=model.state_dict(),
                ema=ema.state_dict(),
                opt=opt.state_dict(),
                config=config,
                step=step,
                epoch=epoch,
                batch_offset=batch_offset,
                rng=states,
                latent_stats=dataset.stats,
            )
            path = save_checkpoint(
                state, output / "checkpoints", milestone=milestone, recovery=args.recovery_every > 0
            )
            print(f"Saved checkpoint {path} at step {step}", flush=True)
        dist.barrier()

    if args.recovery_every and not args.resume and not args.benchmark_fixed_depth:
        checkpoint_step(0)
        torch.cuda.synchronize()
        started = time.perf_counter()
    stop_step = min(args.max_steps, start_step + args.stop_after) if args.stop_after else args.max_steps
    for step in range(start_step + 1, stop_step + 1):
        time_start, time_end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        time_start.record()
        opt.zero_grad(set_to_none=True)
        for micro in range(accumulation):
            try:
                x, y = next(iterator)
            except StopIteration:
                epoch += 1
                batch_offset = 0
                sampler.set_epoch(epoch)
                iterator = iter(loader)
                x, y = next(iterator)
            batch_offset += 1
            # Use the same CPU timesteps for routing and the denoising objective.
            times = (
                torch.randint(LEVELS, (len(x),))
                if sd
                else transport.sample_logit_normal(0, 1, size=len(x)).to(dtype=x.dtype)
            )
            depths = schedule.depths_for_timesteps(times)
            if args.benchmark_fixed_depth:
                depths = np.full(len(x), args.benchmark_fixed_depth, dtype=np.int64)
            plan = RecursionPlan.from_depths(depths, capacity)
            depth_counts += np.asarray(plan.depth_counts)
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            sync = contextlib.nullcontext() if micro == accumulation - 1 else ddp.no_sync()
            with sync:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    kwargs = (
                        dict(y=y, recursion_steps=args.benchmark_fixed_depth)
                        if args.benchmark_fixed_depth
                        else dict(y=y, recursion_plan=plan)
                    )
                    if sd:
                        mse = diffusion.loss(ddp, x, times.to(device), **kwargs)
                        cosine = mse.new_zeros(())
                    else:
                        losses = transport.training_losses(
                            ddp, x, kwargs, timestep_sampler=lambda count: times
                        )
                        mse, cosine = losses["loss"].mean(), losses["cos_loss"].mean()
                    loss = (mse + cosine) / accumulation
                loss.backward()
            running += torch.stack((mse.detach(), cosine.detach())) / accumulation
        if recipe.grad_clip is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), recipe.grad_clip)
        opt.step()
        with torch.no_grad():
            torch._foreach_mul_(ema_params, 0.9999)
            torch._foreach_add_(ema_params, model_params, alpha=0.0001)
        time_end.record()
        update_timings.append((time_start, time_end))
        window_steps += 1
        if step % args.log_every == 0 or step == stop_step:
            torch.cuda.synchronize()
            elapsed = torch.tensor(time.perf_counter() - started, device=device, dtype=torch.float64)
            dist.all_reduce(elapsed, op=dist.ReduceOp.MAX)
            dist.all_reduce(running)
            values = (running / (window_steps * world)).tolist()
            if not np.isfinite(values).all():
                raise FloatingPointError(f"Nonfinite training loss at step {step}: {values}")
            rate = window_steps / elapsed.item()
            memory = torch.tensor(
                [torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved()],
                device=device,
                dtype=torch.float64,
            )
            all_memory = [torch.empty_like(memory) for _ in range(world)]
            dist.all_gather(all_memory, memory)
            counts = torch.tensor(depth_counts, device=device)
            dist.all_reduce(counts)
            counts = counts.cpu().tolist()
            update_seconds = torch.tensor(
                [a.elapsed_time(b) / 1000 for a, b in update_timings], device=device, dtype=torch.float64
            )
            dist.all_reduce(update_seconds)
            update_seconds = (update_seconds / world).tolist()
            if rank == 0:
                average_depth = sum((k + 1) * n for k, n in enumerate(counts)) / sum(counts)
                row = dict(
                    step=step,
                    window_steps=window_steps,
                    elapsed_sec=elapsed.item(),
                    updates_per_sec=rate,
                    images_per_sec=rate * args.global_batch,
                    mse=values[0],
                    cosine=values[1],
                    eta_hours=(stop_step - step) / rate / 3600,
                    peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
                    peak_reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
                    memory_by_rank_gib=[(m / 2**30).tolist() for m in all_memory],
                    depth_sample_counts=counts,
                    active_samples_per_pass=[sum(counts[k:]) for k in range(capacity)],
                    phase_sampling_unit="iid_per_example",
                    cuda_timing_aggregation="rank mean; wall time uses slowest rank",
                    average_recursion_depth=average_depth,
                    fraction_block_work_saved_vs_peak=1 - average_depth / max(schedule.depths),
                    update_cuda_seconds=sum(update_seconds),
                    timestamp_unix=time.time(),
                )
                cosine_text = f"cosine {values[1]:.4f}  "
                if sd:
                    row.pop("cosine")
                    cosine_text = ""
                print(
                    f"Step {step:,}/{stop_step:,}  MSE {values[0]:.4f}  {cosine_text}"
                    f"mean R {average_depth:.2f}  {rate * args.global_batch:,.0f} images/s",
                    flush=True,
                )
                with (output / "throughput.jsonl").open("a") as handle:
                    handle.write(json.dumps(row) + "\n")
            running.zero_()
            window_steps = 0
            update_timings.clear()
            depth_counts.fill(0)
            torch.cuda.synchronize()
            started = time.perf_counter()
        milestone = (
            step % args.ckpt_every == 0
            or (step == args.max_steps and not args.stop_after)
            or (args.save_final and step == stop_step)
        )
        recovery = args.recovery_every > 0 and step % args.recovery_every == 0
        if milestone or recovery:
            checkpoint_step(step, milestone=milestone)
    if rank == 0:
        print(f"Completed {stop_step - start_step:,} updates in {output}", flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
