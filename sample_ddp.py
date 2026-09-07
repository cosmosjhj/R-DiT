# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""
Samples a large number of images from a pre-trained DiT model using DDP.
Subsequently saves a .npz file that can be used to compute FID and other
evaluation metrics via the ADM repo: https://github.com/openai/guided-diffusion/tree/main/evaluations

For a simple single-GPU/CPU sampling script, see sample.py.
"""
import torch
import torch.distributed as dist
from models.models import DiT_models
from models.ffn import FFN_TYPES, normalize_ffn_type
from download import find_model
from diffusion import create_diffusion
from diffusion.gaussian_diffusion import max_timestep_recursion_depth
from diffusers.models import AutoencoderKL
from tqdm import tqdm
import os
from PIL import Image
import numpy as np
import math
import argparse
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm


CHECKPOINT_ARCH_FIELDS = (
    "token_memory_mode",
    "model",
    "data_name",
    "image_size",
    "num_classes",
    "mlp_ratio",
    "ffn_type",
    "use_swiglu",
    "ffn_local_kernel_size",
    "ffn_local_mixer_depth",
    "ffn_inner_recursion_steps",
    "recur_embed_mode",
    "recur_block_mode",
    "recur_adapter_ratio",
    "recur_memory_mode",
    "recur_memory_scale_init",
    "recur_memory_scale_learned",
    "recur_softmax_memory_mode",
    "recur_softmax_memory_max_blocks",
    "num_memory_tokens",
    "num_width_slots",
    "ffn_channel_slots",
    "attn_width_mult",
    "attn_num_heads",
    "channel_state_slots",
    "channel_state_mixer",
    "channel_state_mix_every",
    "channel_state_mixer_per_layer",
    "channel_state_mixer_per_recur",
    "max_recursion_steps",
    "hidden_state_recursion",
    "recur_attn_window_size",
    "recur_attn_start_step",
    "recur_attn_mode",
    "use_qknorm",
    "use_rope",
    "use_rmsnorm",
    "wo_shift",
)


def _get_checkpoint_arg(args_obj, name):
    if args_obj is None:
        return None
    if isinstance(args_obj, dict):
        return args_obj.get(name)
    return getattr(args_obj, name, None)


def _extract_state_dict_and_args(ckpt_path):
    checkpoint = find_model(ckpt_path)
    checkpoint_args = checkpoint.get("args") if isinstance(checkpoint, dict) else None
    state_dict = checkpoint
    if isinstance(checkpoint, dict):
        if "ema" in checkpoint:
            print("Loading EMA weights (Best Quality)...")
            state_dict = checkpoint["ema"]
        elif "model" in checkpoint:
            print("Loading Standard weights (EMA not found)...")
            state_dict = checkpoint["model"]
    return state_dict, checkpoint_args


def _load_state_dict_with_diagnostics(model, state_dict, runtime_args, checkpoint_args, ckpt_path):
    saved_memory = _get_checkpoint_arg(checkpoint_args, "token_memory_mode") or "none"
    if runtime_args.token_memory_mode != saved_memory:
        raise RuntimeError(
            f"Memory mode mismatch: sampling={runtime_args.token_memory_mode}, checkpoint={saved_memory}"
        )
    incompatible = model.load_state_dict(state_dict, strict=False)
    if not incompatible.missing_keys and not incompatible.unexpected_keys:
        return

    lines = [f"Checkpoint architecture mismatch for '{ckpt_path}'."]

    arg_mismatches = []
    for field in CHECKPOINT_ARCH_FIELDS:
        runtime_value = _get_checkpoint_arg(runtime_args, field)
        checkpoint_value = _get_checkpoint_arg(checkpoint_args, field)
        if runtime_value is None and checkpoint_value is None:
            continue
        if runtime_value != checkpoint_value:
            arg_mismatches.append(
                f"  - {field}: sampling={runtime_value!r}, checkpoint={checkpoint_value!r}"
            )

    if arg_mismatches:
        lines.append("Saved training args differ from the current sampling args:")
        lines.extend(arg_mismatches)

    if any("token_mixer" in key for key in incompatible.missing_keys):
        lines.append(
            "The runtime model expects depthwise token mixer weights, but the checkpoint does not "
            "contain them. This usually means the sampling server is building a `dwconv_*` FFN "
            "while the checkpoint was trained with plain `swiglu`/`mlp`, or the two servers are "
            "running different model code."
        )

    if incompatible.missing_keys:
        lines.append("Missing keys:")
        lines.extend(f"  - {key}" for key in incompatible.missing_keys[:20])
        if len(incompatible.missing_keys) > 20:
            lines.append(f"  ... and {len(incompatible.missing_keys) - 20} more")

    if incompatible.unexpected_keys:
        lines.append("Unexpected keys:")
        lines.extend(f"  - {key}" for key in incompatible.unexpected_keys[:20])
        if len(incompatible.unexpected_keys) > 20:
            lines.append(f"  ... and {len(incompatible.unexpected_keys) - 20} more")

    raise RuntimeError("\n".join(lines))

def str2bool(v):
    if isinstance(v, bool):
        return v
    if v.lower() in ('yes', 'true', 't', 'y', '1'):
        return True
    elif v.lower() in ('no', 'false', 'f', 'n', '0'):
        return False
    else:
        raise argparse.ArgumentTypeError('Boolean value expected.')
    
# def create_npz_from_sample_folder(sample_dir, num=50_000):
#     """
#     Builds a single .npz file from a folder of .png samples.
#     """
#     samples = []
#     for i in tqdm(range(num), desc="Building .npz file from samples"):
#         sample_pil = Image.open(f"{sample_dir}/{i:06d}.png")
#         sample_np = np.asarray(sample_pil).astype(np.uint8)
#         samples.append(sample_np)
#     samples = np.stack(samples)
#     assert samples.shape == (num, samples.shape[1], samples.shape[2], 3)
#     npz_path = f"{sample_dir}.npz"
#     np.savez(npz_path, arr_0=samples)
#     print(f"Saved .npz file to {npz_path} [shape={samples.shape}].")
#     return npz_path


def create_npz_from_sample_folder(sample_dir, num=50_000, overwrite=False):
    """
    Builds a single .npz file from a folder of .png samples.
    Writes atomically to avoid leaving/using stale final files.
    """
    npz_path = f"{sample_dir}.npz"
    tmp_npz_path = f"{sample_dir}.tmp.npz"

    if os.path.exists(npz_path):
        if not overwrite:
            raise FileExistsError(
                f"Refusing to overwrite existing npz: {npz_path}. "
                f"Pass overwrite=True if this is intended."
            )
        os.remove(npz_path)

    if os.path.exists(tmp_npz_path):
        os.remove(tmp_npz_path)

    samples = []
    for i in tqdm(range(num), desc="Building .npz file from samples"):
        png_path = f"{sample_dir}/{i:06d}.png"
        if not os.path.exists(png_path):
            raise FileNotFoundError(f"Missing sample png: {png_path}")
        sample_pil = Image.open(png_path).convert("RGB")
        sample_np = np.asarray(sample_pil).astype(np.uint8)
        samples.append(sample_np)

    samples = np.stack(samples)
    assert samples.shape == (num, samples.shape[1], samples.shape[2], 3)

    np.savez(tmp_npz_path, arr_0=samples)

    # atomic rename on same filesystem
    os.replace(tmp_npz_path, npz_path)

    print(f"Saved .npz file to {npz_path} [shape={samples.shape}].")
    return npz_path


def plot_full_hidden_evolution(trajectory, save_path):
    """
    Trajectory shape: [T, L, B, 256, 1152]
    T: Timesteps, L: Layers, B: Batch
    """
    T, L, B, S, D = trajectory.shape
    velocity = np.zeros((L, T))
    
    print(f"Analyzing {T} timesteps across {L} layers...")
    
    for t in tqdm(range(T), desc="Calculating Layer Deltas"):
        for l in range(1, L):
            # Difference between current layer and previous layer
            # [B, 256, 1152]
            diff = trajectory[t, l] - trajectory[t, l-1]
            
            # Frobenius norm averaged over the batch
            # We use float() to ensure precision during the norm calculation
            v = torch.norm(diff.float(), p='fro', dim=(1, 2)).mean().item()
            velocity[l, t] = v

    # --- Print Full Average Values for ICML Tables ---
    print("\n" + "="*60)
    print(f"{'Layer Index':<12} | {'Avg Frobenius Delta (Velocity)':<25}")
    print("-" * 60)
    layer_averages = velocity.mean(axis=1) 
    for l, val in enumerate(layer_averages):
        # Layer 0 is the input embedding (delta is 0)
        print(f"Block {l:02d}     | {val:.10f}")
    print("="*60 + "\n")

    # --- Robust Visualization ---
    plt.figure(figsize=(15, 8))
    
    # Handle zeros for LogNorm: find the smallest non-zero value or use epsilon
    non_zero_vals = velocity[velocity > 0]
    if len(non_zero_vals) > 0:
        v_min = non_zero_vals.min()
        v_max = velocity.max()
    else:
        v_min, v_max = 1e-8, 1e-1 # Fallback if data is all zero
        print("[Warning] All velocity values are zero. Check if model blocks are identical.")

    # We use the 'magma' colormap which is perceptually uniform for scientific papers
    im = plt.imshow(velocity, aspect='auto', cmap='magma', origin='lower',
                    extent=[0, T, 0, L],
                    norm=LogNorm(vmin=max(v_min, 1e-9), vmax=v_max))
    
    plt.colorbar(im, label='Transformation Magnitude (Log Frobenius Norm)')
    plt.xlabel('Diffusion Timestep (t) [Progress: Noise $\\rightarrow$ Clean]')
    plt.ylabel('Transformer Block Index')
    plt.title('Layer-wise Information Transformation across Diffusion Trajectory')
    
    # Add a visual divider for the 3 main phases of diffusion
    plt.axvline(x=T//3, color='white', linestyle=':', alpha=0.5)
    plt.axvline(x=2*T//3, color='white', linestyle=':', alpha=0.5)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    print(f"Full-state heatmap successfully saved to {save_path}")
    
def main(args):
    """
    Run sampling.
    """
    torch.backends.cuda.matmul.allow_tf32 = args.tf32  # True: fast but may lead to some small numerical differences
    assert torch.cuda.is_available(), "Sampling with DDP requires at least one GPU. sample.py supports CPU-only usage"
    torch.set_grad_enabled(False)
    args.ffn_type = normalize_ffn_type(args.ffn_type, use_swiglu=args.use_swiglu)
    args.recursion_step_schedule = args.recursion_step_schedule.strip().lower().replace("-", "_")
    args.model_recursion_steps = max_timestep_recursion_depth(
        args.max_recursion_steps,
        args.recursion_step_delta,
        args.recursion_step_schedule,
    )

    # Setup DDP:
    dist.init_process_group("nccl")
    rank = dist.get_rank()
    device = rank % torch.cuda.device_count()
    seed = args.global_seed * dist.get_world_size() + rank
    
    torch.manual_seed(seed)
    torch.cuda.set_device(device)
    print(f"Starting rank={rank}, seed={seed}, world_size={dist.get_world_size()}.")
    
    dataset_name = args.data_name

    if args.ckpt is None:
        assert args.model == "DiT-XL/2", "Only DiT-XL/2 models are available for auto-download."
        assert args.image_size in [256, 512]
        assert args.num_classes == 1000
        if args.ffn_type != "mlp":
            raise ValueError(
                "Auto-downloaded checkpoints only support the default MLP FFN. "
                "Pass --ckpt when sampling a model trained with a custom ffn_type."
            )
        if args.mlp_ratio != 4.0:
            raise ValueError(
                "Auto-downloaded checkpoints only support mlp_ratio=4.0. "
                "Pass --ckpt when sampling a checkpoint trained with a custom mlp_ratio."
            )
        if args.ffn_inner_recursion_steps != 1:
            raise ValueError(
                "Auto-downloaded checkpoints only support ffn_inner_recursion_steps=1. "
                "Pass --ckpt when sampling a checkpoint trained with nested FFN recursion."
            )

    # Load model:
    if dataset_name == 'imagenet':
        assert args.image_size % 8 == 0, "Image size must be divisible by 8 (for the VAE encoder)."
        latent_size = args.image_size // 8
        model = DiT_models[args.model](
            input_size=latent_size,
            num_classes=args.num_classes,
            learn_sigma=False,
            mlp_ratio=args.mlp_ratio,
            use_qknorm=args.use_qknorm,
            use_swiglu=args.use_swiglu,
            ffn_type=args.ffn_type,
            ffn_local_kernel_size=args.ffn_local_kernel_size,
            ffn_local_mixer_depth=args.ffn_local_mixer_depth,
            recur_attn_window_size=args.recur_attn_window_size,
            recur_attn_start_step=args.recur_attn_start_step,
            recur_attn_mode=args.recur_attn_mode,
            use_rope=args.use_rope,
            use_rmsnorm=args.use_rmsnorm,
            wo_shift=args.wo_shift,
            max_recursion_steps=args.model_recursion_steps,
            hidden_state_recursion=args.hidden_state_recursion,
            ffn_inner_recursion_steps=args.ffn_inner_recursion_steps,
            recur_embed_mode=args.recur_embed_mode,
            recur_block_mode=args.recur_block_mode,
            recur_adapter_ratio=args.recur_adapter_ratio,
            recur_memory_mode=args.recur_memory_mode,
            recur_memory_scale_init=args.recur_memory_scale_init,
            recur_memory_scale_learned=args.recur_memory_scale_learned,
            recur_softmax_memory_mode=args.recur_softmax_memory_mode,
            recur_softmax_memory_max_blocks=args.recur_softmax_memory_max_blocks,
            token_memory_mode=args.token_memory_mode,
            num_memory_tokens=args.num_memory_tokens,
            num_width_slots=args.num_width_slots,
            ffn_channel_slots=args.ffn_channel_slots,
            attn_width_mult=args.attn_width_mult,
            attn_num_heads=args.attn_num_heads,
            channel_state_slots=args.channel_state_slots,
            channel_state_mixer=args.channel_state_mixer,
            channel_state_mix_every=args.channel_state_mix_every,
            channel_state_mixer_per_layer=args.channel_state_mixer_per_layer,
            channel_state_mixer_per_recur=args.channel_state_mixer_per_recur,
            do_analysis=args.do_hidden_trajectory_analysis,
        ).to(device)
    elif dataset_name == 'cifar10':
        latent_size = args.image_size    
        model = DiT_models[args.model](
            input_size=args.image_size, 
            num_classes=args.num_classes, 
            in_channels=3,
            learn_sigma=False,
            mlp_ratio=args.mlp_ratio,
            use_qknorm=args.use_qknorm,
            use_swiglu=args.use_swiglu,
            ffn_type=args.ffn_type,
            ffn_local_kernel_size=args.ffn_local_kernel_size,
            ffn_local_mixer_depth=args.ffn_local_mixer_depth,
            recur_attn_window_size=args.recur_attn_window_size,
            recur_attn_start_step=args.recur_attn_start_step,
            recur_attn_mode=args.recur_attn_mode,
            use_rope=args.use_rope,
            use_rmsnorm=args.use_rmsnorm,
            wo_shift=args.wo_shift,
            max_recursion_steps=args.model_recursion_steps,
            hidden_state_recursion=args.hidden_state_recursion,
            ffn_inner_recursion_steps=args.ffn_inner_recursion_steps,
            recur_embed_mode=args.recur_embed_mode,
            recur_block_mode=args.recur_block_mode,
            recur_adapter_ratio=args.recur_adapter_ratio,
            recur_memory_mode=args.recur_memory_mode,
            recur_memory_scale_init=args.recur_memory_scale_init,
            recur_memory_scale_learned=args.recur_memory_scale_learned,
            recur_softmax_memory_mode=args.recur_softmax_memory_mode,
            recur_softmax_memory_max_blocks=args.recur_softmax_memory_max_blocks,
            token_memory_mode=args.token_memory_mode,
            num_memory_tokens=args.num_memory_tokens,
            num_width_slots=args.num_width_slots,
            ffn_channel_slots=args.ffn_channel_slots,
            attn_width_mult=args.attn_width_mult,
            attn_num_heads=args.attn_num_heads,
            channel_state_slots=args.channel_state_slots,
            channel_state_mixer=args.channel_state_mixer,
            channel_state_mix_every=args.channel_state_mix_every,
            channel_state_mixer_per_layer=args.channel_state_mixer_per_layer,
            channel_state_mixer_per_recur=args.channel_state_mixer_per_recur,
        ).to(device)
    # Auto-download a pre-trained model or load a custom DiT checkpoint from train.py:
    ckpt_path = args.ckpt or f"DiT-XL-2-{args.image_size}x{args.image_size}.pt"
    state_dict, checkpoint_args = _extract_state_dict_and_args(ckpt_path)
    _load_state_dict_with_diagnostics(
        model,
        state_dict,
        runtime_args=args,
        checkpoint_args=checkpoint_args,
        ckpt_path=ckpt_path,
    )
    model.eval() 
    diffusion = create_diffusion(
                timestep_respacing=str(args.num_sampling_steps),
                predict_xstart=args.predict_xstart,
                learn_sigma=False,
                rescale_learned_sigmas=False,
                )
    
    if dataset_name == 'imagenet':
        vae = AutoencoderKL.from_pretrained(f"stabilityai/sd-vae-ft-{args.vae}").to(device)
    elif dataset_name == 'cifar10':
        vae = None
    # assert args.cfg_scale >= 1.0, "In almost all cases, cfg_scale be >= 1.0"
    # using_cfg = args.cfg_scale > 1.0
    assert args.cfg_scale >= 0.0, "In almost all cases, cfg_scale be >= 0.0"
    using_cfg = args.cfg_scale >= 1.0

    sample_folder_dir = f"{args.sample_dir}/{args.exp_name}"
    if rank == 0:
        os.makedirs(sample_folder_dir, exist_ok=True)
        print(f"Saving .png samples at {sample_folder_dir}")
    dist.barrier()

    # Figure out how many samples we need to generate on each GPU and how many iterations we need to run:
    n = args.per_proc_batch_size
    global_batch_size = n * dist.get_world_size()
    # To make things evenly-divisible, we'll sample a bit more than we need and then discard the extra samples:
    total_samples = int(math.ceil(args.num_fid_samples / global_batch_size) * global_batch_size)
    if rank == 0:
        print(f"Total number of images that will be sampled: {total_samples}")
    assert total_samples % dist.get_world_size() == 0, "total_samples must be divisible by world_size"
    samples_needed_this_gpu = int(total_samples // dist.get_world_size())
    assert samples_needed_this_gpu % n == 0, "samples_needed_this_gpu must be divisible by the per-GPU batch size"
    iterations = int(samples_needed_this_gpu // n)
    pbar = range(iterations)
    pbar = tqdm(pbar) if rank == 0 else pbar
    total = 0
    all_samples = [] if rank == 0 else None
    
    for i_batch, _ in enumerate(pbar):
        # Sample inputs:
        z = torch.randn(n, model.in_channels, latent_size, latent_size, device=device)
        y = torch.randint(0, args.num_classes, (n,), device=device)

        # Setup classifier-free guidance:
        if using_cfg:
            z = torch.cat([z, z], 0)
            y_null = torch.tensor([args.num_classes] * n, device=device) 
            y = torch.cat([y, y_null], 0)
            model_kwargs = dict(
                y=y, 
                cfg_scale=args.cfg_scale,
                max_recursion_steps=args.max_recursion_steps,
                recursion_step_delta=args.recursion_step_delta,
                recursion_step_schedule=args.recursion_step_schedule,
                hidden_state_recursion=args.hidden_state_recursion,
                cutoff_time_up=args.cutoff_time_up,
                cutoff_time_low=args.cutoff_time_low,
                recur_start=args.recur_start,
                recur_end=args.recur_end,
                do_hidden_trajectory_analysis=args.do_hidden_trajectory_analysis,
            )
            sample_fn = model.forward_with_cfg
        else:
            model_kwargs = dict(
                y=y, 
                max_recursion_steps=args.max_recursion_steps,
                recursion_step_delta=args.recursion_step_delta,
                recursion_step_schedule=args.recursion_step_schedule,
                hidden_state_recursion=args.hidden_state_recursion,
                cutoff_time_up=args.cutoff_time_up,
                cutoff_time_low=args.cutoff_time_low,
                recur_start=args.recur_start,
                recur_end=args.recur_end,
                do_hidden_trajectory_analysis=args.do_hidden_trajectory_analysis,
            )
            sample_fn = model.forward

        show_progress = (rank == 0)
        # Sample images:
        
        if args.use_ddim:
            out = diffusion.ddim_sample_loop(
                sample_fn, 
                z.shape, 
                z, 
                clip_denoised=False, 
                model_kwargs=model_kwargs, 
                progress=show_progress, 
                device=device,
                eta=args.ddim_eta
            )
        else:
            out = diffusion.p_sample_loop(
                sample_fn, 
                z.shape, 
                z, 
                clip_denoised=False, 
                model_kwargs=model_kwargs, 
                progress=show_progress, 
                device=device
            )
        if args.do_hidden_trajectory_analysis:
            if i_batch == 0 and rank == 0:
                # 1. Reach into the deepest level: Stack the layers for every recursion/timestep
                # trajectory is [T][K][L] -> We want [T, K, L, B, S, D]
            
                time_stack = []
                for recursion_list in out["full_trajectory"]:
                    # recursion_list is [K][L]
                    k_stack = []
                    for layer_list in recursion_list:
                        # layer_list is [L]
                        k_stack.append(torch.stack(layer_list)) # Stacks layers into [L, B, S, D]
                    time_stack.append(torch.stack(k_stack)) # Stacks recursions into [K, L, B, S, D]
                
                # 2. Final stack for Timesteps
                full_traj = torch.stack(time_stack).cpu() # [T, K, L, B, S, D]
                
                # 3. For your current fixed-recursion analysis (K=1), 
                # we squeeze out the recursion dimension to get [T, L, B, S, D]
                full_traj = full_traj.squeeze(1) 
                
                print(f"Captured trajectory with shape: {full_traj.shape}")
                plot_full_hidden_evolution(full_traj, f"{sample_folder_dir}/full_layer_heatmap.png")

        # Extract the samples for the standard FID workflow
        samples = out["sample"]
            
        if using_cfg:
            samples, _ = samples.chunk(2, dim=0)  # Remove null class samples

        if dataset_name == 'imagenet':
            samples = vae.decode(samples / 0.18215).sample
            
        #samples = torch.clamp(127.5 * samples + 128.0, 0, 255).permute(0, 2, 3, 1).to("cpu", dtype=torch.uint8).numpy()
        # Save samples to disk as individual .png files
        # for i, sample in enumerate(samples):
        #     index = i * dist.get_world_size() + rank + total
        #     Image.fromarray(sample).save(f"{sample_folder_dir}/{index:06d}.png")
        # total += global_batch_size

        # Keep samples on GPU until after all_gather
        samples = torch.clamp(127.5 * samples + 128.0, 0, 255).to(torch.uint8)
        samples = samples.permute(0, 2, 3, 1).contiguous()   # [B, H, W, C] on CUDA
        gathered = [torch.zeros_like(samples) for _ in range(dist.get_world_size())]
        dist.all_gather(gathered, samples)
        
        if rank == 0:
            gathered = torch.cat(gathered, dim=0).cpu().numpy()
            all_samples.append(gathered)
        
        total += global_batch_size

    # Make sure all processes have finished saving their samples before attempting to convert to .npz
    # dist.barrier()
    # if rank == 0:
    #     create_npz_from_sample_folder(sample_folder_dir, args.num_fid_samples)
    #     print("Done.")
    # dist.barrier()
    # dist.destroy_process_group()

    dist.barrier()
    if rank == 0:
        all_samples = np.concatenate(all_samples, axis=0)
        all_samples = all_samples[:args.num_fid_samples]
    
        npz_path = f"{sample_folder_dir}.npz"
        tmp_npz_path = f"{sample_folder_dir}.tmp.npz"
    
        if os.path.exists(tmp_npz_path):
            os.remove(tmp_npz_path)
        if os.path.exists(npz_path):
            os.remove(npz_path)
    
        np.savez(tmp_npz_path, arr_0=all_samples)
        os.replace(tmp_npz_path, npz_path)
    
        print(f"Saved .npz file to {npz_path} [shape={all_samples.shape}]")
        print("Done.")
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, choices=list(DiT_models.keys()), default="DiT-XL/2")
    parser.add_argument("--token-memory-mode", choices=["none", "reset", "persistent", "persistent_detached"], default="none")
    parser.add_argument("--vae",  type=str, choices=["ema", "mse"], default="ema")
    parser.add_argument("--sample-dir", type=str, default="samples")
    parser.add_argument("--per-proc-batch-size", type=int, default=32)
    parser.add_argument("--num-fid-samples", type=int, default=50_000)
    parser.add_argument("--image-size", type=int, choices=[32, 64, 256, 512], default=32)
    parser.add_argument("--data-name", type=str, default="cifar10")
    parser.add_argument("--num-classes", type=int, default=1000)
    parser.add_argument("--mlp-ratio", type=float, default=4.0, help="Expansion ratio for transformer MLP hidden dimensions.")
    parser.add_argument("--cfg-scale",  type=float, default=1.5)
    parser.add_argument("--num-sampling-steps", type=int, default=250)
    parser.add_argument("--global-seed", type=int, default=0)
    parser.add_argument("--tf32", action=argparse.BooleanOptionalAction, default=True,
                        help="By default, use TF32 matmuls. This massively accelerates sampling on Ampere GPUs.")
    parser.add_argument("--ckpt", type=str, default=None,
                        help="Optional path to a DiT checkpoint (default: auto-download a pre-trained DiT-XL/2 model).")
    parser.add_argument("--predict-xstart", type=str2bool, default=False, help="Whether DiT should predict x0 (denoised image) or eps (noise).")
    parser.add_argument("--use-qknorm", type=str2bool, default=False, help="Apply per-head normalization to query and key tensors before attention.")
    parser.add_argument(
        "--ffn-type",
        type=str,
        choices=FFN_TYPES,
        default="mlp",
        help="Feed-forward block used by the checkpoint.",
    )
    parser.add_argument(
        "--ffn-local-kernel-size",
        type=int,
        default=3,
        help="Odd kernel size for the local depthwise mixer used by dwconv_* checkpoints.",
    )
    parser.add_argument(
        "--ffn-local-mixer-depth",
        type=int,
        default=1,
        help="Number of stacked local depthwise mixers inside dwconv_* checkpoints.",
    )
    parser.add_argument(
        "--ffn-inner-recursion-steps",
        type=int,
        default=1,
        help="How many shared FFN inner-loop updates to run inside each recurrent hidden-state block step.",
    )
    parser.add_argument("--recur-embed-mode", type=str, choices=["current", "discrete_all", "discrete_recur", "discrete_attn"], default="current",
                        help="Recursion conditioning: current continuous t+k+dk, learned discrete k everywhere, learned k in recursive update only, or learned k in recursive attention only.")
    parser.add_argument("--recur-block-mode", type=str, choices=["full", "mlp_only", "mlp_adapter", "attention_only"], default="full",
                        help="Operator used inside hidden-state recursion blocks: full attention+MLP, MLP only, MLP plus small adapter, or attention only.")
    parser.add_argument("--recur-adapter-ratio", type=float, default=0.5,
                        help="Hidden expansion ratio for the small recurrent adapter used by --recur-block-mode mlp_adapter.")
    parser.add_argument("--recur-memory-mode", type=str, choices=["none", "linear_plain", "linear_gated", "linear_overlay", "linear_gated_overlay"], default="none",
                        help="Cross-recursion fast-weight memory: disabled, replacement linear attention cache, or self-attention plus linear-memory overlay variants.")
    parser.add_argument("--recur-memory-scale-init", type=float, default=0.0,
                        help="Initial gamma for gated recurrent linear-memory cache updates.")
    parser.add_argument("--recur-memory-scale-learned", type=str2bool, default=True,
                        help="Learn the gated recurrent memory update scale. Only used by gated recurrent memory modes.")
    parser.add_argument("--recur-softmax-memory-mode", type=str, choices=["none", "kv_stack"], default="none",
                        help="Cross-recursion softmax KV memory: none keeps block-wise current-token attention; kv_stack lets current queries attend to cached previous recursion K,V plus current K,V.")
    parser.add_argument("--recur-softmax-memory-max-blocks", type=int, default=0,
                        help="Maximum previous recursion blocks kept in the softmax KV cache. 0 keeps all previous blocks.")
    parser.add_argument("--num-memory-tokens", type=int, default=0,
                        help="Number of learned persistent memory tokens prepended to the recurrent hidden state.")
    parser.add_argument("--num-width-slots", type=int, default=1,
                        help="Number of shared-parameter horizontal width slots per image token.")
    parser.add_argument("--ffn-channel-slots", type=int, default=1,
                        help="Number of shared-weight FFN channel-slot passes per transformer block.")
    parser.add_argument("--attn-width-mult", type=float, default=1.0,
                        help="Multiplier for the internal QKV/O attention width while keeping residual hidden size fixed.")
    parser.add_argument("--attn-num-heads", type=int, default=0,
                        help="Internal attention head count. 0 keeps the model default num_heads.")
    parser.add_argument("--channel-state-slots", type=int, default=1,
                        help="Number of persistent shared-block channel-state streams per sample.")
    parser.add_argument("--channel-state-mixer", type=str2bool, default=False,
                        help="Mix persistent channel-state streams after transformer blocks.")
    parser.add_argument("--channel-state-mix-every", type=int, default=1,
                        help="Apply channel-state mixer after every N transformer blocks.")
    parser.add_argument("--channel-state-mixer-per-layer", type=str2bool, default=False,
                        help="Use separate channel-state mixer weights for each transformer layer.")
    parser.add_argument("--channel-state-mixer-per-recur", type=str2bool, default=False,
                        help="Use separate channel-state mixer weights for each recursion step.")
    parser.add_argument(
        "--recur-attn-window-size",
        type=int,
        default=0,
        help="Window size for recursive hidden-state attention. Set <=0 to keep global attention everywhere.",
    )
    parser.add_argument(
        "--recur-attn-start-step",
        type=int,
        default=1,
        help="First recursion step index that switches the recurrent hidden-state path to window attention.",
    )
    parser.add_argument(
        "--recur-attn-mode",
        type=str,
        choices=["all", "alternate", "late"],
        default="all",
        help="How to apply recursive window attention after the start step: all recurrent blocks, alternating global/window blocks, or late recurrent blocks only.",
    )
    parser.add_argument("--use-swiglu", type=str2bool, default=False, help="Backward-compatible alias for --ffn-type swiglu.")
    parser.add_argument("--use-rope", type=str2bool, default=False, help="Use rotary positional embeddings in attention.")
    parser.add_argument("--use-rmsnorm", type=str2bool, default=False, help="Use RMSNorm in place of LayerNorm where supported.")
    parser.add_argument("--wo-shift", type=str2bool, default=False, help="Disable the adaptive shift term in DiT blocks.")
    parser.add_argument("--max-recursion-steps", type=int, default=1)
    parser.add_argument("--recursion-step-delta", type=float, default=0.0,
                        help="Half-range around --max-recursion-steps for timestep-wise recursion depth.")
    parser.add_argument("--recursion-step-schedule", type=str, choices=["constant", "early", "late"], default="constant",
                        help="Timestep-wise recursion schedule. early: more recursion for low timestep indices; late: more for high timestep indices.")
    parser.add_argument("--recursive-weight", type=float, default=1.0)
    parser.add_argument("--hidden-state-recursion", type=str2bool, default=False)
    parser.add_argument("--cutoff-time-up", type=float, default=-1)
    parser.add_argument("--cutoff-time-low", type=float, default=-1)
    parser.add_argument("--exp_name", type=str, default="a")
    parser.add_argument("--use-ddim", type=str2bool, help="Use DDIM sampler instead of DDPM")
    parser.add_argument("--ddim-eta", type=float, default=0.0, help="DDIM eta parameter (0.0 for deterministic)")
    parser.add_argument("--recur-start", type=float, default=0.0)
    parser.add_argument("--recur-end", type=float, default=1.0)
    parser.add_argument("--do-hidden-trajectory-analysis", type=str2bool, default=False)
    args = parser.parse_args()
    main(args)
