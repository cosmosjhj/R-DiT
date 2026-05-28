# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""
Sample new images from a pre-trained DiT.
"""
import torch
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
from torchvision.utils import save_image
from diffusion import create_diffusion
from diffusers.models import AutoencoderKL
from download import find_model
from models.models import DiT_models
from models.ffn import FFN_TYPES, normalize_ffn_type
import argparse


CHECKPOINT_ARCH_FIELDS = (
    "model",
    "image_size",
    "num_classes",
    "ffn_type",
    "use_swiglu",
    "ffn_local_kernel_size",
    "ffn_local_mixer_depth",
    "ffn_inner_recursion_steps",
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
    if v.lower() in ("yes", "true", "t", "y", "1"):
        return True
    if v.lower() in ("no", "false", "f", "n", "0"):
        return False
    raise argparse.ArgumentTypeError("Boolean value expected.")


def main(args):
    # Setup PyTorch:
    torch.manual_seed(args.seed)
    torch.set_grad_enabled(False)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    args.ffn_type = normalize_ffn_type(args.ffn_type, use_swiglu=args.use_swiglu)

    if args.ckpt is None:
        assert args.model == "DiT-XL/2", "Only DiT-XL/2 models are available for auto-download."
        assert args.image_size in [256, 512]
        assert args.num_classes == 1000
        if args.ffn_type != "mlp":
            raise ValueError(
                "Auto-downloaded checkpoints only support the default MLP FFN. "
                "Pass --ckpt when sampling a model trained with a custom ffn_type."
            )
        if args.ffn_inner_recursion_steps != 1:
            raise ValueError(
                "Auto-downloaded checkpoints only support ffn_inner_recursion_steps=1. "
                "Pass --ckpt when sampling a checkpoint trained with nested FFN recursion."
            )

    # Load model:
    latent_size = args.image_size // 8
    model = DiT_models[args.model](
        input_size=latent_size,
        num_classes=args.num_classes,
        ffn_type=args.ffn_type,
        ffn_local_kernel_size=args.ffn_local_kernel_size,
        ffn_local_mixer_depth=args.ffn_local_mixer_depth,
        ffn_inner_recursion_steps=args.ffn_inner_recursion_steps,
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
    model.eval()  # important!
    diffusion = create_diffusion(str(args.num_sampling_steps))
    vae = AutoencoderKL.from_pretrained(f"stabilityai/sd-vae-ft-{args.vae}").to(device)

    # Labels to condition the model with (feel free to change):
    class_labels = [207, 360, 387, 974, 88, 979, 417, 279]

    # Create sampling noise:
    n = len(class_labels)
    z = torch.randn(n, 4, latent_size, latent_size, device=device)
    y = torch.tensor(class_labels, device=device)

    # Setup classifier-free guidance:
    z = torch.cat([z, z], 0)
    y_null = torch.tensor([1000] * n, device=device)
    y = torch.cat([y, y_null], 0)
    model_kwargs = dict(y=y, cfg_scale=args.cfg_scale)

    # Sample images:
    samples = diffusion.p_sample_loop(
        model.forward_with_cfg, z.shape, z, clip_denoised=False, model_kwargs=model_kwargs, progress=True, device=device
    )
    samples, _ = samples.chunk(2, dim=0)  # Remove null class samples
    samples = vae.decode(samples / 0.18215).sample

    # Save and display images:
    save_image(samples, "sample.png", nrow=4, normalize=True, value_range=(-1, 1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, choices=list(DiT_models.keys()), default="DiT-XL/2")
    parser.add_argument("--vae", type=str, choices=["ema", "mse"], default="mse")
    parser.add_argument("--image-size", type=int, choices=[256, 512], default=256)
    parser.add_argument("--num-classes", type=int, default=1000)
    parser.add_argument("--cfg-scale", type=float, default=4.0)
    parser.add_argument("--num-sampling-steps", type=int, default=250)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--ckpt", type=str, default=None,
                        help="Optional path to a DiT checkpoint (default: auto-download a pre-trained DiT-XL/2 model).")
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
    parser.add_argument("--use-swiglu", type=str2bool, default=False, help="Backward-compatible alias for --ffn-type swiglu.")
    args = parser.parse_args()
    main(args)
