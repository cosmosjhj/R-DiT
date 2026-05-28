# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""
A minimal training script for DiT using PyTorch DDP.
"""

import os
os.environ["TORCH_LOAD_WEIGHTS_ONLY"] = "FALSE"
import wandb 
import torch
# the first flag below was False when we tested this script but True makes A100 training a lot faster:
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
import torch.distributed as dist
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.datasets import CIFAR10
import numpy as np

from collections import OrderedDict
from PIL import Image
from copy import deepcopy
from glob import glob
from time import time
import argparse
import logging

from accelerate import Accelerator
from accelerate.utils import set_seed, InitProcessGroupKwargs, DistributedDataParallelKwargs
from models.models import DiT_models
from models.ffn import FFN_TYPES, normalize_ffn_type
from diffusion import create_diffusion
from diffusers.models import AutoencoderKL

from torch_fidelity import calculate_metrics
from torchvision.utils import save_image
import math

import subprocess
import re
from datetime import timedelta

#################################################################################
#                             Training Helper Functions                         #
#################################################################################

def str2bool(v):
    if isinstance(v, bool):
        return v
    if v.lower() in ('yes', 'true', 't', 'y', '1'):
        return True
    elif v.lower() in ('no', 'false', 'f', 'n', '0'):
        return False
    else:
        raise argparse.ArgumentTypeError('Boolean value expected.')
    
    
@torch.no_grad()
def update_ema(ema_model, model, decay=0.9999):
    """
    Step the EMA model towards the current model.
    """
    ema_params = OrderedDict(ema_model.named_parameters())
    model_params = OrderedDict(model.named_parameters())

    for name, param in model_params.items():
        name = name.replace("module.", "")
        # TODO: Consider applying only to params that require_grad to avoid small numerical changes of pos_embed
        ema_params[name].mul_(decay).add_(param.data, alpha=1 - decay)


def requires_grad(model, flag=True):
    """
    Set requires_grad flag for all parameters in a model.
    """
    for p in model.parameters():
        p.requires_grad = flag


def cleanup():
    """
    End DDP training.
    """
    dist.destroy_process_group()


def create_logger(logging_dir):
    """
    Create a logger that writes to a log file and stdout.
    """
    if dist.get_rank() == 0:  # real logger
        logging.basicConfig(
            level=logging.INFO,
            format='[\033[34m%(asctime)s\033[0m] %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S',
            handlers=[logging.StreamHandler(), logging.FileHandler(f"{logging_dir}/log.txt")]
        )
        logger = logging.getLogger(__name__)
    else:  # dummy logger (does nothing)
        logger = logging.getLogger(__name__)
        logger.addHandler(logging.NullHandler())
    return logger


def center_crop_arr(pil_image, image_size):
    """
    Center cropping implementation from ADM.
    https://github.com/openai/guided-diffusion/blob/8fb3ad9197f16bbc40620447b2742e13458d2831/guided_diffusion/image_datasets.py#L126
    """
    while min(*pil_image.size) >= 2 * image_size:
        pil_image = pil_image.resize(
            tuple(x // 2 for x in pil_image.size), resample=Image.BOX
        )

    scale = image_size / min(*pil_image.size)
    pil_image = pil_image.resize(
        tuple(round(x * scale) for x in pil_image.size), resample=Image.BICUBIC
    )

    arr = np.array(pil_image)
    crop_y = (arr.shape[0] - image_size) // 2
    crop_x = (arr.shape[1] - image_size) // 2
    return Image.fromarray(arr[crop_y: crop_y + image_size, crop_x: crop_x + image_size])

class CustomDataset(Dataset):
    def __init__(self, features_dir, labels_dir):
        self.features_dir = features_dir
        self.labels_dir = labels_dir

        self.features_files = sorted(os.listdir(features_dir))
        self.labels_files = sorted(os.listdir(labels_dir))

    def __len__(self):
        assert len(self.features_files) == len(self.labels_files), \
            "Number of feature files and label files should be same"
        return len(self.features_files)

    def __getitem__(self, idx):
        feature_file = self.features_files[idx]
        label_file = self.labels_files[idx]

        features = np.load(os.path.join(self.features_dir, feature_file))
        labels = np.load(os.path.join(self.labels_dir, label_file))
        return torch.from_numpy(features), torch.from_numpy(labels)


@torch.no_grad()
def evaluate_fid_is(model, diffusion, device, image_size, num_classes, ref_path, dataset_name, vae,
                    num_samples=1024, 
                    max_recursion_steps=1,
                    hidden_state_recursion=False, 
                    recur_start=0.0, 
                    recur_end=1.0,
                    eval_batch_size=32,
                    tmp_dir=None,):
    """
    Generates images, saves to NPZ, and runs the external TF-based evaluator.
    """
    
    assert dist.is_available() and dist.is_initialized(), "DDP not initialized."
    world = dist.get_world_size()
    rank = dist.get_rank()
    model.eval()

    if tmp_dir is None:
        # safest: a directory inside your experiment/results folder on shared filesystem
        tmp_dir = os.path.join(os.getcwd(), "eval_tmp")
        
    if rank == 0:
        os.makedirs(tmp_dir, exist_ok=True)
    dist.barrier()

    samples_per_rank = math.ceil(num_samples / world)

    # Define sampling shape
    if dataset_name == "imagenet":
        latent_size = image_size // 8
        img_dims = (4, latent_size, latent_size)
    else:
        img_dims = (3, image_size, image_size)
    
    if rank == 0:
        print(f"[eval] Generating {num_samples} images total "
              f"({samples_per_rank} per rank x {world})  k={max_recursion_steps}")
            
    local_chunks = []
    n_batches = math.ceil(samples_per_rank / eval_batch_size)
    
    for i in range(n_batches):
        n = min(eval_batch_size, samples_per_rank - i * eval_batch_size)
        if n <= 0:
            break

        z = torch.randn((n, *img_dims), device=device)
        y = torch.randint(0, num_classes, (n,), device=device)

        model_kwargs = dict(
            y=y,
            max_recursion_steps=max_recursion_steps,
            hidden_state_recursion=hidden_state_recursion,
            recur_start=recur_start,
            recur_end=recur_end,
        )

        # pass model (not model.forward)
        samples = diffusion.p_sample_loop(
            model, z.shape, z,
            clip_denoised=False,
            model_kwargs=model_kwargs,
            progress=False,
            device=device,
        )

        if dataset_name == "imagenet":
            samples = vae.decode(samples / 0.18215).sample

        # [-1,1] -> [0,1]
        samples = (samples + 1) / 2.0
        samples = samples.clamp(0, 1).cpu().numpy()  # NCHW float
        local_chunks.append(samples)

    if len(local_chunks) == 0:
        # extremely unlikely, but keep safe
        local = np.zeros((0, *img_dims), dtype=np.float32)
    else:
        local = np.concatenate(local_chunks, axis=0)[:samples_per_rank]  # NCHW float32

    local_u8_nhwc = (local * 255).astype(np.uint8).transpose(0, 2, 3, 1)  # NHWC uint8
    dist.barrier()
    gathered = [None for _ in range(world)]
    dist.all_gather_object(gathered, local_u8_nhwc)
    
    metrics = None
    
    if rank == 0:
        # Merge and trim
        all_samples = np.concatenate(gathered, axis=0)[:num_samples]  # (N, H, W, C) uint8

        sample_path = f"temp_samples_eval_{int(time())}.npz"
        np.savez(sample_path, arr_0=all_samples)

        try:
            cmd = ["python", "evaluations/evaluator.py", ref_path, sample_path]
            result = subprocess.check_output(cmd, stderr=subprocess.STDOUT).decode()

            # Parse metrics
            metrics = {
                "Inception_Score": float(re.search(r"Inception Score: ([\d.]+)", result).group(1)),
                "FID": float(re.search(r"FID: ([\d.]+)", result).group(1)),
                "sFID": float(re.search(r"sFID: ([\d.]+)", result).group(1)),
                "Precision": float(re.search(r"Precision: ([\d.]+)", result).group(1)),
                "Recall": float(re.search(r"Recall: ([\d.]+)", result).group(1)),
            }
            print(f"[eval] {metrics}")

        except subprocess.CalledProcessError as e:
            print("[eval] evaluator.py failed!")
            print("----- STDOUT/STDERR -----")
            print(e.output.decode() if isinstance(e.output, (bytes, bytearray)) else e.output)
            metrics = None
        except Exception as e:
            print(f"[eval] Evaluator failed on rank0: {e}")
            metrics = None
        finally:
            if os.path.exists(sample_path):
                os.remove(sample_path)

    # Broadcast metrics to all ranks so caller can use it safely
    obj_list = [metrics]
    dist.broadcast_object_list(obj_list, src=0)
    metrics = obj_list[0]

    dist.barrier()
    model.train()
    return metrics

#################################################################################[]
#                                  Training Loop                                #
#################################################################################

def main(args):
    """
    Trains a new DiT model.
    """
    args.ffn_type = normalize_ffn_type(args.ffn_type, use_swiglu=args.use_swiglu)
    assert torch.cuda.is_available(), "Training currently requires at least one GPU."

    ddp_find_unused = (args.max_recursion_steps == 1) or (not args.hidden_state_recursion) or args.stochastic_depth
    ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=ddp_find_unused)

    kwargs = InitProcessGroupKwargs(timeout=timedelta(seconds=1800))

    # Initialize Accelerator with the kwargs
    accelerator = Accelerator(
        mixed_precision="bf16",
        kwargs_handlers=[kwargs, ddp_kwargs]
    )
    set_seed(args.global_seed)
    device = accelerator.device
    
    dataset_name = args.data_name
    if dataset_name == 'imagenet':
        assert args.image_size in [64, 256, 512], "Image size for ImageNet must be one of [64, 256, 512]."
        assert args.num_classes == 1000, "Number of classes for ImageNet must be 1000."
        print("Training on ImageNet dataset.")
        project_name = "DiT-ImageNet-Recursive"
    elif dataset_name == 'cifar10':
        assert args.image_size == 32, "Image size for CIFAR-10 must be 32."
        assert args.num_classes == 10, "Number of classes for CIFAR-10 must be 10."
        print("Training on CIFAR-10 dataset.")
        project_name = "DiT-CIFAR10-Recursive"
        
        
    # Setup an experiment folder:
    if accelerator.is_main_process:
        os.makedirs(args.results_dir, exist_ok=True)  # Make results folder (holds all experiment subfolders)
        experiment_index = len(glob(f"{args.results_dir}/*"))
        model_string_name = args.model.replace("/", "-")  # e.g., DiT-XL/2 --> DiT-XL-2 (for naming folders)
        ffn_suffix = "" if args.ffn_type == "mlp" else f"-ffn{args.ffn_type}"
        local_mixer_suffix = ""
        if args.ffn_type.startswith("dwconv"):
            local_mixer_suffix = (
                f"-lk{args.ffn_local_kernel_size}"
                f"-ld{args.ffn_local_mixer_depth}"
            )
        recur_attn_suffix = ""
        if args.recur_attn_window_size > 0:
            recur_attn_suffix = (
                f"-raw{args.recur_attn_window_size}"
                f"-ras{args.recur_attn_start_step}"
                f"-ram{args.recur_attn_mode}"
            )
        ffn_inner_recur_suffix = ""
        if args.ffn_inner_recursion_steps > 1:
            ffn_inner_recur_suffix = f"-fir{args.ffn_inner_recursion_steps}"
        canonical_name = (
            f"{experiment_index:03d}-{model_string_name}"
            f"-recur{args.max_recursion_steps}-lambda{args.recursive_weight}"
            f"{ffn_suffix}{local_mixer_suffix}{recur_attn_suffix}{ffn_inner_recur_suffix}"
        )
        final_wandb_name = args.wandb_name if args.wandb_name else canonical_name
        
        experiment_dir = f"{args.results_dir}/{experiment_index:03d}-{model_string_name}-{final_wandb_name}"  # Create an experiment folder
        checkpoint_dir = f"{experiment_dir}/checkpoints"  # Stores saved model checkpoints
        os.makedirs(checkpoint_dir, exist_ok=True)
        logger = create_logger(experiment_dir)
        logger.info(f"Experiment directory created at {experiment_dir}")
        wandb.init(
            project=project_name,  # Change this to your project name
            name=final_wandb_name, 
            config=vars(args)
        )
    # Create model:
    
    if dataset_name == 'imagenet':
        assert args.image_size % 8 == 0, "Image size must be divisible by 8 (for the VAE encoder)."
        latent_size = args.image_size // 8
        model = DiT_models[args.model](
            input_size=latent_size,
            num_classes=args.num_classes,
            learn_sigma=False,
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
            max_recursion_steps=args.max_recursion_steps,
            hidden_state_recursion=args.hidden_state_recursion,
            ffn_inner_recursion_steps=args.ffn_inner_recursion_steps,
        )
    elif dataset_name == 'cifar10':
        model = DiT_models[args.model](
            input_size=args.image_size, 
            num_classes=args.num_classes, 
            in_channels=3,
            learn_sigma=False,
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
            max_recursion_steps=args.max_recursion_steps,
            hidden_state_recursion=args.hidden_state_recursion,
            ffn_inner_recursion_steps=args.ffn_inner_recursion_steps,
        )
    # Note that parameter initialization is done within the DiT constructor
    model = model.to(device)
    ema = deepcopy(model).to(device)  # Create an EMA of the model for use after training
    requires_grad(ema, False)
    diffusion = create_diffusion(timestep_respacing="",
                                predict_xstart=args.predict_xstart,   # x0 prediction is ensured!
                                rescale_learned_sigmas=False,
                                diffusion_steps=1000,
                        )  # default: 1000 steps, linear noise schedule
    
    eval_diffusion = create_diffusion(
        timestep_respacing="250", 
        predict_xstart=args.predict_xstart,
        rescale_learned_sigmas=False,
        diffusion_steps=1000,
    )

    vae = AutoencoderKL.from_pretrained(f"stabilityai/sd-vae-ft-{args.vae}").to(device)
    if accelerator.is_main_process:
        logger.info(f"DiT Parameters: {sum(p.numel() for p in model.parameters()):,}")
        logger.info(f"DDP find_unused_parameters={ddp_find_unused}")
    
    # Setup optimizer (we used default Adam betas=(0.9, 0.999) and a constant learning rate of 1e-4 in our paper):
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0)

    # Setup data:
    if dataset_name == 'imagenet':
        features_dir = f"{args.feature_path}/imagenet256_features"
        labels_dir = f"{args.feature_path}/imagenet256_labels"
        dataset = CustomDataset(features_dir, labels_dir)
        loader = DataLoader(
            dataset,
            batch_size=int(args.global_batch_size // accelerator.num_processes),
            shuffle=True,
            num_workers=args.num_workers,
            pin_memory=True,
            persistent_workers=args.num_workers > 0,
            drop_last=True
        )
    elif dataset_name == 'cifar10':
        transform = transforms.Compose([
            # No center_crop_arr needed! CIFAR is already 32x32 square.
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5], inplace=True)
        ])
        dataset = CIFAR10(root=args.data_path, train=True, download=True, transform=transform)
        loader = DataLoader(
            dataset,
            batch_size=int(args.global_batch_size // accelerator.num_processes),
            shuffle=True,
            num_workers=args.num_workers,
            pin_memory=True,
            persistent_workers=args.num_workers > 0,
            drop_last=True
        )
    if dataset_name == 'imagenet':
        ref_path = "data/VIRTUAL_imagenet256_labeled.npz"
    else:
        ref_path = "data/cifar10_train.npz"
    
    if accelerator.is_main_process:
        logger.info(f"Dataset contains {len(dataset):,} images ({args.feature_path})")

    # Prepare models for training:
    update_ema(ema, model, decay=0)  # Ensure EMA is initialized with synced weights
    model.train()  # important! This enables embedding dropout for classifier-free guidance
    ema.eval()  # EMA model should always be in eval mode
    model, opt, loader = accelerator.prepare(model, opt, loader)

    # Variables for monitoring/logging purposes:
    train_steps = 0
    log_steps = 0
    running_loss = 0
    avg_loss = 0.0  
    start_time = time()
    
    last_n_checkpoints = [] # Stores paths of the saved files
    max_keep_ckpts = 5      # Keep only the last 5
    
    if accelerator.is_main_process:
        logger.info(f"Training for {args.epochs} epochs...")

    for epoch in range(args.epochs):
        if accelerator.is_main_process:
            logger.info(f"Beginning epoch {epoch}...")
        for x, y in loader:
            # x = x.to(device)
            # y = y.to(device)
            x = x.squeeze(dim=1)
            y = y.squeeze(dim=1)
            t = torch.randint(0, diffusion.num_timesteps, (x.shape[0],), device=device)
            
            model_kwargs = dict(y=y, 
                                max_recursion_steps=args.max_recursion_steps, 
                                recursive_weight=args.recursive_weight, 
                                hidden_state_recursion=args.hidden_state_recursion,
                                recur_start=args.recur_start,
                                recur_end=args.recur_end,
                                stochastic_depth=args.stochastic_depth,
                                )
            loss_dict = diffusion.training_losses(model, x, t, model_kwargs)
            loss = loss_dict["loss"].mean()
            opt.zero_grad()
            accelerator.backward(loss)
            if accelerator.sync_gradients:
                accelerator.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            update_ema(ema, model)

            # Log loss values:
            running_loss += loss.item()
            log_steps += 1
            train_steps += 1

            # --- LOGGING TO WANDB ---
            if train_steps % args.log_every == 0:
                # Measure training speed:
                torch.cuda.synchronize()
                end_time = time()
                steps_per_sec = log_steps / (end_time - start_time)
                avg_loss = torch.tensor(running_loss / log_steps, device=device)
                avg_loss = avg_loss.item() / accelerator.num_processes

                avg_loss = torch.tensor(avg_loss, device=accelerator.device)
                avg_loss = accelerator.reduce(avg_loss, reduction="sum")

                if accelerator.is_main_process and wandb.run is not None:
                    
                    logger.info(f"(step={train_steps:07d}) Train Loss: {avg_loss:.4f}, Train Steps/Sec: {steps_per_sec:.2f}")
                    metrics_to_log = {
                        "train/loss": loss.item(),
                        "epoch": epoch,
                    }
                    # Add phase-specific losses (e.g., train/loss_k0, train/loss_k1)
                    for key, val in loss_dict["phase_losses"].items():
                        metrics_to_log[f"train/{key}"] = val
                    wandb.log(metrics_to_log, step=train_steps)
                
                running_loss = 0
                log_steps = 0
                start_time = time()

            # Validation:
            if train_steps % args.eval_every == 0 and train_steps > 0:
                if train_steps % args.ckpt_every == 0:
                    if accelerator.is_main_process:
                        checkpoint = {
                            "model": accelerator.get_state_dict(model),
                            "ema": ema.state_dict(),
                            "opt": opt.state_dict(),
                            "args": args
                        }
                        
                        current_ckpt_path = f"{checkpoint_dir}/{train_steps:07d}.pt"
                        torch.save(checkpoint, current_ckpt_path)
                        logger.info(f"Saved checkpoint to {current_ckpt_path}")  
                        # 3. Rolling Window Logic (Delete Oldest)
                        last_n_checkpoints.append(current_ckpt_path)
                        if len(last_n_checkpoints) > max_keep_ckpts:
                            oldest_ckpt = last_n_checkpoints.pop(0) # Remove first item
                            if os.path.exists(oldest_ckpt):
                                os.remove(oldest_ckpt)
                                logger.info(f"Deleted old checkpoint: {oldest_ckpt}")
                    
                # 4. Run Evaluation (FID/IS)
                # NOTE: We use 'ema' for evaluation as it gives better results
                if accelerator.is_main_process:
                    logger.info("Running intermediate FID/IS evaluation...")
                
                metrics = evaluate_fid_is(
                    model=ema,
                    diffusion=eval_diffusion,
                    device=device,
                    image_size=args.image_size,
                    num_classes=args.num_classes,
                    ref_path=ref_path,
                    dataset_name=dataset_name, 
                    vae=vae,
                    num_samples=1024, # Use >2k for more stable Precision/Recall
                    max_recursion_steps=args.max_recursion_steps,
                    hidden_state_recursion=args.hidden_state_recursion,
                    recur_start=args.recur_start,
                    recur_end=args.recur_end,
                )
                
                if accelerator.is_main_process and metrics is not None:
                    # 1. Log all metrics once to WandB
                    wandb.log({
                        "eval/FID": metrics["FID"],
                        "eval/sFID": metrics["sFID"],
                        "eval/Inception_Score": metrics["Inception_Score"],
                        "eval/Precision": metrics["Precision"],
                        "eval/Recall": metrics["Recall"],
                        "checkpoint_step": train_steps
                    }, step=train_steps) 
                    
                    # 2. Log to local logger (Note the single quotes for keys inside f-string)
                    logger.info(f"Step {train_steps}: FID: {metrics['FID']:.4f}, IS: {metrics['Inception_Score']:.4f}")
                    logger.info(f"Step {train_steps}: Precision: {metrics['Precision']:.4f}, Recall: {metrics['Recall']:.4f}")
                    
                dist.barrier()
                        
                
    model.eval()  # important! This disables randomized embedding dropout
    # do any sampling/FID calculation/etc. with ema (or model) in eval mode ...

    if accelerator.is_main_process:
        # Create the final checkpoint dictionary
        checkpoint = {
            "model": model.module.state_dict(),
            "ema": ema.state_dict(),
            "opt": opt.state_dict(),
            "args": args
        }
        # Define a path for the final model
        final_path = f"{checkpoint_dir}/final_model.pt"
        # Save it to disk
        torch.save(checkpoint, final_path)
        logger.info(f"Saved FINAL checkpoint to {final_path}")
        
        # Optional: Upload to WandB
        if wandb.run is not None:
            wandb.save(final_path)
            wandb.finish()
    cleanup()


if __name__ == "__main__":
    # Default args here will train DiT-XL/2 with the hyperparameters we used in our paper (except training iters).
    parser = argparse.ArgumentParser()
    parser.add_argument("--feature-path", type=str, default="features")
    parser.add_argument("--data-name", type=str, default="cifar10")
    parser.add_argument("--data-path", type=str, required=True)
    parser.add_argument("--wandb-name", type=str, default=None)
    parser.add_argument("--results-dir", type=str, default="results")
    parser.add_argument("--model", type=str, choices=list(DiT_models.keys()), default="DiT-XL/2")
    parser.add_argument("--image-size", type=int, choices=[32, 64, 256, 512], default=32)
    parser.add_argument("--num-classes", type=int, default=1000)
    parser.add_argument("--epochs", type=int, default=1400)
    parser.add_argument("--global-batch-size", type=int, default=256)
    parser.add_argument("--global-seed", type=int, default=42)
    parser.add_argument("--vae", type=str, choices=["ema", "mse"], default="ema")  # Choice doesn't affect training
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--ckpt-every", type=int, default=50_000)
    parser.add_argument("--eval-every", type=int, default=50_000)
    parser.add_argument("--predict-xstart", type=str2bool, default=False, help="Whether DiT should predict x0 (denoised image) or eps (noise).")
    parser.add_argument("--use-qknorm", type=str2bool, default=False, help="Apply per-head normalization to query and key tensors before attention.")
    parser.add_argument(
        "--ffn-type",
        type=str,
        choices=FFN_TYPES,
        default="mlp",
        help="Feed-forward block to use. Depthwise-conv gated FFNs are often strong for recursive image refinement.",
    )
    parser.add_argument(
        "--ffn-local-kernel-size",
        type=int,
        default=3,
        help="Odd kernel size for the local depthwise mixer used by dwconv_* FFNs.",
    )
    parser.add_argument(
        "--ffn-local-mixer-depth",
        type=int,
        default=1,
        help="Number of stacked local depthwise mixers inside dwconv_* FFNs.",
    )
    parser.add_argument(
        "--ffn-inner-recursion-steps",
        type=int,
        default=1,
        help="How many shared FFN inner-loop updates to run inside each recurrent hidden-state block step.",
    )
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
    parser.add_argument("--use-swiglu", type=str2bool, default=False, help="Use SwiGLU in the transformer MLP blocks.")
    parser.add_argument("--use-rope", type=str2bool, default=False, help="Use rotary positional embeddings in attention.")
    parser.add_argument("--use-rmsnorm", type=str2bool, default=False, help="Use RMSNorm in place of LayerNorm where supported.")
    parser.add_argument("--wo-shift", type=str2bool, default=False, help="Disable the adaptive shift term in DiT blocks.")
    parser.add_argument("--max-recursion-steps", type=int, default=1)
    parser.add_argument("--recursive-weight", type=float, default=1.0)
    parser.add_argument("--hidden-state-recursion", type=str2bool, default=False)
    parser.add_argument("--recur-start", type=float, default=0.0,
                    help="Fraction of transformer depth to start recursion pass at (k>=1).")
    parser.add_argument("--recur-end", type=float, default=1.0,
                        help="Fraction of transformer depth to end recursion pass at (k>=1).")
    parser.add_argument("--stochastic-depth", type=str2bool, default=False, help="Whether to apply stochastic depth during training.")
    args = parser.parse_args()
    main(args)
