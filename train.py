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
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from torchvision.datasets import ImageFolder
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
from models import DiT_models
from diffusion import create_diffusion
from diffusers.models import AutoencoderKL

from torch_fidelity import calculate_metrics
from torchvision.utils import save_image
import math

import subprocess
import re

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


@torch.no_grad()
def evaluate_fid_is(model, diffusion, device, image_size, num_classes, 
                    num_samples=1024, max_recursion_steps=1, hidden_state_recursion=False, recur_start=0.0, recur_end=1.0):
    """
    Generates images, saves to NPZ, and runs the external TF-based evaluator.
    """
    model.eval()
    all_samples = []
    
    print(f"Generating {num_samples} images for evaluation (k={max_recursion_steps})...")
    
    eval_batch_size = 128
    n_batches = math.ceil(num_samples / eval_batch_size)
    
    for i in range(n_batches):
        n = min(eval_batch_size, num_samples - i * eval_batch_size)
        
        # Sample inputs
        z = torch.randn(n, 3, image_size, image_size, device=device)
        y = torch.randint(0, num_classes, (n,), device=device)
        
        # Pass recursion depth to the sampling logic
        model_kwargs = dict(y=y, 
                            max_recursion_steps=max_recursion_steps, 
                            hidden_state_recursion=hidden_state_recursion,
                            recur_start=recur_start,
                            recur_end=recur_end,
                        )
        
        # Diffusion Sampling
        samples = diffusion.p_sample_loop(
            model.forward, z.shape, z, clip_denoised=False, 
            model_kwargs=model_kwargs,
            progress=False, device=device
        )
        
        # Convert to [0, 1], then to numpy uint8 [0, 255]
        samples = (samples + 1) / 2.0
        samples = samples.clamp(0, 1).cpu().numpy()
        all_samples.append(samples)

    # 1. Prepare NPZ for Evaluator
    all_samples = np.concatenate(all_samples, axis=0)
    all_samples = (all_samples * 255).astype(np.uint8)
    # Convert NCHW (Torch) to NHWC (TF/Numpy)
    all_samples = all_samples.transpose(0, 2, 3, 1) 
    
    sample_path = f"temp_samples_k{max_recursion_steps}_{int(time())}.npz"
    np.savez(sample_path, arr_0=all_samples)

    # 2. Define Reference path (Ensure you have created this file!)
    ref_path = "data/cifar10_train.npz" 
    
    # 3. Call External Evaluator
    # print("Launching TensorFlow Evaluator...")

    # try:
    #     cmd = ["python", "evaluations/evaluator.py", ref_path, sample_path]
    #     # Change check_output to run with capture_output=True to see the error
    #     result = subprocess.run(cmd, capture_output=True, text=True)
        
    #     if result.returncode != 0:
    #         print("--- EVALUATOR STDOUT ---")
    #         print(result.stdout)
    #         print("--- EVALUATOR STDERR ---")
    #         print(result.stderr) # This will show the actual Python error
    #         raise Exception(f"Evaluator exited with code {result.returncode}")

    #     output_text = result.stdout

    try:
        cmd = ["python", "evaluations/evaluator.py", ref_path, sample_path]
        result = subprocess.check_output(cmd, stderr=subprocess.STDOUT).decode()
        
        # 4. Parse Metrics using Regex
        metrics = {
            "Inception_Score": float(re.search(r"Inception Score: ([\d.]+)", result).group(1)),
            "FID": float(re.search(r"FID: ([\d.]+)", result).group(1)),
            "sFID": float(re.search(r"sFID: ([\d.]+)", result).group(1)),
            "Precision": float(re.search(r"Precision: ([\d.]+)", result).group(1)),
            "Recall": float(re.search(r"Recall: ([\d.]+)", result).group(1)),
        }
        
        print(f"Evaluation Results: {metrics}")
        
    except Exception as e:
        print(f"Evaluation failed: {e}")
        metrics = None
    finally:
        # Cleanup
        if os.path.exists(sample_path):
            os.remove(sample_path)
    
    model.train() # Switch back to train mode
    return metrics

#################################################################################[]
#                                  Training Loop                                #
#################################################################################

def main(args):
    """
    Trains a new DiT model.
    """
    assert torch.cuda.is_available(), "Training currently requires at least one GPU."

    # Setup DDP:
    dist.init_process_group("nccl")
    assert args.global_batch_size % dist.get_world_size() == 0, f"Batch size must be divisible by world size."
    rank = dist.get_rank()
    device = rank % torch.cuda.device_count()
    seed = args.global_seed * dist.get_world_size() + rank
    torch.manual_seed(seed)
    torch.cuda.set_device(device)
    print(f"Starting rank={rank}, seed={seed}, world_size={dist.get_world_size()}.")
    
    dataset_name = 'cifar10'

    # Setup an experiment folder:
    if rank == 0:
        os.makedirs(args.results_dir, exist_ok=True)  # Make results folder (holds all experiment subfolders)
        experiment_index = len(glob(f"{args.results_dir}/*"))
        model_string_name = args.model.replace("/", "-")  # e.g., DiT-XL/2 --> DiT-XL-2 (for naming folders)
        canonical_name = f"{experiment_index:03d}-{model_string_name}-recur{args.max_recursion_steps}-lambda{args.recursive_weight}"
        final_wandb_name = args.wandb_name if args.wandb_name else canonical_name

        experiment_dir = f"{args.results_dir}/{final_wandb_name}"
        checkpoint_dir = f"{experiment_dir}/checkpoints"
        os.makedirs(checkpoint_dir, exist_ok=True)
        logger = create_logger(experiment_dir)
        logger.info(f"Experiment directory created at {experiment_dir}")
        wandb.init(
            project="DiT-CIFAR10-Recursive",  # Change this to your project name
            name=final_wandb_name, 
            config=vars(args)
        )
    else:
        logger = create_logger(None)

    # Create model:
    
    if dataset_name == 'imagenet':
        assert args.image_size % 8 == 0, "Image size must be divisible by 8 (for the VAE encoder)."
        latent_size = args.image_size // 8
        model = DiT_models[args.model](
            input_size=latent_size,
            num_classes=args.num_classes
        )
    elif dataset_name == 'cifar10':
        # NEW (Pixel Space Logic - Use this!)
        model = DiT_models[args.model](
            input_size=args.image_size, 
            num_classes=args.num_classes, 
            in_channels=3,
            learn_sigma=False,
            max_recursion_steps=args.max_recursion_steps,
            hidden_state_recursion=args.hidden_state_recursion,
        )
    # Note that parameter initialization is done within the DiT constructor
    ema = deepcopy(model).to(device)  # Create an EMA of the model for use after training
    requires_grad(ema, False)
    model = DDP(model.to(device), device_ids=[rank])
    diffusion = create_diffusion(timestep_respacing="",
                                 predict_xstart=True,   # x0 prediction is ensured!
                                 rescale_learned_sigmas=False,
                                 diffusion_steps=1000,
                            )  # default: 1000 steps, linear noise schedule
    if dataset_name == 'imagenet':
        vae = AutoencoderKL.from_pretrained(f"stabilityai/sd-vae-ft-{args.vae}").to(device)
    elif dataset_name == 'cifar10':
        vae = None
    logger.info(f"DiT Parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Setup optimizer (we used default Adam betas=(0.9, 0.999) and a constant learning rate of 1e-4 in our paper):
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0)

    # Setup data
    if dataset_name == 'imagenet':
        transform = transforms.Compose([
            transforms.Lambda(lambda pil_image: center_crop_arr(pil_image, args.image_size)),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5], inplace=True)
        ])
        dataset = ImageFolder(args.data_path, transform=transform)
    elif dataset_name == 'cifar10':
        transform = transforms.Compose([
            # No center_crop_arr needed! CIFAR is already 32x32 square.
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5], inplace=True)
        ])
        if rank == 0:
            dataset = CIFAR10(root=args.data_path, train=True, download=True, transform=transform)
            dist.barrier() # Wait for download to finish
        else:
            dist.barrier() # Wait for rank 0
            dataset = CIFAR10(root=args.data_path, train=True, download=False, transform=transform)
            
    sampler = DistributedSampler(
        dataset,
        num_replicas=dist.get_world_size(),
        rank=rank,
        shuffle=True,
        seed=args.global_seed
    )
    loader = DataLoader(
        dataset,
        batch_size=int(args.global_batch_size // dist.get_world_size()),
        shuffle=False,
        sampler=sampler,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True
    )
    logger.info(f"Dataset contains {len(dataset):,} images ({args.data_path})")

    # Prepare models for training:
    update_ema(ema, model.module, decay=0)  # Ensure EMA is initialized with synced weights
    model.train()  # important! This enables embedding dropout for classifier-free guidance
    ema.eval()  # EMA model should always be in eval mode

    # Variables for monitoring/logging purposes:
    train_steps = 0
    log_steps = 0
    running_loss = 0
    avg_loss = 0.0  
    start_time = time()
    
    last_n_checkpoints = [] # Stores paths of the saved files
    max_keep_ckpts = 5      # Keep only the last 5

    logger.info(f"Training for {args.epochs} epochs...")
    for epoch in range(args.epochs):
        sampler.set_epoch(epoch)
        logger.info(f"Beginning epoch {epoch}...")
        for x, y in loader:
            x = x.to(device)
            y = y.to(device)
            if dataset_name == 'imagenet':
                with torch.no_grad():
                    # Map input images to latent space + normalize latents:
                    x = vae.encode(x).latent_dist.sample().mul_(0.18215)
            t = torch.randint(0, diffusion.num_timesteps, (x.shape[0],), device=device)
            
            model_kwargs = dict(y=y, 
                                max_recursion_steps=args.max_recursion_steps, 
                                recursive_weight=args.recursive_weight, 
                                hidden_state_recursion=args.hidden_state_recursion,
                                recur_start=args.recur_start,
                                recur_end=args.recur_end,
                                )
            opt.zero_grad()
            loss_dict = diffusion.training_losses(model, x, t, model_kwargs)
            loss = loss_dict["loss"].mean()
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            update_ema(ema, model.module)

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
                # Reduce loss history over all processes:
                avg_loss = torch.tensor(running_loss / log_steps, device=device)
                dist.all_reduce(avg_loss, op=dist.ReduceOp.SUM)
                avg_loss = avg_loss.item() / dist.get_world_size()
                logger.info(f"(step={train_steps:07d}), Train Loss: {avg_loss:.4f}, Train Steps/Sec: {steps_per_sec:.2f}")
                if rank == 0 and wandb.run is not None:
                    metrics_to_log = {
                        "train/loss": loss.item(),
                        "train/grad_norm": grad_norm.item(),
                        "epoch": epoch,
                    }
                    # Add phase-specific losses (e.g., train/loss_k0, train/loss_k1)
                    for key, val in loss_dict["phase_losses"].items():
                        metrics_to_log[f"train/{key}"] = val
                    wandb.log(metrics_to_log, step=train_steps)
                
                running_loss = 0
                log_steps = 0
                start_time = time()

            # Save DiT checkpoint:
            if train_steps % args.ckpt_every == 0 and train_steps > 0:
                if rank == 0:
                    checkpoint = {
                        "model": model.module.state_dict(),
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
                    logger.info("Running intermediate FID/IS evaluation...")
                    metrics = evaluate_fid_is(
                        model=ema,
                        diffusion=diffusion,
                        device=device,
                        image_size=args.image_size,
                        num_classes=args.num_classes,
                        num_samples=1024, # Use >2k for more stable Precision/Recall
                        max_recursion_steps=args.max_recursion_steps,
                        hidden_state_recursion=args.hidden_state_recursion,
                        recur_start=args.recur_start,
                        recur_end=args.recur_end,
                    )

                    if metrics is not None and wandb.run is not None:
                        # 1. Log all metrics once to WandB
                        wandb.log({
                            "eval/FID": metrics["FID"],
                            "eval/sFID": metrics["sFID"],
                            "eval/Inception_Score": metrics["Inception_Score"],
                            "eval/Precision": metrics["Precision"],
                            "eval/Recall": metrics["Recall"],
                            "checkpoint_step": train_steps
                        }, commit=False)
                        
                        # 2. Log to local logger (Note the single quotes for keys inside f-string)
                        logger.info(f"Step {train_steps}: FID: {metrics['FID']:.4f}, IS: {metrics['Inception_Score']:.4f}")
                        logger.info(f"Step {train_steps}: Precision: {metrics['Precision']:.4f}, Recall: {metrics['Recall']:.4f}")
                        
                dist.barrier()
                
    model.eval()  # important! This disables randomized embedding dropout
    # do any sampling/FID calculation/etc. with ema (or model) in eval mode ...

    if rank == 0:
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
    parser.add_argument("--data-name", type=str, default="cifar10")
    parser.add_argument("--data-path", type=str, required=True)
    parser.add_argument("--wandb-name", type=str, default=None)
    parser.add_argument("--results-dir", type=str, default="results")
    parser.add_argument("--model", type=str, choices=list(DiT_models.keys()), default="DiT-XL/2")
    parser.add_argument("--image-size", type=int, choices=[32, 64, 256, 512], default=32)
    parser.add_argument("--num-classes", type=int, default=1000)
    parser.add_argument("--epochs", type=int, default=1400)
    parser.add_argument("--global-batch-size", type=int, default=256)
    parser.add_argument("--global-seed", type=int, default=0)
    parser.add_argument("--vae", type=str, choices=["ema", "mse"], default="ema")  # Choice doesn't affect training
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--ckpt-every", type=int, default=50_000)
    parser.add_argument("--max-recursion-steps", type=int, default=1)
    parser.add_argument("--recursive-weight", type=float, default=1.0)
    parser.add_argument("--hidden-state-recursion", type=str2bool, default=False)
    parser.add_argument("--recur-start", type=float, default=0.0,
                    help="Fraction of transformer depth to start recursion pass at (k>=1).")
    parser.add_argument("--recur-end", type=float, default=1.0,
                        help="Fraction of transformer depth to end recursion pass at (k>=1).")
    args = parser.parse_args()
    main(args)
