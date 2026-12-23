import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from torchvision import transforms
from torchvision.datasets import ImageFolder
from tqdm import tqdm
from evaluation.autoencoder import center_crop_arr, load_vavae, DECODER
from evaluation.sdvae import load_sdvae
from runtime.recipes import load_recipe, SD_VAE, SD_REVISION


def init_distributed():
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", device_id=device)
    return dist.get_rank(), dist.get_world_size(), device


def build_encoder(args, device):
    recipe = load_recipe(args.config)
    metadata = dict(
        tokenizer=args.config,
        image_size=256,
        hflip_prob=args.hflip_prob,
        latent_multiplier=recipe.multiplier,
        embed_dim=recipe.latent_shape[0],
        sample_shape=recipe.latent_shape,
        seed=args.global_seed,
        world_size=dist.get_world_size(),
        global_batch_size=args.global_batch_size,
        num_workers=args.num_workers,
    )

    if args.config == "sdvae":
        vae = load_sdvae(device, SD_VAE, SD_REVISION)
        metadata.update(encoder=SD_VAE, revision=SD_REVISION)
    else:
        vae = load_vavae(args.decoder, device)
        metadata["decoder_sha256"] = DECODER["sha256"]

    @torch.inference_mode()
    def encode(images):
        encoded = vae.encode(images)
        if args.config == "sdvae":
            return encoded.latent_dist.sample() * recipe.multiplier
        return encoded.sample()

    return encode, metadata


def main(args):
    assert torch.cuda.is_available(), "Latent extraction requires at least one CUDA device."

    rank, world_size, device = init_distributed()
    seed = args.global_seed * world_size + rank
    torch.manual_seed(seed)
    if args.global_batch_size < 1 or args.global_batch_size % world_size != 0:
        raise ValueError(
            f"global_batch_size ({args.global_batch_size}) must be divisible by world size ({world_size})"
        )

    output_root = Path(args.features_path)
    features_dir = output_root / "imagenet256_features"
    labels_dir = output_root / "imagenet256_labels"

    if rank == 0:
        if output_root.exists() and any(output_root.iterdir()):
            raise FileExistsError(f"Use an empty cache directory: {output_root}")
        output_root.mkdir(parents=True, exist_ok=True)
        features_dir.mkdir(parents=True, exist_ok=True)
        labels_dir.mkdir(parents=True, exist_ok=True)

    dist.barrier()
    encode_fn, metadata = build_encoder(args, device)

    transform = transforms.Compose(
        [
            transforms.Lambda(lambda pil_image: center_crop_arr(pil_image, args.image_size)),
            transforms.RandomHorizontalFlip(p=args.hflip_prob),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5], inplace=True),
        ]
    )
    dataset = ImageFolder(args.data_path, transform=transform)
    if len(dataset.classes) != 1000:
        raise ValueError("Expected ImageNet-1K in ImageFolder layout")
    sampler = DistributedSampler(
        dataset,
        num_replicas=world_size,
        rank=rank,
        shuffle=False,
        seed=args.global_seed,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.global_batch_size // world_size,
        shuffle=False,
        sampler=sampler,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=False,
    )

    num_samples = len(sampler)
    sample_shape = None
    if rank == 0:
        print(f"Encoding {len(dataset):,} images on {world_size} GPUs ({num_samples:,} images per rank)")

    progress = tqdm(
        total=len(loader),
        desc="Extracting latents",
        dynamic_ncols=True,
        disable=(rank != 0),
    )

    for step, (images, labels) in enumerate(loader):
        images = images.to(device)
        labels = labels.to(device)
        latents = encode_fn(images)

        if not torch.isfinite(latents).all() or list(latents.shape[1:]) != metadata["sample_shape"]:
            raise ValueError("Invalid autoencoder output")
        if sample_shape is None:
            sample_shape = tuple(int(dim) for dim in latents.shape[1:])

        latents_np = latents.detach().cpu().numpy()
        labels_np = labels.detach().cpu().numpy()

        for i in range(latents_np.shape[0]):
            save_num = step * args.global_batch_size + world_size * i + rank
            if save_num >= len(dataset):
                continue  # drop DistributedSampler padding
            np.save(features_dir / f"{save_num}.npy", np.expand_dims(latents_np[i], axis=0))
            np.save(labels_dir / f"{save_num}.npy", np.expand_dims(labels_np[i], axis=0))

        progress.update(1)
        if rank == 0:
            progress.set_postfix(
                batch=latents_np.shape[0],
                latent_shape=sample_shape,
            )

    progress.close()

    dist.barrier()

    if rank == 0:
        if sample_shape is None:
            raise RuntimeError("No samples were encoded.")
        metadata["num_samples"] = len(dataset)
        metadata["sample_shape"] = sample_shape
        metadata["source_data_path"] = args.data_path
        metadata["output_path"] = str(output_root)
        with (output_root / "latent_metadata.json").open("w") as f:
            json.dump(metadata, f, indent=2)
        print(f"Saved latent metadata to {output_root / 'latent_metadata.json'}")

    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Encode one view per ImageNet-1K training image for R-DiT."
    )
    parser.add_argument("--data-path", type=str, required=True, help="ImageFolder root for raw images.")
    parser.add_argument(
        "--features-path", type=str, required=True, help="Output directory for npy latents."
    )
    parser.add_argument(
        "--config", choices=["sdvae", "vavae"], default=os.environ.get("CONFIG", "vavae")
    )
    parser.add_argument("--image-size", type=int, choices=[256], default=256)
    parser.add_argument("--global-batch-size", type=int, default=256)
    parser.add_argument("--global-seed", type=int, default=0)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--hflip-prob", type=float, default=0.5)
    parser.add_argument("--decoder", default="assets/decoder.pt", help="Autoencoder checkpoint.")
    parser.add_argument("--vavae-ckpt", dest="decoder", help=argparse.SUPPRESS)
    args = parser.parse_args()
    main(args)
