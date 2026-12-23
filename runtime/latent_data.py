"""Validate ImageNet caches and normalize VA-VAE latents."""

import json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
from torch.utils.data import Dataset
from recipes import load_recipe, SD_VAE, SD_REVISION


class Latents(Dataset):
    def __init__(self, path, stats_path=None, normalize=True, config="vavae"):
        self.path = Path(path)
        self.metadata = json.loads((self.path / "latent_metadata.json").read_text())
        recipe = load_recipe(config)
        self.shape = tuple(recipe.latent_shape)
        if self.metadata["tokenizer"] != config or self.metadata["sample_shape"] != recipe.latent_shape:
            raise ValueError(f"Expected {config} ImageNet256 latents of shape {self.shape}")
        if config == "sdvae":
            if (
                self.metadata.get("latent_multiplier") != recipe.multiplier
                or self.metadata.get("encoder") != SD_VAE
                or self.metadata.get("revision") != SD_REVISION
            ):
                raise ValueError("SD-VAE encoder or latent scale differs from the training recipe")
            normalize = False
        self.count = int(self.metadata["num_samples"])
        self.stats = torch.load(stats_path, weights_only=True) if normalize else None
        if self.stats and (
            self.stats["data_path"] != str(self.path.resolve())
            or self.stats["num_samples"] != self.count
        ):
            raise ValueError("Normalization statistics belong to a different dataset")
        self[0]

    def __len__(self):
        return self.count  # exclude the distributed extractor's padded final sample

    def feature(self, idx):
        x = torch.from_numpy(np.load(self.path / "imagenet256_features" / f"{idx}.npy"))
        if x.shape == (1, *self.shape):
            x = x[0]
        if tuple(x.shape) != self.shape:
            raise ValueError(f"Invalid latent shape at index {idx}, expected {self.shape}")
        return x.float()

    def __getitem__(self, idx):
        x = self.feature(idx)
        y = int(np.load(self.path / "imagenet256_labels" / f"{idx}.npy").item())
        if not 0 <= y < 1000:
            raise ValueError(f"Invalid ImageNet class {y}")
        if self.stats:
            x = (x - self.stats["mean"].squeeze(0)) / self.stats["std"].squeeze(0)
        return x, y


def prepare_stats(path, output):
    output = Path(output)
    if output.exists():
        Latents(path, output)
        return
    dataset = Latents(path, output, normalize=False)
    # Match upstream's 10,000-image, per-channel mean/std reduction (unbiased std).
    indices = np.random.RandomState(0).choice(len(dataset), min(10000, len(dataset)), replace=False)
    with ThreadPoolExecutor(max_workers=8) as pool:
        x = torch.stack(list(pool.map(dataset.feature, indices)))
    stats = dict(
        mean=x.mean(dim=(0, 2, 3), keepdim=True),
        std=x.std(dim=(0, 2, 3), keepdim=True),
        indices=torch.from_numpy(indices),
        seed=0,
        data_path=str(Path(path).resolve()),
        num_samples=len(dataset),
        orientation="one preselected view per image in local cache",
    )
    if not torch.isfinite(x).all() or not (stats["std"] > 0).all():
        raise ValueError("Nonfinite latents or degenerate channel statistics")
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(stats, str(output) + ".tmp")
    Path(str(output) + ".tmp").replace(output)
    print(f"Saved channel statistics from {len(indices)} images to {output}", flush=True)


if __name__ == "__main__":
    import sys

    prepare_stats(sys.argv[1], sys.argv[2])
