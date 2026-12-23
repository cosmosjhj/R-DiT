"""ImageNet backbone and optimizer presets."""

from dataclasses import dataclass
from pathlib import Path

import yaml


SD_VAE = "stabilityai/sd-vae-ft-ema"
SD_REVISION = "f04b2c4b98319346dad8c65879f680b1997b204a"
SD_SCALE = 0.18215


@dataclass(frozen=True)
class Recipe:
    name: str
    latent_shape: list[int]
    patch_size: int
    width: int
    heads: int
    rope: bool
    rmsnorm: bool
    qknorm: bool
    lr: float
    betas: list[float]
    grad_clip: float | None

    @property
    def multiplier(self):
        return SD_SCALE if self.name == "sdvae" else 1.0


def load_recipe(name):
    if name not in ("sdvae", "vavae"):
        raise ValueError("Choose sdvae or vavae")
    path = Path(__file__).resolve().parents[1] / "configs" / f"{name}.yaml"
    return Recipe(name, **yaml.safe_load(path.read_text()))
