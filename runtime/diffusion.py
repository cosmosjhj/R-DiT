"""Fixed-variance diffusion for SD-VAE DiT, following DiT and OpenAI guided-diffusion."""

from dataclasses import dataclass
import numpy as np
import torch
from torch.nn import functional as F

LEVELS = 1000
ALPHA_BAR = np.cumprod(1.0 - np.linspace(1e-4, 0.02, LEVELS, dtype=np.float64))


@dataclass(frozen=True)
class DiscreteSchedule:
    """The original low-noise ramp, indexed by discrete diffusion timestep."""

    average: int
    span: int

    def __post_init__(self):
        if self.average < 1 or not 0 <= self.span < self.average:
            raise ValueError("R must be positive and the depth span must lie in [0, R)")

    @property
    def depths(self):
        return range(self.average - self.span, self.average + self.span + 1)

    def depths_for_timesteps(self, times, levels=LEVELS):
        if levels == 1:
            return torch.full_like(times, self.average)
        fraction = times.float() / (levels - 1)
        return (self.average + self.span * (1 - 2 * fraction)).round().long()

    def as_dict(self):
        return dict(average=self.average, span=self.span, levels=LEVELS, noise_schedule="linear")

    @classmethod
    def from_dict(cls, value):
        schedule = cls(value["average"], value["span"])
        if schedule.as_dict() != value:
            raise ValueError("Unsupported SD-VAE diffusion schedule")
        return schedule


class NoisePrediction:
    """Train the last recursion to predict the noise added to a scaled SD-VAE latent."""

    def __init__(self, device):
        self.signal = torch.tensor(np.sqrt(ALPHA_BAR), device=device, dtype=torch.float32)
        self.noise = torch.tensor(np.sqrt(1 - ALPHA_BAR), device=device, dtype=torch.float32)

    def add_noise(self, x, t, noise):
        return self.signal[t, None, None, None] * x + self.noise[t, None, None, None] * noise

    def loss(self, model, x, t, **kwargs):
        noise = torch.randn_like(x)
        prediction = model(self.add_noise(x, t, noise), t, **kwargs)
        return F.mse_loss(prediction.float(), noise)


def respaced_timesteps(steps):
    """Match DiT's single-section spacing, including its cumulative rounding."""
    if not 1 <= steps <= LEVELS:
        raise ValueError(f"SD-VAE requires 1 <= T <= {LEVELS}")
    if steps == 1:
        return [LEVELS - 1]
    stride = (LEVELS - 1) / (steps - 1)
    index = 0.0
    result = []
    for _ in range(steps):
        result.append(round(index))
        index += stride
    return result


class DiscreteSampler:
    """DDIM (eta=0) or fixed-large DDPM without clipping the predicted clean latent."""

    def __init__(self, steps, schedule, method, device):
        if method not in ("ddim", "ddpm"):
            raise ValueError("Choose ddim or ddpm")
        self.method = method
        self.timesteps = respaced_timesteps(steps)
        self.depths = schedule.depths_for_timesteps(torch.arange(steps), steps).tolist()
        alpha = ALPHA_BAR[self.timesteps]
        prev = np.append(1.0, alpha[:-1])
        beta = 1 - alpha / prev

        def tensor(values):
            return torch.tensor(values, device=device, dtype=torch.float32)

        self.recip = tensor(np.sqrt(1 / alpha))
        self.recip_noise = tensor(np.sqrt(1 / alpha - 1))
        self.prev = tensor(prev)
        self.clean_coef = tensor(beta * np.sqrt(prev) / (1 - alpha))
        self.noisy_coef = tensor((1 - prev) * np.sqrt(1 - beta) / (1 - alpha))
        self.std = torch.exp(0.5 * tensor(np.log(beta)))

    def step(self, x, eps, i, generator=None):
        scaled = self.recip[i] * x
        clean = scaled - self.recip_noise[i] * eps
        if i == 0:
            return clean
        if self.method == "ddim":
            eps = (scaled - clean) / self.recip_noise[i]
            return self.prev[i].sqrt() * clean + (1 - self.prev[i]).sqrt() * eps
        noise = torch.randn(x.shape, dtype=x.dtype, device=x.device, generator=generator)
        return self.clean_coef[i] * clean + self.noisy_coef[i] * x + self.std[i] * noise

    @torch.no_grad()
    def sample(self, model, x, labels, cfg_scale, generator=None):
        # The original SD-VAE launcher uses scale zero for class conditioning without CFG.
        guided = cfg_scale > 1
        if guided:
            labels = torch.cat((labels, torch.full_like(labels, 1000)))
        for i in reversed(range(len(self.timesteps))):
            t = torch.full_like(labels, self.timesteps[i])
            inputs = torch.cat((x, x)) if guided else x
            eps = model(inputs, t, labels, recursion_steps=self.depths[i])
            if guided:
                cond, uncond = eps.chunk(2)
                eps = uncond + cfg_scale * (cond - uncond)
            x = self.step(x, eps, i, generator)
        return x
