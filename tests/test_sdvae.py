"""Offline SD-VAE checks. No model downloads or GPU required."""

import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "runtime"), str(ROOT / "evaluation")]
from diffusion import DiscreteSampler, DiscreteSchedule, NoisePrediction, respaced_timesteps
from latent_data import Latents
from recipes import load_recipe, SD_SCALE, SD_VAE, SD_REVISION
from sample import checkpoint_settings, parse_args


def dry_run(script, **env):
    return subprocess.run(
        ["bash", str(ROOT / script)],
        env=dict(PATH=os.environ["PATH"], CONFIG="sdvae", DRY_RUN="1", **env),
        capture_output=True,
        text=True,
    )


class SDTests(unittest.TestCase):
    def test_launchers(self):
        launch = dry_run("launch.sh")
        launch.check_returncode()
        command = shlex.split(launch.stdout)
        for key, value in [("--config", "sdvae"), ("--L", "3"), ("--R", "4"), ("--global-batch", "256")]:
            self.assertEqual(command[command.index(key) + 1], value)
        self.assertNotIn("--stats", command)
        self.assertIn("/data/sdvae", launch.stdout)
        self.assertIn("/runs/sdvae", launch.stdout)
        for env, sampler, steps in [({}, "ddim", 250), (dict(SAMPLER="ddpm", T="25"), "ddpm", 25)]:
            run = dry_run("evaluate.sh", **env)
            run.check_returncode()
            sample, score = run.stdout.splitlines()
            self.assertNotIn("decoder.pt", sample)
            command = shlex.split(sample)
            args = parse_args(command[command.index("--checkpoint") :])
            self.assertEqual((args.sampler, args.T, args.cfg_scale), (sampler, steps, 0))
            self.assertIn(f"/{sampler}/t{steps}/cfg0/", score)
        for overrides in (dict(SELF_GUIDANCE="1"), dict(T="1001"), dict(SAMPLER="euler")):
            self.assertNotEqual(dry_run("evaluate.sh", **overrides).returncode, 0)

    def test_recipe_and_checkpoint(self):
        sd = load_recipe("sdvae")
        self.assertEqual((sd.patch_size, sd.width, sd.heads), (2, 768, 12))
        self.assertFalse(sd.qknorm or sd.rmsnorm or sd.rope)
        self.assertEqual((sd.lr, sd.betas, sd.grad_clip), (1e-4, [0.9, 0.999], 1.0))
        schedule = DiscreteSchedule(4, 2)
        config = dict(
            recipe="sdvae",
            model_type="rdit-3l-sdvae",
            encoder_revision=SD_REVISION,
            latent_multiplier=SD_SCALE,
            num_blocks=3,
            recursion_capacity=6,
            recursion_schedule=schedule.as_dict(),
        )
        self.assertEqual(checkpoint_settings(config), (3, 6, schedule))
        with self.assertRaises(ValueError):
            checkpoint_settings(dict(config, latent_multiplier=1.0))

    def test_cache_scale_and_shape(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            meta = dict(
                tokenizer="sdvae",
                sample_shape=[4, 32, 32],
                num_samples=1,
                latent_multiplier=SD_SCALE,
                encoder=SD_VAE,
                revision=SD_REVISION,
            )
            info = root / "latent_metadata.json"
            info.write_text(json.dumps(meta))
            latent = torch.randn(4, 32, 32) * SD_SCALE
            for folder, value in [("features", latent.numpy()[None]), ("labels", [5])]:
                path = root / f"imagenet256_{folder}"
                path.mkdir()
                np.save(path / "0.npy", value)
            cache = Latents(root, config="sdvae")
            self.assertIsNone(cache.stats)
            torch.testing.assert_close(cache[0][0], latent, atol=0, rtol=0)
            with self.assertRaises(ValueError):
                Latents(root, config="vavae")
            info.write_text(json.dumps(dict(meta, latent_multiplier=1.0)))
            with self.assertRaises(ValueError):
                Latents(root, config="sdvae")

    def test_noise_and_final_loss(self):
        process = NoisePrediction("cpu")
        t = torch.tensor([0, 999])
        x = torch.ones(2, 4, 2, 2)
        eps = torch.zeros_like(x)
        noisy = process.add_noise(x, t, eps)
        torch.testing.assert_close(noisy[:, 0, 0, 0], torch.tensor([0.99994999875, 0.006352818]))
        weight = torch.nn.Parameter(torch.tensor(0.0))
        torch.manual_seed(23)
        expected = torch.randn_like(x).square().mean()
        torch.manual_seed(23)
        loss = process.loss(lambda x, t: x * weight, x, t)
        torch.testing.assert_close(loss, expected)
        loss.backward()
        self.assertTrue(torch.isfinite(weight.grad) and weight.grad.abs() > 0)

    def test_respacing_and_cfg(self):
        self.assertEqual(respaced_timesteps(250)[-1], 999)
        for steps in (0, 1001):
            with self.assertRaises(ValueError):
                respaced_timesteps(steps)
        calls = []

        def model(x, t, y, recursion_steps):
            calls.append((t[0].item(), recursion_steps))
            return torch.where((y == 1000)[:, None, None, None], 0.0, 1.0).expand_as(x)

        sampler = DiscreteSampler(5, DiscreteSchedule(4, 2), "ddim", "cpu")
        x = torch.zeros(1, 4, 2, 2)
        y = torch.tensor([9])
        guided = sampler.sample(model, x, y, 2)
        self.assertEqual(calls, [(999, 2), (749, 3), (500, 4), (250, 5), (0, 6)])
        conditional = sampler.sample(model, x, y, 0)
        torch.testing.assert_close(guided, 2 * conditional)

    def test_ddpm_resume_and_final_step(self):
        sampler = DiscreteSampler(4, DiscreteSchedule(1, 0), "ddpm", "cpu")
        x = torch.randn(2, 4, 2, 2)

        def draw(seed):
            return sampler.sample(
                lambda z, *a, **kw: torch.zeros_like(z),
                x,
                torch.tensor([1, 2]),
                0,
                torch.Generator().manual_seed(seed),
            )

        self.assertTrue(torch.equal(draw(1), draw(1)))
        self.assertFalse(torch.equal(draw(1), draw(2)))
        torch.testing.assert_close(sampler.step(x, torch.zeros_like(x), 0), x / (1 - 1e-4) ** 0.5)
