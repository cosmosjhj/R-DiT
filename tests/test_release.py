"""Offline checks of the release interfaces, cache format and ImageNet export."""

import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "runtime"), str(ROOT / "evaluation")]
from latent_data import Latents, prepare_stats
from sample_archive import pack_images
from autoencoder import load_vavae


class ReleaseTests(unittest.TestCase):
    def test_schedule_preview(self):
        output = subprocess.check_output(
            [sys.executable, str(ROOT / "runtime" / "recursion_schedule.py")], text=True
        )
        lines = output.splitlines()
        self.assertEqual([line.split() for line in lines[1:-1]], [
            ["1-6", "2"], ["7-18", "3"], ["19-31", "4"], ["32-43", "5"], ["44-49", "6"]
        ])
        self.assertIn("49 predictions, 196 passes per guidance branch", lines[-1])

    def test_recipe(self):
        def commands(script, **overrides):
            env = {"PATH": os.environ["PATH"], "DRY_RUN": "1", **overrides}
            text = subprocess.check_output(["bash", str(ROOT / script)], env=env, text=True)
            return [shlex.split(line) for line in text.splitlines()]

        (train,) = commands("launch.sh")
        self.assertIn("--nproc_per_node=8", train)
        for key, value in {
            "--max-steps": 80000,
            "--micro-batch": 32,
            "--global-batch": 1024,
            "--recursion-sampling-points": 50,
            "--max-recursion-steps": 6,
        }.items():
            self.assertEqual(train[train.index(key) + 1], str(value))
        (custom,) = commands("launch.sh", L="1", R="9", DEPTH_MODE="adaptive", DEPTH_SPAN="3")
        for flag, value in [("--L", "1"), ("--R", "9"), ("--depth-mode", "adaptive"),
                            ("--depth-span", "3"), ("--max-recursion-steps", "0")]:
            self.assertEqual(custom[custom.index(flag) + 1], value)
        for sample in commands("evaluate.sh", T="25")[::2]:
            self.assertEqual(sample[sample.index("--T") + 1], "25")
            self.assertIn("/evaluation/t25/", sample[sample.index("--output") + 1])
        evaluation = commands("evaluate.sh")
        self.assertEqual(len(evaluation), 6)
        for cfg, sample, score in zip(["10", "15", "20"], evaluation[::2], evaluation[1::2]):
            self.assertEqual(sample[sample.index("--cfg-scale") + 1], cfg)
            self.assertEqual(sample[sample.index("--num-samples") + 1], "50000")
            self.assertEqual(sample[sample.index("--steps") + 1], "50")
            out = Path(sample[sample.index("--output") + 1])
            self.assertEqual(out / "samples-50000.npz", Path(score[score.index("--samples") + 1]))

    def test_single_view_latents(self):
        with tempfile.TemporaryDirectory() as d:
            cache = Path(d)
            (cache / "imagenet256_features").mkdir()
            (cache / "imagenet256_labels").mkdir()
            data = np.random.default_rng(5).standard_normal((6, 32, 16, 16), dtype=np.float32)
            for i, value in enumerate(data):
                np.save(cache / "imagenet256_features" / f"{i}.npy", value[None])
                np.save(cache / "imagenet256_labels" / f"{i}.npy", [i])
            (cache / "latent_metadata.json").write_text(
                json.dumps(dict(tokenizer="vavae", num_samples=6, sample_shape=[32, 16, 16]))
            )
            stats = cache / "latents_stats.pt"
            prepare_stats(cache, stats)
            dataset = Latents(cache, stats)
            x, y = dataset[3]
            self.assertEqual(y, 3)
            expected = torch.from_numpy(data)
            mean, std = expected.mean((0, 2, 3)), expected.std((0, 2, 3))
            torch.testing.assert_close(x, (expected[3] - mean[:, None, None]) / std[:, None, None])

    def test_archive_and_decoder_integrity(self):
        with tempfile.TemporaryDirectory() as d:
            output = Path(d)
            for i in range(2):
                Image.new("RGB", (256, 256), (50 * i, 0, 0)).save(output / f"{i:06d}.png")
            archive = output / "samples-2.npz"
            pack_images(output, archive, 2)
            with np.load(archive) as arr:
                rgb = arr["arr_0"]
            self.assertEqual(rgb.shape, (2, 256, 256, 3))
            self.assertEqual(rgb.dtype, np.uint8)
            self.assertEqual(rgb[1, 0, 0, 0], 50)
            with self.assertRaisesRegex(ValueError, "checksum"):
                load_vavae(archive, "cpu")
