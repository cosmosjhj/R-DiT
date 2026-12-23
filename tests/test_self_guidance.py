"""ImageNet self-guidance on synthetic inputs, without trained weights."""

import os
from pathlib import Path
import shlex
import subprocess
import sys
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "runtime"), str(ROOT / "evaluation")]
from budget_schedule import MatchedEulerCFG
from recursion_guidance import RecursionGuidance
from recursion_schedule import RecursionSchedule, euler_grid
from sample import checkpoint_settings, parse_args
from transport import Sampler, create_transport


class GuidanceTests(unittest.TestCase):
    def test_intervals_channels_and_overlap(self):
        calls = []

        def model(x, t, y, recursion_steps, return_previous=False):
            calls.append((len(x), return_previous))
            # The conditional prediction is 10, unconditional is 4. The earlier
            # conditional prediction is 7, so the self-guidance delta is 3.
            pred = torch.where(y[:, None, None, None] == 1000, 4.0, 10.0).expand_as(x)
            return (pred, pred - 3) if return_previous else pred

        x = torch.ones(4, 32, 2, 2)
        y = torch.tensor([1, 2, 1000, 1000])
        guide = RecursionGuidance(scale=3, start=0.02, end=0.2)
        for time, expected, batch, pair in [
            (0.0, 10, 2, False),
            (0.02, 16, 2, True),
            (0.11, 22, 4, True),
            (0.2, 16, 4, False),
        ]:
            actual = guide(model, x, torch.full((4,), time), 3, y, cfg_scale=2, cfg_interval=True)
            torch.testing.assert_close(actual, torch.full_like(x, expected))
            self.assertEqual(calls[-1], (batch, pair))

    def test_paper_schedule_with_euler(self):
        flow = create_transport(
            "Linear", "velocity", None, None, None, use_cosine_loss=True, use_lognorm=True
        )
        sample = Sampler(flow).sample_ode(sampling_method="euler", num_steps=100, timestep_shift=0.3)
        calls = []

        def model(x, t, y, recursion_steps, return_previous=False):
            calls.append((recursion_steps, len(x), return_previous))
            pred = torch.zeros_like(x)
            return (pred, pred) if return_previous else pred

        grid = sample.__self__.t
        schedule = RecursionSchedule(average=16)
        guided = MatchedEulerCFG(model, schedule, grid, self_guidance=RecursionGuidance())
        sample(
            torch.ones(2, 32, 2, 2),
            guided,
            y=torch.tensor([1, 1000]),
            cfg_scale=2.0,
            cfg_interval=True,
            cfg_interval_start=0.11,
        )
        guided.check_complete()
        self.assertEqual(len(calls), 99)
        self.assertEqual(sum(depth for depth, _, _ in calls), 16 * 99)
        self.assertEqual([pair for _, _, pair in calls], (grid[:-1] < 0.05).tolist())
        self.assertEqual([batch for _, batch, _ in calls], [1 if t < 0.11 else 2 for t in grid[:-1]])

    def test_invalid_settings_and_cfg_only_control(self):
        for kwargs in [dict(scale=float("nan")), dict(scale=-1), dict(start=0.05), dict(end=1.1)]:
            with self.assertRaises(ValueError):
                RecursionGuidance(**kwargs)
        grid = torch.tensor(euler_grid(50, 0.3))
        r1 = RecursionSchedule(average=1)
        with self.assertRaisesRegex(ValueError, "two passes"):
            MatchedEulerCFG(None, r1, grid, self_guidance=RecursionGuidance())
        with self.assertRaisesRegex(ValueError, "No Euler"):
            MatchedEulerCFG(None, r1, grid, self_guidance=RecursionGuidance(start=0.99, end=1))
        guide = MatchedEulerCFG(
            lambda x, t, y, recursion_steps: x, r1, grid, self_guidance=RecursionGuidance(scale=1)
        )
        x = torch.ones(2, 32, 2, 2)
        torch.testing.assert_close(guide(x, torch.zeros(2), y=torch.tensor([1, 1000]), cfg_scale=1), x)

    def test_checkpoint_formats(self):
        schedule = RecursionSchedule(num_time_points=250, average=16)
        config = dict(
            model_type="rdit-1l-adaptive-r16",
            average_depth=16,
            canonical_points=250,
            distinct_layers=1,
            depth_mode="dynamic",
            depth_schedule=dict(
                embedding_capacity=24,
                depths=schedule.inference_depths.tolist(),
                exact_grid=euler_grid(250, 0.3).tolist(),
            ),
        )
        self.assertEqual(checkpoint_settings(config), (1, 24, schedule))
        config["depth_schedule"]["depths"][0] += 1
        with self.assertRaises(ValueError):
            checkpoint_settings(config)
        modern = dict(
            model_type="rdit-3l-dynamic",
            num_blocks=3,
            recursion_capacity=24,
            recursion_schedule=schedule.as_dict(),
        )
        self.assertEqual(checkpoint_settings(modern), (3, 24, schedule))

    def test_launcher_and_sampler_agree(self):
        def launch(**overrides):
            env = dict(
                PATH=os.environ["PATH"],
                DRY_RUN="1",
                SELF_GUIDANCE="1",
                RESULTS_DIR="runs/l1-r16",
                CHECKPOINT_STEP="1000000",
                **overrides,
            )
            lines = subprocess.check_output(["bash", str(ROOT / "evaluate.sh")], env=env, text=True)
            sample, metrics = map(shlex.split, lines.splitlines())
            args = parse_args(sample[sample.index("--checkpoint") :])
            self.assertEqual(Path(args.output) / "metrics.json", Path(metrics[-1]))
            return args

        args = launch()
        self.assertEqual(args.expected_checkpoint_step, 1000000)
        self.assertEqual(args.checkpoint, "runs/l1-r16/checkpoints/1000000.pt")
        self.assertEqual((args.cfg_scale, args.steps, args.guidance), (2, 100, RecursionGuidance()))
        custom = launch(T="25", SG_SCALE="1", CFG_SCALE="3", SG_START="0.01", SG_END="0.2")
        self.assertEqual(
            (custom.cfg_scale, custom.steps, custom.guidance), (3, 26, RecursionGuidance(1, 0.01, 0.2))
        )
        self.assertNotEqual(custom.output, args.output)
        defaults = parse_args(["--checkpoint", "weights.pt", "--output", "out"])
        self.assertEqual((defaults.cfg_scale, defaults.steps, defaults.guidance), (10, 50, None))
