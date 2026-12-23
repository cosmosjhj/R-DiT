import copy
from pathlib import Path
import sys
import unittest

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "runtime"), str(ROOT / "evaluation")]
from budget_schedule import MatchedEulerCFG, build_depth_plan
from recursion_schedule import RecursionSchedule, euler_grid


class BudgetTests(unittest.TestCase):
    def test_budgets_and_changes(self):
        schedule = RecursionSchedule()
        original = copy.deepcopy(schedule.as_dict())
        counts = {50: [6, 12, 13, 12, 6]}
        for points in counts:
            with self.subTest(points=points):
                grid = euler_grid(points, 0.3)
                plan = build_depth_plan(schedule, grid)
                self.assertEqual(schedule.as_dict()["sampling_depth_counts"], counts[points])
                self.assertEqual(plan["euler_model_calls"], points - 1)
                self.assertEqual(plan["total_recursions"], 4 * (points - 1))
                self.assertEqual(plan["average_sampling_depth"], 4.0)
                np.testing.assert_array_equal(np.array(plan["time_grid"], dtype=grid.dtype), grid)
                self.assertEqual(plan["inference_adjustments"], [])
        self.assertEqual(schedule.as_dict(), original)

    def test_custom_euler_steps(self):
        from transport import Sampler, create_transport

        flow = create_transport("Linear", "velocity", None, None, None,
                                use_cosine_loss=True, use_lognorm=True)
        for r, span, steps in [(1, 0, 1), (5, 0, 17), (9, 4, 1), (7, 3, 25), (55, 40, 100)]:
            schedule = RecursionSchedule(average=r, span=span)
            self.assertEqual(RecursionSchedule.from_dict(schedule.as_dict()), schedule)
            sample = Sampler(flow).sample_ode(sampling_method="euler", num_steps=steps + 1,
                                               timestep_shift=0.3)
            calls = []

            def model(x, t, y, recursion_steps):
                calls.append(recursion_steps)
                return torch.zeros_like(x)

            cfg = MatchedEulerCFG(model, schedule, sample.__self__.t)
            sample(torch.ones(2, 3, 2, 2), cfg, y=torch.tensor([0, 1000]), cfg_scale=10.)
            cfg.check_complete()
            self.assertEqual(len(calls), steps)
            self.assertEqual(calls, cfg.plan["depths_per_euler_evaluation"])
            self.assertEqual(sum(calls), r * steps)
            self.assertEqual(min(calls), r - span if steps > 1 else r)
            self.assertEqual(max(calls), r + span if steps > 1 else r)

    def test_reject_modified_inputs(self):
        grid = euler_grid(50, 0.3).copy()
        grid[10] += 0.0001
        with self.assertRaises(ValueError):
            build_depth_plan(RecursionSchedule(), grid)
        with self.assertRaises(ValueError):
            RecursionSchedule(num_time_points=1)
        with self.assertRaises(ValueError):
            build_depth_plan(RecursionSchedule(), euler_grid(50, 0.3).astype(np.float64))

    def test_original_cfg_parity_and_call_counts(self):
        def model(x, t, y, recursion_steps):
            return x * recursion_steps + y[:, None, None, None]

        x = torch.randn(4, 32, 2, 2)
        y = torch.tensor([2.0, 7.0, 1000.0, 1000.0])
        for cfg in (10.0, 15.0, 20.0):
            points = 50
            schedule = RecursionSchedule()
            grid = torch.from_numpy(euler_grid(points, 0.3))
            matched = MatchedEulerCFG(model, schedule, grid)
            with self.assertRaises(RuntimeError):
                matched.check_complete()
            for index, timestep in enumerate(grid[:-1]):
                t = timestep.expand(4)
                kwargs = dict(y=y, cfg_scale=cfg, cfg_interval=True, cfg_interval_start=0.11)
                actual = matched(x, t, **kwargs)
                pred = model(x[:2].repeat(2, 1, 1, 1), t, y, int(schedule.inference_depths[index]))
                cond, uncond = pred[:, :3].chunk(2)
                guided = cond if timestep < 0.11 else uncond + cfg * (cond - uncond)
                expected = torch.cat([guided.repeat(2, 1, 1, 1), pred[:, 3:]], dim=1)
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            matched.check_complete()
            with self.assertRaises(RuntimeError):
                matched(x, t, **kwargs)
            matched.reset()
            self.assertEqual(matched.calls, 0)
            self.assertIsNone(matched.depth)
