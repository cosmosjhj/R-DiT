import sys
import unittest
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'runtime'), str(ROOT / 'evaluation')]
from active_batch import RecursionPlan
from flow_model import RecursiveFlow
from recursion_schedule import RecursionSchedule, euler_grid, linear_depths, schedule_from_args
from budget_schedule import build_depth_plan
from transport import create_transport


class ToyBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.y_embedder = SimpleNamespace(dropout_prob=.1)
        self.weight = nn.Parameter(torch.randn(3, 3) * .2)
        self.head = nn.Linear(3, 3)
        self.records = []

    def forward(self, x, t, y, recur_step_index, hidden_state, last_recur,
                force_drop_ids=None, final_sample_start=None):
        self.records.append((y.detach().clone(), None if force_drop_ids is None else force_drop_ids.clone()))
        labels = y.float() if force_drop_ids is None else torch.where(force_drop_ids.bool(), 10, y).float()
        value = x if hidden_state is None else hidden_state
        h = torch.tanh(value @ self.weight + .01 * labels[:, None] + t[:, None] + recur_step_index * .03)
        out = self.head(h[final_sample_start:] if final_sample_start is not None else h) if last_recur else None
        return out, h


def toy():
    result = RecursiveFlow.__new__(RecursiveFlow)
    nn.Module.__init__(result)
    result.backbone = ToyBackbone()
    result.max_recursion_steps = 6
    return result


class ActiveTests(unittest.TestCase):
    def test_forward_and_gradients(self):
        for depths in ([1], [1, 3, 2, 1], [6, 2, 5, 3, 4, 2, 6], [4] * 7, [2, 6, 2, 6], [2], [6]):
            torch.manual_seed(7)
            model = toy()
            reference = deepcopy(model)
            b = len(depths)
            x = torch.randn(b, 3, requires_grad=True)
            xr = x.detach().clone().requires_grad_()
            t, y = torch.rand(b), torch.arange(b)
            drops = y % 3 == 0
            plan = RecursionPlan.from_depths(depths)
            actual = model(x, t, y, recursion_plan=plan, force_drop_ids=drops)
            # Per-example reference preserves the same depth, conditioning and dropout.
            expected = torch.cat([reference(xr[i:i+1], t[i:i+1], y[i:i+1],
                recursion_steps=k, force_drop_ids=drops[i:i+1]) for i, k in enumerate(depths)])
            torch.testing.assert_close(actual, expected)
            actual.square().mean().backward()
            expected.square().mean().backward()
            torch.testing.assert_close(x.grad, xr.grad)
            for p, q in zip(model.parameters(), reference.parameters()):
                torch.testing.assert_close(p.grad, q.grad)
            self.assertEqual([len(r[0]) for r in model.backbone.records], list(plan.active_counts))
            self.assertEqual(sum(plan.active_counts), sum(depths))
            for labels, mask in model.backbone.records:
                torch.testing.assert_close(mask, drops[labels])

    def test_previous_prediction_shares_the_recurrent_prefix(self):
        model = toy()
        x, t, y = torch.randn(2, 3), torch.rand(2), torch.arange(2)
        with self.assertRaises(ValueError):
            model(x, t, y, recursion_steps=3, return_previous=True)
        model.eval()
        with self.assertRaises(ValueError):
            model(x, t, y, recursion_steps=1, return_previous=True)
        for depth in (2, 5):
            model.backbone.records.clear()
            full, previous = model(x, t, y, recursion_steps=depth, return_previous=True)
            self.assertEqual(len(model.backbone.records), depth)
            torch.testing.assert_close(full, model(x, t, y, recursion_steps=depth))
            torch.testing.assert_close(previous, model(x, t, y, recursion_steps=depth - 1))

    def test_dropout_once_and_eval_rng(self):
        torch.manual_seed(8)
        model = toy()
        b = 20000
        x, t, y = torch.zeros(b, 3), torch.zeros(b), torch.arange(b)
        plan = RecursionPlan.from_depths(np.tile([2, 3, 4, 5, 6], b // 5))
        model(x, t, y, recursion_plan=plan)
        labels, mask = model.backbone.records[0]
        original = torch.empty_like(mask)
        original[labels] = mask
        self.assertLess(abs(mask.float().mean().item() - .1), .01)
        for labels, mask in model.backbone.records:
            torch.testing.assert_close(mask, original[labels])
        model.eval()
        state = torch.get_rng_state()
        model(x[:7], t[:7], y[:7], recursion_steps=4)
        torch.testing.assert_close(state, torch.get_rng_state())
        self.assertIsNone(model.backbone.records[-1][1])

    def test_training_overrides(self):
        args = SimpleNamespace(recursion_steps=None, depth_mode=None, depth_span=None)
        self.assertEqual(schedule_from_args(args), RecursionSchedule())
        args.recursion_steps = 11
        self.assertEqual(schedule_from_args(args).depths, (11,))
        args.depth_mode = 'adaptive'
        self.assertEqual(schedule_from_args(args).depths, tuple(range(6, 17)))
        args.depth_span = 11
        with self.assertRaises(ValueError):
            schedule_from_args(args)
        with self.assertRaises(ValueError):
            RecursiveFlow(num_blocks=0)
        with self.assertRaises(ValueError):
            RecursionSchedule(average=0)

    def test_schedule_exact_budget(self):
        schedule = RecursionSchedule()
        plan = build_depth_plan(schedule, euler_grid(50, .3))
        self.assertEqual(plan['total_recursions'], 196)
        self.assertEqual(schedule.as_dict()['sampling_depth_counts'], [6, 12, 13, 12, 6])
        self.assertEqual(schedule.depths_for_timesteps([0., 1.]).tolist(), [2, 6])
        self.assertEqual(RecursionSchedule.from_dict(schedule.as_dict()), schedule)
        for calls in range(5, 251):
            depths = linear_depths(calls)
            self.assertEqual(depths.sum(), 4 * calls)
            self.assertTrue(np.all(np.diff(depths) >= 0))
        with self.assertRaises(ValueError):
            build_depth_plan(schedule, np.linspace(0, 1, 50, dtype=np.float32))

    def test_iid_sampler_matches_original_draws_and_rng(self):
        transport = create_transport('Linear', 'velocity', None, None, None,
                                     use_cosine_loss=True, use_lognorm=True)
        x = torch.zeros(256, 3)
        torch.manual_seed(10)
        np.random.seed(10)
        expected = transport.sample(x)
        np_state, torch_state = np.random.get_state(), torch.get_rng_state()
        torch.manual_seed(10)
        np.random.seed(10)
        times = transport.sample_logit_normal(0, 1, size=len(x)).to(x)
        RecursionPlan.from_depths(RecursionSchedule().depths_for_timesteps(times))
        actual = transport.sample(x, timestep_sampler=lambda count: times)
        for a, b in zip(actual, expected):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
        np.testing.assert_array_equal(np.random.get_state()[1], np_state[1])
        torch.testing.assert_close(torch.get_rng_state(), torch_state, rtol=0, atol=0)

    def test_plan_rejects_invalid_depths(self):
        for depths in ([], [0, 3], [2, 7], [2.5, 4], [[2, 3]]):
            with self.assertRaises(ValueError):
                RecursionPlan.from_depths(depths)


if __name__ == '__main__':
    unittest.main()
