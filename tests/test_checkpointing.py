import copy
import random
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'runtime'))
from checkpointing import atomic_save, save_checkpoint, select_checkpoint


def snapshot(step):
    return dict(model={'w': torch.tensor([float(step)])}, ema={'w': torch.tensor([step / 2])},
                opt={}, rng=[], latent_stats={}, config={}, step=step, epoch=0, batch_offset=step)


class CheckpointTests(unittest.TestCase):
    def test_latest_and_milestones(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            save_checkpoint(snapshot(0), folder)
            self.assertEqual(select_checkpoint(folder), (folder / 'latest.pt', 0))
            save_checkpoint(snapshot(1000), folder)
            self.assertEqual(len(list(folder.glob('*.pt'))), 1)
            save_checkpoint(snapshot(20000), folder, milestone=True)
            permanent = folder / '0020000.pt'
            self.assertEqual(permanent.stat().st_ino, (folder / 'latest.pt').stat().st_ino)
            self.assertEqual(select_checkpoint(folder), (permanent, 20000))
            save_checkpoint(snapshot(21000), folder)
            self.assertEqual(select_checkpoint(folder), (folder / 'latest.pt', 21000))
            self.assertEqual(torch.load(permanent, weights_only=False)['step'], 20000)

    def test_failed_write_preserves_previous_recovery(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'latest.pt'
            atomic_save(snapshot(1000), path)
            before = path.read_bytes()
            def fail(state, handle):
                handle.write(b'partial write')
                raise OSError('Simulated interruption')
            with patch('checkpointing.torch.save', side_effect=fail):
                with self.assertRaises(OSError):
                    atomic_save(snapshot(2000), path)
            self.assertEqual(path.read_bytes(), before)
            self.assertFalse(path.with_suffix('.pt.tmp').exists())

    def test_ignore_partial_and_fallback_from_corrupt_latest(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            save_checkpoint(snapshot(20000), folder, milestone=True)
            (folder / 'latest.pt').unlink()
            (folder / 'latest.pt').write_bytes(b'broken')
            (folder / 'latest.pt.tmp').write_bytes(b'partial')
            with self.assertWarns(UserWarning):
                self.assertEqual(select_checkpoint(folder), (folder / '0020000.pt', 20000))

    def test_model_optimizer_ema_and_rng_continue_identically(self):
        random.seed(5)
        np.random.seed(5)
        torch.manual_seed(5)
        model = torch.nn.Linear(3, 2)
        ema = copy.deepcopy(model).requires_grad_(False)
        optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
        def step():
            optimizer.zero_grad(set_to_none=True)
            x = torch.randn(4, 3) * float(np.random.random()) + random.random()
            model(x).square().mean().backward()
            optimizer.step()
            with torch.no_grad():
                for a, b in zip(ema.parameters(), model.parameters()):
                    a.mul_(.9999).add_(b, alpha=.0001)
        step()
        saved = copy.deepcopy(dict(model=model.state_dict(), ema=ema.state_dict(), opt=optimizer.state_dict(),
            rng=dict(torch=torch.get_rng_state(), numpy=np.random.get_state(), python=random.getstate())))
        step()
        expected = copy.deepcopy((model.state_dict(), ema.state_dict(), optimizer.state_dict()))
        model.load_state_dict(saved['model'])
        ema.load_state_dict(saved['ema'])
        optimizer.load_state_dict(saved['opt'])
        torch.set_rng_state(saved['rng']['torch'])
        np.random.set_state(saved['rng']['numpy'])
        random.setstate(saved['rng']['python'])
        step()
        for actual, want in zip((model.state_dict(), ema.state_dict()), expected[:2]):
            for key in actual:
                torch.testing.assert_close(actual[key], want[key], rtol=0, atol=0)
        for key, state in optimizer.state_dict()['state'].items():
            for name, tensor in state.items():
                torch.testing.assert_close(tensor, expected[2]['state'][key][name], rtol=0, atol=0)


if __name__ == '__main__':
    unittest.main()
