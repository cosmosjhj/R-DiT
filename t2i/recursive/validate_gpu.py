"""Small-model DDP reference parity and compiled BF16 forward/backward parity."""

import argparse
import copy
import json
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from t2i.vendor.looped_dit.utils import init_distributed, rank, world_size

from .model import RecursiveMMDiT


def make_model():
    torch.manual_seed(19)
    model = RecursiveMMDiT(
        image_size=32,
        patch_size=8,
        hidden_size=32,
        num_heads=4,
        head_dim=8,
        mlp_ratio=2,
        pca_channels=8,
        text_dim=24,
        text_preamble_depth=2,
    )
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "modulation" in name or "adaLN" in name or name.startswith("final."):
                p.normal_(std=0.03)
    return model


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--compile", action="store_true")
    a = p.parse_args()
    device = init_distributed()
    model = make_model().to(device)
    reference = copy.deepcopy(model)
    net = DDP(model, device_ids=[device.index])
    torch.manual_seed(81)
    n = 3 * world_size()
    x = torch.randn(n, 3, 32, 32, device=device)
    txt = torch.randn(n, 7, 24, device=device)
    mask = torch.ones(n, 7, device=device, dtype=torch.long)
    mask[:, -2:] = 0
    t = torch.linspace(0.02, 0.98, n, device=device)
    depths = tuple([4, 12, 7, 5, 10, 8, 12, 6, 4, 9, 11, 5][:n])
    selected = slice(rank() * 3, (rank() + 1) * 3)
    actual = net(x[selected], txt[selected], mask[selected], t[selected], depths[selected])
    actual.square().mean().backward()
    expected = reference(x, txt, mask, t, depths)
    expected.square().mean().backward()
    for (name, p), (_, q) in zip(model.named_parameters(), reference.named_parameters()):
        assert p.grad is not None and q.grad is not None, name
        torch.testing.assert_close(p.grad, q.grad, atol=3e-6, rtol=5e-4, msg=name)
    results = {"ddp_gradient_reference_parity": True}
    dist.barrier()
    if a.compile:
        eager = make_model().to(device)
        compiled = copy.deepcopy(eager)
        # Populate static rotary tables before tracing; no optimizer update is taken.
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            eager(x[selected], txt[selected], mask[selected], t[selected], depths[selected])
        compiled.enable_compile()
        eager_ddp = DDP(eager, device_ids=[device.index], find_unused_parameters=True)
        compiled_ddp = DDP(compiled, device_ids=[device.index], find_unused_parameters=True)
        errors = []
        for routed_depths in (depths[selected], (1, 1, 1), (8, 8, 8)):
            eager_ddp.zero_grad(set_to_none=True)
            compiled_ddp.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                ey = eager_ddp(x[selected], txt[selected], mask[selected], t[selected], routed_depths)
                cy = compiled_ddp(x[selected], txt[selected], mask[selected], t[selected], routed_depths)
            ey.square().mean().backward()
            cy.square().mean().backward()
            torch.testing.assert_close(ey, cy, atol=0.02, rtol=0.04)
            for (name, p), (_, q) in zip(eager.named_parameters(), compiled.named_parameters()):
                # AOTAutograd can materialize exact zero for an unused leaf output.
                if (p.grad is None) != (q.grad is None):
                    other = q.grad if p.grad is None else p.grad
                    assert not bool(torch.count_nonzero(other)), name
                    continue
                if p.grad is not None:
                    relative = (p.grad.float() - q.grad.float()).norm() / (p.grad.float().norm() + 1e-8)
                    errors.append((name, float(relative)))
                    assert float(relative) < 0.12 or float((p.grad - q.grad).abs().max()) < 2e-5, (
                        name,
                        float(relative),
                    )
        results.update(
            compiled_bf16_output_gradient_parity=True,
            compiled_inside_ddp=True,
            compiled_depth_modes=["mixed_4_to_12", "fixed_1", "fixed_8"],
            worst_relative_gradient_error=max(errors, key=lambda x: x[1]),
        )
    if rank() == 0:
        a.output.parent.mkdir(parents=True, exist_ok=True)
        a.output.write_text(json.dumps(dict(status="PASS", **results), indent=2) + "\n")
        print(json.dumps(results), flush=True)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
