"""Optional full-width CPU check with synthetic inputs and no checkpoint."""
import hashlib
import os
from pathlib import Path
import sys

os.environ["TORCH_COMPILE_DISABLE"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "runtime"))

import torch
from active_batch import RecursionPlan
from flow_model import RecursiveFlow, RecursiveDiT

# Recorded by the original 80K training pipeline before the first optimizer step.
EXPECTED = "6250919bd34560f98113ec10432da36dcfd1f64df38a6de3d2199af4dc0745cb"


@torch.no_grad()
def main():
    torch.manual_seed(0)
    model = RecursiveFlow().eval()
    digest = hashlib.sha256()
    for value in model.state_dict().values():
        digest.update(value.contiguous().numpy().tobytes())
    if digest.hexdigest() != EXPECTED:
        raise RuntimeError(f"Initialization differs from reference: {digest.hexdigest()}")
    print("Seed-0 initialization verified", digest.hexdigest())

    # A newly initialized output projection is zero. Exercise the entire update.
    for param in model.parameters():
        if param.requires_grad and (param == 0).all():
            param.normal_(std=0.01)
    x = torch.randn(3, 32, 16, 16)
    t = torch.tensor([0.09, 0.31, 0.8])
    y = torch.tensor([6, 37, 15])
    depths = [2, 6, 4]
    actual = model(x, t, y, recursion_plan=RecursionPlan.from_depths(depths))
    reference = torch.cat([
        model(x[i:i+1], t[i:i+1], y[i:i+1], recursion_steps=k)
        for i, k in enumerate(depths)
    ])
    torch.testing.assert_close(actual, reference, rtol=1e-4, atol=2e-5)
    print("Mixed and individual predictions match for depths 2, 6 and 4.")
    del model
    model = RecursiveFlow(num_blocks=1, max_recursion_steps=9).eval()
    assert len(model.backbone.blocks) == 1
    model.backbone.final_layer.linear.weight.normal_(std=0.01)
    plan = RecursionPlan.from_depths([1, 9], capacity=9)
    actual = model(x[:2], t[:2], y[:2], recursion_plan=plan)
    expected = torch.cat([
        model(x[i:i+1], t[i:i+1], y[i:i+1], recursion_steps=k)
        for i, k in enumerate([1, 9])
    ])
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=2e-5)
    print("One-block predictions match for depths 1 and 9.")
    full, previous = model(x, t, y, recursion_steps=3, return_previous=True)
    for prediction, depth in [(full, 3), (previous, 2)]:
        reference = model(x, t, y, recursion_steps=depth)
        torch.testing.assert_close(prediction, reference, rtol=0, atol=0)
    print("Both self-guidance predictions match independent passes.")


@torch.no_grad()
def verify_sdvae():
    # Seed-0 DiT-SSS/768/2 from the original SD-VAE implementation.
    torch.manual_seed(0)
    model = RecursiveDiT(config="sdvae", num_blocks=3, max_recursion_steps=4).eval()
    digest = hashlib.sha256()
    for value in model.backbone.state_dict().values():
        digest.update(value.contiguous().numpy().tobytes())
    if digest.hexdigest() != "f0d8cd32a41fbd54a3f9a12593f5ad001ab9a2293949595d47e1e60077258d77":
        raise RuntimeError("SD-VAE backbone initialization differs from the original DiT")
    model.backbone.final_layer.linear.weight.normal_(std=0.01)
    x = torch.randn(2, 4, 32, 32)
    t = torch.tensor([200, 900])
    y = torch.tensor([12, 37])
    depths = [4, 2]
    actual = model(x, t, y, recursion_plan=RecursionPlan.from_depths(depths, 4))
    expected = torch.cat([
        model(x[i:i+1], t[i:i+1], y[i:i+1], recursion_steps=k)
        for i, k in enumerate(depths)
    ])
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=2e-5)
    print("SD-VAE initialization and mixed-depth predictions verified.")


if __name__ == "__main__":
    main()
    verify_sdvae()
