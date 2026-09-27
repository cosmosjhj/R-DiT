"""Full seven-block recursion at a caller-specified depth; pinned VA-VAE recipe."""
import torch
from torch import nn
from models.models import DiT, RMSNorm


class RecursiveFlow(nn.Module):
    def __init__(self, qknorm=True, max_recursion_steps=6):
        super().__init__()
        self.backbone = DiT(input_size=16, patch_size=1, in_channels=32,
                            hidden_size=1152, depth=7, num_heads=16,
                            learn_sigma=False, ffn_type='swiglu', use_qknorm=qknorm,
                            use_rope=True, use_rmsnorm=True, wo_shift=False,
                            max_recursion_steps=4, hidden_state_recursion=True,
                            recur_embed_mode='discrete_all', recur_memory_mode='none',
                            recur_softmax_memory_mode='none')
        # The old rDiT head always used LayerNorm. LightningDiT uses RMSNorm here.
        self.backbone.final_layer.norm_final = RMSNorm(1152)
        self.max_recursion_steps = max(4, int(max_recursion_steps))
        if self.max_recursion_steps > 4:
            # Preserve every existing R4 weight and its initialization RNG sequence.
            old = self.backbone.recur_k_embedder.weight.detach()
            with torch.random.fork_rng(devices=[]):
                extra = old.new_empty(self.max_recursion_steps - 4, old.shape[1])
                nn.init.normal_(extra, std=0.02)
            self.backbone.recur_k_embedder = nn.Embedding.from_pretrained(
                torch.cat((old, extra)), freeze=False)
            self.backbone.max_recursion_steps = self.max_recursion_steps

    def forward(self, x, t, y, recursion_steps=None, recursion_plan=None, force_drop_ids=None):
        if (recursion_steps is None) == (recursion_plan is None):
            raise ValueError('Supply exactly one fixed depth or per-sample recursion plan')
        # One class decision per original example, reused throughout its trajectory.
        if force_drop_ids is None and self.training and self.backbone.y_embedder.dropout_prob > 0:
            force_drop_ids = torch.rand(y.shape[0], device=y.device) < self.backbone.y_embedder.dropout_prob
        if recursion_plan is not None:
            return self.forward_active(x, t, y, recursion_plan, force_drop_ids)
        if type(recursion_steps) is not int or not 1 <= recursion_steps <= self.max_recursion_steps:
            raise ValueError('recursion_steps must be a Python int within the configured maximum')
        hidden = None
        for k in range(recursion_steps):
            output, hidden = self.backbone(
                x if k == 0 else None, t, y,
                recur_step_index=k,
                hidden_state=hidden, last_recur=k == recursion_steps - 1,
                force_drop_ids=force_drop_ids)
        # Match Accelerate's conversion of autocast model outputs to float32.
        return output.float()

    def forward_active(self, x, t, y, plan, drop_ids):
        if plan.active_counts[0] != len(x) or len(plan.active_counts) > self.max_recursion_steps:
            raise ValueError('Routing plan does not match the input or model capacity')
        order = plan.order.to(x.device)
        inverse = plan.inverse.to(x.device)
        x, t, y = x[order], t[order], y[order]
        drops = None if drop_ids is None else drop_ids[order]
        hidden, finished = None, []
        for k, active in enumerate(plan.active_counts):
            remaining = plan.active_counts[k + 1] if k + 1 < len(plan.active_counts) else 0
            output, hidden = self.backbone(
                x if k == 0 else None, t[:active], y[:active], recur_step_index=k,
                hidden_state=hidden, last_recur=remaining < active,
                final_sample_start=remaining if remaining < active else None,
                force_drop_ids=None if drops is None else drops[:active])
            if remaining < active:
                finished.append(output)
            # Do not detach: earlier passes receive gradients from all subsequent passes.
            hidden = hidden[:remaining]
        return torch.cat(finished[::-1], dim=0)[inverse].float()


class LightningFlow(nn.Module):
    """Official XL/1 architecture, with optional upstream activation checkpointing."""
    def __init__(self, qknorm=True, activation_checkpoint=False, checkpoint_blocks=28):
        super().__init__()
        from models.official_lightningdit import LightningDiT
        self.backbone = LightningDiT(
            input_size=16, patch_size=1, in_channels=32,
            hidden_size=1152, depth=28, num_heads=16, learn_sigma=False,
            use_qknorm=qknorm, use_swiglu=True, use_rope=True,
            use_rmsnorm=True, wo_shift=False, use_checkpoint=activation_checkpoint)
        if not 0 <= checkpoint_blocks <= 28:
            raise ValueError('checkpoint_blocks must be in [0, 28]')
        self.backbone.checkpoint_blocks = checkpoint_blocks

    def forward(self, x, t, y):
        return self.backbone(x, t, y).float()
