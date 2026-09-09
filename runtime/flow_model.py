"""Keep rDiT's discrete R4 hidden recurrence; use the LightningDiT recipe."""
import torch
from torch import nn
from models.models import DiT, RMSNorm


class RecursiveFlow(nn.Module):
    def __init__(self, qknorm=True):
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

    def forward(self, x, t, y):
        hidden = None
        for k in range(4):
            output, hidden = self.backbone(
                x if k == 0 else None, t, y,
                k=torch.full_like(t, k), recur_step_index=k,
                hidden_state=hidden, last_recur=k == 3)
        # Match Accelerate's conversion of autocast model outputs to float32.
        return output.float()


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
