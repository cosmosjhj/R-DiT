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

    def forward(self, x, t, y, recursion_steps):
        if type(recursion_steps) is not int or not 1 <= recursion_steps <= self.max_recursion_steps:
            raise ValueError('recursion_steps must be a Python int within the configured maximum')
        hidden = None
        for k in range(recursion_steps):
            output, hidden = self.backbone(
                x if k == 0 else None, t, y,
                recur_step_index=k,
                hidden_state=hidden, last_recur=k == recursion_steps - 1)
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
