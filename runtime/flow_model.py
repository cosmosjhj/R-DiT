"""R-DiT with configurable shared blocks and per-example recursion depth."""

import torch
from torch import nn
from models.models import DiT, RMSNorm
from recipes import load_recipe


class RecursiveDiT(nn.Module):
    shared_dropout = True

    def __init__(self, qknorm=None, max_recursion_steps=6, num_blocks=7, config="vavae"):
        super().__init__()
        if type(num_blocks) is not int or num_blocks < 1:
            raise ValueError("L must be a positive integer")
        if type(max_recursion_steps) is not int or max_recursion_steps < 1:
            raise ValueError("Recursion capacity must be a positive integer")
        recipe = load_recipe(config)
        self.num_blocks = num_blocks
        self.shared_dropout = config == "vavae"
        if qknorm is None:
            qknorm = recipe.qknorm
        # SD-VAE initializes its full recursion embedding in the original DiT constructor.
        initial_capacity = max_recursion_steps if config == "sdvae" else 4
        self.backbone = DiT(
            input_size=recipe.latent_shape[1],
            patch_size=recipe.patch_size,
            in_channels=recipe.latent_shape[0],
            hidden_size=recipe.width,
            depth=num_blocks,
            num_heads=recipe.heads,
            learn_sigma=False,
            ffn_type="swiglu",
            use_qknorm=qknorm,
            use_rope=recipe.rope,
            use_rmsnorm=recipe.rmsnorm,
            wo_shift=False,
            max_recursion_steps=initial_capacity,
            hidden_state_recursion=True,
            recur_embed_mode="discrete_all",
            recur_memory_mode="none",
            recur_softmax_memory_mode="none",
        )
        # Use RMSNorm in the output head to match the VA-VAE checkpoints.
        if recipe.rmsnorm:
            self.backbone.final_layer.norm_final = RMSNorm(recipe.width)
        self.max_recursion_steps = max(initial_capacity, max_recursion_steps)
        if self.max_recursion_steps > initial_capacity:
            # Preserve every existing R4 weight and its initialization RNG sequence.
            old = self.backbone.recur_k_embedder.weight.detach()
            with torch.random.fork_rng(devices=[]):
                extra = old.new_empty(self.max_recursion_steps - 4, old.shape[1])
                nn.init.normal_(extra, std=0.02)
            self.backbone.recur_k_embedder = nn.Embedding.from_pretrained(
                torch.cat((old, extra)), freeze=False
            )
            self.backbone.max_recursion_steps = self.max_recursion_steps

    def forward(
        self,
        x,
        t,
        y,
        recursion_steps=None,
        recursion_plan=None,
        force_drop_ids=None,
        return_previous=False,
    ):
        if (recursion_steps is None) == (recursion_plan is None):
            raise ValueError("Supply exactly one fixed depth or per-sample recursion plan")
        if return_previous and (self.training or recursion_plan is not None):
            raise ValueError("The previous prediction is only available at a fixed depth in eval mode")
        # The flow recipe shares class dropout. Original SD-VAE DiT draws it per pass.
        if (
            self.shared_dropout
            and force_drop_ids is None
            and self.training
            and self.backbone.y_embedder.dropout_prob > 0
        ):
            force_drop_ids = (
                torch.rand(y.shape[0], device=y.device) < self.backbone.y_embedder.dropout_prob
            )
        if recursion_plan is not None:
            return self.forward_active(x, t, y, recursion_plan, force_drop_ids)
        if type(recursion_steps) is not int or not 1 <= recursion_steps <= self.max_recursion_steps:
            raise ValueError("recursion_steps must be a Python int within the configured maximum")
        if return_previous and recursion_steps < 2:
            raise ValueError("The previous prediction requires at least two passes")
        hidden = None
        for k in range(recursion_steps):
            # Decode the penultimate state without rerunning any Transformer blocks.
            penultimate = return_previous and k == recursion_steps - 2
            output, hidden = self.backbone(
                x if k == 0 else None,
                t,
                y,
                recur_step_index=k,
                hidden_state=hidden,
                last_recur=penultimate or k == recursion_steps - 1,
                force_drop_ids=force_drop_ids,
            )
            if penultimate:
                previous = output.float()
        if return_previous:
            return output.float(), previous
        # Compute the loss in float32 even under autocast.
        return output.float()

    def forward_active(self, x, t, y, plan, drop_ids):
        if plan.active_counts[0] != len(x) or len(plan.active_counts) > self.max_recursion_steps:
            raise ValueError("Routing plan does not match the input or model capacity")
        order = plan.order.to(x.device)
        inverse = plan.inverse.to(x.device)
        x, t, y = x[order], t[order], y[order]
        drops = None if drop_ids is None else drop_ids[order]
        hidden, finished = None, []
        for k, active in enumerate(plan.active_counts):
            remaining = plan.active_counts[k + 1] if k + 1 < len(plan.active_counts) else 0
            output, hidden = self.backbone(
                x if k == 0 else None,
                t[:active],
                y[:active],
                recur_step_index=k,
                hidden_state=hidden,
                last_recur=remaining < active,
                final_sample_start=remaining if remaining < active else None,
                force_drop_ids=None if drops is None else drops[:active],
            )
            if remaining < active:
                finished.append(output)
            # Do not detach: earlier passes receive gradients from all subsequent passes.
            hidden = hidden[:remaining]
        return torch.cat(finished[::-1], dim=0)[inverse].float()


# Backward-compatible name for the ImageNet flow model.
RecursiveFlow = RecursiveDiT
