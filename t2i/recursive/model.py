"""Shared MMDiT blocks refine image and text tokens at a fixed flow time."""

import math

import torch
import torch.nn.functional as F
from torch import nn

from t2i.vendor.looped_dit.model import (
    DoubleStreamBlock,
    PatchEmbed,
    RMSNorm,
    TextBlock,
    apply_rope,
    sincos_2d,
)


def modulate(x, shift, scale):
    return x * (1 + scale[:, None]) + shift[:, None]


def zero_linear(layer):
    nn.init.zeros_(layer.weight)
    if layer.bias is not None:
        nn.init.zeros_(layer.bias)


class RecurrentController(nn.Module):
    """ImageNet ConditionedSwiGLURecurrentController, without compile decorators."""

    def __init__(self, width):
        super().__init__()
        self.norm = nn.LayerNorm(width, elementwise_affine=False, eps=1e-6)
        self.adaLN = nn.Sequential(nn.SiLU(), nn.Linear(width, 2 * width))
        self.w1 = nn.Linear(width, 2 * width)
        self.w2 = nn.Linear(width, 2 * width)
        self.out = nn.Linear(2 * width, width)

    def forward(self, x, c):
        shift, scale = self.adaLN(c).chunk(2, dim=-1)
        z = modulate(self.norm(x), shift, scale)
        return x + self.out(F.silu(self.w1(z)) * self.w2(z))


class ModulatedDoubleStreamBlock(DoubleStreamBlock):
    def __init__(self, width, heads, head_dim, mlp_ratio, grid):
        super().__init__(
            width, heads, head_dim, mlp_ratio, grid, use_xsa=False, use_attn_gate=False, update_text=True
        )
        self.img_modulation = nn.Sequential(nn.SiLU(), nn.Linear(width, 6 * width))
        self.txt_modulation = nn.Sequential(nn.SiLU(), nn.Linear(width, 6 * width))

    def forward(self, img, txt, c):
        im = self.img_modulation(c).chunk(6, dim=-1)
        tm = self.txt_modulation(c).chunk(6, dim=-1)
        img_n = modulate(self.img_norm1(img), im[0], im[1])
        txt_n = modulate(self.txt_norm1(txt), tm[0], tm[1])
        b, li, _ = img.shape
        lt = txt.shape[1]
        qi, ki, vi = self.img_qkv(img_n).view(b, li, 3, self.num_heads, self.head_dim).unbind(2)
        qt, kt, vt = self.txt_qkv(txt_n).view(b, lt, 3, self.num_heads, self.head_dim).unbind(2)
        q = torch.cat([qt, qi], dim=1).transpose(1, 2)
        k = torch.cat([kt, ki], dim=1).transpose(1, 2)
        v = torch.cat([vt, vi], dim=1).transpose(1, 2)
        q = torch.cat(
            [apply_rope(self.q_norm(q[:, :, :lt])), apply_rope(self.q_norm(q[:, :, lt:]), self.grid)],
            dim=2,
        )
        k = torch.cat(
            [apply_rope(self.k_norm(k[:, :, :lt])), apply_rope(self.k_norm(k[:, :, lt:]), self.grid)],
            dim=2,
        )
        out = F.scaled_dot_product_attention(q, k, v, scale=self.head_dim**-0.5).transpose(1, 2)
        img = img + im[2][:, None] * self.img_proj(out[:, lt:].reshape(b, li, -1))
        txt = txt + tm[2][:, None] * self.txt_proj(out[:, :lt].reshape(b, lt, -1))
        img = img + im[5][:, None] * self.img_mlp(modulate(self.img_norm2(img), im[3], im[4]))
        txt = txt + tm[5][:, None] * self.txt_mlp(modulate(self.txt_norm2(txt), tm[3], tm[4]))
        return img, txt


class RecursiveMMDiT(nn.Module):
    def __init__(
        self,
        image_size=512,
        patch_size=32,
        hidden_size=768,
        num_heads=12,
        head_dim=64,
        mlp_ratio=2.6667,
        pca_channels=128,
        text_dim=1024,
        text_preamble_depth=2,
        max_recursion_steps=36,
        num_blocks=1,
    ):
        super().__init__()
        if image_size % patch_size or hidden_size % 4 or head_dim % 4:
            raise ValueError("Invalid patch grid, hidden width or rotary head dimension")
        self.patch_size, self.grid = patch_size, image_size // patch_size
        if type(num_blocks) is not int or num_blocks < 1:
            raise ValueError("L must be a positive integer")
        self.max_recursion_steps = max_recursion_steps
        self.img_embed = PatchEmbed(patch_size, 3, hidden_size, pca_channels)
        self.txt_embed = nn.Linear(text_dim, hidden_size, bias=False)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, text_dim))
        self.register_buffer("pos_embed", sincos_2d(hidden_size, self.grid)[None], persistent=False)
        self.txt_blocks = nn.ModuleList(
            TextBlock(hidden_size, num_heads, head_dim, mlp_ratio) for _ in range(text_preamble_depth)
        )
        # Keep the original block.* parameter names for one-layer checkpoints.
        block_args = (hidden_size, num_heads, head_dim, mlp_ratio, self.grid)
        self.block = ModulatedDoubleStreamBlock(*block_args)
        self.extra_blocks = nn.ModuleList(
            ModulatedDoubleStreamBlock(*block_args) for _ in range(num_blocks - 1)
        )
        self.t_embed = nn.Sequential(
            nn.Linear(256, hidden_size), nn.SiLU(), nn.Linear(hidden_size, hidden_size)
        )
        self.recur_k_embed = nn.Embedding(max_recursion_steps, 256)
        self.pooled_embed = nn.Linear(text_dim, hidden_size, bias=False)
        self.img_recur_norm = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.txt_recur_norm = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        for modality in ("img", "txt"):
            setattr(
                self,
                modality + "_recur_modulation",
                nn.Sequential(nn.SiLU(), nn.Linear(hidden_size, 2 * hidden_size)),
            )
            setattr(self, modality + "_recur_controller", RecurrentController(hidden_size))
            setattr(self, modality + "_recur_gate", nn.Sequential(nn.SiLU(), nn.Linear(hidden_size, 1)))
        self.final_norm = RMSNorm(hidden_size)
        self.final_modulation = nn.Sequential(nn.SiLU(), nn.Linear(hidden_size, 2 * hidden_size))
        self.final = nn.Linear(hidden_size, patch_size * patch_size * 3)
        self.apply(self._initialize_linear)
        nn.init.normal_(self.mask_token, std=0.02)
        nn.init.normal_(self.recur_k_embed.weight, std=0.02)
        for layer in (self.t_embed[0], self.t_embed[2]):
            nn.init.normal_(layer.weight, std=0.02)
        for modality in ("img", "txt"):
            for block in (self.block, *self.extra_blocks):
                zero_linear(getattr(block, modality + "_modulation")[-1])
            zero_linear(getattr(self, modality + "_recur_modulation")[-1])
            controller = getattr(self, modality + "_recur_controller")
            zero_linear(controller.adaLN[-1])
            zero_linear(controller.out)
            gate = getattr(self, modality + "_recur_gate")[-1]
            zero_linear(gate)
            nn.init.constant_(gate.bias, -2.0)
        zero_linear(self.final_modulation[-1])
        zero_linear(self.final)

    @staticmethod
    def _initialize_linear(module):
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    @staticmethod
    def timestep_embedding(t):
        frequencies = torch.exp(-math.log(10000) * torch.arange(128, device=t.device).float() / 128)
        angles = t.float()[:, None] * frequencies[None]
        return torch.cat([angles.cos(), angles.sin()], dim=-1)

    def _run_blocks(self, img, txt, c):
        img, txt = self.block(img, txt, c)
        for block in self.extra_blocks:
            img, txt = block(img, txt, c)
        return img, txt

    def _step(self, img, txt, c, recurrent: bool):
        if not recurrent:
            return self._run_blocks(img, txt, c)
        im = self.img_recur_modulation(c).chunk(2, dim=-1)
        tm = self.txt_recur_modulation(c).chunk(2, dim=-1)
        di = modulate(self.img_recur_norm(img), *im)
        dt = modulate(self.txt_recur_norm(txt), *tm)
        di, dt = self._run_blocks(di, dt, c)
        di = self.img_recur_controller(di, c)
        dt = self.txt_recur_controller(dt, c)
        img = img + torch.sigmoid(self.img_recur_gate(c))[:, None] * di
        txt = txt + torch.sigmoid(self.txt_recur_gate(c))[:, None] * dt
        return img, txt

    def decode(self, img, c):
        shift, scale = self.final_modulation(c).chunk(2, dim=-1)
        pixels = self.final(modulate(self.final_norm(img), shift, scale))
        b, _, _ = pixels.shape
        p, g = self.patch_size, self.grid
        return pixels.view(b, g, g, p, p, 3).permute(0, 5, 1, 3, 2, 4).reshape(b, 3, g * p, g * p).float()

    def forward(self, x, text, text_mask, t, depth):
        depths = (depth,) * len(x) if isinstance(depth, int) else tuple(depth)
        if (
            len(depths) != len(x)
            or not depths
            or min(depths) < 1
            or max(depths) > self.max_recursion_steps
        ):
            raise ValueError("One integer depth per example within embedding capacity is required")
        valid = text_mask.to(torch.bool)
        masked = torch.where(valid[:, :, None], text, self.mask_token.to(text.dtype))
        count = valid.sum(dim=1, keepdim=True)
        pooled = (text * valid[:, :, None]).sum(dim=1) / count.clamp_min(1)
        pooled = torch.where(count > 0, pooled, self.mask_token[:, 0].to(text.dtype))
        pooled = self.pooled_embed(pooled)
        img = self.img_embed(x) + self.pos_embed.to(x.dtype)
        txt = self.txt_embed(masked)
        for block in self.txt_blocks:
            txt = block(txt)
        time_features = self.timestep_embedding(t)
        indices = torch.arange(len(x), device=x.device)
        outputs, output_indices = [], []
        for k in range(max(depths)):
            k_indices = torch.full((len(img),), k, device=x.device, dtype=torch.long)
            c = self.t_embed(time_features + self.recur_k_embed(k_indices)) + pooled
            img, txt = self._step(img, txt, c, k > 0)
            done = [i for i, d in enumerate(depths) if d == k + 1]
            if done:
                selected = torch.tensor(done, device=x.device)
                outputs.append(self.decode(img.index_select(0, selected), c.index_select(0, selected)))
                output_indices.append(indices.index_select(0, selected))
                keep = [i for i, d in enumerate(depths) if d > k + 1]
                if keep:
                    selected = torch.tensor(keep, device=x.device)
                    img, txt = img.index_select(0, selected), txt.index_select(0, selected)
                    pooled, time_features = (
                        pooled.index_select(0, selected),
                        time_features.index_select(0, selected),
                    )
                    indices = indices.index_select(0, selected)
                    depths = tuple(depths[i] for i in keep)
        return torch.cat(outputs).index_select(0, torch.cat(output_indices).argsort())

    def enable_compile(self):
        # The data-dependent routing stays eager; tensor computation supports shrinking batches.
        # Leaf compilation must not be re-partitioned by Dynamo's DDP optimizer.
        # Ordinary DDP gradient reduction remains active outside these leaf graphs.
        torch._dynamo.config.optimize_ddp = False
        self._step = torch.compile(self._step, dynamic=True, fullgraph=True)
        for block in self.txt_blocks:
            block.forward = torch.compile(block.forward, dynamic=True, fullgraph=True)
