# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
# --------------------------------------------------------
# References:
# GLIDE: https://github.com/openai/glide-text2im
# MAE: https://github.com/facebookresearch/mae/blob/main/models_mae.py
# --------------------------------------------------------

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math
from timm.models.vision_transformer import PatchEmbed

from models.ffn import build_ffn, normalize_ffn_type
from models.pos_embed import VisionRotaryEmbeddingFast
try:
    from models.rmsnorm import RMSNorm
    
except ModuleNotFoundError:
    class RMSNorm(nn.Module):
        def __init__(self, dim: int, eps: float = 1e-6):
            super().__init__()
            self.eps = eps
            self.weight = nn.Parameter(torch.ones(dim))

        def _norm(self, x):
            return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

        def forward(self, x):
            output = self._norm(x.float()).type_as(x)
            return output * self.weight

def modulate(x, shift, scale):
    x = x * (1 + scale.unsqueeze(1))
    if shift is not None:
        x = x + shift.unsqueeze(1)
    return x


class Attention(nn.Module):
    """
    Attention module of LightningDiT.
    """
    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        qkv_bias: bool = False,
        qk_norm: bool = False,
        attn_drop: float = 0.,
        proj_drop: float = 0.,
        norm_layer: nn.Module = nn.LayerNorm,
        fused_attn: bool = True,
        use_rmsnorm: bool = False,
        attn_width_mult: float = 1.0,
        attn_num_heads: int = 0,
    ) -> None:
        super().__init__()
        self.num_heads = int(attn_num_heads) if int(attn_num_heads) > 0 else num_heads
        attn_dim = int(round(dim * float(attn_width_mult)))
        attn_dim = max(attn_dim, self.num_heads)
        if attn_dim % self.num_heads != 0:
            attn_dim = ((attn_dim + self.num_heads - 1) // self.num_heads) * self.num_heads

        self.dim = dim
        self.attn_dim = attn_dim
        self.head_dim = self.attn_dim // self.num_heads
        self.scale = self.head_dim ** -0.5
        self.fused_attn = fused_attn
        
        if use_rmsnorm:
            norm_layer = RMSNorm
            
        self.qkv = nn.Linear(dim, self.attn_dim * 3, bias=qkv_bias)
        self.q_norm = norm_layer(self.head_dim) if qk_norm else nn.Identity()
        self.k_norm = norm_layer(self.head_dim) if qk_norm else nn.Identity()
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(self.attn_dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def _window_attention(self, q, k, v, window_size: int) -> torch.Tensor:
        batch, _, tokens, _ = q.shape
        side = math.isqrt(tokens)
        windows_per_side = side // window_size
        window_area = window_size * window_size

        def partition(tensor):
            tensor = tensor.reshape(batch, self.num_heads, side, side, self.head_dim)
            tensor = tensor.reshape(
                batch,
                self.num_heads,
                windows_per_side,
                window_size,
                windows_per_side,
                window_size,
                self.head_dim,
            )
            return tensor.permute(0, 2, 4, 1, 3, 5, 6).reshape(
                batch * windows_per_side * windows_per_side,
                self.num_heads,
                window_area,
                self.head_dim,
            )

        q_windows = partition(q)
        k_windows = partition(k)
        v_windows = partition(v)

        if self.fused_attn:
            attended = F.scaled_dot_product_attention(
                q_windows,
                k_windows,
                v_windows,
                dropout_p=self.attn_drop.p if self.training else 0.,
            )
        else:
            q_windows = q_windows * self.scale
            attn = q_windows @ k_windows.transpose(-2, -1)
            attn = attn.softmax(dim=-1)
            attn = self.attn.attn_drop(attn)
            attended = attn @ v_windows

        attended = attended.reshape(
            batch,
            windows_per_side,
            windows_per_side,
            self.num_heads,
            window_size,
            window_size,
            self.head_dim,
        )
        return attended.permute(0, 3, 1, 4, 2, 5, 6).reshape(batch, self.num_heads, tokens, self.head_dim)
        
    def forward(self, x: torch.Tensor, rope=None, window_size: int = 0) -> torch.Tensor:
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        q, k = self.q_norm(q), self.k_norm(k)
        
        if rope is not None:
            q = rope(q)
            k = rope(k)

        use_window_attention = (
            window_size is not None
            and window_size > 0
            and math.isqrt(N) ** 2 == N
            and math.isqrt(N) % window_size == 0
        )
        if use_window_attention:
            x = self._window_attention(q, k, v, window_size)
        elif self.fused_attn:
            x = F.scaled_dot_product_attention(
                q, k, v,
                dropout_p=self.attn_drop.p if self.training else 0.,
            )
        else:
            q = q * self.scale
            attn = q @ k.transpose(-2, -1)
            attn = attn.softmax(dim=-1)
            attn = self.attn_drop(attn)
            x = attn @ v

        x = x.transpose(1, 2).reshape(B, N, self.attn_dim)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class RecurrentStepLoRA(nn.Module):
    """Step-specific low-rank update used to relax recurrent weight sharing.

    Recursion step zero uses the shared base weights. Each later step owns one
    zero-initialized LoRA delta, so enabling relaxed recursion preserves the
    original model function at initialization.
    """

    def __init__(self, in_features, out_features, num_recur_steps, rank=8, alpha=8.0):
        super().__init__()
        if rank <= 0:
            raise ValueError(f"recur_lora_rank must be positive, got {rank}.")
        if num_recur_steps <= 0:
            raise ValueError("Relaxed recursion requires at least two recursion steps.")
        self.num_recur_steps = int(num_recur_steps)
        self.rank = int(rank)
        self.scaling = float(alpha) / self.rank
        self.lora_A = nn.Parameter(torch.empty(self.num_recur_steps, self.rank, in_features))
        self.lora_B = nn.Parameter(torch.zeros(self.num_recur_steps, out_features, self.rank))
        for step_A in self.lora_A:
            nn.init.kaiming_uniform_(step_A, a=math.sqrt(5))

    def forward(self, x, recur_step_index):
        if torch.is_tensor(recur_step_index):
            recur_step_index = int(recur_step_index.detach().flatten()[0].item())
        # Step zero is the unmodified base pass, so LoRA slot zero belongs to k=1.
        slot = max(0, min(int(recur_step_index) - 1, self.num_recur_steps - 1))
        return F.linear(F.linear(x, self.lora_A[slot]), self.lora_B[slot]) * self.scaling


class SwiGLURecurrentController(nn.Module):
    def __init__(self, hidden_size, mlp_ratio=2.0):
        super().__init__()
        inner = int(hidden_size * mlp_ratio)

        self.w1 = nn.Linear(hidden_size, inner)
        self.w2 = nn.Linear(hidden_size, inner)
        self.out = nn.Linear(inner, hidden_size)

    @torch.compile
    def forward(self, x):
        z = F.silu(self.w1(x)) * self.w2(x)
        return x + self.out(z)

class ResidualMLPRecurrentController(nn.Module):
    def __init__(self, hidden_size, mlp_ratio=2.0):
        super().__init__()
        inner = int(hidden_size * mlp_ratio)
        self.net = nn.Sequential(
            nn.Linear(hidden_size, inner),
            nn.SiLU(),
            nn.Linear(inner, hidden_size),
        )

    def forward(self, x):
        return x + self.net(x)

class ConditionedSwiGLURecurrentController(nn.Module):
    def __init__(self, hidden_size, mlp_ratio=2.0):
        super().__init__()
        inner = int(hidden_size * mlp_ratio)

        self.norm = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)

        self.adaLN = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 2 * hidden_size),
        )

        self.w1 = nn.Linear(hidden_size, inner)
        self.w2 = nn.Linear(hidden_size, inner)
        self.out = nn.Linear(inner, hidden_size)

    @torch.compile
    def forward(self, x, c):
        shift, scale = self.adaLN(c).chunk(2, dim=1)
        z = modulate(self.norm(x), shift, scale)
        z = F.silu(self.w1(z)) * self.w2(z)
        return x + self.out(z)


#################################################################################
#               Embedding Layers for Timesteps and Class Labels                 #
#################################################################################


class ContinuousTimestepEmbedder_withoutdk(nn.Module):
    """
    Embeds diffusion timestep and continuous recursion progress without dk.
    """
    def __init__(self, 
                 hidden_size, 
                 t_frequency_embedding_size=256, 
                 k_frequency_embedding_size=256,
                 max_recursion_steps=1):
        super().__init__()

        self.t_frequency_embedding_size = t_frequency_embedding_size
        self.k_frequency_embedding_size = k_frequency_embedding_size
        self.max_recursion_steps = max_recursion_steps
        in_dim = t_frequency_embedding_size + k_frequency_embedding_size
    
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=True),
        )

    @staticmethod
    def sinusoidal_embedding(x, dim, max_period=10000):
        half = dim // 2
        freqs = torch.exp(
            -math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32, device=x.device) / half
        )
        args = x[:, None].float() * freqs[None]
        emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            emb = torch.cat([emb, torch.zeros_like(emb[:, :1])], dim=-1)
        return emb

    def forward(self, t, k):
        # diffusion timestep embedding
        t_emb = self.sinusoidal_embedding(t, self.t_frequency_embedding_size)

        # Sampling/training now pass k as continuous progress in [0, 1].
        # Keep integer-k callers compatible by normalizing values above 1.
        k_float = k.float()
        if self.max_recursion_steps > 1 and k_float.max() > 1.0:
            k_float = k_float / (self.max_recursion_steps - 1)

        # recursion embedding
        k_emb = self.sinusoidal_embedding(k_float * 1000.0, self.k_frequency_embedding_size)

        joint = torch.cat([t_emb, k_emb], dim=-1)
        out = self.mlp(joint)
        return out
    
class ContinuousTimestepEmbedder(nn.Module):
    """
    Embeds continuous timesteps (t), recursion progress (k), and step size (dk).
    """
    def __init__(self, hidden_size, frequency_embedding_size=256, max_recursion_steps=1):
        super().__init__()
        self.frequency_embedding_size = frequency_embedding_size
        self.max_recursion_steps = max_recursion_steps

        # Concatenate frequency features for t, k, and dk.
        in_dim = frequency_embedding_size * 3
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=True),
        )

    @staticmethod
    def timestep_embedding(t, dim, max_period=10000):
        """
        Create sinusoidal timestep embeddings for continuous values.
        """
        half = dim // 2
        freqs = torch.exp(
            -math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32) / half
        ).to(device=t.device)

        args = t[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding

    def forward(self, t, k, dk=1.0):
        # t is a float in [0, 1000]
        t_freq = self.timestep_embedding(t, self.frequency_embedding_size)

        # k is a continuous float in [0.0, 1.0] provided by the training/inference loop.
        k_freq = self.timestep_embedding(k * 1000.0, self.frequency_embedding_size)

        if not torch.is_tensor(dk):
            dk = torch.full_like(t, float(dk), dtype=torch.float32)
        else:
            dk = dk.to(device=t.device, dtype=torch.float32)
            if dk.ndim == 0:
                dk = dk.expand_as(t)
            else:
                dk = dk.reshape_as(t)

        # Log-scale step sizes so halving dk shifts the code by a fixed amount:
        # dk=1 -> 0, 1/2 -> 250, 1/4 -> 500, 1/8 -> 750, 1/16 -> 1000.
        dk_code = -torch.log2(dk.clamp_min(1e-6)) * 250.0
        dk_freq = self.timestep_embedding(dk_code, self.frequency_embedding_size)

        joint = torch.cat([t_freq, k_freq, dk_freq], dim=-1)
        return self.mlp(joint)

class TimestepEmbedder(nn.Module):
    """
    Embeds scalar timesteps into vector representations.
    """
    def __init__(self, hidden_size, frequency_embedding_size=256, max_recursion_steps=1):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=True),
        )
        self.frequency_embedding_size = frequency_embedding_size
        self.k_shifter = nn.Embedding(max_recursion_steps, frequency_embedding_size)

    @staticmethod
    def timestep_embedding(t, dim, max_period=10000):
        """
        Create sinusoidal timestep embeddings.
        :param t: a 1-D Tensor of N indices, one per batch element.
                          These may be fractional.
        :param dim: the dimension of the output.
        :param max_period: controls the minimum frequency of the embeddings.
        :return: an (N, D) Tensor of positional embeddings.
        """
        # https://github.com/openai/glide-text2im/blob/main/glide_text2im/nn.py
        half = dim // 2
        freqs = torch.exp(
            -math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32) / half
        ).to(device=t.device)
        args = t[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding

    def forward(self, t, k):
        t_freq = self.timestep_embedding(t, self.frequency_embedding_size)
        k_shift = self.k_shifter(k)
        t_emb = self.mlp(t_freq + k_shift)  # 2d time embedding
        return t_emb

class OriginalTimestepEmbedder(nn.Module):
    """
    Embeds scalar timesteps into vector representations.
    """
    def __init__(self, hidden_size, frequency_embedding_size=256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=True),
        )
        self.frequency_embedding_size = frequency_embedding_size

    @staticmethod
    def timestep_embedding(t, dim, max_period=10000):
        """
        Create sinusoidal timestep embeddings.
        :param t: a 1-D Tensor of N indices, one per batch element.
                          These may be fractional.
        :param dim: the dimension of the output.
        :param max_period: controls the minimum frequency of the embeddings.
        :return: an (N, D) Tensor of positional embeddings.
        """
        # https://github.com/openai/glide-text2im/blob/main/glide_text2im/nn.py
        half = dim // 2
        freqs = torch.exp(
            -math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32) / half
        ).to(device=t.device)
        args = t[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding

    def forward(self, t):
        t_freq = self.timestep_embedding(t, self.frequency_embedding_size)
        t_emb = self.mlp(t_freq)
        return t_emb

class LabelEmbedder(nn.Module):
    """
    Embeds class labels into vector representations. Also handles label dropout for classifier-free guidance.
    """
    def __init__(self, num_classes, hidden_size, dropout_prob):
        super().__init__()
        use_cfg_embedding = dropout_prob > 0
        self.embedding_table = nn.Embedding(num_classes + use_cfg_embedding, hidden_size)
        self.num_classes = num_classes
        self.dropout_prob = dropout_prob

    def token_drop(self, labels, force_drop_ids=None):
        """
        Drops labels to enable classifier-free guidance.
        """
        if force_drop_ids is None:
            drop_ids = torch.rand(labels.shape[0], device=labels.device) < self.dropout_prob
        else:
            drop_ids = force_drop_ids == 1
        labels = torch.where(drop_ids, self.num_classes, labels)
        return labels

    def forward(self, labels, train, force_drop_ids=None):
        use_dropout = self.dropout_prob > 0
        if (train and use_dropout) or (force_drop_ids is not None):
            labels = self.token_drop(labels, force_drop_ids)
        embeddings = self.embedding_table(labels)
        return embeddings


#################################################################################
#                                 Core DiT Model                                #
#################################################################################


class LightningDiTBlock(nn.Module):
    """
    Lightning DiT Block. We add features including: 
    - ROPE
    - QKNorm 
    - RMSNorm
    - SwiGLU
    - No shift AdaLN.
    Not all of them are used in the final model, please refer to the paper for more details.
    """
    def __init__(
        self,
        hidden_size,
        num_heads,
        mlp_ratio=4.0,
        ffn_type="mlp",
        ffn_local_kernel_size=3,
        ffn_local_mixer_depth=1,
        ffn_channel_slots=1,
        attn_width_mult=1.0,
        attn_num_heads=0,
        use_recur_adapter=False,
        recur_adapter_ratio=0.5,
        recur_lora_mode="none",
        recur_lora_rank=8,
        recur_lora_alpha=8.0,
        max_recursion_steps=1,
        use_qknorm=False,
        use_swiglu=False, 
        use_rmsnorm=False,
        wo_shift=False,
        **block_kwargs
    ):
        super().__init__()
        
        # Initialize normalization layers
        if not use_rmsnorm:
            self.norm1 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
            self.norm2 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        else:
            self.norm1 = RMSNorm(hidden_size)
            self.norm2 = RMSNorm(hidden_size)
            
        # Initialize attention layer
        self.attn = Attention(
            hidden_size,
            num_heads=num_heads,
            qkv_bias=True,
            qk_norm=use_qknorm,
            use_rmsnorm=use_rmsnorm,
            attn_width_mult=attn_width_mult,
            attn_num_heads=attn_num_heads,
            **block_kwargs
        )
        
        # Initialize MLP layer
        mlp_hidden_dim = int(hidden_size * mlp_ratio)
        self.ffn_type = normalize_ffn_type(ffn_type, use_swiglu=use_swiglu)
        self.ffn_channel_slots = max(int(ffn_channel_slots), 1)
        self.mlp = build_ffn(
            self.ffn_type,
            in_features=hidden_size,
            hidden_features=mlp_hidden_dim,
            out_features=hidden_size,
            drop=0.0,
            local_kernel_size=ffn_local_kernel_size,
            local_mixer_depth=ffn_local_mixer_depth,
        )
            
        # Initialize AdaLN modulation
        if wo_shift:
            self.adaLN_modulation = nn.Sequential(
                nn.SiLU(),
                nn.Linear(hidden_size, 4 * hidden_size, bias=True)
            )
        else:
            self.adaLN_modulation = nn.Sequential(
                nn.SiLU(),
                nn.Linear(hidden_size, 6 * hidden_size, bias=True)
            )
        self.wo_shift = wo_shift
        if self.ffn_channel_slots > 1:
            self.ffn_channel_slot_embed = nn.Parameter(torch.zeros(self.ffn_channel_slots, hidden_size))
            self.ffn_channel_slot_logits = nn.Parameter(torch.zeros(self.ffn_channel_slots))
            nn.init.normal_(self.ffn_channel_slot_embed, std=0.02)
        else:
            self.register_parameter("ffn_channel_slot_embed", None)
            self.register_parameter("ffn_channel_slot_logits", None)
        self.recur_adapter = (
            ConditionedSwiGLURecurrentController(hidden_size, mlp_ratio=recur_adapter_ratio)
            if use_recur_adapter
            else None
        )
        self.recur_lora_mode = str(recur_lora_mode).lower()
        if self.recur_lora_mode not in {"none", "attention", "mlp"}:
            raise ValueError(f"Unknown recur_lora_mode: {recur_lora_mode}")
        num_relaxed_steps = max(int(max_recursion_steps) - 1, 0)
        if self.recur_lora_mode != "none" and num_relaxed_steps == 0:
            raise ValueError("Relaxed recursion LoRA requires max_recursion_steps >= 2.")

        self.recur_attn_qkv_lora = None
        self.recur_attn_proj_lora = None
        self.recur_mlp_in_lora = None
        self.recur_mlp_out_lora = None
        self.recur_mlp_layout = None
        if self.recur_lora_mode == "attention":
            self.recur_attn_qkv_lora = RecurrentStepLoRA(
                self.attn.qkv.in_features,
                self.attn.qkv.out_features,
                num_relaxed_steps,
                rank=recur_lora_rank,
                alpha=recur_lora_alpha,
            )
            self.recur_attn_proj_lora = RecurrentStepLoRA(
                self.attn.proj.in_features,
                self.attn.proj.out_features,
                num_relaxed_steps,
                rank=recur_lora_rank,
                alpha=recur_lora_alpha,
            )
        elif self.recur_lora_mode == "mlp":
            if hasattr(self.mlp, "w12") and hasattr(self.mlp, "w3"):
                mlp_in, mlp_out = self.mlp.w12, self.mlp.w3
                self.recur_mlp_layout = "gated"
            elif hasattr(self.mlp, "fc1") and hasattr(self.mlp, "fc2"):
                mlp_in, mlp_out = self.mlp.fc1, self.mlp.fc2
                self.recur_mlp_layout = "mlp"
            else:
                raise ValueError(
                    f"recur_lora_mode='mlp' does not support FFN type {type(self.mlp).__name__}."
                )
            self.recur_mlp_in_lora = RecurrentStepLoRA(
                mlp_in.in_features,
                mlp_in.out_features,
                num_relaxed_steps,
                rank=recur_lora_rank,
                alpha=recur_lora_alpha,
            )
            self.recur_mlp_out_lora = RecurrentStepLoRA(
                mlp_out.in_features,
                mlp_out.out_features,
                num_relaxed_steps,
                rank=recur_lora_rank,
                alpha=recur_lora_alpha,
            )

    def _split_modulation(self, c):
        if self.wo_shift:
            scale_msa, gate_msa, scale_mlp, gate_mlp = self.adaLN_modulation(c).chunk(4, dim=1)
            shift_msa = None
            shift_mlp = None
        else:
            shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN_modulation(c).chunk(6, dim=1)
        return shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp

    def _apply_relaxed_mlp(self, x, recur_step_index):
        if self.recur_mlp_layout == "gated":
            x12 = self.mlp.w12(x) + self.recur_mlp_in_lora(x, recur_step_index)
            x1, x2 = x12.chunk(2, dim=-1)
            if self.ffn_type in {"geglu", "dwconv_geglu"}:
                hidden = F.gelu(x1, approximate="tanh") * x2
            else:
                hidden = F.silu(x1) * x2
            token_mixer = getattr(self.mlp, "token_mixer", None)
            if token_mixer is not None:
                hidden = hidden + token_mixer(hidden)
            return self.mlp.w3(hidden) + self.recur_mlp_out_lora(hidden, recur_step_index)

        hidden = self.mlp.fc1(x) + self.recur_mlp_in_lora(x, recur_step_index)
        hidden = self.mlp.act(hidden)
        hidden = self.mlp.drop1(hidden)
        if hasattr(self.mlp, "norm"):
            hidden = self.mlp.norm(hidden)
        return self.mlp.drop2(
            self.mlp.fc2(hidden) + self.recur_mlp_out_lora(hidden, recur_step_index)
        )

    def _apply_mlp_branch(self, x, c, recur_step_index=None):
        norm_x = self.norm2(x)
        if self.ffn_channel_slots <= 1:
            _, _, _, shift_mlp, scale_mlp, gate_mlp = self._split_modulation(c)
            mlp_input = modulate(norm_x, shift_mlp, scale_mlp)
            mlp_output = (
                self._apply_relaxed_mlp(mlp_input, recur_step_index)
                if self.recur_lora_mode == "mlp" and recur_step_index is not None
                else self.mlp(mlp_input)
            )
            return x + gate_mlp.unsqueeze(1) * mlp_output

        delta = 0.0
        slot_weights = self.ffn_channel_slot_logits.softmax(dim=0).to(dtype=norm_x.dtype)
        for slot_weight, slot_embed in zip(slot_weights, self.ffn_channel_slot_embed):
            slot_c = c + slot_embed.unsqueeze(0)
            _, _, _, shift_mlp, scale_mlp, gate_mlp = self._split_modulation(slot_c)
            mlp_input = modulate(norm_x, shift_mlp, scale_mlp)
            mlp_output = (
                self._apply_relaxed_mlp(mlp_input, recur_step_index)
                if self.recur_lora_mode == "mlp" and recur_step_index is not None
                else self.mlp(mlp_input)
            )
            slot_delta = gate_mlp.unsqueeze(1) * mlp_output
            delta = delta + slot_weight * slot_delta
        return x + delta

    def _apply_recursive_mlp_branch(self, x, c, ffn_inner_conditions=None, recur_step_index=None):
        if not ffn_inner_conditions:
            return self._apply_mlp_branch(x, c, recur_step_index=recur_step_index)
        for inner_c in ffn_inner_conditions:
            x = self._apply_mlp_branch(x, inner_c, recur_step_index=recur_step_index)
        return x

    def _apply_relaxed_attention(self, x, feat_rope, attn_window_size, recur_step_index):
        batch, tokens, _ = x.shape
        qkv = self.attn.qkv(x) + self.recur_attn_qkv_lora(x, recur_step_index)
        qkv = qkv.reshape(
            batch, tokens, 3, self.attn.num_heads, self.attn.head_dim
        ).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        q, k = self.attn.q_norm(q), self.attn.k_norm(k)
        if feat_rope is not None:
            q, k = feat_rope(q), feat_rope(k)

        use_window_attention = (
            attn_window_size is not None
            and attn_window_size > 0
            and math.isqrt(tokens) ** 2 == tokens
            and math.isqrt(tokens) % attn_window_size == 0
        )
        if use_window_attention:
            attended = self.attn._window_attention(q, k, v, attn_window_size)
        elif self.attn.fused_attn:
            attended = F.scaled_dot_product_attention(
                q, k, v,
                dropout_p=self.attn.attn_drop.p if self.training else 0.,
            )
        else:
            attention = (q * self.attn.scale) @ k.transpose(-2, -1)
            attention = self.attn.attn_drop(attention.softmax(dim=-1))
            attended = attention @ v

        attended = attended.transpose(1, 2).reshape(batch, tokens, self.attn.attn_dim)
        projected = self.attn.proj(attended) + self.recur_attn_proj_lora(
            attended, recur_step_index
        )
        return self.attn.proj_drop(projected)

    def _apply_attention_branch(
        self, x, c, feat_rope=None, attn_window_size=0, recur_step_index=None
    ):
        shift_msa, scale_msa, gate_msa, _, _, _ = self._split_modulation(c)
        attn_input = modulate(self.norm1(x), shift_msa, scale_msa)
        attn_output = (
            self._apply_relaxed_attention(
                attn_input, feat_rope, attn_window_size, recur_step_index
            )
            if self.recur_lora_mode == "attention" and recur_step_index is not None
            else self.attn(attn_input, rope=feat_rope, window_size=attn_window_size)
        )
        return x + gate_msa.unsqueeze(1) * attn_output

    def _linear_memory_qkv(self, x, c):
        shift_msa, scale_msa, _, _, _, _ = self._split_modulation(c)
        x = modulate(self.norm1(x), shift_msa, scale_msa)
        b, n, _ = x.shape
        qkv = self.attn.qkv(x).reshape(
            b, n, 3, self.attn.num_heads, self.attn.head_dim
        ).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        q = self.attn.q_norm(q)
        k = self.attn.k_norm(k)
        return q, k, v

    def linear_memory_write(self, x, c):
        _, k, v = self._linear_memory_qkv(x, c)
        k = F.elu(k) + 1.0
        kv = torch.matmul(k.transpose(-2, -1), v)
        k_sum = k.sum(dim=-2)
        return kv, k_sum

    def _apply_linear_memory_attention_branch(
        self,
        x,
        c,
        memory_cache,
        eps=1e-6,
    ):
        shift_msa, scale_msa, gate_msa, _, _, _ = self._split_modulation(c)
        x_mod = modulate(self.norm1(x), shift_msa, scale_msa)
        b, n, _ = x_mod.shape
        qkv = self.attn.qkv(x_mod).reshape(
            b, n, 3, self.attn.num_heads, self.attn.head_dim
        ).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        q = F.elu(self.attn.q_norm(q)) + 1.0
        k = F.elu(self.attn.k_norm(k)) + 1.0
        new_cache = (torch.matmul(k.transpose(-2, -1), v), k.sum(dim=-2))

        if memory_cache is None:
            attn_out = torch.zeros(
                b, n, self.attn.attn_dim, device=x.device, dtype=x.dtype
            )
        else:
            kv_cache, k_sum_cache = memory_cache
            read = torch.matmul(q, kv_cache)
            denom = torch.matmul(q, k_sum_cache.unsqueeze(-1)).clamp_min(eps)
            read = read / denom
            attn_out = read.transpose(1, 2).reshape(b, n, self.attn.attn_dim)
            attn_out = self.attn.proj_drop(self.attn.proj(attn_out))

        x = x + gate_msa.unsqueeze(1) * attn_out
        return x, new_cache

    def forward_with_linear_memory(
        self,
        x,
        c,
        memory_cache,
        ffn_inner_conditions=None,
        recur_block_mode="full",
        mlp_c=None,
    ):
        mode = str(recur_block_mode).lower()
        mlp_c = c if mlp_c is None else mlp_c
        if mode in {"full", "attention_only", "mlp_only", "mlp_adapter"}:
            x, new_cache = self._apply_linear_memory_attention_branch(
                x, c, memory_cache
            )
        else:
            raise ValueError(f"Unknown recur_block_mode: {recur_block_mode}")
        if mode in {"full", "mlp_only", "mlp_adapter"}:
            x = self._apply_recursive_mlp_branch(x, mlp_c, ffn_inner_conditions=ffn_inner_conditions)
        if mode == "mlp_adapter":
            if self.recur_adapter is None:
                raise RuntimeError("recur_block_mode='mlp_adapter' requires use_recur_adapter=True.")
            x = self.recur_adapter(x, c)
        return x, new_cache

    def _apply_attention_with_linear_memory_overlay(
        self,
        x,
        c,
        memory_cache,
        feat_rope=None,
        attn_window_size=0,
        eps=1e-6,
    ):
        shift_msa, scale_msa, gate_msa, _, _, _ = self._split_modulation(c)
        x_mod = modulate(self.norm1(x), shift_msa, scale_msa)
        b, n, _ = x_mod.shape
        qkv = self.attn.qkv(x_mod).reshape(
            b, n, 3, self.attn.num_heads, self.attn.head_dim
        ).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        q = self.attn.q_norm(q)
        k = self.attn.k_norm(k)

        q_mem = F.elu(q) + 1.0
        k_mem = F.elu(k) + 1.0
        new_cache = (torch.matmul(k_mem.transpose(-2, -1), v), k_mem.sum(dim=-2))

        q_self, k_self = q, k
        if feat_rope is not None:
            q_self = feat_rope(q_self)
            k_self = feat_rope(k_self)

        use_window_attention = (
            attn_window_size is not None
            and attn_window_size > 0
            and math.isqrt(n) ** 2 == n
            and math.isqrt(n) % attn_window_size == 0
        )
        if use_window_attention:
            attended = self.attn._window_attention(q_self, k_self, v, attn_window_size)
        elif self.attn.fused_attn:
            attended = F.scaled_dot_product_attention(
                q_self,
                k_self,
                v,
                dropout_p=self.attn.attn_drop.p if self.training else 0.,
            )
        else:
            q_self = q_self * self.attn.scale
            attn = q_self @ k_self.transpose(-2, -1)
            attn = attn.softmax(dim=-1)
            attn = self.attn.attn_drop(attn)
            attended = attn @ v

        if memory_cache is not None:
            kv_cache, k_sum_cache = memory_cache
            read = torch.matmul(q_mem, kv_cache)
            denom = torch.matmul(q_mem, k_sum_cache.unsqueeze(-1)).clamp_min(eps)
            attended = attended + (read / denom)

        attn_out = attended.transpose(1, 2).reshape(b, n, self.attn.attn_dim)
        attn_out = self.attn.proj_drop(self.attn.proj(attn_out))
        x = x + gate_msa.unsqueeze(1) * attn_out
        return x, new_cache

    def forward_with_linear_memory_overlay(
        self,
        x,
        c,
        memory_cache,
        feat_rope=None,
        attn_window_size=0,
        ffn_inner_conditions=None,
        recur_block_mode="full",
        mlp_c=None,
    ):
        mode = str(recur_block_mode).lower()
        mlp_c = c if mlp_c is None else mlp_c
        new_cache = None
        if mode in {"full", "attention_only"}:
            x, new_cache = self._apply_attention_with_linear_memory_overlay(
                x,
                c,
                memory_cache,
                feat_rope=feat_rope,
                attn_window_size=attn_window_size,
            )
        elif mode not in {"mlp_only", "mlp_adapter"}:
            raise ValueError(f"Unknown recur_block_mode: {recur_block_mode}")
        if mode in {"full", "mlp_only", "mlp_adapter"}:
            x = self._apply_recursive_mlp_branch(x, mlp_c, ffn_inner_conditions=ffn_inner_conditions)
        if mode == "mlp_adapter":
            if self.recur_adapter is None:
                raise RuntimeError("recur_block_mode='mlp_adapter' requires use_recur_adapter=True.")
            x = self.recur_adapter(x, c)
        if new_cache is None:
            new_cache = self.linear_memory_write(x, c)
        return x, new_cache

    def _apply_attention_with_softmax_memory_stack(
        self,
        x,
        c,
        memory_cache,
        feat_rope=None,
        attn_window_size=0,
    ):
        shift_msa, scale_msa, gate_msa, _, _, _ = self._split_modulation(c)
        x_mod = modulate(self.norm1(x), shift_msa, scale_msa)
        b, n, _ = x_mod.shape
        qkv = self.attn.qkv(x_mod).reshape(
            b, n, 3, self.attn.num_heads, self.attn.head_dim
        ).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        q = self.attn.q_norm(q)
        k = self.attn.k_norm(k)

        if feat_rope is not None:
            q = feat_rope(q)
            k = feat_rope(k)

        if memory_cache is None:
            k_all, v_all = k, v
        else:
            k_prev, v_prev = memory_cache
            k_all = torch.cat([k_prev, k], dim=-2)
            v_all = torch.cat([v_prev, v], dim=-2)
        # Reuse the concatenated tensors when updating the recurrent cache.
        # Returning only (k, v) would make _update_recur_softmax_memory repeat
        # these potentially large concatenations after attention has finished.
        new_cache = (k_all, v_all)

        use_window_attention = (
            memory_cache is None
            and attn_window_size is not None
            and attn_window_size > 0
            and math.isqrt(n) ** 2 == n
            and math.isqrt(n) % attn_window_size == 0
        )
        if use_window_attention:
            attended = self.attn._window_attention(q, k, v, attn_window_size)
        elif self.attn.fused_attn:
            attended = F.scaled_dot_product_attention(
                q,
                k_all,
                v_all,
                dropout_p=self.attn.attn_drop.p if self.training else 0.,
            )
        else:
            q = q * self.attn.scale
            attn = q @ k_all.transpose(-2, -1)
            attn = attn.softmax(dim=-1)
            attn = self.attn.attn_drop(attn)
            attended = attn @ v_all

        attn_out = attended.transpose(1, 2).reshape(b, n, self.attn.attn_dim)
        attn_out = self.attn.proj_drop(self.attn.proj(attn_out))
        x = x + gate_msa.unsqueeze(1) * attn_out
        return x, new_cache

    @torch.compile(dynamic=True)
    def forward_with_softmax_memory_stack(
        self,
        x,
        c,
        memory_cache,
        feat_rope=None,
        attn_window_size=0,
        ffn_inner_conditions=None,
        recur_block_mode="full",
        mlp_c=None,
    ):
        mode = str(recur_block_mode).lower()
        mlp_c = c if mlp_c is None else mlp_c
        new_cache = None
        if mode in {"full", "attention_only"}:
            x, new_cache = self._apply_attention_with_softmax_memory_stack(
                x,
                c,
                memory_cache,
                feat_rope=feat_rope,
                attn_window_size=attn_window_size,
            )
        elif mode not in {"mlp_only", "mlp_adapter"}:
            raise ValueError(f"Unknown recur_block_mode: {recur_block_mode}")
        if mode in {"full", "mlp_only", "mlp_adapter"}:
            x = self._apply_recursive_mlp_branch(x, mlp_c, ffn_inner_conditions=ffn_inner_conditions)
        if mode == "mlp_adapter":
            if self.recur_adapter is None:
                raise RuntimeError("recur_block_mode='mlp_adapter' requires use_recur_adapter=True.")
            x = self.recur_adapter(x, c)
        return x, new_cache

    def _forward_impl(
        self,
        x,
        c,
        feat_rope=None,
        attn_window_size=0,
        ffn_inner_conditions=None,
        recur_block_mode="full",
        mlp_c=None,
        recur_step_index=None,
    ):
        mode = str(recur_block_mode).lower()
        mlp_c = c if mlp_c is None else mlp_c
        if mode in {"full", "attention_only"}:
            x = self._apply_attention_branch(
                x,
                c,
                feat_rope=feat_rope,
                attn_window_size=attn_window_size,
                recur_step_index=recur_step_index,
            )
        if mode in {"full", "mlp_only", "mlp_adapter"}:
            x = self._apply_recursive_mlp_branch(
                x,
                mlp_c,
                ffn_inner_conditions=ffn_inner_conditions,
                recur_step_index=recur_step_index,
            )
        if mode == "mlp_adapter":
            if self.recur_adapter is None:
                raise RuntimeError("recur_block_mode='mlp_adapter' requires use_recur_adapter=True.")
            x = self.recur_adapter(x, c)
        elif mode not in {"full", "mlp_only", "attention_only"}:
            raise ValueError(f"Unknown recur_block_mode: {recur_block_mode}")
        return x

    @torch.compile
    def _forward_global(self, x, c, feat_rope=None):
        return self._forward_impl(x, c, feat_rope=feat_rope, attn_window_size=0)

    def forward(
        self,
        x,
        c,
        feat_rope=None,
        attn_window_size=0,
        ffn_inner_conditions=None,
        recur_block_mode="full",
        mlp_c=None,
        recur_step_index=None,
    ):
        # With no recursion-specific LoRA and identical conditions, the operations match.
        if (recur_step_index is None or self.recur_lora_mode == "none") and (mlp_c is None or mlp_c is c) and recur_block_mode == "full" and (ffn_inner_conditions is None or len(ffn_inner_conditions) == 0) and (
            attn_window_size is None or attn_window_size <= 0
        ):
            return self._forward_global(x, c, feat_rope=feat_rope)
        return self._forward_impl(
            x,
            c,
            feat_rope=feat_rope,
            attn_window_size=attn_window_size,
            ffn_inner_conditions=ffn_inner_conditions,
            recur_block_mode=recur_block_mode,
            mlp_c=mlp_c,
            recur_step_index=recur_step_index,
        )
    
class DiTBlock(nn.Module):
    """
    A DiT block with adaptive layer norm zero (adaLN-Zero) conditioning.
    """
    def __init__(self, hidden_size, num_heads, mlp_ratio=4.0, **block_kwargs):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.attn = Attention(hidden_size, num_heads=num_heads, qkv_bias=True, **block_kwargs)
        self.norm2 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        mlp_hidden_dim = int(hidden_size * mlp_ratio)
        self.mlp = build_ffn(
            "mlp",
            in_features=hidden_size,
            hidden_features=mlp_hidden_dim,
            out_features=hidden_size,
            drop=0.0,
        )
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 6 * hidden_size, bias=True)
        )

    def forward(self, x, c):
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN_modulation(c).chunk(6, dim=1)
        x = x + gate_msa.unsqueeze(1) * self.attn(modulate(self.norm1(x), shift_msa, scale_msa))
        x = x + gate_mlp.unsqueeze(1) * self.mlp(modulate(self.norm2(x), shift_mlp, scale_mlp))
        return x


class FinalLayer(nn.Module):
    """
    The final layer of DiT.
    """
    def __init__(self, hidden_size, patch_size, out_channels):
        super().__init__()
        self.norm_final = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.linear = nn.Linear(hidden_size, patch_size * patch_size * out_channels, bias=True)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 2 * hidden_size, bias=True)
        )

    def forward(self, x, c):
        shift, scale = self.adaLN_modulation(c).chunk(2, dim=1)
        x = modulate(self.norm_final(x), shift, scale)
        x = self.linear(x)
        return x


class DiT(nn.Module):
    """
    Diffusion model with a Transformer backbone.
    """
    def __init__(
        self,
        input_size=32,
        patch_size=2,
        in_channels=4,
        hidden_size=1152,
        depth=28,
        num_heads=16,
        mlp_ratio=4.0,
        class_dropout_prob=0.1,
        num_classes=1000,
        learn_sigma=False,
        use_qknorm=False,
        use_swiglu=False,
        ffn_type="mlp",
        ffn_local_kernel_size=3,
        ffn_local_mixer_depth=1,
        recur_attn_window_size=0,
        recur_attn_start_step=1,
        recur_attn_mode="all",
        use_rope=False,
        use_rmsnorm=False,
        wo_shift=False,
        max_recursion_steps=1,
        hidden_state_recursion=False,
        ffn_inner_recursion_steps=1,
        recur_embed_mode="current",
        recur_block_mode="full",
        recur_adapter_ratio=0.5,
        recur_lora_mode="none",
        recur_lora_rank=8,
        recur_lora_alpha=8.0,
        num_memory_tokens=0,
        num_width_slots=1,
        ffn_channel_slots=1,
        attn_width_mult=1.0,
        attn_num_heads=0,
        channel_state_slots=1,
        channel_state_mixer=False,
        channel_state_mix_every=1,
        channel_state_mixer_per_layer=False,
        channel_state_mixer_per_recur=False,
        recur_memory_mode="none",
        recur_memory_scale_init=0.0,
        recur_memory_scale_learned=True,
        recur_softmax_memory_mode="none",
        recur_softmax_memory_max_blocks=0,
        do_analysis=False,
    ):
        super().__init__()
        self.learn_sigma = learn_sigma
        self.in_channels = in_channels
        self.out_channels = in_channels * 2 if learn_sigma else in_channels
        self.patch_size = patch_size
        self.num_heads = num_heads
        self.use_rope = use_rope
        self.use_rmsnorm = use_rmsnorm
        self.ffn_type = normalize_ffn_type(ffn_type, use_swiglu=use_swiglu)
        self.ffn_local_kernel_size = ffn_local_kernel_size
        self.ffn_local_mixer_depth = ffn_local_mixer_depth
        self.recur_attn_window_size = recur_attn_window_size
        self.recur_attn_start_step = recur_attn_start_step
        self.recur_attn_mode = str(recur_attn_mode).lower()
        self.max_recursion_steps = max(int(max_recursion_steps), 1)
        self.ffn_inner_recursion_steps = max(int(ffn_inner_recursion_steps), 1)
        self.recur_embed_mode = str(recur_embed_mode).lower()
        if self.recur_embed_mode not in {"current", "discrete_all", "discrete_recur", "discrete_attn"}:
            raise ValueError(f"Unknown recur_embed_mode: {recur_embed_mode}")
        self.recur_block_mode = str(recur_block_mode).lower()
        if self.recur_block_mode not in {"full", "mlp_only", "mlp_adapter", "attention_only"}:
            raise ValueError(f"Unknown recur_block_mode: {recur_block_mode}")
        self.recur_adapter_ratio = float(recur_adapter_ratio)
        self.recur_lora_mode = str(recur_lora_mode).lower()
        if self.recur_lora_mode not in {"none", "attention", "mlp"}:
            raise ValueError(f"Unknown recur_lora_mode: {recur_lora_mode}")
        self.recur_lora_rank = int(recur_lora_rank)
        self.recur_lora_alpha = float(recur_lora_alpha)
        self.num_memory_tokens = max(int(num_memory_tokens), 0)
        self.num_width_slots = max(int(num_width_slots), 1)
        self.ffn_channel_slots = max(int(ffn_channel_slots), 1)
        self.attn_width_mult = float(attn_width_mult)
        self.attn_num_heads = int(attn_num_heads)
        self.channel_state_slots = max(int(channel_state_slots), 1)
        self.channel_state_mixer = bool(channel_state_mixer)
        self.channel_state_mix_every = max(int(channel_state_mix_every), 1)
        self.channel_state_mixer_per_layer = bool(channel_state_mixer_per_layer)
        self.channel_state_mixer_per_recur = bool(channel_state_mixer_per_recur)
        self.recur_memory_mode = str(recur_memory_mode).lower()
        recur_memory_aliases = {
            "linear_accum": "linear_plain",
            "linear_prev_only": "linear_plain",
            "plain": "linear_plain",
            "gated": "linear_gated",
            "overlay": "linear_overlay",
            "gated_overlay": "linear_gated_overlay",
        }
        self.recur_memory_mode = recur_memory_aliases.get(self.recur_memory_mode, self.recur_memory_mode)
        if self.recur_memory_mode not in {"none", "linear_plain", "linear_gated", "linear_overlay", "linear_gated_overlay"}:
            raise ValueError(f"Unknown recur_memory_mode: {recur_memory_mode}")
        self.recur_memory_scale_init = float(recur_memory_scale_init)
        self.recur_memory_scale_learned = bool(recur_memory_scale_learned)
        self.recur_softmax_memory_mode = str(recur_softmax_memory_mode).lower()
        if self.recur_softmax_memory_mode not in {"none", "kv_stack"}:
            raise ValueError(f"Unknown recur_softmax_memory_mode: {recur_softmax_memory_mode}")
        self.recur_softmax_memory_max_blocks = max(int(recur_softmax_memory_max_blocks), 0)
        if self.recur_lora_mode != "none" and (
            self.recur_memory_mode != "none" or self.recur_softmax_memory_mode != "none"
        ):
            raise ValueError(
                "Relaxed recursion LoRA currently requires recurrent memory modes to be disabled."
            )

        self.x_embedder = PatchEmbed(input_size, patch_size, in_channels, hidden_size, bias=True)

        # Ablation A: Naive Weight Sharing (no step-conditioning)
        # self.t_embedder = OriginalTimestepEmbedder(hidden_size=hidden_size)

        # Ablation B,C,D: Step-Conditioned Timestep Embedding (ACTIVE)
        # if max_recursion_steps == 1:
        #     self.t_embedder = OriginalTimestepEmbedder(hidden_size=hidden_size)
        #     self.do_recursion = False
        # else:
        #     self.t_embedder = TimestepEmbedder(hidden_size=hidden_size, max_recursion_steps=max_recursion_steps)
        #     self.do_recursion = True

        # Ablation E: Continuous Step Embedding (ACTIVE by default).
        # Discrete modes use a t-only embedder plus a learned recursion-index embedding.
        if max_recursion_steps == 1:
            self.t_embedder = OriginalTimestepEmbedder(hidden_size=hidden_size)
            self.recur_k_embedder = None
            self.do_recursion = False
        elif self.recur_embed_mode == "current":
            self.t_embedder = ContinuousTimestepEmbedder(hidden_size=hidden_size, max_recursion_steps=max_recursion_steps)
            # self.t_embedder = ContinuousTimestepEmbedder_withoutdk(hidden_size=hidden_size, max_recursion_steps=max_recursion_steps)
            self.recur_k_embedder = None
            self.do_recursion = True
        else:
            self.t_embedder = OriginalTimestepEmbedder(hidden_size=hidden_size)
            self.recur_k_embedder = nn.Embedding(
                self.max_recursion_steps,
                self.t_embedder.frequency_embedding_size,
            )
            self.do_recursion = True
        self.ffn_inner_step_embedder = None
        if self.ffn_inner_recursion_steps > 1:
            self.ffn_inner_step_embedder = OriginalTimestepEmbedder(hidden_size=hidden_size)

        self.y_embedder = LabelEmbedder(num_classes, hidden_size, class_dropout_prob)
        num_patches = self.x_embedder.num_patches
        # Will use fixed sin-cos embedding:
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches, hidden_size), requires_grad=False)
        if self.num_memory_tokens > 0:
            self.memory_tokens = nn.Parameter(torch.zeros(1, self.num_memory_tokens, hidden_size))
        else:
            self.register_parameter("memory_tokens", None)
        if self.num_width_slots > 1:
            self.width_slot_embed = nn.Parameter(torch.zeros(1, 1, self.num_width_slots, hidden_size))
        else:
            self.register_parameter("width_slot_embed", None)
        if self.channel_state_slots > 1:
            self.channel_state_embed = nn.Parameter(torch.zeros(1, self.channel_state_slots, 1, hidden_size))
            self.channel_state_merge_logits = nn.Parameter(torch.zeros(self.channel_state_slots))
            if self.channel_state_mixer:
                mixer_recur = self.max_recursion_steps if self.channel_state_mixer_per_recur else 1
                mixer_layers = depth if self.channel_state_mixer_per_layer else 1
                mixer = torch.eye(self.channel_state_slots).view(1, 1, self.channel_state_slots, self.channel_state_slots)
                mixer = mixer.repeat(mixer_recur, mixer_layers, 1, 1)
                self.channel_state_mixer_weight = nn.Parameter(mixer)
            else:
                self.register_parameter("channel_state_mixer_weight", None)
        else:
            self.register_parameter("channel_state_embed", None)
            self.register_parameter("channel_state_merge_logits", None)
            self.register_parameter("channel_state_mixer_weight", None)

        # self.blocks = nn.ModuleList([
        #     DiTBlock(hidden_size, num_heads, mlp_ratio=mlp_ratio) for _ in range(depth)
        # ])

         # use rotary position encoding, borrow from EVA
        if self.use_rope:
            attn_heads = self.attn_num_heads if self.attn_num_heads > 0 else num_heads
            attn_dim = int(round(hidden_size * self.attn_width_mult))
            attn_dim = max(attn_dim, attn_heads)
            if attn_dim % attn_heads != 0:
                attn_dim = ((attn_dim + attn_heads - 1) // attn_heads) * attn_heads
            half_head_dim = attn_dim // attn_heads // 2
            hw_seq_len = input_size // patch_size
            self.feat_rope = VisionRotaryEmbeddingFast(
                dim=half_head_dim,
                pt_seq_len=hw_seq_len,
            )
        else:
            self.feat_rope = None

        self.blocks = nn.ModuleList([
            LightningDiTBlock(hidden_size, 
                     num_heads, 
                     mlp_ratio=mlp_ratio, 
                     ffn_type=self.ffn_type,
                     ffn_local_kernel_size=self.ffn_local_kernel_size,
                     ffn_local_mixer_depth=self.ffn_local_mixer_depth,
                     ffn_channel_slots=self.ffn_channel_slots,
                     attn_width_mult=self.attn_width_mult,
                     attn_num_heads=self.attn_num_heads,
                     use_recur_adapter=self.recur_block_mode == "mlp_adapter",
                     recur_adapter_ratio=self.recur_adapter_ratio,
                     recur_lora_mode=self.recur_lora_mode,
                     recur_lora_rank=self.recur_lora_rank,
                     recur_lora_alpha=self.recur_lora_alpha,
                     max_recursion_steps=self.max_recursion_steps,
                     use_qknorm=use_qknorm, 
                     use_swiglu=False,
                     use_rmsnorm=use_rmsnorm,
                     wo_shift=wo_shift,
                     ) for _ in range(depth)
        ])

        self.final_layer = FinalLayer(hidden_size, patch_size, self.out_channels)
        self.hidden_state_recursion = hidden_state_recursion
        self.norm_recur = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        # Ablation B
        self.recur_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 2 * hidden_size, bias=True)
        )
        # Added for ablation C
        # self.recur_delta_proj = nn.Linear(hidden_size, hidden_size, bias=True)
        # self.recur_step_gate = nn.Sequential(
        #     nn.SiLU(),
        #     nn.Linear(hidden_size, 1, bias=True)
        # )

        # Ablation F
        self.recur_delta_proj = ConditionedSwiGLURecurrentController(
            hidden_size,
            mlp_ratio=2.0,  
        )
        # self.recur_step_gate = nn.Sequential(
        #     nn.SiLU(),
        #     nn.Linear(hidden_size, hidden_size, bias=True), 
        # )
        self.recur_step_gate = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 1, bias=True), 
        )
        if self.recur_memory_mode not in {"linear_gated", "linear_gated_overlay"}:
            self.register_parameter("recur_memory_scale", None)
        elif self.recur_memory_scale_learned:
            self.recur_memory_scale = nn.Parameter(torch.tensor(float(recur_memory_scale_init)))
        else:
            self.register_buffer("recur_memory_scale", torch.tensor(float(recur_memory_scale_init)))
        self._recur_memory_cache = None
        self._recur_softmax_memory_cache = None
        
        self.initialize_weights()

        self.do_analysis = do_analysis
        self._last_layer_drift_stats = None

    def initialize_weights(self):
        # Initialize transformer layers:
        def _basic_init(module):
            if isinstance(module, nn.Linear):
                torch.nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
        self.apply(_basic_init)

        # Initialize (and freeze) pos_embed by sin-cos embedding:
        pos_embed = get_2d_sincos_pos_embed(self.pos_embed.shape[-1], int(self.x_embedder.num_patches ** 0.5))
        self.pos_embed.data.copy_(torch.from_numpy(pos_embed).float().unsqueeze(0))

        # Initialize patch_embed like nn.Linear (instead of nn.Conv2d):
        w = self.x_embedder.proj.weight.data
        nn.init.xavier_uniform_(w.view([w.shape[0], -1]))
        nn.init.constant_(self.x_embedder.proj.bias, 0)

        # Initialize label embedding table:
        nn.init.normal_(self.y_embedder.embedding_table.weight, std=0.02)
        if self.memory_tokens is not None:
            nn.init.normal_(self.memory_tokens, std=0.02)
        if self.width_slot_embed is not None:
            nn.init.normal_(self.width_slot_embed, std=0.02)
        if self.channel_state_embed is not None:
            nn.init.normal_(self.channel_state_embed, std=0.02)
        if self.recur_k_embedder is not None:
            nn.init.normal_(self.recur_k_embedder.weight, std=0.02)

        # Initialize timestep embedding MLP:
        nn.init.normal_(self.t_embedder.mlp[0].weight, std=0.02)
        nn.init.normal_(self.t_embedder.mlp[2].weight, std=0.02)
        if self.ffn_inner_step_embedder is not None:
            nn.init.normal_(self.ffn_inner_step_embedder.mlp[0].weight, std=0.02)
            nn.init.constant_(self.ffn_inner_step_embedder.mlp[2].weight, 0)
            nn.init.constant_(self.ffn_inner_step_embedder.mlp[2].bias, 0)
        # Zero-out adaLN modulation layers in DiT blocks:
        for block in self.blocks:
            nn.init.constant_(block.adaLN_modulation[-1].weight, 0)
            nn.init.constant_(block.adaLN_modulation[-1].bias, 0)

        # Zero-out output layers:
        nn.init.constant_(self.final_layer.adaLN_modulation[-1].weight, 0)
        nn.init.constant_(self.final_layer.adaLN_modulation[-1].bias, 0)
        nn.init.constant_(self.final_layer.linear.weight, 0)
        nn.init.constant_(self.final_layer.linear.bias, 0)

        # Ablation B
        nn.init.constant_(self.recur_modulation[-1].weight, 0)
        nn.init.constant_(self.recur_modulation[-1].bias, 0)

        # Ablation C
        # nn.init.constant_(self.recur_delta_proj.weight, 0)
        # nn.init.constant_(self.recur_delta_proj.bias, 0)

        nn.init.constant_(self.recur_step_gate[-1].weight, 0)
        nn.init.constant_(self.recur_step_gate[-1].bias, -2.0)
        if hasattr(self.recur_delta_proj, "expand"):
            nn.init.constant_(self.recur_delta_proj.expand.weight, 0)
            nn.init.constant_(self.recur_delta_proj.expand.bias, 0)
        if isinstance(self.recur_delta_proj, SwiGLURecurrentController):
            nn.init.constant_(self.recur_delta_proj.out.weight, 0)
            nn.init.constant_(self.recur_delta_proj.out.bias, 0)
        if isinstance(self.recur_delta_proj, ConditionedSwiGLURecurrentController):
            nn.init.constant_(self.recur_delta_proj.adaLN[-1].weight, 0)
            nn.init.constant_(self.recur_delta_proj.adaLN[-1].bias, 0)
            nn.init.constant_(self.recur_delta_proj.out.weight, 0)
            nn.init.constant_(self.recur_delta_proj.out.bias, 0)
            
    def unpatchify(self, x):
        """
        x: (N, T, patch_size**2 * C)
        imgs: (N, H, W, C)
        """
        c = self.out_channels
        p = self.x_embedder.patch_size[0]
        h = w = int(x.shape[1] ** 0.5)
        assert h * w == x.shape[1]

        x = x.reshape(shape=(x.shape[0], h, w, p, p, c))
        x = torch.einsum('nhwpqc->nchpwq', x)
        imgs = x.reshape(shape=(x.shape[0], c, h * p, h * p))
        return imgs

    @staticmethod
    def _stat_dict(values, prefix):
        return {
            f"{prefix}_mean": values.mean().item(),
            f"{prefix}_std": values.std(unbiased=False).item(),
            f"{prefix}_min": values.min().item(),
            f"{prefix}_max": values.max().item(),
        }

    @classmethod
    def _layer_drift_record(cls, before, after, layer_index, stage):
        before_flat = before.detach().float().reshape(before.shape[0], -1)
        after_flat = after.detach().float().reshape(after.shape[0], -1)
        delta = after_flat - before_flat

        before_norm = before_flat.norm(dim=1).clamp_min(1e-8)
        after_norm = after_flat.norm(dim=1).clamp_min(1e-8)
        delta_norm = delta.norm(dim=1)
        relative_l2 = delta_norm / before_norm
        rms_delta = delta.pow(2).mean(dim=1).sqrt()
        cosine = (before_flat * after_flat).sum(dim=1) / (before_norm * after_norm)

        record = {
            "stage": stage,
            "layer_index": int(layer_index),
        }
        record.update(cls._stat_dict(before_norm, "input_norm"))
        record.update(cls._stat_dict(after_norm, "output_norm"))
        record.update(cls._stat_dict(cosine, "layer_cos"))
        record.update(cls._stat_dict(relative_l2, "layer_relative_l2"))
        record.update(cls._stat_dict(rms_delta, "layer_rms_delta"))
        return record

    def _expand_width_slots(self, x):
        if self.num_width_slots <= 1:
            return x
        b, n, d = x.shape
        x = x.unsqueeze(2) + self.width_slot_embed.expand(b, n, -1, -1)
        return x.reshape(b, n * self.num_width_slots, d)

    def _merge_width_slots(self, x):
        if self.num_width_slots <= 1:
            return x
        b, n_slots, d = x.shape
        n = self.x_embedder.num_patches
        if n_slots != n * self.num_width_slots:
            raise ValueError(
                f"Expected {n * self.num_width_slots} image width-slot tokens, got {n_slots}."
            )
        return x.reshape(b, n, self.num_width_slots, d).mean(dim=2)

    def _expand_channel_state_slots(self, x, c):
        if self.channel_state_slots <= 1:
            return x, c
        b, n, d = x.shape
        s = self.channel_state_slots
        slot_embed = self.channel_state_embed.to(dtype=x.dtype)
        x = x.unsqueeze(1) + slot_embed
        x = x.reshape(b * s, n, d)
        c = c.unsqueeze(1) + slot_embed.squeeze(2).to(dtype=c.dtype)
        c = c.reshape(b * s, d)
        return x, c

    def _expand_channel_condition(self, c):
        if self.channel_state_slots <= 1:
            return c
        b, d = c.shape
        slot_embed = self.channel_state_embed.squeeze(2).to(dtype=c.dtype)
        return (c.unsqueeze(1) + slot_embed).reshape(b * self.channel_state_slots, d)

    def _expand_channel_vector(self, value, reference):
        if self.channel_state_slots <= 1 or not torch.is_tensor(value):
            return value
        value = value.to(device=reference.device)
        if value.ndim == 0:
            value = value.expand(reference.shape[0] // self.channel_state_slots)
        return value.repeat_interleave(self.channel_state_slots, dim=0)

    def _merge_channel_state_slots(self, x, batch_size):
        if self.channel_state_slots <= 1:
            return x
        b_slots, n, d = x.shape
        s = self.channel_state_slots
        if b_slots != batch_size * s:
            raise ValueError(
                f"Expected {batch_size * s} channel-state streams, got {b_slots}."
            )
        slot_weights = self.channel_state_merge_logits.softmax(dim=0).to(dtype=x.dtype)
        x = x.reshape(batch_size, s, n, d)
        return (x * slot_weights.view(1, s, 1, 1)).sum(dim=1)

    @staticmethod
    def _index_to_int(value, default=0):
        if value is None:
            return default
        if torch.is_tensor(value):
            return int(value.detach().flatten()[0].item())
        return int(value)

    def _mix_channel_state_slots(self, x, batch_size, layer_index=None, recur_step_index=None):
        if (
            self.channel_state_slots <= 1
            or self.channel_state_mixer_weight is None
            or (layer_index is not None and (layer_index + 1) % self.channel_state_mix_every != 0)
        ):
            return x
        b_slots, n, d = x.shape
        s = self.channel_state_slots
        if b_slots != batch_size * s:
            raise ValueError(
                f"Expected {batch_size * s} channel-state streams, got {b_slots}."
            )
        x = x.reshape(batch_size, s, n, d)
        recur_idx = 0
        layer_idx = 0
        if self.channel_state_mixer_per_recur:
            recur_idx = self._index_to_int(recur_step_index)
            recur_idx = max(0, min(recur_idx, self.channel_state_mixer_weight.shape[0] - 1))
        if self.channel_state_mixer_per_layer:
            layer_idx = self._index_to_int(layer_index)
            layer_idx = max(0, min(layer_idx, self.channel_state_mixer_weight.shape[1] - 1))
        mixer = self.channel_state_mixer_weight[recur_idx, layer_idx].to(dtype=x.dtype)
        x = torch.einsum("bsnd,os->bond", x, mixer)
        return x.reshape(batch_size * s, n, d)

    def _recur_memory_enabled(self):
        return self.recur_memory_mode != "none" and self.hidden_state_recursion

    def _recur_softmax_memory_enabled(self):
        return self.recur_softmax_memory_mode != "none" and self.hidden_state_recursion

    def _reset_recur_softmax_memory_cache(self):
        self._recur_softmax_memory_cache = [None for _ in self.blocks]

    def _clear_recur_softmax_memory_cache(self):
        self._recur_softmax_memory_cache = None

    def _update_recur_softmax_memory(self, layer_index, new_cache, should_write=True):
        if (
            not should_write
            or new_cache is None
            or not self._recur_softmax_memory_enabled()
            or self._recur_softmax_memory_cache is None
        ):
            return
        # forward_with_softmax_memory_stack returns the full cache used by the
        # attention operation, so it must not be concatenated with old_cache a
        # second time here.
        k_cache, v_cache = new_cache
        max_blocks = self.recur_softmax_memory_max_blocks
        if max_blocks > 0:
            block_tokens = new_cache[0].shape[-2]
            max_tokens = max_blocks * block_tokens
            k_cache = k_cache[:, :, -max_tokens:]
            v_cache = v_cache[:, :, -max_tokens:]
        self._recur_softmax_memory_cache[layer_index] = (k_cache, v_cache)

    def _recur_any_memory_enabled(self):
        return self._recur_memory_enabled() or self._recur_softmax_memory_enabled()

    def _reset_recur_memory_cache(self):
        self._recur_memory_cache = [None for _ in self.blocks]

    def _clear_recur_memory_cache(self):
        self._recur_memory_cache = None

    def _write_recur_memory(self, block, layer_index, x, c, should_write=True):
        if (
            not should_write
            or not self._recur_memory_enabled()
            or self._recur_memory_cache is None
        ):
            return
        self._update_recur_memory(layer_index, block.linear_memory_write(x, c), should_write=True)

    def _recur_memory_write_scale(self, reference):
        if self.recur_memory_mode not in {"linear_gated", "linear_gated_overlay"}:
            return None
        return self.recur_memory_scale.to(dtype=reference.dtype, device=reference.device)

    def _update_recur_memory(self, layer_index, new_cache, should_write=True):
        if (
            not should_write
            or new_cache is None
            or not self._recur_memory_enabled()
            or self._recur_memory_cache is None
        ):
            return
        write_scale = self._recur_memory_write_scale(new_cache[0])
        if write_scale is not None:
            new_cache = (write_scale * new_cache[0], write_scale * new_cache[1])
        old_cache = self._recur_memory_cache[layer_index]
        if old_cache is None:
            self._recur_memory_cache[layer_index] = new_cache
        else:
            self._recur_memory_cache[layer_index] = (
                old_cache[0] + new_cache[0],
                old_cache[1] + new_cache[1],
            )

    def _discrete_recur_index(self, t, recur_step_index):
        if torch.is_tensor(recur_step_index):
            k_idx = recur_step_index.to(device=t.device, dtype=torch.long)
            if k_idx.ndim == 0:
                k_idx = k_idx.expand_as(t)
            else:
                k_idx = k_idx.reshape_as(t)
        else:
            k_idx = torch.full_like(t, int(recur_step_index), dtype=torch.long)
        return k_idx.clamp(min=0, max=self.max_recursion_steps - 1)

    def _discrete_recur_timestep_embedding(self, t, recur_step_index):
        if self.recur_k_embedder is None:
            return None
        k_idx = self._discrete_recur_index(t, recur_step_index)
        t_freq = self.t_embedder.timestep_embedding(t, self.t_embedder.frequency_embedding_size)
        tk_freq = t_freq + self.recur_k_embedder(k_idx)
        return self.t_embedder.mlp(tk_freq)

    def _build_ffn_inner_conditions(self, c, t):
        if self.ffn_inner_step_embedder is None or self.ffn_inner_recursion_steps <= 1:
            return None

        positions = torch.linspace(
            0.0,
            1.0,
            self.ffn_inner_recursion_steps,
            device=t.device,
            dtype=torch.float32,
        ).tolist()

        inner_conditions = []
        for r_progress in positions:
            r = torch.full_like(t, r_progress * 1000.0, dtype=torch.float32)
            inner_conditions.append(c + self.ffn_inner_step_embedder(r))
        return inner_conditions

    def forward(
        self,
        x,
        t,
        y,
        k=None,
        dk=1.0,
        hidden_state=None,
        last_recur=None,
        recur_start=0.0,
        recur_end=1.0,
        recur_step_index=0,
        track_recur_alpha=False,
        track_layer_drift=False,
        force_drop_ids=None,
        final_sample_start=None,
    ):
        """
        Forward pass of DiT.
        x: (N, C, H, W) tensor of spatial inputs (images or latent representations of images)
        t: (N,) tensor of diffusion timesteps
        y: (N,) tensor of class labels
        """

        # given input only for the first recursion step

        n = len(self.blocks)
        s = int(round(n * recur_start))
        e = int(round(n * recur_end))
        if self.do_analysis:
            layer_history = []
        self._last_layer_drift_stats = [] if track_layer_drift else None

        if x is not None:
            # (N, D)
            x_tokens = self.x_embedder(x) + self.pos_embed
            x_tokens = self._expand_width_slots(x_tokens)
            if self.memory_tokens is not None:
                mem = self.memory_tokens.expand(x_tokens.shape[0], -1, -1)
                x_tokens = torch.cat([mem, x_tokens], dim=1)

        # Ablation A
        # t_emb = self.t_embedder(t)

        # Ablation B, C, D, E
        if self.do_recursion and self.recur_embed_mode == "current":
            # Current continuous mode: t, continuous k, and dk are fused in the timestep embedder.
            t_emb = self.t_embedder(t, k, dk)
            tk_emb = None
        else:
            t_emb = self.t_embedder(t)
            tk_emb = self._discrete_recur_timestep_embedding(t, recur_step_index) if self.do_recursion else None

        y_emb = self.y_embedder(y, self.training, force_drop_ids=force_drop_ids)  # (N, D)
        c_t = t_emb + y_emb
        c_tk = c_t if tk_emb is None else tk_emb + y_emb
        if self.recur_embed_mode in {"current", "discrete_all"}:
            c = c_tk
        else:
            c = c_t
        base_batch_size = c.shape[0]
        if x is not None:
            x_tokens, block_c = self._expand_channel_state_slots(x_tokens, c)
        else:
            block_c = self._expand_channel_condition(c)
        block_c_t = self._expand_channel_condition(c_t)
        block_c_tk = self._expand_channel_condition(c_tk)
        block_t = self._expand_channel_vector(t, block_c)
        block_dk = self._expand_channel_vector(dk, block_c)
        if hidden_state is None and self._recur_memory_enabled():
            self._reset_recur_memory_cache()
        if hidden_state is None and self._recur_softmax_memory_enabled():
            self._reset_recur_softmax_memory_cache()

        self._last_recur_alpha_stats = None
        alpha = None
        should_compute_alpha = (
            self.do_recursion
            and (
                track_recur_alpha
                or (hidden_state is not None and self.hidden_state_recursion)
            )
        )
        if should_compute_alpha:
            if self.recur_embed_mode in {"discrete_recur", "discrete_all"}:
                gate_c = block_c_tk
            elif self.recur_embed_mode == "discrete_attn":
                gate_c = block_c_t
            else:
                gate_c = block_c
            alpha = torch.sigmoid(self.recur_step_gate(gate_c)).unsqueeze(1)  # (N,1,1)
            if track_recur_alpha:
                with torch.no_grad():
                    alpha_for_stats = alpha.detach()
                    if torch.is_tensor(block_dk):
                        dk_for_stats = block_dk.to(
                            device=alpha_for_stats.device,
                            dtype=alpha_for_stats.dtype,
                        )
                        if dk_for_stats.ndim == 0:
                            dk_for_stats = dk_for_stats.view(1, 1, 1)
                        else:
                            dk_for_stats = dk_for_stats.reshape(-1, 1, 1)
                    else:
                        dk_for_stats = alpha_for_stats.new_tensor(float(dk))
                    effective_alpha = dk_for_stats * alpha_for_stats
                    self._last_recur_alpha_stats = {
                        "alpha_mean": alpha_for_stats.mean().item(),
                        "alpha_std": alpha_for_stats.std(unbiased=False).item(),
                        "alpha_min": alpha_for_stats.min().item(),
                        "alpha_max": alpha_for_stats.max().item(),
                        "effective_alpha_mean": effective_alpha.mean().item(),
                        "effective_alpha_std": effective_alpha.std(unbiased=False).item(),
                        "effective_alpha_min": effective_alpha.min().item(),
                        "effective_alpha_max": effective_alpha.max().item(),
                        "alpha_used": bool(hidden_state is not None and self.hidden_state_recursion),
                    }

        if hidden_state is None or (not self.hidden_state_recursion):
            if hidden_state is None:
                if x is None:
                    raise ValueError("DiT.forward requires x or hidden_state.")
                x = x_tokens
                normal_blocks = self.blocks[:e]
                normal_start = 0
            else:
                x = hidden_state
                normal_blocks = self.blocks[s:e]
                normal_start = s
            for layer_index, block in enumerate(normal_blocks, start=normal_start):
                before = x
                if self._recur_softmax_memory_enabled():
                    x, new_softmax_memory_cache = block.forward_with_softmax_memory_stack(
                        x,
                        block_c,
                        self._recur_softmax_memory_cache[layer_index],
                        feat_rope=self.feat_rope,
                        recur_block_mode="full",
                    )
                else:
                    x = block(x, block_c, feat_rope=self.feat_rope)
                    new_softmax_memory_cache = None
                x = self._mix_channel_state_slots(x, base_batch_size, layer_index, recur_step_index)
                self._update_recur_softmax_memory(layer_index, new_softmax_memory_cache, should_write=not last_recur)
                self._write_recur_memory(block, layer_index, x, block_c, should_write=not last_recur)
                if track_layer_drift:
                    self._last_layer_drift_stats.append(
                        self._layer_drift_record(before, x, layer_index, "base")
                    )
                if self.do_analysis:
                    layer_history.append(x.detach().cpu())
        else:
            h = hidden_state
            # persistent recurrent state
            ## ------- Ablation A, B : Naive Weight Sharing ---------------
            # x = h  # Direct pass-through, no adaLN or gating

            # ------- Ablation C : Step-Conditioned adaLN (ACTIVE) ---------------
            # # 1. Normalize the persistent state
            # h_norm = self.norm_recur(h)
            # # 2. Generate shift and scale parameters from the step-aware conditioning vector (c)
            # shift, scale = self.recur_modulation(c).chunk(2, dim=1)
            # # 3. Apply the modulation (Overwrite method)
            # x = modulate(h_norm, shift, scale)

            # for block in self.blocks[s:e]:
            #     x = block(x, c)
            #     if self.do_analysis:
            #         layer_history.append(x.detach().cpu())

            # ------- Ablation D, E : Pure Gated Residual (ACTIVE) ---------------
            if self.recur_embed_mode in {"discrete_recur", "discrete_all"}:
                recur_c = block_c_tk
                recur_attn_c = block_c_tk
                recur_mlp_c = block_c_tk
            elif self.recur_embed_mode == "discrete_attn":
                recur_c = block_c_t
                recur_attn_c = block_c_tk
                recur_mlp_c = block_c_t
            else:
                recur_c = block_c
                recur_attn_c = block_c
                recur_mlp_c = block_c

            h_norm = self.norm_recur(h)
            shift, scale = self.recur_modulation(recur_c).chunk(2, dim=1)
            delta = modulate(h_norm, shift, scale)
            recur_attn_window_size = 0
            if (
                self.recur_attn_window_size > 0
                and recur_step_index is not None
                and recur_step_index >= self.recur_attn_start_step
            ):
                recur_attn_window_size = self.recur_attn_window_size
            num_recur_blocks = max(e - s, 1)
            late_window_start = s + (num_recur_blocks // 2)
            ffn_inner_conditions = self._build_ffn_inner_conditions(recur_mlp_c, block_t)
            for layer_index, block in enumerate(self.blocks[s:e], start=s):
                before = delta
                new_softmax_memory_cache = None
                layer_attn_window_size = recur_attn_window_size
                local_layer_index = layer_index - s
                if self.recur_attn_mode == "alternate" and local_layer_index % 2 == 0:
                    layer_attn_window_size = 0
                elif self.recur_attn_mode == "late" and layer_index < late_window_start:
                    layer_attn_window_size = 0
                if self.recur_softmax_memory_mode == "kv_stack":
                    delta, new_softmax_memory_cache = block.forward_with_softmax_memory_stack(
                        delta,
                        recur_attn_c,
                        self._recur_softmax_memory_cache[layer_index],
                        feat_rope=self.feat_rope,
                        attn_window_size=layer_attn_window_size,
                        ffn_inner_conditions=ffn_inner_conditions,
                        recur_block_mode=self.recur_block_mode,
                        mlp_c=recur_mlp_c,
                    )
                    new_memory_cache = None
                elif self.recur_memory_mode in {"linear_overlay", "linear_gated_overlay"}:
                    delta, new_memory_cache = block.forward_with_linear_memory_overlay(
                        delta,
                        recur_attn_c,
                        self._recur_memory_cache[layer_index],
                        feat_rope=self.feat_rope,
                        attn_window_size=layer_attn_window_size,
                        ffn_inner_conditions=ffn_inner_conditions,
                        recur_block_mode=self.recur_block_mode,
                        mlp_c=recur_mlp_c,
                    )
                elif self._recur_memory_enabled():
                    delta, new_memory_cache = block.forward_with_linear_memory(
                        delta,
                        recur_attn_c,
                        self._recur_memory_cache[layer_index],
                        ffn_inner_conditions=ffn_inner_conditions,
                        recur_block_mode=self.recur_block_mode,
                        mlp_c=recur_mlp_c,
                    )
                else:
                    delta = block(
                        delta,
                        recur_attn_c,
                        feat_rope=self.feat_rope,
                        attn_window_size=layer_attn_window_size,
                        ffn_inner_conditions=ffn_inner_conditions,
                        recur_block_mode=self.recur_block_mode,
                        mlp_c=recur_mlp_c,
                        recur_step_index=recur_step_index,
                    )
                    new_memory_cache = None
                    new_softmax_memory_cache = None
                delta = self._mix_channel_state_slots(delta, base_batch_size, layer_index, recur_step_index)
                self._update_recur_softmax_memory(layer_index, new_softmax_memory_cache, should_write=not last_recur)
                self._update_recur_memory(layer_index, new_memory_cache, should_write=not last_recur)
                if track_layer_drift:
                    self._last_layer_drift_stats.append(
                        self._layer_drift_record(before, delta, layer_index, "recur_delta")
                    )
                if self.do_analysis:
                    layer_history.append(delta.detach().cpu())
            delta = self.recur_delta_proj(delta, recur_c)
            if alpha is None:
                alpha = torch.sigmoid(self.recur_step_gate(recur_c)).unsqueeze(1)  # (N,1,1)
            # controlled residual write

            # Ablation D: disretized k
            x = h + alpha * delta

            # Ablation E: continuous k / EULER INTEGRATION STEP: Use dk!
            # if torch.is_tensor(dk):
            #     dk_for_update = dk.to(device=alpha.device, dtype=alpha.dtype)
            #     if dk_for_update.ndim == 0:
            #         dk_for_update = dk_for_update.view(1, 1, 1)
            #     else:
            #         dk_for_update = dk_for_update.reshape(-1, 1, 1)
            # else:
            #     dk_for_update = float(dk)
            # x = h + (dk_for_update * alpha) * delta

        raw_hidden = x
        
        if last_recur:
            for layer_index, block in enumerate(self.blocks[e:], start=e):
                before = x
                x = block(x, block_c, feat_rope=self.feat_rope)
                x = self._mix_channel_state_slots(x, base_batch_size, layer_index, recur_step_index)
                if track_layer_drift:
                    self._last_layer_drift_stats.append(
                        self._layer_drift_record(before, x, layer_index, "tail")
                    )
            if self.do_analysis:
                layer_history.append(x.detach().cpu())
            x = self._merge_channel_state_slots(x, base_batch_size)
            if self.num_memory_tokens > 0:
                x = x[:, self.num_memory_tokens:]
            x = self._merge_width_slots(x)
            if final_sample_start is not None:
                x, c = x[final_sample_start:], c[final_sample_start:]
            x = self.final_layer(x, c)
            x = self.unpatchify(x)
        else:
            # Return dummy pixels or None to skip the heavy math
            x = None
        if last_recur and self._recur_memory_enabled():
            self._clear_recur_memory_cache()
        if last_recur and self._recur_softmax_memory_enabled():
            self._clear_recur_softmax_memory_cache()

        if self.do_analysis == False:
            return x, raw_hidden
        return x, layer_history


    def forward_with_cfg(self, x, t, y, cfg_scale, k=None, hidden_state=None, **kwargs):
        """
        Forward pass of DiT, but also batches the unconditional forward pass for classifier-free guidance.
        """
        # https://github.com/openai/glide-text2im/blob/main/notebooks/text2im.ipynb
        if x is None:
            combined = None
        else:
            half = x[: len(x) // 2]
            combined = torch.cat([half, half], dim=0)

        model_out, new_hidden = self.forward(
            combined, t, y,
            k=k,
            hidden_state=hidden_state,
            **kwargs
        )

        if model_out is None:
            return None, new_hidden

        # For exact reproducibility reasons, we apply classifier-free guidance on only
        # three channels by default. The standard approach to cfg applies it to all channels.
        # This can be done by uncommenting the following line and commenting-out the line following that.
        eps, rest = model_out[:, :self.in_channels], model_out[:, self.in_channels:]
        # eps, rest = model_out[:, :3], model_out[:, 3:]
        cond_eps, uncond_eps = torch.split(eps, len(eps) // 2, dim=0)
        half_eps = uncond_eps + cfg_scale * (cond_eps - uncond_eps)
        eps = torch.cat([half_eps, half_eps], dim=0)
        return torch.cat([eps, rest], dim=1), new_hidden

#################################################################################
#                   Sine/Cosine Positional Embedding Functions                  #
#################################################################################
# https://github.com/facebookresearch/mae/blob/main/util/pos_embed.py

def get_2d_sincos_pos_embed(embed_dim, grid_size, cls_token=False, extra_tokens=0):
    """
    grid_size: int of the grid height and width
    return:
    pos_embed: [grid_size*grid_size, embed_dim] or [1+grid_size*grid_size, embed_dim] (w/ or w/o cls_token)
    """
    grid_h = np.arange(grid_size, dtype=np.float32)
    grid_w = np.arange(grid_size, dtype=np.float32)
    grid = np.meshgrid(grid_w, grid_h)  # here w goes first
    grid = np.stack(grid, axis=0)

    grid = grid.reshape([2, 1, grid_size, grid_size])
    pos_embed = get_2d_sincos_pos_embed_from_grid(embed_dim, grid)
    if cls_token and extra_tokens > 0:
        pos_embed = np.concatenate([np.zeros([extra_tokens, embed_dim]), pos_embed], axis=0)
    return pos_embed


def get_2d_sincos_pos_embed_from_grid(embed_dim, grid):
    assert embed_dim % 2 == 0

    # use half of dimensions to encode grid_h
    emb_h = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[0])  # (H*W, D/2)
    emb_w = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[1])  # (H*W, D/2)

    emb = np.concatenate([emb_h, emb_w], axis=1) # (H*W, D)
    return emb


def get_1d_sincos_pos_embed_from_grid(embed_dim, pos):
    """
    embed_dim: output dimension for each position
    pos: a list of positions to be encoded: size (M,)
    out: (M, D)
    """
    assert embed_dim % 2 == 0
    omega = np.arange(embed_dim // 2, dtype=np.float64)
    omega /= embed_dim / 2.
    omega = 1. / 10000**omega  # (D/2,)

    pos = pos.reshape(-1)  # (M,)
    out = np.einsum('m,d->md', pos, omega)  # (M, D/2), outer product

    emb_sin = np.sin(out) # (M, D/2)
    emb_cos = np.cos(out) # (M, D/2)

    emb = np.concatenate([emb_sin, emb_cos], axis=1)  # (M, D)
    return emb


#################################################################################
#                                   DiT Configs                                  #
#################################################################################

def DiT_XL_2(**kwargs):
    return DiT(depth=28, hidden_size=1152, patch_size=2, num_heads=16, **kwargs)

def DiT_R7_2(**kwargs):
    return DiT(depth=7, hidden_size=1152, patch_size=2, num_heads=16, **kwargs)

def DiT_XL_4(**kwargs):
    return DiT(depth=28, hidden_size=1152, patch_size=4, num_heads=16, **kwargs)

def DiT_XL_8(**kwargs):
    return DiT(depth=28, hidden_size=1152, patch_size=8, num_heads=16, **kwargs)

def DiT_L_2(**kwargs):
    return DiT(depth=24, hidden_size=1024, patch_size=2, num_heads=16, **kwargs)

def DiT_L_4(**kwargs):
    return DiT(depth=24, hidden_size=1024, patch_size=4, num_heads=16, **kwargs)

def DiT_L_8(**kwargs):
    return DiT(depth=24, hidden_size=1024, patch_size=8, num_heads=16, **kwargs)

def DiT_B_2(**kwargs):
    return DiT(depth=12, hidden_size=768, patch_size=2, num_heads=12, **kwargs)

def DiT_B_4(**kwargs):
    return DiT(depth=12, hidden_size=768, patch_size=4, num_heads=12, **kwargs)

def DiT_B_8(**kwargs):
    return DiT(depth=12, hidden_size=768, patch_size=8, num_heads=12, **kwargs)

def DiT_S_2(**kwargs):
    return DiT(depth=12, hidden_size=384, patch_size=2, num_heads=6, **kwargs)

def DiT_S_4(**kwargs):
    return DiT(depth=12, hidden_size=384, patch_size=4, num_heads=6, **kwargs)

def DiT_S_8(**kwargs):
    return DiT(depth=12, hidden_size=384, patch_size=8, num_heads=6, **kwargs)

def DiT_SS_384_2(**kwargs):
    return DiT(depth=6, hidden_size=384, patch_size=2, num_heads=6, **kwargs)

def DiT_SS_768_2(**kwargs):
    return DiT(depth=6, hidden_size=768, patch_size=2, num_heads=12, **kwargs)

def DiT_SL_2(**kwargs):
    return DiT(depth=24, hidden_size=384, patch_size=2, num_heads=6, **kwargs)

def DiT_SS_4(**kwargs):
    return DiT(depth=6, hidden_size=384, patch_size=4, num_heads=6, **kwargs)

def DiT_SS_8(**kwargs):
    return DiT(depth=6, hidden_size=384, patch_size=8, num_heads=6, **kwargs)

def DiT_SSS_2(**kwargs):
    return DiT(depth=3, hidden_size=384, patch_size=2, num_heads=6, **kwargs)

def DiT_SSS_768_2(**kwargs):
    return DiT(depth=3, hidden_size=768, patch_size=2, num_heads=12, **kwargs)

def DiT_SSS_1152_2(**kwargs):
    return DiT(depth=3, hidden_size=1152, patch_size=2, num_heads=16, **kwargs)

def DiT_SSS_1792_2(**kwargs):
    return DiT(depth=3, hidden_size=1792, patch_size=2, num_heads=28, **kwargs)

DiT_models = {
    'DiT-R7/2': DiT_R7_2,
    'DiT-XL/2': DiT_XL_2,  'DiT-XL/4': DiT_XL_4,  'DiT-XL/8': DiT_XL_8,
    'DiT-L/2':  DiT_L_2,   'DiT-L/4':  DiT_L_4,   'DiT-L/8':  DiT_L_8,
    'DiT-B/2':  DiT_B_2,   'DiT-B/4':  DiT_B_4,   'DiT-B/8':  DiT_B_8,
    'DiT-S/2':  DiT_S_2,   'DiT-S/4':  DiT_S_4,   'DiT-S/8':  DiT_S_8,
    'DiT-SS/384/2': DiT_SS_384_2,  'DiT-SS/4': DiT_SS_4,  'DiT-SS/8': DiT_SS_8,
    'DiT-SL/2': DiT_SL_2,  'DiT-SS/768/2': DiT_SS_768_2, 'DiT-SSS/2': DiT_SSS_2,
    'DiT-SSS/768/2': DiT_SSS_768_2, 'DiT-SSS/1152/2': DiT_SSS_1152_2,
    'DiT-SSS/1792/2': DiT_SSS_1792_2,
}
