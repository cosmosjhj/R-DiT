import math
from typing import Callable, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.models.vision_transformer import Mlp

from models.swiglu_ffn import SwiGLUFFN, SwiGLUFFNFused


FFN_TYPES = (
    "mlp",
    "swiglu",
    "swiglu_aligned",
    "geglu",
    "dwconv_swiglu",
    "dwconv_geglu",
)

_FFN_TYPE_ALIASES = {
    "default": "mlp",
    "vanilla": "mlp",
    "gelu_mlp": "mlp",
    "timm_mlp": "mlp",
    "swiglu_fused": "swiglu_aligned",
    "aligned_swiglu": "swiglu_aligned",
    "conv_swiglu": "dwconv_swiglu",
    "conv_geglu": "dwconv_geglu",
}


def normalize_ffn_type(ffn_type: Optional[str], use_swiglu: bool = False) -> str:
    if ffn_type is None:
        key = "mlp"
    else:
        key = str(ffn_type).strip().lower().replace("-", "_")
        if key == "":
            key = "mlp"
    key = _FFN_TYPE_ALIASES.get(key, key)
    if use_swiglu and key == "mlp":
        key = "swiglu"
    if key not in FFN_TYPES:
        raise ValueError(
            f"Unknown ffn_type '{ffn_type}'. Choose one of: {', '.join(FFN_TYPES)}."
        )
    return key


def validate_local_mixer_config(kernel_size: int, depth: int) -> None:
    if kernel_size <= 0:
        raise ValueError(f"ffn_local_kernel_size must be a positive integer, got {kernel_size}.")
    if depth <= 0:
        raise ValueError(f"ffn_local_mixer_depth must be >= 1, got {depth}.")


class GEGLUFFN(nn.Module):
    def __init__(
        self,
        in_features: int,
        hidden_features: Optional[int] = None,
        out_features: Optional[int] = None,
        bias: bool = True,
    ) -> None:
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.w12 = nn.Linear(in_features, 2 * hidden_features, bias=bias)
        self.w3 = nn.Linear(hidden_features, out_features, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x12 = self.w12(x)
        x1, x2 = x12.chunk(2, dim=-1)
        hidden = F.gelu(x1, approximate="tanh") * x2
        return self.w3(hidden)


class DepthwiseTokenConv(nn.Module):
    def __init__(self, hidden_features: int, kernel_size: int = 3, bias: bool = True) -> None:
        super().__init__()
        validate_local_mixer_config(kernel_size, depth=1)
        self.hidden_features = hidden_features
        self.kernel_size = kernel_size
        if kernel_size % 2 == 1:
            self.padding = kernel_size // 2
            self.pad = None
        else:
            total_pad = kernel_size - 1
            pad_before = total_pad // 2
            pad_after = total_pad - pad_before
            # Match "same" behavior for even kernels by putting the extra pixel
            # on the right/bottom so the spatial size is preserved.
            self.padding = 0
            self.pad = (pad_before, pad_after, pad_before, pad_after)
        self.weight = nn.Parameter(torch.zeros(hidden_features, kernel_size, kernel_size))
        if bias:
            self.bias = nn.Parameter(torch.zeros(hidden_features))
        else:
            self.register_parameter("bias", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weight = self.weight.unsqueeze(1).contiguous()
        if self.pad is not None:
            x = F.pad(x, self.pad)
        return F.conv2d(x, weight, bias=self.bias, padding=self.padding, groups=self.hidden_features)


class DepthwiseTokenMixer(nn.Module):
    def __init__(
        self,
        hidden_features: int,
        kernel_size: int = 3,
        depth: int = 1,
        bias: bool = True,
    ) -> None:
        super().__init__()
        validate_local_mixer_config(kernel_size, depth)
        self.hidden_features = hidden_features
        self.kernel_size = kernel_size
        self.depth = depth
        self.layers = nn.ModuleList(
            [DepthwiseTokenConv(hidden_features, kernel_size=kernel_size, bias=bias) for _ in range(depth)]
        )

    def _load_from_state_dict(
        self,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ):
        if self.depth == 1:
            current_weight_key = prefix + "layers.0.weight"
            current_bias_key = prefix + "layers.0.bias"
            for legacy_weight_key in (prefix + "weight", prefix + "dwconv.weight"):
                if legacy_weight_key in state_dict and current_weight_key not in state_dict:
                    tensor = state_dict.pop(legacy_weight_key)
                    if tensor.ndim == 4 and tensor.shape[1] == 1:
                        tensor = tensor.squeeze(1)
                    state_dict[current_weight_key] = tensor
                    break
            for legacy_bias_key in (prefix + "bias", prefix + "dwconv.bias"):
                if legacy_bias_key in state_dict and current_bias_key not in state_dict:
                    state_dict[current_bias_key] = state_dict.pop(legacy_bias_key)
                    break
        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, tokens, channels = x.shape
        side = math.isqrt(tokens)
        if side * side != tokens:
            return x
        if channels != self.hidden_features:
            raise ValueError(
                f"DepthwiseTokenMixer expected {self.hidden_features} channels, got {channels}."
            )
        x = x.transpose(1, 2).reshape(batch, channels, side, side)
        last_index = len(self.layers) - 1
        for index, layer in enumerate(self.layers):
            x = layer(x)
            if index < last_index:
                x = F.silu(x)
        return x.flatten(2).transpose(1, 2)


class GatedFFN(nn.Module):
    def __init__(
        self,
        in_features: int,
        hidden_features: Optional[int] = None,
        out_features: Optional[int] = None,
        gate_activation: Callable[[torch.Tensor], torch.Tensor] = F.silu,
        token_mixer: Optional[nn.Module] = None,
        bias: bool = True,
    ) -> None:
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.w12 = nn.Linear(in_features, 2 * hidden_features, bias=bias)
        self.w3 = nn.Linear(hidden_features, out_features, bias=bias)
        self.gate_activation = gate_activation
        self.token_mixer = token_mixer

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x12 = self.w12(x)
        x1, x2 = x12.chunk(2, dim=-1)
        hidden = self.gate_activation(x1) * x2
        if self.token_mixer is not None:
            hidden = hidden + self.token_mixer(hidden)
        return self.w3(hidden)


def build_ffn(
    ffn_type: str,
    in_features: int,
    hidden_features: int,
    out_features: Optional[int] = None,
    drop: float = 0.0,
    bias: bool = True,
    local_kernel_size: int = 3,
    local_mixer_depth: int = 1,
) -> nn.Module:
    resolved = normalize_ffn_type(ffn_type)
    out_features = out_features or in_features
    gated_hidden = int((2 * hidden_features) / 3)

    if resolved == "mlp":
        approx_gelu = lambda: nn.GELU(approximate="tanh")
        return Mlp(
            in_features=in_features,
            hidden_features=hidden_features,
            out_features=out_features,
            act_layer=approx_gelu,
            drop=drop,
        )

    if resolved == "swiglu":
        return SwiGLUFFN(
            in_features=in_features,
            hidden_features=gated_hidden,
            out_features=out_features,
            drop=drop,
            bias=bias,
        )

    if resolved == "swiglu_aligned":
        return SwiGLUFFNFused(
            in_features=in_features,
            hidden_features=hidden_features,
            out_features=out_features,
            drop=drop,
            bias=bias,
        )

    if resolved == "geglu":
        return GEGLUFFN(
            in_features=in_features,
            hidden_features=gated_hidden,
            out_features=out_features,
            bias=bias,
        )

    if resolved == "dwconv_swiglu":
        return GatedFFN(
            in_features=in_features,
            hidden_features=gated_hidden,
            out_features=out_features,
            gate_activation=F.silu,
            token_mixer=DepthwiseTokenMixer(
                gated_hidden,
                kernel_size=local_kernel_size,
                depth=local_mixer_depth,
            ),
            bias=bias,
        )

    if resolved == "dwconv_geglu":
        return GatedFFN(
            in_features=in_features,
            hidden_features=gated_hidden,
            out_features=out_features,
            gate_activation=lambda x: F.gelu(x, approximate="tanh"),
            token_mixer=DepthwiseTokenMixer(
                gated_hidden,
                kernel_size=local_kernel_size,
                depth=local_mixer_depth,
            ),
            bias=bias,
        )

    raise AssertionError(f"Unhandled ffn_type '{resolved}'.")
