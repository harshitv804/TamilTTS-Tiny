from __future__ import annotations

import math

import torch
from torch import nn

from config import Config

from .attention import GatedMultiHeadAttention
from .ffn import SwiGLU
from .liger_ops import RMSNorm
from .short_conv import DepthwisePointwiseConv, ShortConv

DEFAULT_INIT_STD = 0.02


def init_module(module: nn.Module, std: float = DEFAULT_INIT_STD) -> None:
    """Default weight initialization for linear, embedding, conv, and norm layers."""
    if isinstance(module, nn.Linear):
        nn.init.normal_(module.weight, mean=0.0, std=std)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, nn.Embedding):
        nn.init.normal_(module.weight, mean=0.0, std=std)
        if module.padding_idx is not None:
            with torch.no_grad():
                module.weight[module.padding_idx].zero_()
    elif isinstance(module, nn.Conv1d):
        nn.init.normal_(module.weight, mean=0.0, std=std)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, RMSNorm):
        nn.init.ones_(module.weight)


def init_residual_projections(
    layers: nn.ModuleList,
    depth: int,
    branches: int,
    base_std: float = DEFAULT_INIT_STD,
) -> None:
    """Scale residual output projections by ``1 / sqrt(branches * depth)``."""
    if depth <= 0 or branches <= 0:
        return

    std = base_std / math.sqrt(branches * depth)
    for layer in layers:
        for module in layer.modules():
            if isinstance(module, GatedMultiHeadAttention):
                nn.init.normal_(module.o_proj.weight, mean=0.0, std=std)
            elif isinstance(module, SwiGLU):
                nn.init.normal_(module.down_proj.weight, mean=0.0, std=std)
            elif isinstance(module, ShortConv):
                nn.init.normal_(module.pointwise_proj.weight, mean=0.0, std=std)
            elif isinstance(module, DepthwisePointwiseConv):
                nn.init.normal_(module.pointwise_conv.weight, mean=0.0, std=std)


def init_weights(model: nn.Module, cfg: Config | None = None) -> None:
    """Initialize all model weights. Call once for a fresh training run."""
    cfg = cfg or getattr(model, "cfg", None)
    model.apply(init_module)

    encoder = getattr(model, "encoder", None)
    decoder = getattr(model, "decoder", None)

    if encoder is not None and hasattr(encoder, "layers"):
        depth = cfg.n_enc_layers if cfg is not None else len(encoder.layers)
        init_residual_projections(encoder.layers, depth=depth, branches=3)

    if decoder is not None and hasattr(decoder, "layers"):
        depth = cfg.n_dec_layers if cfg is not None else len(decoder.layers)
        # self-attn + cross-attn + conv + feed-forward
        init_residual_projections(decoder.layers, depth=depth, branches=4)

    if decoder is not None and getattr(decoder, "audio_head_vocab", None) is not None:
        nn.init.normal_(decoder.audio_head_vocab, mean=0.0, std=DEFAULT_INIT_STD)
