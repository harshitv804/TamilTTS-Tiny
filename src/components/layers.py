from torch import nn

from config import Config

from .attention import GatedMultiHeadAttention
from .ffn import SwiGLU
from .liger_ops import RMSNorm
from .short_conv import DepthwisePointwiseConv


class EncoderLayer(nn.Module):
    """Pre-norm non-causal conv + bidirectional gated self-attention + SwiGLU FFN."""

    def __init__(self, cfg: Config):
        super().__init__()
        self.conv_norm = RMSNorm(cfg.dim, eps=cfg.norm_eps)
        self.conv = DepthwisePointwiseConv(cfg.dim, kernel=cfg.conv_kernel, causal=False)
        self.attn_norm = RMSNorm(cfg.dim, eps=cfg.norm_eps)
        self.attn = GatedMultiHeadAttention(cfg)
        self.mlp_norm = RMSNorm(cfg.dim, eps=cfg.norm_eps)
        self.mlp = SwiGLU(cfg)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x, rope, attn_mask=None, conv_mask=None):
        residual = x
        h = self.conv_norm(x)
        h = self.conv(h, attn_mask=conv_mask)
        x = residual + self.drop(h)

        residual = x
        h = self.attn_norm(x)
        h = self.attn(h, rope=rope, attn_mask=attn_mask)
        x = residual + self.drop(h)

        residual = x
        h = self.mlp_norm(x)
        h = self.mlp(h)
        x = residual + self.drop(h)

        return x


class DecoderLayer(nn.Module):
    """Pre-norm causal gated self-attn + cross-attn + causal conv + SwiGLU FFN."""

    def __init__(self, cfg: Config):
        super().__init__()
        self.self_norm = RMSNorm(cfg.dim, eps=cfg.norm_eps)
        self.self_attn = GatedMultiHeadAttention(cfg)
        self.cross_norm = RMSNorm(cfg.dim, eps=cfg.norm_eps)
        self.cross_attn = GatedMultiHeadAttention(cfg)
        self.conv_norm = RMSNorm(cfg.dim, eps=cfg.norm_eps)
        self.conv = DepthwisePointwiseConv(cfg.dim, kernel=cfg.conv_kernel, causal=True)
        self.mlp_norm = RMSNorm(cfg.dim, eps=cfg.norm_eps)
        self.mlp = SwiGLU(cfg)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(
        self,
        x,
        memory,
        rope,
        cross_mask=None,
        tgt_mask=None,
        conv_mask=None,
        cache=None,
        use_cache: bool = False,
    ):
        self_kv, cross_kv, conv_state = cache if cache is not None else (None, None, None)

        # 1) Causal self-attention (RoPE on q/k)
        residual = x
        h = self.self_norm(x)
        self_out = self.self_attn(
            h,
            rope=rope,
            attn_mask=tgt_mask,
            is_causal=True,
            past_kv=self_kv,
            use_cache=use_cache,
        )
        if use_cache:
            h, new_self_kv = self_out
        else:
            h, new_self_kv = self_out, None
        x = residual + self.drop(h)

        # 2) Cross-attention to encoder text memory (no RoPE across modalities)
        residual = x
        h = self.cross_norm(x)
        cross_out = self.cross_attn(
            h,
            context=memory,
            attn_mask=cross_mask,
            past_kv=cross_kv,
            use_cache=use_cache,
        )
        if use_cache:
            h, new_cross_kv = cross_out
        else:
            h, new_cross_kv = cross_out, None
        x = residual + self.drop(h)

        # 3) Causal depthwise conv for local acoustic context
        residual = x
        h = self.conv_norm(x)
        conv_out = self.conv(
            h,
            attn_mask=conv_mask,
            conv_state=conv_state,
            use_cache=use_cache,
        )
        if use_cache:
            h, new_conv_state = conv_out
        else:
            h, new_conv_state = conv_out, None
        x = residual + self.drop(h)

        # 4) Feed-forward
        residual = x
        h = self.mlp_norm(x)
        h = self.mlp(h)
        x = residual + self.drop(h)

        if use_cache:
            return x, (new_self_kv, new_cross_kv, new_conv_state)
        return x
