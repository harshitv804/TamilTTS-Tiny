import torch
import torch.nn.functional as F
from torch import nn

from config import Config

from .liger_ops import RMSNorm
from .rope import apply_rope


def _merge_causal_mask(
    attn_mask: torch.Tensor | None,
    q_len: int,
    k_len: int,
    offset: int,
    device: torch.device,
) -> torch.Tensor:
    q_idx = offset + torch.arange(q_len, device=device)[:, None]
    k_idx = torch.arange(k_len, device=device)[None, :]
    causal = q_idx >= k_idx

    if attn_mask is None:
        return causal[None, None, :, :]

    if attn_mask.dtype == torch.bool:
        merged = attn_mask & causal
        if offset == 0 and q_len == k_len:
            merged.diagonal(dim1=-2, dim2=-1).fill_(True)
    else:
        merged = attn_mask.masked_fill(~causal, float("-inf"))
        if offset == 0 and q_len == k_len:
            merged.diagonal(dim1=-2, dim2=-1).fill_(0.0)

    return merged


class GatedMultiHeadAttention(nn.Module):
    """Standard MHA + SDPA + QK-Norm + RoPE + optional elementwise sigmoid output gate."""

    def __init__(
        self,
        cfg: Config,
        dim: int | None = None,
        n_heads: int | None = None,
        gated: bool = True,
    ):
        super().__init__()

        model_dim = cfg.dim if dim is None else dim
        self.n_heads = cfg.n_heads if n_heads is None else n_heads
        assert model_dim % self.n_heads == 0, "dim must be divisible by n_heads"
        self.head_dim = model_dim // self.n_heads
        self.dropout = cfg.dropout
        self.gated = gated

        q_dim = self.n_heads * self.head_dim

        self.q_proj = nn.Linear(model_dim, q_dim, bias=False)
        self.k_proj = nn.Linear(model_dim, q_dim, bias=False)
        self.v_proj = nn.Linear(model_dim, q_dim, bias=False)

        # Elementwise output gate per query head/channel.
        self.gate_proj = nn.Linear(model_dim, q_dim, bias=False) if gated else None
        self.o_proj = nn.Linear(q_dim, model_dim, bias=False)

        self.q_norm = RMSNorm(self.head_dim, eps=cfg.norm_eps) if cfg.qk_norm else None
        self.k_norm = RMSNorm(self.head_dim, eps=cfg.norm_eps) if cfg.qk_norm else None

    def forward(
        self,
        x: torch.Tensor,
        context: torch.Tensor | None = None,
        rope: tuple[torch.Tensor, torch.Tensor] | None = None,
        attn_mask: torch.Tensor | None = None,
        is_causal: bool = False,
        past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        use_cache: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        B, T, _ = x.shape

        q = self.q_proj(x).view(B, T, self.n_heads, self.head_dim)
        if self.q_norm is not None:
            q = self.q_norm(q)
        q = q.transpose(1, 2)  # (B, H, T, D)

        if context is not None and past_kv is not None:
            k, v = past_kv
        else:
            kv_input = x if context is None else context
            S = kv_input.shape[1]

            k = self.k_proj(kv_input).view(B, S, self.n_heads, self.head_dim)
            v = self.v_proj(kv_input).view(B, S, self.n_heads, self.head_dim)
            if self.k_norm is not None:
                k = self.k_norm(k)

            k = k.transpose(1, 2)
            v = v.transpose(1, 2)

            if rope is not None:
                cos, sin = rope
                q = apply_rope(q, cos, sin)
                k = apply_rope(k, cos, sin)

            if context is None and past_kv is not None:
                past_k, past_v = past_kv
                k = torch.cat([past_k, k], dim=2)
                v = torch.cat([past_v, v], dim=2)

        k_len = k.shape[2]
        if is_causal:
            if past_kv is not None and T == 1 and attn_mask is None:
                is_causal = False
            elif attn_mask is not None or past_kv is not None:
                offset = k_len - T if context is None else 0
                attn_mask = _merge_causal_mask(
                    attn_mask, q_len=T, k_len=k_len, offset=offset, device=x.device
                )
                is_causal = False

        attn_out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=is_causal,
        )

        # Elementwise sigmoid gate (when enabled)
        attn_out = attn_out.transpose(1, 2).reshape(B, T, -1)
        if self.gate_proj is not None:
            attn_out = attn_out * torch.sigmoid(self.gate_proj(x))
        out = self.o_proj(attn_out)

        if use_cache:
            return out, (k, v)
        return out
