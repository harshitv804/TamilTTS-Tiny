import torch
import torch.nn.functional as F
from torch import nn


class ShortConv(nn.Module):
    """Depthwise 1D convolution stem for local phonetic/acoustic context."""

    def __init__(self, dim: int, kernel: int = 7, causal: bool = False):
        super().__init__()
        assert kernel % 2 == 1, "Kernel size must be odd for centered padding."
        self.kernel = kernel
        self.causal = causal

        self.depthwise_conv = nn.Conv1d(
            in_channels=dim,
            out_channels=dim,
            kernel_size=kernel,
            padding=0 if causal else kernel // 2,
            groups=dim,
            bias=False,
        )
        self.pointwise_proj = nn.Linear(dim, dim, bias=False)

    def forward(self, x, attn_mask=None):
        if attn_mask is not None:
            token_mask = attn_mask.unsqueeze(-1)
            x = x * token_mask

        # Conv1d expects [B, D, T]. Causal mode left-pads only to prevent future leakage.
        x_t = x.transpose(1, 2)
        if self.causal:
            x_t = F.pad(x_t, (self.kernel - 1, 0))
        conv_features = self.depthwise_conv(x_t).transpose(1, 2)
        output = self.pointwise_proj(F.silu(conv_features))

        if attn_mask is not None:
            output = output * token_mask

        return output


class DepthwisePointwiseConv(nn.Module):
    """Causal or centered depthwise Conv1d -> SiLU -> pointwise Conv1d."""

    def __init__(self, dim: int, kernel: int = 7, causal: bool = True):
        super().__init__()
        assert kernel % 2 == 1, "Kernel size must be odd for centered padding."
        self.dim = dim
        self.kernel = kernel
        self.causal = causal

        self.depthwise_conv = nn.Conv1d(
            in_channels=dim,
            out_channels=dim,
            kernel_size=kernel,
            padding=0 if causal else kernel // 2,
            groups=dim,
            bias=False,
        )
        self.pointwise_conv = nn.Conv1d(
            in_channels=dim,
            out_channels=dim,
            kernel_size=1,
            bias=False,
        )

    def forward(
        self,
        x: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
        conv_state: torch.Tensor | None = None,
        use_cache: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor | None]:
        if attn_mask is not None:
            token_mask = attn_mask.unsqueeze(-1)
            x = x * token_mask

        # Conv1d expects [B, D, T]. Causal mode left-pads only to prevent future leakage.
        x_t = x.transpose(1, 2)
        next_state: torch.Tensor | None = None
        if self.causal:
            if conv_state is not None or use_cache:
                if conv_state is None:
                    conv_state = x_t.new_zeros(x_t.size(0), self.dim, self.kernel - 1)
                x_t = torch.cat([conv_state, x_t], dim=-1)
                if use_cache:
                    next_state = (
                        x_t[:, :, -(self.kernel - 1) :]
                        if self.kernel > 1
                        else x_t[:, :, :0]
                    )
            else:
                x_t = F.pad(x_t, (self.kernel - 1, 0))

        h = F.silu(self.depthwise_conv(x_t))
        output = self.pointwise_conv(h).transpose(1, 2)

        if attn_mask is not None:
            output = output * token_mask

        if use_cache:
            return output, next_state
        return output
