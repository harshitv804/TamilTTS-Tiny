import torch
import torch.nn.functional as F
from torch import nn

from config import Config

from .liger_ops import liger_swiglu, use_liger


class SwiGLU(nn.Module):
    def __init__(
        self,
        cfg: Config,
        dim: int | None = None,
        ffn_dim: int | None = None,
    ):
        super().__init__()
        model_dim = cfg.dim if dim is None else dim
        hidden_dim = cfg.ffn_dim if ffn_dim is None else ffn_dim
        self.gate_proj = nn.Linear(model_dim, hidden_dim, bias=False)
        self.up_proj = nn.Linear(model_dim, hidden_dim, bias=False)
        self.down_proj = nn.Linear(hidden_dim, model_dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate = self.gate_proj(x)
        up = self.up_proj(x)

        if use_liger(gate):
            return self.down_proj(liger_swiglu(gate, up))

        return self.down_proj(F.silu(gate) * up)
