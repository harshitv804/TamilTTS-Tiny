from __future__ import annotations

import torch
from torch import nn

try:
    from liger_kernel.functional import swiglu as liger_swiglu
    from liger_kernel.transformers import LigerRMSNorm
    from liger_kernel.transformers.functional import liger_rms_norm

    HAS_LIGER = True
except ImportError:  # pragma: no cover - liger is optional
    liger_swiglu = None
    LigerRMSNorm = None
    liger_rms_norm = None
    HAS_LIGER = False


def use_liger(target: torch.Tensor | torch.device | str | None = None) -> bool:
    """Liger's kernels are Triton and CUDA-only."""
    if not HAS_LIGER:
        return False

    if target is None:
        return torch.cuda.is_available()

    if isinstance(target, torch.Tensor):
        return target.is_cuda

    return torch.device(target).type == "cuda"


class RMSNorm(nn.RMSNorm):
    """RMSNorm dispatching to Liger's Triton kernel on CUDA and PyTorch on CPU."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if use_liger(x) and liger_rms_norm is not None:
            eps = 1e-6 if self.eps is None else self.eps
            return liger_rms_norm(x, self.weight, eps)
        return super().forward(x)


__all__ = [
    "HAS_LIGER",
    "LigerRMSNorm",
    "RMSNorm",
    "liger_rms_norm",
    "liger_swiglu",
    "use_liger",
]
