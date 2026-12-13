"""Global prosody conditioning for expressive TTS.

``speed`` / ``pitch_shift`` / ``pitch_range`` are utterance-level continuous
controls.  Each scalar is expanded with Fourier features and projected to the
model width, then broadcast over time and added to the encoder text tokens and
decoder audio tokens.
"""

from __future__ import annotations

import math

import torch
from torch import nn

from config import Config


class ProsodyConditioner(nn.Module):
    """Embed three normalized prosody scalars into a ``[B, dim]`` vector."""

    def __init__(self, cfg: Config):
        super().__init__()
        self.n_bins = max(1, int(cfg.cond_fourier_bins))
        self.dim = cfg.dim
        feat_dim = 3 * (2 * self.n_bins + 1)
        self.net = nn.Sequential(
            nn.Linear(feat_dim, cfg.cond_hidden_dim, bias=True),
            nn.SiLU(),
            nn.Linear(cfg.cond_hidden_dim, cfg.dim, bias=True),
        )

    def _fourier(self, x: torch.Tensor) -> torch.Tensor:
        freqs = torch.arange(self.n_bins, device=x.device, dtype=x.dtype)
        freqs = (2.0**freqs) * math.pi
        args = x[:, None] * freqs[None, :]
        return torch.cat([x[:, None], torch.sin(args), torch.cos(args)], dim=-1)

    @staticmethod
    def _as_batch(value, batch_size: int, device, dtype) -> torch.Tensor:
        if value is None:
            return torch.zeros(batch_size, device=device, dtype=dtype)
        if not isinstance(value, torch.Tensor):
            value = torch.as_tensor(value, device=device, dtype=dtype)
        value = value.to(device=device, dtype=dtype).reshape(-1)
        if value.numel() == 1:
            value = value.expand(batch_size)
        if value.numel() != batch_size:
            raise ValueError(
                f"prosody control has {value.numel()} values for batch {batch_size}"
            )
        return value

    def forward(
        self,
        speed: torch.Tensor | float | None = None,
        pitch_shift: torch.Tensor | float | None = None,
        pitch_range: torch.Tensor | float | None = None,
        *,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor | None:
        if speed is None and pitch_shift is None and pitch_range is None:
            return None

        s = self._as_batch(speed, batch_size, device, dtype)
        p = self._as_batch(pitch_shift, batch_size, device, dtype)
        r = self._as_batch(pitch_range, batch_size, device, dtype)

        feats = torch.cat(
            [self._fourier(s), self._fourier(p), self._fourier(r)], dim=-1
        )
        return self.net(feats)
