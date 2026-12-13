from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from config import Config


class AudioTokenPrenet(nn.Module):
    """Embeds multi-codebook discrete audio tokens in factorized space and projects to ``dim``."""

    def __init__(self, cfg: Config):
        super().__init__()
        self.n_codebooks = cfg.n_codebooks
        self.pad_id = cfg.audio_pad_id
        self.tok_embs = nn.ModuleList(
            nn.Embedding(
                cfg.audio_vocab_size,
                cfg.audio_emb_dim,
                padding_idx=cfg.audio_pad_id,
            )
            for _ in range(cfg.n_codebooks)
        )
        self.scale = 1.0 / math.sqrt(cfg.n_codebooks)
        self.drop = (
            nn.Dropout(cfg.prenet_dropout) if cfg.prenet_dropout > 0 else nn.Identity()
        )
        self.out_proj = nn.Linear(cfg.audio_emb_dim, cfg.dim, bias=False)

    def forward(
        self,
        audio_inputs: torch.Tensor,
        audio_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Embed `[B, K, T_seq]` token IDs into `[B, T_seq, dim]`."""
        if audio_inputs.dim() != 3 or audio_inputs.size(1) != self.n_codebooks:
            raise ValueError(
                f"expected audio_inputs of shape (B, {self.n_codebooks}, T), "
                f"got {tuple(audio_inputs.shape)}"
            )

        x = self.tok_embs[0](audio_inputs[:, 0])
        for k in range(1, self.n_codebooks):
            x = x + self.tok_embs[k](audio_inputs[:, k])
        x = self.out_proj(self.drop(x * self.scale))
        if audio_mask is not None:
            x = x * audio_mask.unsqueeze(-1)
        return x


def _find_vocoder_root(
    checkpoint_path: Path,
    indic_vocoder_dir: str | Path | None = None,
) -> Path:
    for parent in checkpoint_path.resolve().parents:
        if (parent / "vocoder" / "__init__.py").is_file():
            return parent
    if indic_vocoder_dir is not None:
        root = Path(indic_vocoder_dir)
        if (root / "vocoder" / "__init__.py").is_file():
            return root
    raise FileNotFoundError(
        f"Could not locate the `vocoder` package near {checkpoint_path} or {indic_vocoder_dir}"
    )


def load_codec(
    checkpoint_path: str | Path,
    config_path: str | Path | None = None,
    device: str | torch.device = "cpu",
    indic_vocoder_dir: str | Path | None = None,
) -> tuple[nn.Module, Any, int]:
    """Load a frozen trained `IndicVocoder` `AudioCodec` checkpoint."""
    ckpt_path = Path(checkpoint_path)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Codec checkpoint not found: {ckpt_path}")

    cfg_path = Path(config_path) if config_path else ckpt_path.parent / "config.json"
    if not cfg_path.exists():
        raise FileNotFoundError(
            f"Codec config not found: {cfg_path} (pass codec_config explicitly)"
        )

    vocoder_root = str(_find_vocoder_root(ckpt_path, indic_vocoder_dir))
    if vocoder_root not in sys.path:
        sys.path.insert(0, vocoder_root)

    from vocoder.config import (
        AudioConfig,
        CodecConfig,
        Config as VocoderFullConfig,
        DataConfig,
        TrainConfig,
    )
    from vocoder.model import AudioCodec

    raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    voc_cfg = VocoderFullConfig(
        model=CodecConfig(**raw["model"]),
        audio=AudioConfig(**raw["audio"]),
        data=DataConfig(**raw.get("data", {})),
        train=TrainConfig(**raw.get("train", {})),
    )

    state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = state.get("generator", state)
    if any(k.startswith("_orig_mod.") for k in sd):
        sd = {k.removeprefix("_orig_mod."): v for k, v in sd.items()}

    # bf16 weights are upcast to fp32 here: the frozen codec's decode path
    # computes in fp32 internally, so bf16 storage is a disk-size win only.
    codec = AudioCodec(voc_cfg.model)
    codec.load_state_dict(sd, strict=True)
    codec = codec.to(torch.device(device)).eval()
    for param in codec.parameters():
        param.requires_grad_(False)

    step = int(state.get("step", -1))
    return codec, voc_cfg, step


@torch.no_grad()
def encode_waveforms(
    codec: nn.Module,
    wav: torch.Tensor,
    frame_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Encode padded waveforms ``(B, 1, N)`` or ``(B, N)`` into RFSQ codes ``(B, K, T)``."""
    if wav.dim() == 2:
        wav = wav.unsqueeze(1)
    elif wav.dim() != 3:
        raise ValueError(f"expected (B, 1, N) or (B, N) waveform, got {tuple(wav.shape)}")

    device = next(codec.parameters()).device
    wav_dev = wav.to(device=device, dtype=torch.float32)
    mask_dev = frame_mask.to(device=device) if frame_mask is not None else None

    z = codec.encoder(wav_dev, token_mask=mask_dev)
    return codec.quantizer(z, token_mask=mask_dev).codes


@torch.no_grad()
def decode_audio_tokens(
    codec: nn.Module,
    codes: torch.Tensor,
    audio_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Decode discrete RFSQ codes ``(B, K, T)`` or ``(K, T)`` into waveform."""
    squeeze = codes.dim() == 2
    if squeeze:
        codes = codes.unsqueeze(0)
        if audio_mask is not None and audio_mask.dim() == 1:
            audio_mask = audio_mask.unsqueeze(0)

    device = next(codec.parameters()).device
    codes_dev = codes.to(device=device, dtype=torch.long).clamp(
        0, codec.codebook_size - 1
    )
    mask_dev = audio_mask.to(device=device) if audio_mask is not None else None

    z_q = codec.quantizer.decode_codes(codes_dev)
    wav = codec.decoder(z_q, token_mask=mask_dev)
    return wav.squeeze(0) if squeeze else wav
