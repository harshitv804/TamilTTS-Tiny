from __future__ import annotations

import math

import torch
from torch import nn

from config import Config

from .codec import AudioTokenPrenet
from .conditioning import ProsodyConditioner
from .init import init_weights as _init_weights
from .layers import DecoderLayer, EncoderLayer
from .liger_ops import RMSNorm
from .rope import RotaryEmbedding


def _is_right_padded(mask: torch.Tensor) -> bool:
    if mask.shape[1] <= 1:
        return True
    # No False -> True transition in any row.
    return bool((mask[:, :-1] | ~mask[:, 1:]).all())


def _build_sinusoidal_pe(max_len: int, dim: int) -> torch.Tensor:
    """Precompute standard non-parametric sinusoidal positional encoding ``(1, L, D)``."""
    pos = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
    half_dim = (dim + 1) // 2
    div_term = torch.exp(
        torch.arange(0, half_dim, dtype=torch.float32)
        * (-2.0 * math.log(10000.0) / max(1, dim))
    )
    angles = pos * div_term
    pe = torch.zeros(max_len, dim, dtype=torch.float32)
    pe[:, 0::2] = torch.sin(angles[:, : pe[:, 0::2].shape[1]])
    pe[:, 1::2] = torch.cos(angles[:, : pe[:, 1::2].shape[1]])
    return pe.unsqueeze(0)


def _sample_next_tokens(
    logits: torch.Tensor,
    do_sample: bool = False,
    temperature: float = 1.0,
    top_k: int | None = None,
    top_p: float | None = None,
) -> torch.Tensor:
    """Sample or argmax from logits ``(B, K, V)`` -> ``(B, K)``."""
    if not do_sample or temperature <= 0.0:
        return logits.argmax(dim=-1)

    scaled = logits.float() / float(temperature)
    B, K, V = scaled.shape
    flat = scaled.reshape(B * K, V)

    if top_k is not None and 0 < top_k < V:
        kth_vals = torch.topk(flat, top_k, dim=-1).values[:, -1, None]
        flat = flat.masked_fill(flat < kth_vals, float("-inf"))

    if top_p is not None and 0.0 < top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(flat, descending=True, dim=-1)
        probs = torch.softmax(sorted_logits, dim=-1)
        cum_probs = torch.cumsum(probs, dim=-1)
        remove = (cum_probs - probs) > float(top_p)
        remove[:, 0] = False
        sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
        flat = torch.full_like(flat, float("-inf")).scatter(
            -1, sorted_idx, sorted_logits
        )

    probs = torch.softmax(flat, dim=-1)
    sampled = torch.multinomial(probs, num_samples=1).squeeze(-1)
    return sampled.view(B, K)


class IndicTTSEnc(nn.Module):
    """Encodes tokenized text with speaker + prosody conditioning (RoPE only)."""

    def __init__(self, cfg: Config = Config(), rope: RotaryEmbedding | None = None):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.dim)
        self.speaker_emb = (
            nn.Embedding(cfg.n_speakers, cfg.dim) if cfg.n_speakers > 0 else None
        )
        self.prosody = ProsodyConditioner(cfg)

        self.rope = rope or RotaryEmbedding(
            cfg.head_dim,
            max(cfg.max_text_len, cfg.max_decoder_len),
            cfg.rope_theta,
        )
        self.layers = nn.ModuleList(
            EncoderLayer(cfg) for _ in range(cfg.n_enc_layers)
        )
        self.norm = RMSNorm(cfg.dim, eps=cfg.norm_eps)
        self.register_buffer(
            "mem_sin_pe",
            _build_sinusoidal_pe(max(1, cfg.max_text_len), cfg.dim),
            persistent=False,
        )

    def _conditioning(
        self,
        speaker_ids: torch.Tensor | None,
        speed: torch.Tensor | float | None,
        pitch_shift: torch.Tensor | float | None,
        pitch_range: torch.Tensor | float | None,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor | None:
        cond = self.prosody(
            speed,
            pitch_shift,
            pitch_range,
            batch_size=batch_size,
            device=device,
            dtype=dtype,
        )
        if self.speaker_emb is not None and speaker_ids is not None:
            spk = self.speaker_emb(speaker_ids)
            cond = spk if cond is None else cond + spk
        return None if cond is None else cond.unsqueeze(1)  # [B, 1, D]

    def forward(
        self,
        text_ids: torch.Tensor,
        text_mask: torch.Tensor | None = None,
        speaker_ids: torch.Tensor | None = None,
        speed: torch.Tensor | float | None = None,
        pitch_shift: torch.Tensor | float | None = None,
        pitch_range: torch.Tensor | float | None = None,
    ) -> torch.Tensor:
        x = self.tok_emb(text_ids)
        B = text_ids.shape[0]
        cond = self._conditioning(
            speaker_ids,
            speed,
            pitch_shift,
            pitch_range,
            batch_size=B,
            device=x.device,
            dtype=x.dtype,
        )
        if cond is not None:
            x = x + cond

        T = text_ids.shape[1]
        rope = self.rope(T)
        attn_mask = text_mask[:, None, None, :] if text_mask is not None else None

        for layer in self.layers:
            x = layer(x, rope=rope, attn_mask=attn_mask, conv_mask=text_mask)

        memory = self.norm(x)
        if cond is not None:
            memory = memory + cond
        pe_scale = float(getattr(self.cfg, "text_mem_pe_scale", 0.0))
        if pe_scale != 0.0:
            S = text_ids.shape[1]
            if S <= self.mem_sin_pe.shape[1]:
                pe = self.mem_sin_pe[:, :S, :]
            else:
                pe = _build_sinusoidal_pe(S, self.cfg.dim).to(device=memory.device)
            pe = pe.to(dtype=memory.dtype) * pe_scale
            if text_mask is not None:
                pe = pe * text_mask.unsqueeze(-1)
            memory = memory + pe
        return memory


class IndicTTSDec(nn.Module):
    """Single-AR audio-token decoder cross-attending to text memory.

    One causal transformer step predicts all ``K`` codebooks in parallel.  A
    MusicGen-style delay pattern shifts codebook ``k`` by ``k`` steps so the
    autoregressive factorization stays consistent at generation time.
    """

    def __init__(
        self,
        cfg: Config = Config(),
        rope: RotaryEmbedding | None = None,
        speaker_emb: nn.Embedding | None = None,
    ):
        super().__init__()
        self.cfg = cfg
        self.rope = rope or RotaryEmbedding(
            cfg.head_dim,
            max(cfg.max_text_len, cfg.max_decoder_len),
            cfg.rope_theta,
        )
        self.speaker_emb = (
            speaker_emb
            if speaker_emb is not None
            else (nn.Embedding(cfg.n_speakers, cfg.dim) if cfg.n_speakers > 0 else None)
        )
        self.prosody = ProsodyConditioner(cfg)
        self.prenet = AudioTokenPrenet(cfg)
        self.layers = nn.ModuleList(
            DecoderLayer(cfg) for _ in range(cfg.n_dec_layers)
        )
        self.norm = RMSNorm(cfg.dim, eps=cfg.norm_eps)
        self.factorize_audio_head = bool(getattr(cfg, "factorize_audio_head", False))
        self.tie_audio_head = (
            bool(getattr(cfg, "tie_audio_head", False)) and self.factorize_audio_head
        )
        if self.factorize_audio_head:
            self.audio_head_proj = nn.Linear(
                cfg.dim,
                cfg.n_codebooks * cfg.audio_emb_dim,
                bias=False,
            )
            if not self.tie_audio_head:
                self.audio_head_vocab = nn.Parameter(
                    torch.empty(cfg.n_codebooks, cfg.audio_vocab_size, cfg.audio_emb_dim)
                )
            else:
                self.audio_head_vocab = None
            self.audio_head = None
            pad_row_mask = torch.ones((cfg.audio_vocab_size, 1), dtype=torch.float32)
            pad_row_mask[cfg.audio_pad_id, 0] = 0.0
            self.register_buffer("pad_row_mask", pad_row_mask, persistent=False)
        else:
            self.audio_head = nn.Linear(
                cfg.dim,
                cfg.n_codebooks * cfg.audio_vocab_size,
                bias=False,
            )
            self.audio_head_proj = None
            self.audio_head_vocab = None

    def _project_audio_logits(self, hidden: torch.Tensor) -> torch.Tensor:
        """Project decoder hidden states ``[B, T, dim]`` to ``[B, K, T, V]`` logits."""
        B, T, _ = hidden.shape
        K = self.cfg.n_codebooks
        V = self.cfg.audio_vocab_size
        if not self.factorize_audio_head:
            logits = self.audio_head(hidden).view(B, T, K, V)
            return logits.permute(0, 2, 1, 3).contiguous()

        E = self.cfg.audio_emb_dim
        proj = self.audio_head_proj(hidden).view(B, T, K, E)
        proj = proj.permute(2, 0, 1, 3).reshape(K, B * T, E)
        vocab_w = (
            torch.stack([emb.weight for emb in self.prenet.tok_embs], dim=0)
            if self.tie_audio_head
            else self.audio_head_vocab
        )
        vocab_w = vocab_w.to(dtype=proj.dtype) * self.pad_row_mask.to(dtype=proj.dtype)
        logits = torch.bmm(proj, vocab_w.transpose(1, 2))
        return logits.view(K, B, T, V).permute(1, 0, 2, 3).contiguous()

    def prepare_inputs_and_targets(
        self,
        audio_tokens: torch.Tensor,
        audio_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Build BOS/EOS teacher-forcing ``(inputs, targets, dec_mask)``.

        Codebook ``k`` is delayed by ``k`` steps when ``use_delay_pattern``.

        Args:
            audio_tokens: Raw codec tokens ``[B, K, T_raw]`` in ``[0, codebook_size - 1]``.
            audio_mask: Bool mask ``[B, T_raw]`` over valid codec frames.
        Returns:
            dec_inputs: ``[B, K, T_seq]`` token IDs starting with ``BOS``.
            dec_targets: ``[B, K, T_seq]`` target token IDs ending with ``EOS``.
            dec_mask: ``[B, T_seq]`` bool mask of active decoder steps.
        """
        B, K, T_raw = audio_tokens.shape
        if K != self.cfg.n_codebooks:
            raise ValueError(
                f"expected {self.cfg.n_codebooks} codebooks, got {K}"
            )
        device = audio_tokens.device
        max_delay = (K - 1) if self.cfg.use_delay_pattern else 0
        T_seq = T_raw + 1 + max_delay

        lengths = (
            audio_mask.sum(dim=1).long()
            if audio_mask is not None
            else torch.full((B,), T_raw, dtype=torch.long, device=device)
        )
        delays = (
            torch.arange(K, device=device, dtype=torch.long)
            if self.cfg.use_delay_pattern
            else torch.zeros(K, device=device, dtype=torch.long)
        )

        t = torch.arange(T_seq, device=device, dtype=torch.long)[None, None, :]
        d = delays[None, :, None]
        lens = lengths[:, None, None]

        dec_inputs = torch.full(
            (B, K, T_seq), self.cfg.audio_pad_id, dtype=torch.long, device=device
        )
        dec_targets = torch.full(
            (B, K, T_seq), self.cfg.audio_pad_id, dtype=torch.long, device=device
        )

        if T_raw > 0:
            in_pos = t - (d + 1)
            in_valid = (in_pos >= 0) & (in_pos < lens)
            gathered_in = audio_tokens.gather(
                2, in_pos.clamp(0, T_raw - 1).expand(B, K, T_seq)
            )
            dec_inputs = torch.where(in_valid, gathered_in, dec_inputs)

            tgt_pos = t - d
            tgt_valid = (tgt_pos >= 0) & (tgt_pos < lens)
            gathered_tgt = audio_tokens.gather(
                2, tgt_pos.clamp(0, T_raw - 1).expand(B, K, T_seq)
            )
            dec_targets = torch.where(tgt_valid, gathered_tgt, dec_targets)

        dec_inputs = torch.where(
            t <= d,
            torch.full_like(dec_inputs, self.cfg.audio_bos_id),
            dec_inputs,
        )
        dec_inputs = torch.where(
            t == (d + 1 + lens),
            torch.full_like(dec_inputs, self.cfg.audio_eos_id),
            dec_inputs,
        )
        dec_targets = torch.where(
            t == (d + lens),
            torch.full_like(dec_targets, self.cfg.audio_eos_id),
            dec_targets,
        )

        dec_mask = torch.arange(T_seq, device=device)[None, :] < (
            lengths[:, None] + 1 + max_delay
        )
        return dec_inputs, dec_targets, dec_mask

    def _embed_inputs(
        self,
        audio_inputs: torch.Tensor,
        audio_mask: torch.Tensor | None = None,
        speaker_ids: torch.Tensor | None = None,
        speed: torch.Tensor | float | None = None,
        pitch_shift: torch.Tensor | float | None = None,
        pitch_range: torch.Tensor | float | None = None,
    ) -> torch.Tensor:
        x = self.prenet(audio_inputs, audio_mask=audio_mask)
        B = x.shape[0]
        cond = self.prosody(
            speed,
            pitch_shift,
            pitch_range,
            batch_size=B,
            device=x.device,
            dtype=x.dtype,
        )
        if cond is not None:
            x = x + cond.unsqueeze(1)
        if self.speaker_emb is not None and speaker_ids is not None:
            x = x + self.speaker_emb(speaker_ids).unsqueeze(1)
        if audio_mask is not None:
            x = x * audio_mask.unsqueeze(-1)
        return x

    def forward(
        self,
        audio_inputs: torch.Tensor,
        memory: torch.Tensor,
        cross_mask: torch.Tensor | None = None,
        audio_mask: torch.Tensor | None = None,
        speaker_ids: torch.Tensor | None = None,
        speed: torch.Tensor | float | None = None,
        pitch_shift: torch.Tensor | float | None = None,
        pitch_range: torch.Tensor | float | None = None,
    ) -> torch.Tensor:
        """Return per-codebook logits ``[B, K, T_seq, audio_vocab_size]``."""
        x = self._embed_inputs(
            audio_inputs,
            audio_mask=audio_mask,
            speaker_ids=speaker_ids,
            speed=speed,
            pitch_shift=pitch_shift,
            pitch_range=pitch_range,
        )
        B, T, _ = x.shape
        rope = self.rope(T)

        cross_attn_mask = (
            cross_mask[:, None, None, :] if cross_mask is not None else None
        )
        self_attn_mask = None
        if audio_mask is not None and not _is_right_padded(audio_mask):
            self_attn_mask = audio_mask[:, None, None, :]

        for layer in self.layers:
            x = layer(
                x,
                memory=memory,
                rope=rope,
                cross_mask=cross_attn_mask,
                tgt_mask=self_attn_mask,
                conv_mask=audio_mask,
            )

        hidden = self.norm(x)
        logits = self._project_audio_logits(hidden)
        return logits

    def forward_step(
        self,
        audio_input_step: torch.Tensor,
        memory: torch.Tensor,
        pos: int,
        cache: list[tuple] | None = None,
        cross_mask: torch.Tensor | None = None,
        speaker_ids: torch.Tensor | None = None,
        speed: torch.Tensor | float | None = None,
        pitch_shift: torch.Tensor | float | None = None,
        pitch_range: torch.Tensor | float | None = None,
    ) -> tuple[torch.Tensor, list[tuple]]:
        """Run one incremental decoding step ``[B, K, 1]`` with KV + conv cache."""
        x = self._embed_inputs(
            audio_input_step,
            audio_mask=None,
            speaker_ids=speaker_ids,
            speed=speed,
            pitch_shift=pitch_shift,
            pitch_range=pitch_range,
        )
        B = x.shape[0]
        rope = self.rope(1, offset=pos)
        cross_attn_mask = (
            cross_mask[:, None, None, :] if cross_mask is not None else None
        )

        new_cache: list[tuple] = []
        for idx, layer in enumerate(self.layers):
            layer_cache = cache[idx] if cache is not None else None
            x, next_layer_cache = layer(
                x,
                memory=memory,
                rope=rope,
                cross_mask=cross_attn_mask,
                tgt_mask=None,
                conv_mask=None,
                cache=layer_cache,
                use_cache=True,
            )
            new_cache.append(next_layer_cache)

        hidden = self.norm(x)
        logits = self._project_audio_logits(hidden).squeeze(2)
        return logits, new_cache


class IndicTTS(nn.Module):
    """Encoder-decoder single-AR transformer predicting discrete audio tokens."""

    def __init__(self, cfg: Config = Config()):
        super().__init__()
        self.cfg = cfg

        self.rope = RotaryEmbedding(
            cfg.head_dim,
            max(cfg.max_text_len, cfg.max_decoder_len),
            cfg.rope_theta,
        )
        self.encoder = IndicTTSEnc(cfg, rope=self.rope)
        self.decoder = IndicTTSDec(
            cfg, rope=self.rope, speaker_emb=self.encoder.speaker_emb
        )

    def init_weights(self):
        """Initialize all model weights. Call once for a fresh training run."""
        _init_weights(self, self.cfg)

    def encode(
        self,
        text_ids: torch.Tensor,
        text_mask: torch.Tensor | None = None,
        speaker_ids: torch.Tensor | None = None,
        speed: torch.Tensor | float | None = None,
        pitch_shift: torch.Tensor | float | None = None,
        pitch_range: torch.Tensor | float | None = None,
    ) -> torch.Tensor:
        return self.encoder(
            text_ids,
            text_mask=text_mask,
            speaker_ids=speaker_ids,
            speed=speed,
            pitch_shift=pitch_shift,
            pitch_range=pitch_range,
        )

    def decode(
        self,
        audio_inputs: torch.Tensor,
        memory: torch.Tensor,
        cross_mask: torch.Tensor | None = None,
        audio_mask: torch.Tensor | None = None,
        speaker_ids: torch.Tensor | None = None,
        speed: torch.Tensor | float | None = None,
        pitch_shift: torch.Tensor | float | None = None,
        pitch_range: torch.Tensor | float | None = None,
    ) -> torch.Tensor:
        return self.decoder(
            audio_inputs,
            memory,
            cross_mask=cross_mask,
            audio_mask=audio_mask,
            speaker_ids=speaker_ids,
            speed=speed,
            pitch_shift=pitch_shift,
            pitch_range=pitch_range,
        )

    def forward(
        self,
        text_ids: torch.Tensor,
        audio_tokens: torch.Tensor,
        text_mask: torch.Tensor | None = None,
        audio_mask: torch.Tensor | None = None,
        speaker_ids: torch.Tensor | None = None,
        speed: torch.Tensor | float | None = None,
        pitch_shift: torch.Tensor | float | None = None,
        pitch_range: torch.Tensor | float | None = None,
    ) -> dict[str, torch.Tensor]:
        memory = self.encode(
            text_ids,
            text_mask=text_mask,
            speaker_ids=speaker_ids,
            speed=speed,
            pitch_shift=pitch_shift,
            pitch_range=pitch_range,
        )
        dec_inputs, dec_targets, dec_mask = self.decoder.prepare_inputs_and_targets(
            audio_tokens, audio_mask=audio_mask
        )
        logits = self.decode(
            dec_inputs,
            memory,
            cross_mask=text_mask,
            audio_mask=dec_mask,
            speaker_ids=speaker_ids,
            speed=speed,
            pitch_shift=pitch_shift,
            pitch_range=pitch_range,
        )
        out: dict[str, torch.Tensor] = {
            "logits": logits,
            "targets": dec_targets,
            "audio_mask": dec_mask,
        }
        return out

    @torch.no_grad()
    def generate(
        self,
        text_ids: torch.Tensor,
        text_mask: torch.Tensor | None = None,
        speaker_ids: torch.Tensor | None = None,
        speed: torch.Tensor | float | None = None,
        pitch_shift: torch.Tensor | float | None = None,
        pitch_range: torch.Tensor | float | None = None,
        max_steps: int | None = None,
        min_steps: int = 1,
        do_sample: bool = False,
        temperature: float = 1.0,
        top_k: int | None = None,
        top_p: float | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Autoregressive decode returning ``(audio_tokens [B, K, T], audio_mask [B, T])``."""
        memory = self.encode(
            text_ids,
            text_mask=text_mask,
            speaker_ids=speaker_ids,
            speed=speed,
            pitch_shift=pitch_shift,
            pitch_range=pitch_range,
        )

        B = text_ids.shape[0]
        K = self.cfg.n_codebooks
        device = text_ids.device

        max_steps = max(1, min(max_steps or self.cfg.max_audio_len, self.cfg.max_audio_len))
        min_steps = max(1, min(min_steps, max_steps))
        max_delay = (K - 1) if self.cfg.use_delay_pattern else 0
        delays = (
            torch.arange(K, device=device, dtype=torch.long)
            if self.cfg.use_delay_pattern
            else torch.zeros(K, device=device, dtype=torch.long)
        )
        total_steps = max_steps + max_delay

        bos_id = self.cfg.audio_bos_id
        eos_id = self.cfg.audio_eos_id
        pad_id = self.cfg.audio_pad_id

        cur_input = torch.full((B, K, 1), bos_id, dtype=torch.long, device=device)
        eos_step = torch.full((B,), -1, dtype=torch.long, device=device)
        cache: list[tuple] | None = None
        pred_steps: list[torch.Tensor] = []

        for t in range(total_steps):
            if t >= max_steps:
                eos_step = torch.where(
                    eos_step == -1, torch.full_like(eos_step, max_steps), eos_step
                )

            step_logits, cache = self.decoder.forward_step(
                cur_input,
                memory,
                pos=t,
                cache=cache,
                cross_mask=text_mask,
                speaker_ids=speaker_ids,
                speed=speed,
                pitch_shift=pitch_shift,
                pitch_range=pitch_range,
            )

            # Restrict outputs to valid codec codes [0, codebook_size - 1],
            # permitting EOS only on codebook 0 when active and t >= min_steps.
            masked_logits = step_logits.clone()
            masked_logits[:, :, self.cfg.codebook_size :] = float("-inf")
            if t >= min_steps and t < max_steps:
                can_stop = eos_step == -1
                if can_stop.any():
                    masked_logits[can_stop, 0, eos_id] = step_logits[can_stop, 0, eos_id]

            sampled = _sample_next_tokens(
                masked_logits,
                do_sample=do_sample,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
            )

            hit_eos = (eos_step == -1) & (sampled[:, 0] == eos_id)
            eos_step = torch.where(hit_eos, torch.full_like(eos_step, t), eos_step)

            d_grid = delays[None, :]
            eos_grid = eos_step[:, None]
            has_eos = eos_grid != -1

            # Active steps for stream k are t >= d_k and before its EOS step.
            active_stream = (t >= d_grid) & (~has_eos | (t < eos_grid + d_grid))
            step_record = torch.where(active_stream, sampled, torch.zeros_like(sampled))
            pred_steps.append(step_record)

            if bool((eos_step != -1).all()) and t >= int(eos_step.max().item()) + max(
                0, max_delay - 1
            ):
                break

            next_input = torch.full((B, K), pad_id, dtype=torch.long, device=device)
            next_input = torch.where(
                (t + 1) <= d_grid,
                torch.full_like(next_input, bos_id),
                next_input,
            )
            next_input = torch.where(active_stream, sampled, next_input)
            is_stream_eos = has_eos & (t == (eos_grid + d_grid))
            next_input = torch.where(
                is_stream_eos,
                torch.full_like(next_input, eos_id),
                next_input,
            )
            cur_input = next_input.unsqueeze(-1)

        eos_step = torch.where(
            eos_step == -1, torch.full_like(eos_step, max_steps), eos_step
        )
        T_gen = int(eos_step.max().item())
        pred_stack = torch.stack(pred_steps, dim=2)  # [B, K, steps_run]

        out_codes = torch.zeros((B, K, T_gen), dtype=torch.long, device=device)
        for k in range(K):
            d_k = int(delays[k].item())
            out_codes[:, k, :] = pred_stack[:, k, d_k : d_k + T_gen]

        audio_mask = torch.arange(T_gen, device=device)[None, :] < eos_step[:, None]
        out_codes = out_codes.masked_fill(~audio_mask.unsqueeze(1), 0)
        return out_codes, audio_mask


TextEncoder = IndicTTSEnc
AudioDecoder = IndicTTSDec
MelDecoder = IndicTTSDec
IndicTTSTransformer = IndicTTS
TamilTTSTiny = IndicTTS
