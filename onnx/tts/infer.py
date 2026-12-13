
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .tokenizer import DEFAULT_TOKENIZER_PATH, GraphemeTokenizer
from ..codec.infer import (
    DEFAULT_CODEC_DIR,
    OnnxAudioCodec,
    _build_session,
    _numpy_dtype_from_ort,
)

DEFAULT_TTS_DIR = Path(__file__).resolve().parent / "models"

_GENDER_ALIASES: dict[str, int] = {
    "male": 0,
    "female": 1,
    "m": 0,
    "f": 1,
    "0": 0,
    "1": 1,
}
_SPEED_REF_HZ = 4.5
_SPEED_NORM_SCALE = 2.0
_PITCH_SHIFT_NORM_SCALE = 12.0
_PITCH_RANGE_NORM_SCALE = 12.0
_DEFAULT_PITCH_RANGE_SEMITONES = 6.0
_PROSODY_CLAMP = 2.0
_DEFAULT_CHUNK_MAX_SECS = 50.0
_DEFAULT_CHARS_PER_SEC = 10.0
_DEFAULT_CHUNK_MAX_CHARS = 500

_SENTENCE_SPLIT_RE = re.compile(
    r"(?<=[!?।॥…])\s+|(?<=(?<!\d)\.)\s+|(?<=[.!?।॥…][\"'\)\]\u201d\u2019])\s+"
)
_CLAUSE_SPLIT_RE = re.compile(r"(?<=[,;:\u2013\u2014])\s+")


@dataclass(frozen=True)
class TextChunk:

    text: str
    break_kind: str = "sentence"  # Valid values are paragraph, sentence, clause, space, and end.


def _pack_units(
    units: Sequence[tuple[str, str]],
    max_chars: int,
    *,
    allow_merge_across: tuple[str, ...] = ("sentence",),
) -> list[TextChunk]:
    packed: list[TextChunk] = []
    cur_text = ""
    cur_break = ""

    for piece, brk in units:
        piece = piece.strip()
        if not piece:
            continue
        if not cur_text:
            cur_text = piece
            cur_break = brk
            continue

        candidate = f"{cur_text} {piece}"
        if cur_break in allow_merge_across and len(candidate) <= max_chars:
            cur_text = candidate
            cur_break = brk
        else:
            packed.append(TextChunk(text=cur_text, break_kind=cur_break))
            cur_text = piece
            cur_break = brk

    if cur_text:
        packed.append(TextChunk(text=cur_text, break_kind=cur_break))
    return packed


def _split_long_clause(clause: str, max_chars: int, trailing_break: str) -> list[TextChunk]:
    words = clause.split()
    if not words:
        return []

    raw_pieces: list[str] = []
    cur = ""
    for word in words:
        if len(word) > max_chars:
            if cur:
                raw_pieces.append(cur)
                cur = ""
            for i in range(0, len(word), max_chars):
                raw_pieces.append(word[i : i + max_chars])
            continue
        candidate = word if not cur else f"{cur} {word}"
        if len(candidate) <= max_chars:
            cur = candidate
        else:
            raw_pieces.append(cur)
            cur = word
    if cur:
        raw_pieces.append(cur)

    return [
        TextChunk(
            text=piece,
            break_kind=trailing_break if idx == len(raw_pieces) - 1 else "space",
        )
        for idx, piece in enumerate(raw_pieces)
    ]


def _split_long_sentence(
    sentence: str, max_chars: int, trailing_break: str
) -> list[TextChunk]:
    clauses = [c.strip() for c in _CLAUSE_SPLIT_RE.split(sentence) if c.strip()]
    if len(clauses) <= 1:
        return _split_long_clause(sentence, max_chars, trailing_break)

    clause_units: list[tuple[str, str]] = [
        (c, trailing_break if idx == len(clauses) - 1 else "clause")
        for idx, c in enumerate(clauses)
    ]
    packed_clauses = _pack_units(
        clause_units, max_chars, allow_merge_across=("clause",)
    )

    out: list[TextChunk] = []
    for chunk in packed_clauses:
        if len(chunk.text) <= max_chars:
            out.append(chunk)
        else:
            out.extend(_split_long_clause(chunk.text, max_chars, chunk.break_kind))
    return out


def split_text_chunks(
    text: str,
    *,
    max_chars: int = _DEFAULT_CHUNK_MAX_CHARS,
) -> list[TextChunk]:
    max_chars = max(20, int(max_chars))
    paragraphs = [
        re.sub(r"\s+", " ", p).strip()
        for p in re.split(r"\r?\n+", text.strip())
        if p.strip()
    ]
    if not paragraphs:
        return [TextChunk(text=text.strip(), break_kind="end")]

    all_chunks: list[TextChunk] = []
    for p_idx, para in enumerate(paragraphs):
        is_last_para = p_idx == len(paragraphs) - 1
        sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(para) if s.strip()]
        sent_units: list[tuple[str, str]] = []
        for s_idx, sent in enumerate(sentences):
            is_last_sent = s_idx == len(sentences) - 1
            brk = (
                "end"
                if (is_last_para and is_last_sent)
                else ("paragraph" if is_last_sent else "sentence")
            )
            sent_units.append((sent, brk))

        packed_sents = _pack_units(
            sent_units, max_chars, allow_merge_across=("sentence",)
        )
        for chunk in packed_sents:
            if len(chunk.text) <= max_chars:
                all_chunks.append(chunk)
            else:
                all_chunks.extend(
                    _split_long_sentence(chunk.text, max_chars, chunk.break_kind)
                )

    if all_chunks:
        all_chunks[-1] = TextChunk(text=all_chunks[-1].text, break_kind="end")
    return all_chunks


def _apply_edge_fade(wav: np.ndarray, fade_samples: int) -> np.ndarray:
    n = min(int(fade_samples), len(wav) // 4)
    if n <= 1:
        return wav
    out = wav.astype(np.float32, copy=True)
    ramp = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, n, dtype=np.float32)))
    out[:n] *= ramp
    out[-n:] *= ramp[::-1]
    return out


def _limit_peak(wav: np.ndarray, peak_limit: float = 0.98) -> np.ndarray:
    if wav.size == 0:
        return wav
    peak = float(np.max(np.abs(wav)))
    if peak > 1.0:
        return (wav / peak * float(peak_limit)).astype(np.float32, copy=False)
    return wav


def stitch_audio_chunks(
    wav_chunks: Sequence[np.ndarray],
    chunks_meta: Sequence[TextChunk],
    sample_rate: int,
    *,
    sentence_pause_ms: float = 200.0,
    clause_pause_ms: float = 70.0,
    paragraph_pause_ms: float = 350.0,
    space_pause_ms: float = 20.0,
    fade_ms: float = 5.0,
    peak_limit: float = 0.98,
) -> np.ndarray:
    if not wav_chunks:
        return np.zeros((0,), dtype=np.float32)

    fade_samples = int(round(max(0.0, fade_ms) * sample_rate / 1000.0))
    pause_map = {
        "paragraph": max(0.0, paragraph_pause_ms),
        "sentence": max(0.0, sentence_pause_ms),
        "clause": max(0.0, clause_pause_ms),
        "space": max(0.0, space_pause_ms),
        "end": 0.0,
    }

    segments: list[np.ndarray] = []
    for idx, (wav, meta) in enumerate(zip(wav_chunks, chunks_meta)):
        seg = np.asarray(wav, dtype=np.float32).reshape(-1)
        if seg.size > 0:
            segments.append(_apply_edge_fade(seg, fade_samples))
        if idx < len(wav_chunks) - 1:
            pause_ms = pause_map.get(meta.break_kind, sentence_pause_ms)
            gap_samples = int(round(pause_ms * sample_rate / 1000.0))
            if gap_samples > 0:
                segments.append(np.zeros((gap_samples,), dtype=np.float32))

    if not segments:
        return np.zeros((0,), dtype=np.float32)

    stitched = _limit_peak(np.concatenate(segments, axis=0), peak_limit)
    return stitched.astype(np.float32, copy=False)


def parse_speaker_id(gender: int | str) -> int:
    if isinstance(gender, bool):
        raise ValueError(f"Unsupported boolean gender value: {gender!r}")
    if isinstance(gender, (int, np.integer)):
        speaker_id = int(gender)
        if speaker_id in (0, 1):
            return speaker_id
        raise ValueError(f"Speaker ID out of range [0, 1]: {speaker_id}")
    if isinstance(gender, str):
        key = gender.strip().lower()
        if key in _GENDER_ALIASES:
            return _GENDER_ALIASES[key]
    raise ValueError(f"Unsupported gender value: {gender!r}")


def _normalize_speed(speed: float) -> float:
    rate_hz = _SPEED_REF_HZ * float(speed)
    return float(
        np.clip((rate_hz - _SPEED_REF_HZ) / _SPEED_NORM_SCALE, -_PROSODY_CLAMP, _PROSODY_CLAMP)
    )


def _normalize_pitch_shift(pitch_shift: float) -> float:
    return float(
        np.clip(float(pitch_shift) / _PITCH_SHIFT_NORM_SCALE, -_PROSODY_CLAMP, _PROSODY_CLAMP)
    )


def _normalize_pitch_range(pitch_range: float) -> float:
    return float(
        np.clip(float(pitch_range) / _PITCH_RANGE_NORM_SCALE, 0.0, _PROSODY_CLAMP)
    )


def prosody_from_values(
    speed: float = 1.0,
    pitch_shift: float = 0.0,
    pitch_range: float = _DEFAULT_PITCH_RANGE_SEMITONES,
) -> dict[str, float]:
    return {
        "speed": _normalize_speed(speed),
        "pitch_shift": _normalize_pitch_shift(pitch_shift),
        "pitch_range": _normalize_pitch_range(pitch_range),
    }


def _sample_next_tokens(
    logits: np.ndarray,
    rng: np.random.Generator,
    *,
    do_sample: bool = False,
    temperature: float = 1.0,
    top_k: int | None = None,
    top_p: float | None = None,
) -> np.ndarray:
    if not do_sample or temperature <= 0.0:
        return logits.argmax(axis=-1).astype(np.int64)

    scaled = logits.astype(np.float32) / float(temperature)
    B, K, V = scaled.shape
    flat = scaled.reshape(B * K, V)

    if top_k is not None and 0 < top_k < V:
        kth = np.partition(flat, V - top_k, axis=-1)[:, V - top_k : V - top_k + 1]
        flat = np.where(flat < kth, -np.inf, flat)

    if top_p is not None and 0.0 < top_p < 1.0:
        order = np.argsort(-flat, axis=-1)
        sorted_logits = np.take_along_axis(flat, order, axis=-1)
        shifted = sorted_logits - np.max(sorted_logits, axis=-1, keepdims=True)
        exp_vals = np.exp(shifted)
        probs_sorted = exp_vals / np.sum(exp_vals, axis=-1, keepdims=True)
        cum = np.cumsum(probs_sorted, axis=-1)
        remove = (cum - probs_sorted) > float(top_p)
        remove[:, 0] = False
        sorted_logits = np.where(remove, -np.inf, sorted_logits)
        flat = np.full_like(flat, -np.inf)
        np.put_along_axis(flat, order, sorted_logits, axis=-1)

    shifted = flat - np.max(flat, axis=-1, keepdims=True)
    exp_vals = np.exp(shifted)
    probs = exp_vals / np.sum(exp_vals, axis=-1, keepdims=True)
    cdf = np.cumsum(probs, axis=-1)
    cdf[:, -1] = 1.0
    u = rng.random((B * K, 1))
    sampled = np.argmax(cdf >= u, axis=-1).astype(np.int64)
    return sampled.reshape(B, K)


def _broadcast_param(
    value: Any,
    batch_size: int,
    transform,
    dtype: np.dtype,
) -> np.ndarray:
    if isinstance(value, (list, tuple, np.ndarray)) and not isinstance(value, (str, bytes)):
        seq = list(value)
        if len(seq) == 1 and batch_size > 1:
            seq = seq * batch_size
        if len(seq) != batch_size:
            raise ValueError(f"Expected 1 or {batch_size} values, got {len(seq)}")
        return np.asarray([transform(v) for v in seq], dtype=dtype)
    return np.full((batch_size,), transform(value), dtype=dtype)


class OnnxIndicTTS:

    def __init__(
        self,
        encoder_path: str | Path,
        decoder_step_path: str | Path,
        config_path: str | Path,
        *,
        tokenizer_path: str | Path | None = None,
        codec: OnnxAudioCodec | None = None,
        intra_threads: int | None = None,
        inter_threads: int | None = None,
    ):
        cfg_file = Path(config_path)
        raw = json.loads(cfg_file.read_text(encoding="utf-8"))
        self.meta: dict[str, Any] = raw
        self.model_cfg: dict[str, Any] = dict(raw.get("model_config", raw))

        self.dim = int(self.model_cfg.get("dim", 192))
        self.n_heads = int(self.model_cfg.get("n_heads", 6))
        self.head_dim = self.dim // self.n_heads
        self.n_dec_layers = int(self.model_cfg.get("n_dec_layers", 6))
        self.conv_kernel = int(self.model_cfg.get("conv_kernel", 5))
        self.max_text_len = int(self.model_cfg.get("max_text_len", 512))
        self.max_audio_len = int(self.model_cfg.get("max_audio_len", 2048))
        self.n_codebooks = int(self.model_cfg.get("n_codebooks", 8))
        self.codebook_size = int(self.model_cfg.get("codebook_size", 2048))
        self.use_delay_pattern = bool(self.model_cfg.get("use_delay_pattern", True))

        self.audio_pad_id = self.codebook_size
        self.audio_bos_id = self.codebook_size + 1
        self.audio_eos_id = self.codebook_size + 2

        tok_candidate = Path(tokenizer_path) if tokenizer_path else cfg_file.parent / "tokenizer.json"
        if tok_candidate.is_file():
            self.tokenizer = GraphemeTokenizer.from_file(tok_candidate)
        elif DEFAULT_TOKENIZER_PATH.is_file():
            self.tokenizer = GraphemeTokenizer.from_file(DEFAULT_TOKENIZER_PATH)
        else:
            self.tokenizer = GraphemeTokenizer()

        self.encoder_session = _build_session(
            encoder_path,
            intra_threads=intra_threads,
            inter_threads=inter_threads,
        )
        self.decoder_session = _build_session(
            decoder_step_path,
            intra_threads=intra_threads,
            inter_threads=inter_threads,
        )
        self.codec = codec

        enc_inputs = {i.name: i for i in self.encoder_session.get_inputs()}
        dec_inputs = {i.name: i for i in self.decoder_session.get_inputs()}
        self._enc_input_names = set(enc_inputs)
        self._enc_float_dtype = _numpy_dtype_from_ort(enc_inputs["speed"].type)
        self._cache_dtype = _numpy_dtype_from_ort(dec_inputs["past_k_0"].type)

    @property
    def providers(self) -> list[str]:
        return self.decoder_session.get_providers()

    @property
    def frame_rate(self) -> float:
        if self.codec is not None:
            return float(self.codec.sample_rate) / float(self.codec.hop_length)
        sr = float(self.model_cfg.get("sample_rate", 24000))
        hop = float(self.model_cfg.get("codec_hop_length", 2000))
        return sr / hop

    def _resolve_chunk_limits(
        self,
        *,
        chunk_max_chars: int | None,
        chunk_max_secs: float,
        max_steps: int | None,
    ) -> tuple[int, int]:
        secs = max(1.0, float(chunk_max_secs))
        encoder_char_limit = max(20, self.max_text_len - 1)
        if chunk_max_chars is None:
            target_chars = int(round(secs * _DEFAULT_CHARS_PER_SEC))
            resolved_chars = min(encoder_char_limit, max(20, target_chars))
        else:
            resolved_chars = min(encoder_char_limit, max(20, int(chunk_max_chars)))

        if max_steps is not None:
            resolved_steps = max(1, min(int(max_steps), self.max_audio_len))
        else:
            resolved_steps = max(
                1, min(int(round(secs * self.frame_rate)), self.max_audio_len)
            )
        return resolved_chars, resolved_steps

    @classmethod
    def from_dir(
        cls,
        tts_dir: str | Path = DEFAULT_TTS_DIR,
        *,
        codec_dir: str | Path | None = None,
        codec: OnnxAudioCodec | None = None,
        load_codec: bool = True,
        intra_threads: int | None = None,
        inter_threads: int | None = None,
    ) -> OnnxIndicTTS:
        root = Path(tts_dir)
        cfg_path = root / "tts_config.json"
        if not cfg_path.is_file():
            raise FileNotFoundError(f"TTS config not found: {cfg_path}")
        raw = json.loads(cfg_path.read_text(encoding="utf-8"))

        enc_path = root / raw.get("encoder_file", "tts_encoder_fp16.onnx")
        dec_path = root / raw.get("decoder_file", "tts_decoder_step_fp16.onnx")
        tok_file = raw.get("tokenizer_file", "tokenizer.json")
        tok_path = root / tok_file

        if codec is None and load_codec:
            candidate_dirs: list[Path] = []
            if codec_dir is not None:
                candidate_dirs.append(Path(codec_dir))
            else:
                candidate_dirs.extend(
                    [
                        root / "codec",
                        root.parent / "codec",
                        DEFAULT_CODEC_DIR,
                    ]
                )
            for cdir in candidate_dirs:
                codec_cfg_path = cdir / "codec_config.json"
                dec_name = "codec_decoder_fp16.onnx"
                if codec_cfg_path.is_file():
                    codec_raw = json.loads(codec_cfg_path.read_text(encoding="utf-8"))
                    dec_name = codec_raw.get("decoder_file") or dec_name
                if (cdir / dec_name).is_file():
                    codec = OnnxAudioCodec.from_dir(
                        cdir,
                        load_encoder=False,
                        load_decoder=True,
                        intra_threads=intra_threads,
                        inter_threads=inter_threads,
                    )
                    break
            if codec is None and codec_dir is not None:
                raise FileNotFoundError(
                    f"Codec decoder ONNX not found in {Path(codec_dir)}"
                )

        return cls(
            encoder_path=enc_path,
            decoder_step_path=dec_path,
            config_path=cfg_path,
            tokenizer_path=tok_path if tok_path.is_file() else None,
            codec=codec,
            intra_threads=intra_threads,
            inter_threads=inter_threads,
        )

    @classmethod
    def from_pretrained(
        cls,
        tts_dir: str | Path | None = None,
        *,
        codec_dir: str | Path | None = None,
        load_codec: bool = True,
        intra_threads: int | None = None,
        inter_threads: int | None = None,
    ) -> OnnxIndicTTS:
        return cls.from_dir(
            DEFAULT_TTS_DIR if tts_dir is None else tts_dir,
            codec_dir=codec_dir,
            load_codec=load_codec,
            intra_threads=intra_threads,
            inter_threads=inter_threads,
        )

    def generate(
        self,
        text: str | Sequence[str],
        *,
        speaker: str | int | Sequence[str | int] = "female",
        speed: float | Sequence[float] = 1.0,
        pitch_shift: float | Sequence[float] = 0.0,
        pitch_range: float | Sequence[float] = 6.0,
        max_steps: int | None = None,
        min_steps: int = 1,
        do_sample: bool = True,
        temperature: float = 0.8,
        top_k: int | None = 50,
        top_p: float | None = None,
        seed: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        texts = [text] if isinstance(text, str) else list(text)
        if not texts:
            raise ValueError("text batch must not be empty")
        B = len(texts)

        batch_ids, batch_masks = self.tokenizer.batch_encode(
            texts,
            add_bos=False,
            add_eos=True,
            max_len=self.max_text_len,
        )
        text_ids = np.asarray(batch_ids, dtype=np.int64)
        text_mask = np.asarray(batch_masks, dtype=bool)
        speaker_ids = _broadcast_param(speaker, B, parse_speaker_id, np.dtype(np.int64))
        speed_arr = _broadcast_param(speed, B, _normalize_speed, self._enc_float_dtype)
        shift_arr = _broadcast_param(
            pitch_shift, B, _normalize_pitch_shift, self._enc_float_dtype
        )
        range_arr = _broadcast_param(
            pitch_range, B, _normalize_pitch_range, self._enc_float_dtype
        )

        enc_feeds = {
            "text_ids": text_ids,
            "text_mask": text_mask,
            "speaker_ids": speaker_ids,
            "speed": speed_arr,
            "pitch_shift": shift_arr,
            "pitch_range": range_arr,
        }
        enc_outs = self.encoder_session.run(
            None,
            {k: v for k, v in enc_feeds.items() if k in self._enc_input_names},
        )
        dec_cond = enc_outs[0]
        cross_kv = enc_outs[1:]

        K = self.n_codebooks
        max_steps_eff = max(1, min(max_steps or self.max_audio_len, self.max_audio_len))
        min_steps_eff = max(1, min(int(min_steps), max_steps_eff))
        max_delay = (K - 1) if self.use_delay_pattern else 0
        delays = (
            np.arange(K, dtype=np.int64)
            if self.use_delay_pattern
            else np.zeros(K, dtype=np.int64)
        )
        total_steps = max_steps_eff + max_delay

        base_feeds: dict[str, np.ndarray] = {
            "dec_cond": dec_cond,
            "cross_mask": text_mask,
        }
        for i in range(self.n_dec_layers):
            base_feeds[f"cross_k_{i}"] = cross_kv[2 * i]
            base_feeds[f"cross_v_{i}"] = cross_kv[2 * i + 1]

        conv_state_len = self.conv_kernel - 1
        self_cache: list[np.ndarray] = []
        for _ in range(self.n_dec_layers):
            self_cache.extend(
                [
                    np.zeros((B, self.n_heads, 0, self.head_dim), dtype=self._cache_dtype),
                    np.zeros((B, self.n_heads, 0, self.head_dim), dtype=self._cache_dtype),
                    np.zeros((B, self.dim, conv_state_len), dtype=self._cache_dtype),
                ]
            )

        rng = np.random.default_rng(seed)
        cur_input = np.full((B, K, 1), self.audio_bos_id, dtype=np.int64)
        eos_step = np.full((B,), -1, dtype=np.int64)
        pred_steps: list[np.ndarray] = []

        for t in range(total_steps):
            if t >= max_steps_eff:
                eos_step = np.where(eos_step == -1, max_steps_eff, eos_step)

            feeds = dict(base_feeds)
            feeds["audio_step"] = cur_input
            feeds["pos"] = np.array(t, dtype=np.int64)
            for i in range(self.n_dec_layers):
                feeds[f"past_k_{i}"] = self_cache[3 * i]
                feeds[f"past_v_{i}"] = self_cache[3 * i + 1]
                feeds[f"conv_{i}"] = self_cache[3 * i + 2]

            outs = self.decoder_session.run(None, feeds)
            step_logits = outs[0].astype(np.float32)
            self_cache = outs[1:]

            masked_logits = step_logits.copy()
            masked_logits[:, :, self.codebook_size :] = -np.inf
            if min_steps_eff <= t < max_steps_eff:
                can_stop = eos_step == -1
                if np.any(can_stop):
                    masked_logits[can_stop, 0, self.audio_eos_id] = step_logits[
                        can_stop, 0, self.audio_eos_id
                    ]

            sampled = _sample_next_tokens(
                masked_logits,
                rng,
                do_sample=do_sample,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
            )

            hit_eos = (eos_step == -1) & (sampled[:, 0] == self.audio_eos_id)
            eos_step = np.where(hit_eos, t, eos_step)

            d_grid = delays[None, :]
            eos_grid = eos_step[:, None]
            has_eos = eos_grid != -1

            active_stream = (t >= d_grid) & (~has_eos | (t < eos_grid + d_grid))
            pred_steps.append(np.where(active_stream, sampled, 0))

            if bool(np.all(eos_step != -1)) and t >= int(eos_step.max()) + max(
                0, max_delay - 1
            ):
                break

            next_input = np.full((B, K), self.audio_pad_id, dtype=np.int64)
            next_input = np.where((t + 1) <= d_grid, self.audio_bos_id, next_input)
            next_input = np.where(active_stream, sampled, next_input)
            is_stream_eos = has_eos & (t == (eos_grid + d_grid))
            next_input = np.where(is_stream_eos, self.audio_eos_id, next_input)
            cur_input = next_input[:, :, None]

        eos_step = np.where(eos_step == -1, max_steps_eff, eos_step)
        T_gen = int(eos_step.max())
        pred_stack = np.stack(pred_steps, axis=2)

        out_codes = np.zeros((B, K, T_gen), dtype=np.int64)
        for k in range(K):
            d_k = int(delays[k])
            out_codes[:, k, :] = pred_stack[:, k, d_k : d_k + T_gen]

        audio_mask = np.arange(T_gen, dtype=np.int64)[None, :] < eos_step[:, None]
        out_codes = np.where(audio_mask[:, None, :], out_codes, 0)
        return out_codes, audio_mask

    def synthesize_batch(
        self,
        texts: Sequence[str],
        *,
        speaker: str | int | Sequence[str | int] = "female",
        speed: float | Sequence[float] = 1.0,
        pitch_shift: float | Sequence[float] = 0.0,
        pitch_range: float | Sequence[float] = 6.0,
        max_steps: int | None = None,
        min_steps: int = 1,
        do_sample: bool = True,
        temperature: float = 0.8,
        top_k: int | None = 50,
        top_p: float | None = None,
        seed: int | None = None,
        apply_peak_limit: bool = True,
    ) -> tuple[list[np.ndarray], np.ndarray, np.ndarray]:
        if self.codec is None:
            raise RuntimeError(
                "No OnnxAudioCodec attached. Pass codec=... or codec_dir=..."
            )
        codes, mask = self.generate(
            texts,
            speaker=speaker,
            speed=speed,
            pitch_shift=pitch_shift,
            pitch_range=pitch_range,
            max_steps=max_steps,
            min_steps=min_steps,
            do_sample=do_sample,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            seed=seed,
        )
        wavs_padded = self.codec.decode(codes, audio_mask=mask)
        hop = self.codec.hop_length
        out_wavs: list[np.ndarray] = []
        for b in range(codes.shape[0]):
            n_frames = int(mask[b].sum())
            wav = wavs_padded[b, 0, : n_frames * hop].astype(np.float32, copy=True)
            if apply_peak_limit:
                wav = _limit_peak(wav)
            out_wavs.append(wav)
        return out_wavs, codes, mask

    def synthesize_long(
        self,
        text: str,
        *,
        speaker: str | int = "female",
        speed: float = 1.0,
        pitch_shift: float = 0.0,
        pitch_range: float = 6.0,
        chunk_max_chars: int | None = None,
        chunk_max_secs: float = _DEFAULT_CHUNK_MAX_SECS,
        batch_size: int = 8,
        sentence_pause_ms: float = 200.0,
        clause_pause_ms: float = 70.0,
        paragraph_pause_ms: float = 350.0,
        max_steps: int | None = None,
        min_steps: int = 1,
        do_sample: bool = True,
        temperature: float = 0.8,
        top_k: int | None = 50,
        top_p: float | None = None,
        seed: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray, list[TextChunk]]:
        if self.codec is None:
            raise RuntimeError(
                "No OnnxAudioCodec attached. Pass codec=... or codec_dir=..."
            )

        resolved_chars, chunk_step_cap = self._resolve_chunk_limits(
            chunk_max_chars=chunk_max_chars,
            chunk_max_secs=chunk_max_secs,
            max_steps=max_steps,
        )
        chunks = split_text_chunks(text, max_chars=resolved_chars)
        if len(chunks) == 1:
            wavs, codes, _ = self.synthesize_batch(
                [chunks[0].text],
                speaker=speaker,
                speed=speed,
                pitch_shift=pitch_shift,
                pitch_range=pitch_range,
                max_steps=chunk_step_cap,
                min_steps=min_steps,
                do_sample=do_sample,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                seed=seed,
            )
            return wavs[0], codes[0], chunks

        bs = max(1, int(batch_size))
        order = sorted(range(len(chunks)), key=lambda i: len(chunks[i].text))
        wav_results: list[np.ndarray] = [np.empty(0, dtype=np.float32)] * len(chunks)
        token_results: list[np.ndarray] = [
            np.empty((self.n_codebooks, 0), dtype=np.int64)
        ] * len(chunks)

        speed_eff = max(0.5, float(speed))
        for b_idx, start in enumerate(range(0, len(order), bs)):
            idxs = order[start : start + bs]
            batch_texts = [chunks[i].text for i in idxs]
            if max_steps is not None:
                batch_max_steps = chunk_step_cap
            else:
                longest = max(len(t) for t in batch_texts)
                batch_max_steps = min(
                    chunk_step_cap,
                    max(120, int(round(longest * 1.8 / speed_eff))),
                )

            batch_seed = None if seed is None else int(seed) + b_idx
            wavs, codes, mask = self.synthesize_batch(
                batch_texts,
                speaker=speaker,
                speed=speed,
                pitch_shift=pitch_shift,
                pitch_range=pitch_range,
                max_steps=batch_max_steps,
                min_steps=min_steps,
                do_sample=do_sample,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                seed=batch_seed,
                apply_peak_limit=False,
            )
            for slot, orig_idx in enumerate(idxs):
                n_frames = int(mask[slot].sum())
                wav_results[orig_idx] = wavs[slot]
                token_results[orig_idx] = codes[slot, :, :n_frames]

        stitched_wav = stitch_audio_chunks(
            wav_results,
            chunks,
            self.codec.sample_rate,
            sentence_pause_ms=sentence_pause_ms,
            clause_pause_ms=clause_pause_ms,
            paragraph_pause_ms=paragraph_pause_ms,
        )
        concat_tokens = (
            np.concatenate(token_results, axis=1)
            if token_results
            else np.zeros((self.n_codebooks, 0), dtype=np.int64)
        )
        return stitched_wav, concat_tokens, chunks

    def synthesize(
        self,
        text: str,
        *,
        speaker: str | int = "female",
        speed: float = 1.0,
        pitch_shift: float = 0.0,
        pitch_range: float = 6.0,
        max_steps: int | None = None,
        min_steps: int = 1,
        do_sample: bool = True,
        temperature: float = 0.8,
        top_k: int | None = 50,
        top_p: float | None = None,
        seed: int | None = None,
        chunk: bool = True,
        chunk_max_chars: int | None = None,
        chunk_max_secs: float = _DEFAULT_CHUNK_MAX_SECS,
        batch_size: int = 8,
        sentence_pause_ms: float = 200.0,
        clause_pause_ms: float = 70.0,
        paragraph_pause_ms: float = 350.0,
    ) -> tuple[np.ndarray, np.ndarray]:
        resolved_chars, chunk_step_cap = self._resolve_chunk_limits(
            chunk_max_chars=chunk_max_chars,
            chunk_max_secs=chunk_max_secs,
            max_steps=max_steps,
        )
        if chunk and (len(text.strip()) > resolved_chars or "\n" in text):
            wav, tokens, _ = self.synthesize_long(
                text,
                speaker=speaker,
                speed=speed,
                pitch_shift=pitch_shift,
                pitch_range=pitch_range,
                chunk_max_chars=resolved_chars,
                chunk_max_secs=chunk_max_secs,
                batch_size=batch_size,
                sentence_pause_ms=sentence_pause_ms,
                clause_pause_ms=clause_pause_ms,
                paragraph_pause_ms=paragraph_pause_ms,
                max_steps=max_steps,
                min_steps=min_steps,
                do_sample=do_sample,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                seed=seed,
            )
            return wav, tokens

        wavs, codes, _ = self.synthesize_batch(
            [text],
            speaker=speaker,
            speed=speed,
            pitch_shift=pitch_shift,
            pitch_range=pitch_range,
            max_steps=chunk_step_cap,
            min_steps=min_steps,
            do_sample=do_sample,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            seed=seed,
        )
        return wavs[0], codes[0]


OnnxTamilTTSTiny = OnnxIndicTTS
