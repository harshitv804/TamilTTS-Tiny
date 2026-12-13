from __future__ import annotations

import io
import math
from typing import Any

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader

from components.codec import encode_waveforms, load_codec
from config import SPEAKER_TO_ID, Config, is_train_lang
from grapheme_tokenizer import DEFAULT_TOKENIZER_PATH, GraphemeTokenizer
from prosody import (
    batched_vad_speech_seconds,
    count_syllables,
    estimate_pitch,
    estimate_prosody,
    normalize_speed,
    speed_from_syllables,
)

_GENDER_ALIASES: dict[str, int] = {
    **SPEAKER_TO_ID,
    "m": SPEAKER_TO_ID["male"],
    "f": SPEAKER_TO_ID["female"],
    "0": 0,
    "1": 1,
}


def parse_speaker_id(gender: int | str) -> int:
    """Convert dataset gender label ('male'/'female', 'm'/'f', or 0/1) to speaker ID."""
    if isinstance(gender, bool):
        raise ValueError(f"Unsupported boolean gender value: {gender!r}")
    if isinstance(gender, int) or type(gender).__name__.startswith(("int", "uint")):
        speaker_id = int(gender)
        if speaker_id in (0, 1):
            return speaker_id
        raise ValueError(f"Speaker ID out of range [0, 1]: {speaker_id}")
    if isinstance(gender, str):
        key = gender.strip().lower()
        if key in _GENDER_ALIASES:
            return _GENDER_ALIASES[key]
    raise ValueError(f"Unsupported gender value: {gender!r}")


def is_supported_speaker(gender: Any) -> bool:
    """Return True if ``gender`` maps to a supported speaker ID."""
    try:
        parse_speaker_id(gender)
        return True
    except ValueError:
        return False


def is_valid_text(text: Any) -> bool:
    """Return True if ``text`` is a non-empty string the tokenizer can encode."""
    return isinstance(text, str) and bool(text.strip())


def _extract_waveform_and_sr(audio: Any, default_sr: int) -> tuple[torch.Tensor, int]:
    """Normalize HF Audio dict, torchcodec AudioDecoder, or raw array into 1D float32 tensor."""
    if isinstance(audio, dict):
        if audio.get("array") is not None:
            raw = audio["array"]
            sr = int(audio.get("sampling_rate", default_sr))
        else:
            raw_bytes = audio.get("bytes")
            source = io.BytesIO(raw_bytes) if raw_bytes is not None else audio["path"]
            raw, sr = sf.read(source, dtype="float32", always_2d=False)
            sr = int(sr)
    elif hasattr(audio, "get_all_samples"):
        # datasets >= 4.0 AudioDecoder (torchcodec)
        samples = audio.get_all_samples()
        raw = samples.data
        sr = int(getattr(samples, "sample_rate", default_sr))
    else:
        raw = audio
        sr = default_sr

    wav = torch.as_tensor(raw, dtype=torch.float32)
    if wav.ndim == 2:
        # Collapse channels to mono: handle [C, T] or [T, C]
        if wav.shape[0] <= 8 and wav.shape[1] > wav.shape[0]:
            wav = wav.mean(dim=0)
        else:
            wav = wav.mean(dim=-1)
    elif wav.ndim != 1:
        wav = wav.reshape(-1)
    return wav.contiguous(), sr


def _resample_1d(wav: torch.Tensor, orig_sr: int, target_sr: int) -> torch.Tensor:
    if orig_sr == target_sr:
        return wav
    try:
        import torchaudio.functional as AF

        return AF.resample(wav, orig_sr, target_sr)
    except ImportError:
        pass

    try:
        from scipy.signal import resample_poly

        gcd = math.gcd(int(orig_sr), int(target_sr))
        up = int(target_sr) // gcd
        down = int(orig_sr) // gcd
        resampled = resample_poly(wav.detach().cpu().numpy(), up, down)
        return torch.from_numpy(np.ascontiguousarray(resampled, dtype=np.float32))
    except ImportError:
        new_len = max(1, int(round(wav.shape[0] * target_sr / orig_sr)))
        return F.interpolate(
            wav.view(1, 1, -1),
            size=new_len,
            mode="linear",
            align_corners=False,
        ).view(-1)


def _normalize_loudness(
    wav: torch.Tensor,
    target_rms: float = 0.10,
    max_peak: float = 0.95,
    max_gain: float = 10.0,
) -> torch.Tensor:
    """Remove DC offset and scale active speech to a consistent RMS without clipping."""
    if wav.numel() == 0 or target_rms <= 0.0:
        return wav.clamp(-1.0, 1.0)

    wav = wav - wav.mean()
    peak = float(wav.abs().max())
    if peak < 1e-4:
        return wav.clamp(-1.0, 1.0)

    active = wav[wav.abs() >= 0.02 * peak]
    rms = float(
        active.pow(2).mean().sqrt() if active.numel() > 0 else wav.pow(2).mean().sqrt()
    )
    if rms < 1e-4:
        return wav.clamp(-1.0, 1.0)

    gain = min(target_rms / rms, max_gain, max_peak / peak)
    return (wav * gain).clamp(-1.0, 1.0)


class IndicTTSCollator:
    """DataLoader collate callable that encodes raw 24 kHz audio via the trained codec.

    Expects dataset rows with keys: ``text``, ``audio``, ``gender`` (and optional
    ``language``). Rows with unsupported speakers, invalid text, non-``train_langs``
    languages, or audio duration ``> max_audio_seconds`` (60 s by default) are
    dropped before batching. Returns tensors matching ``IndicTTS.forward(...)``:
      - ``text_ids``:     LongTensor [B, S]
      - ``text_mask``:    BoolTensor [B, S]
      - ``audio_tokens``: LongTensor [B, K, T_frames]
      - ``audio_mask``:   BoolTensor [B, T_frames]
      - ``speaker_ids``:  LongTensor [B] (0 = male, 1 = female)

    ``T_frames`` is the 12 Hz codec frame count (one frame = 2000 samples at
    24 kHz), so ``tail_silence_frames`` / ``codec_pad_frames`` are codec frames.
    """

    def __init__(
        self,
        cfg: Config | None = None,
        tokenizer: GraphemeTokenizer | None = None,
        codec: torch.nn.Module | None = None,
        codec_device: str | torch.device | None = None,
        tail_silence_frames: int = 2,
        codec_pad_frames: int = 4,
        encode: bool = True,
        vad: bool = True,
        max_audio_seconds: float | None = 60.0,
    ):
        self.cfg = cfg or Config()
        self.tail_silence_frames = max(0, int(tail_silence_frames))
        self.codec_pad_frames = max(0, int(codec_pad_frames))
        self.encode = bool(encode)
        self.max_audio_seconds = (
            None if max_audio_seconds is None else float(max_audio_seconds)
        )
        # An in-process collator must produce all controls itself, so it keeps
        # VAD even when the caller asked for the deferred-CUDA path.
        self.vad = bool(vad) or self.encode
        if tokenizer is not None:
            self.tokenizer = tokenizer
        elif DEFAULT_TOKENIZER_PATH.exists():
            self.tokenizer = GraphemeTokenizer.from_file(DEFAULT_TOKENIZER_PATH)
        else:
            self.tokenizer = GraphemeTokenizer()

        if not self.encode:
            self.codec = None
            return

        if codec is None:
            device = (
                torch.device(codec_device)
                if codec_device is not None
                else torch.device("cuda" if torch.cuda.is_available() else "cpu")
            )
            self.codec, _, _ = load_codec(
                self.cfg.codec_checkpoint,
                config_path=self.cfg.codec_config,
                device=device,
                indic_vocoder_dir=self.cfg.indic_vocoder_dir,
            )
        else:
            self.codec = codec.eval()
            for param in self.codec.parameters():
                param.requires_grad_(False)
            if codec_device is not None:
                self.codec = self.codec.to(torch.device(codec_device))

        if getattr(self.codec, "sample_rate", self.cfg.sample_rate) != self.cfg.sample_rate:
            raise ValueError(
                f"Codec sample_rate ({self.codec.sample_rate}) != cfg.sample_rate ({self.cfg.sample_rate})"
            )
        if getattr(self.codec, "hop_length", self.cfg.codec_hop_length) != self.cfg.codec_hop_length:
            raise ValueError(
                f"Codec hop_length ({self.codec.hop_length}) != cfg.codec_hop_length ({self.cfg.codec_hop_length})"
            )
        if getattr(self.codec, "n_codebooks", self.cfg.n_codebooks) != self.cfg.n_codebooks:
            raise ValueError(
                f"Codec n_codebooks ({self.codec.n_codebooks}) != cfg.n_codebooks ({self.cfg.n_codebooks})"
            )
        if getattr(self.codec, "codebook_size", self.cfg.codebook_size) != self.cfg.codebook_size:
            raise ValueError(
                f"Codec codebook_size ({self.codec.codebook_size}) != cfg.codebook_size ({self.cfg.codebook_size})"
            )

    def _empty_batch(self) -> dict[str, torch.Tensor]:
        return {
            "text_ids": torch.empty((0, 0), dtype=torch.long),
            "text_mask": torch.empty((0, 0), dtype=torch.bool),
            "audio_tokens": torch.empty((0, self.cfg.n_codebooks, 0), dtype=torch.long),
            "audio_mask": torch.empty((0, 0), dtype=torch.bool),
            "speaker_ids": torch.empty((0,), dtype=torch.long),
            "speed": torch.empty((0,), dtype=torch.float32),
            "pitch_shift": torch.empty((0,), dtype=torch.float32),
            "pitch_range": torch.empty((0,), dtype=torch.float32),
        }

    @torch.no_grad()
    def __call__(self, batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        candidates = [
            item
            for item in batch
            if is_supported_speaker(item["gender"])
            and is_valid_text(item.get("text"))
            and (
                item.get("language") is None
                or is_train_lang(item["language"], self.cfg.train_langs)
            )
        ]
        if not candidates:
            return self._empty_batch()

        hop = self.cfg.codec_hop_length
        effective_tail_frames = min(
            self.tail_silence_frames, max(0, self.cfg.max_audio_len - 1)
        )
        max_raw_wav_len = max(
            hop, (self.cfg.max_audio_len - effective_tail_frames) * hop
        )

        kept_items: list[dict[str, Any]] = []
        extracted_wavs: list[torch.Tensor] = []
        for item in candidates:
            wav, sr = _extract_waveform_and_sr(item["audio"], self.cfg.sample_rate)
            if sr <= 0:
                continue
            if (
                self.max_audio_seconds is not None
                and wav.numel() > self.max_audio_seconds * sr
            ):
                continue
            if sr != self.cfg.sample_rate:
                wav = _resample_1d(wav, sr, self.cfg.sample_rate)
                if (
                    self.max_audio_seconds is not None
                    and wav.numel() > self.max_audio_seconds * self.cfg.sample_rate
                ):
                    continue
            if wav.numel() > max_raw_wav_len:
                wav = wav[:max_raw_wav_len]
            kept_items.append(item)
            extracted_wavs.append(wav)

        if not kept_items:
            return self._empty_batch()

        texts = [item["text"] for item in kept_items]
        batch_ids, batch_masks = self.tokenizer.batch_encode(
            texts,
            add_bos=False,
            add_eos=True,
            max_len=self.cfg.max_text_len,
        )
        text_ids = torch.tensor(batch_ids, dtype=torch.long)
        text_mask = torch.tensor(batch_masks, dtype=torch.bool)

        speaker_ids = torch.tensor(
            [parse_speaker_id(item["gender"]) for item in kept_items],
            dtype=torch.long,
        )

        wavs: list[torch.Tensor] = []
        frame_lengths: list[int] = []
        raw_lengths: list[int] = []
        prosody_rows: list[dict[str, float]] = []
        syllable_counts: list[int] = []
        pitch_rows: list[dict[str, float]] = []
        for i, (item, wav) in enumerate(zip(kept_items, extracted_wavs)):
            wav = _normalize_loudness(
                wav,
                target_rms=self.cfg.audio_target_rms,
                max_peak=self.cfg.audio_max_peak,
                max_gain=self.cfg.audio_max_gain,
            )
            raw_lengths.append(int(wav.numel()))
            if self.vad:
                prosody_rows.append(
                    estimate_prosody(
                        wav,
                        sr=self.cfg.sample_rate,
                        gender=int(speaker_ids[i]),
                        text=item["text"],
                    )
                )
            else:
                syllable_counts.append(count_syllables(item["text"]))
                pitch_rows.append(
                    estimate_pitch(
                        wav,
                        sr=self.cfg.sample_rate,
                        gender=int(speaker_ids[i]),
                    )
                )

            if wav.numel() < hop:
                wav = F.pad(wav, (0, hop - wav.numel()))
            rem = wav.numel() % hop
            if rem != 0:
                wav = F.pad(wav, (0, hop - rem))
            if effective_tail_frames > 0:
                wav = F.pad(wav, (0, effective_tail_frames * hop))

            wavs.append(wav)
            frame_lengths.append(wav.numel() // hop)

        wav_padded = pad_sequence(wavs, batch_first=True, padding_value=0.0)
        max_frames = wav_padded.size(-1) // hop
        audio_mask = (
            torch.arange(max_frames, dtype=torch.long)[None, :]
            < torch.tensor(frame_lengths, dtype=torch.long)[:, None]
        )

        # Pad past max_frames and encode without frame_mask so AudioEncoder's
        # right-side receptive field sees continuous trailing silence instead of
        # a hard mask edge that leaks sequence end to cb0_head.
        wav_for_codec = (
            F.pad(wav_padded, (0, self.codec_pad_frames * hop))
            if self.codec_pad_frames > 0
            else wav_padded
        )

        if self.vad:
            prosody = {
                "speed": torch.tensor(
                    [row["speed"] for row in prosody_rows], dtype=torch.float32
                ),
                "pitch_shift": torch.tensor(
                    [row["pitch_shift"] for row in prosody_rows], dtype=torch.float32
                ),
                "pitch_range": torch.tensor(
                    [row["pitch_range"] for row in prosody_rows], dtype=torch.float32
                ),
            }
        else:
            # The train loop runs VAD on CUDA and fills ``speed`` from these.
            prosody = {
                "syllables": torch.tensor(syllable_counts, dtype=torch.long),
                "vad_lengths": torch.tensor(raw_lengths, dtype=torch.long),
                "pitch_shift": torch.tensor(
                    [row["pitch_shift"] for row in pitch_rows], dtype=torch.float32
                ),
                "pitch_range": torch.tensor(
                    [row["pitch_range"] for row in pitch_rows], dtype=torch.float32
                ),
            }

        if not self.encode:
            # CPU-only batch: hand the padded waveforms to the train loop, which
            # runs the codec on the GPU. Keeping the codec out of DataLoader
            # workers lets us use num_workers > 0 without CUDA in each worker.
            return {
                "text_ids": text_ids,
                "text_mask": text_mask,
                "audio_mask": audio_mask,
                "speaker_ids": speaker_ids,
                "wav": wav_for_codec,
                "max_frames": int(max_frames),
                **prosody,
            }

        codes = encode_waveforms(
            self.codec, wav_for_codec.unsqueeze(1), frame_mask=None
        )[:, :, :max_frames].cpu()
        codes = codes.masked_fill(~audio_mask.unsqueeze(1), self.cfg.audio_pad_id)

        return {
            "text_ids": text_ids,
            "text_mask": text_mask,
            "audio_tokens": codes,
            "audio_mask": audio_mask,
            "speaker_ids": speaker_ids,
            **prosody,
        }


@torch.no_grad()
def encode_batch_to_tokens(
    batch: dict[str, Any],
    codec: torch.nn.Module,
    audio_pad_id: int,
) -> dict[str, Any]:
    """Encode a CPU collate batch's padded waveforms into codec tokens on the GPU.

    Consumes ``batch["wav"]`` / ``batch["max_frames"]`` and adds
    ``batch["audio_tokens"]`` ``[B, K, T]``. The batch tensors must already be on
    the codec's device.
    """
    wav = batch.pop("wav")
    max_frames = int(batch.pop("max_frames"))
    codes = encode_waveforms(codec, wav.unsqueeze(1), frame_mask=None)[
        :, :, :max_frames
    ]
    audio_mask = batch["audio_mask"]
    batch["audio_tokens"] = codes.masked_fill(~audio_mask.unsqueeze(1), audio_pad_id)
    return batch


def apply_batched_vad(
    batch: dict[str, Any],
    sr: int,
    vad_device: str | torch.device,
) -> dict[str, Any]:
    """Run batched Silero VAD on ``vad_device`` and fill the normalized speed.

    Consumes ``syllables`` and ``vad_lengths`` from the CPU collator. The batch
    tensors must already be on the compute device.
    """
    syllables = batch.pop("syllables")
    lengths = batch.pop("vad_lengths")
    wav = batch["wav"]
    seconds = batched_vad_speech_seconds(
        wav, sr=sr, lengths=lengths, device=vad_device
    )
    speeds = [
        normalize_speed(speed_from_syllables(int(s), float(t)))
        for s, t in zip(syllables.cpu(), seconds)
    ]
    batch["speed"] = torch.tensor(speeds, dtype=torch.float32, device=wav.device)
    return batch


def create_dataloader(
    dataset: Any,
    cfg: Config | None = None,
    tokenizer: GraphemeTokenizer | None = None,
    codec: torch.nn.Module | None = None,
    codec_device: str | torch.device | None = None,
    batch_size: int = 16,
    shuffle: bool = True,
    num_workers: int = 0,
    pin_memory: bool = False,
    drop_last: bool = False,
    encode: bool = True,
    vad: bool = True,
    worker_init_fn: Any | None = None,
    max_audio_seconds: float | None = 60.0,
) -> DataLoader:
    """Create a DataLoader with ``IndicTTSCollator``.

    With ``encode=False`` the collator returns padded waveforms instead of codec
    tokens, so workers do only CPU work and the caller encodes on the GPU. This
    is what makes ``num_workers > 0`` useful: the codec stays on the GPU instead
    of running on every worker's CPU.
    """
    if not encode:
        codec = None
        codec_device = None
    elif codec_device is None and codec is None and num_workers > 0:
        codec_device = "cpu"
    collate_fn = IndicTTSCollator(
        cfg=cfg,
        tokenizer=tokenizer,
        codec=codec,
        codec_device=codec_device,
        encode=encode,
        vad=vad,
        max_audio_seconds=max_audio_seconds,
    )
    loader_kwargs: dict[str, Any] = {}
    if num_workers > 0:
        loader_kwargs["persistent_workers"] = True
        loader_kwargs["prefetch_factor"] = 4
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=drop_last,
        collate_fn=collate_fn,
        worker_init_fn=worker_init_fn,
        **loader_kwargs,
    )
