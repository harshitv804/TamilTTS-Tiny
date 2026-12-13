"""Prosody controls derived from audio and text for TTS conditioning.

The training corpus exposes ``text``, ``audio``, ``gender`` and ``language``.
Three continuous controls are derived:

* ``speed``: articulation rate in syllables per second, the syllable count of
  the text divided by the speech duration Silero VAD finds in the waveform.
  Silence is excluded, so this is an articulation rate, not a whole-clip rate.
* ``pitch_shift``: median F0 in semitones relative to the speaker's gender
  reference (``0`` means the speaker's natural pitch).
* ``pitch_range``: F0 span from p10 to p90 in semitones, a measure of intonation
  range.

Each value is normalized to about [-2, 2] so the model can consume it with
Fourier features. The collator and ``infer.py`` call the same helpers, so
training and inference stay aligned.
"""

from __future__ import annotations

import math
import re
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

# Reference speaking rate (syllables/second) for a neutral ``speed`` control.
SPEED_REF_HZ: float = 4.5
SPEED_NORM_SCALE: float = 2.0
SPEED_MIN_HZ: float = 1.0
SPEED_MAX_HZ: float = 10.0
MIN_SPEECH_SECONDS: float = 0.1

# Silero VAD only supports 8 kHz and 16 kHz.
VAD_SAMPLE_RATE: int = 16000

# Median F0 references for male (0) / female (1) speakers.
PITCH_REF_HZ: tuple[float, float] = (110.0, 200.0)
PITCH_SHIFT_NORM_SCALE: float = 12.0
PITCH_RANGE_NORM_SCALE: float = 12.0
DEFAULT_PITCH_RANGE_SEMITONES: float = 6.0

MIN_F0_HZ: float = 60.0
MAX_F0_HZ: float = 500.0

_CLAMP = 2.0

# (independent vowel range, consonant range, virama codepoint) per script.
_INDIC_SCRIPTS: tuple[tuple[tuple[int, int], tuple[int, int], int], ...] = (
    ((0x0B85, 0x0B94), (0x0B95, 0x0BB9), 0x0BCD),  # Tamil
    ((0x0905, 0x0914), (0x0915, 0x0939), 0x094D),  # Devanagari
    ((0x0C05, 0x0C14), (0x0C15, 0x0C39), 0x0C4D),  # Telugu
    ((0x0C85, 0x0C94), (0x0C95, 0x0CB9), 0x0CCD),  # Kannada
    ((0x0D05, 0x0D14), (0x0D15, 0x0D39), 0x0D4D),  # Malayalam
)

_VAD_MODEL = None
_VAD_MODELS: dict[str, Any] = {}


def _as_tensor(wav: Any) -> torch.Tensor:
    if isinstance(wav, torch.Tensor):
        wav = wav.detach().cpu().float()
    else:
        wav = torch.as_tensor(np.asarray(wav), dtype=torch.float32)
    return wav.reshape(-1)


def _get_vad():
    """Load and cache the Silero VAD JIT model on CPU."""
    global _VAD_MODEL
    if _VAD_MODEL is None:
        try:
            from silero_vad import load_silero_vad
        except ImportError as exc:  # pragma: no cover - dependency guard
            raise ImportError(
                "speed estimation requires the 'silero-vad' package. Install it "
                "with: uv pip install --no-deps silero-vad"
            ) from exc
        _VAD_MODEL = load_silero_vad()
    return _VAD_MODEL


def _resample_to_vad_rate(wav: torch.Tensor, sr: int) -> torch.Tensor:
    if sr == VAD_SAMPLE_RATE:
        return wav
    from scipy.signal import resample_poly

    gcd = math.gcd(int(sr), VAD_SAMPLE_RATE)
    up = VAD_SAMPLE_RATE // gcd
    down = int(sr) // gcd
    out = resample_poly(wav.numpy(), up, down)
    return torch.from_numpy(np.ascontiguousarray(out, dtype=np.float32))


@torch.no_grad()
def vad_speech_seconds(wav: Any, sr: int = 24000) -> float:
    """Total voiced duration in seconds, estimated by Silero VAD."""
    wav_t = _as_tensor(wav)
    if wav_t.numel() == 0:
        return 0.0
    peak = float(wav_t.abs().max())
    if peak > 1.0:
        wav_t = wav_t / peak
    wav_t = _resample_to_vad_rate(wav_t, sr)

    try:
        from silero_vad import get_speech_timestamps
    except ImportError as exc:  # pragma: no cover - dependency guard
        raise ImportError(
            "speed estimation requires the 'silero-vad' package. Install it "
            "with: uv pip install --no-deps silero-vad"
        ) from exc

    model = _get_vad()
    model.reset_states()
    segments = get_speech_timestamps(
        wav_t, model, sampling_rate=VAD_SAMPLE_RATE, return_seconds=True
    )
    return float(sum(seg["end"] - seg["start"] for seg in segments))


def _get_vad_on(device: Any) -> Any:
    """Load and cache one Silero VAD JIT model per device."""
    key = str(device)
    if key not in _VAD_MODELS:
        try:
            from silero_vad import load_silero_vad
        except ImportError as exc:  # pragma: no cover - dependency guard
            raise ImportError(
                "speed estimation requires the 'silero-vad' package. Install it "
                "with: uv pip install --no-deps silero-vad"
            ) from exc
        _VAD_MODELS[key] = load_silero_vad().to(device).eval()
    return _VAD_MODELS[key]


@torch.no_grad()
def batched_vad_speech_seconds(
    wavs: torch.Tensor,
    sr: int,
    lengths: torch.Tensor | None = None,
    device: str | torch.device = "cuda",
) -> list[float]:
    """Voiced seconds for each row of a padded waveform batch ``[B, N]``.

    The recurrent model runs once per 512-sample window with all rows batched on
    ``device``. Silero's own timestamp helper then converts the probabilities to
    durations, so smoothing matches the single-clip path.
    """
    try:
        from silero_vad import get_speech_timestamps_from_probs
    except ImportError as exc:  # pragma: no cover - dependency guard
        raise ImportError(
            "speed estimation requires the 'silero-vad' package. Install it "
            "with: uv pip install --no-deps silero-vad"
        ) from exc

    wavs = wavs.detach().cpu().float()
    B = wavs.shape[0]
    if B == 0:
        return []

    x16: list[torch.Tensor] = []
    for i in range(B):
        w = wavs[i]
        if lengths is not None:
            w = w[: int(lengths[i].item())]
        if sr != VAD_SAMPLE_RATE:
            w = _resample_to_vad_rate(w, sr)
        x16.append(w)

    win = 512
    nwin = max(1, (max(w.numel() for w in x16) + win - 1) // win)
    frames = torch.zeros((B, nwin * win), dtype=torch.float32)
    for i, w in enumerate(x16):
        frames[i, : w.numel()] = w

    model = _get_vad_on(device)
    model.reset_states()
    chunks = frames.view(B, nwin, win).to(device)
    probs: list[torch.Tensor] = []
    for t in range(nwin):
        probs.append(model(chunks[:, t], VAD_SAMPLE_RATE))
    probs_t = torch.cat(probs, dim=1).cpu()

    seconds: list[float] = []
    for i, w in enumerate(x16):
        ts = get_speech_timestamps_from_probs(
            probs_t[i].tolist(),
            sampling_rate=VAD_SAMPLE_RATE,
            return_seconds=True,
            audio_length_samples=w.numel(),
        )
        seconds.append(float(sum(seg["end"] - seg["start"] for seg in ts)))
    return seconds


def _count_latin_syllables(text: str) -> int:
    """English-style syllable count via vowel groups."""
    total = 0
    for word in re.findall(r"[a-z]+", text.lower()):
        groups = re.findall(r"[aeiouy]+", word)
        n = len(groups)
        if n > 1 and word.endswith("e") and not word.endswith(("le", "ee")):
            n -= 1
        total += max(1, n)
    return total


def _count_indic_syllables(
    text: str,
    vowel_range: tuple[int, int],
    cons_range: tuple[int, int],
    virama: int,
) -> int:
    """Count one syllable per base letter and independent vowel, minus one per virama."""
    n = 0
    for ch in text:
        cp = ord(ch)
        if vowel_range[0] <= cp <= vowel_range[1]:
            n += 1
        elif cons_range[0] <= cp <= cons_range[1]:
            n += 1
        elif cp == virama:
            n -= 1
    return max(0, n)


def count_syllables(text: str | None, language: str | None = None) -> int:
    """Count syllables in mixed Latin and Indic text.

    The count is script based, so mixed-language strings work. ``language`` is
    accepted for callers that pass it but is not needed.
    """
    if not text:
        return 0
    total = _count_latin_syllables(text)
    for vowel_range, cons_range, virama in _INDIC_SCRIPTS:
        total += _count_indic_syllables(text, vowel_range, cons_range, virama)
    return total


def speed_from_syllables(syllables: int, speech_seconds: float) -> float:
    """Raw syllables per second from a syllable count and VAD speech duration."""
    if syllables >= 1 and speech_seconds >= MIN_SPEECH_SECONDS:
        return float(
            np.clip(syllables / speech_seconds, SPEED_MIN_HZ, SPEED_MAX_HZ)
        )
    return SPEED_REF_HZ


@torch.no_grad()
def estimate_f0(
    wav: torch.Tensor,
    sr: int = 24000,
    win: int = 1024,
    hop: int = 240,
    fmin: float = MIN_F0_HZ,
    fmax: float = MAX_F0_HZ,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Estimate per-frame F0 and a voiced mask via normalized autocorrelation.

    Returns ``(f0_hz [N], voiced [N])``.  Unvoiced frames are still assigned an
    F0 value but should be filtered with ``voiced``.
    """
    wav = _as_tensor(wav)
    if wav.numel() < win:
        pad = win - wav.numel()
        wav = F.pad(wav, (0, pad))

    frames = wav.unfold(0, win, hop)
    frames = frames - frames.mean(dim=1, keepdim=True)
    window = torch.hann_window(win, device=frames.device)
    frames = frames * window

    nfft = 1 << (2 * win - 1).bit_length()
    spec = torch.fft.rfft(frames, n=nfft)
    ac = torch.fft.irfft(spec.real.pow(2) + spec.imag.pow(2), n=nfft)[:, :win]
    ac = ac / ac[:, :1].clamp_min(1e-8)

    min_lag = max(2, int(sr / fmax))
    max_lag = min(win - 1, int(sr / fmin))
    if max_lag <= min_lag:
        return torch.full((frames.size(0),), 0.0), torch.zeros(
            frames.size(0), dtype=torch.bool
        )

    seg = ac[:, min_lag : max_lag + 1]
    peak_val, peak_idx = seg.max(dim=1)
    f0 = sr / (min_lag + peak_idx).float().clamp_min(1.0)
    f0 = f0.clamp(fmin, fmax)

    rms = frames.pow(2).mean(dim=1).sqrt()
    voiced = (peak_val > 0.30) & (rms > 0.05 * rms.max().clamp_min(1e-6))
    return f0, voiced


def normalize_speed(rate_hz: float) -> float:
    """Map a syllables/second rate to a neutral-centered control value."""
    value = (float(rate_hz) - SPEED_REF_HZ) / SPEED_NORM_SCALE
    return float(np.clip(value, -_CLAMP, _CLAMP))


def normalize_pitch_shift(semitones: float) -> float:
    """Map a semitone shift (relative to the speaker reference) to a control."""
    value = float(semitones) / PITCH_SHIFT_NORM_SCALE
    return float(np.clip(value, -_CLAMP, _CLAMP))


def normalize_pitch_range(semitones: float) -> float:
    """Map an F0 span in semitones to a non-negative control value."""
    value = float(semitones) / PITCH_RANGE_NORM_SCALE
    return float(np.clip(value, 0.0, _CLAMP))


def _pitch_reference(gender: int | str | None) -> float:
    if isinstance(gender, str):
        key = gender.strip().lower()
        if key in ("male", "m", "0"):
            gender = 0
        elif key in ("female", "f", "1"):
            gender = 1
        else:
            gender = None
    if gender in (0, 1):
        return PITCH_REF_HZ[int(gender)]
    return 0.5 * (PITCH_REF_HZ[0] + PITCH_REF_HZ[1])


@torch.no_grad()
def estimate_pitch(
    wav: Any,
    sr: int = 24000,
    gender: int | str | None = None,
) -> dict[str, float]:
    """Derive pitch shift and pitch range controls from a waveform."""
    wav_t = _as_tensor(wav)
    # Pitch is a global statistic; a center crop caps the frames analyzed on long clips.
    pitch_wav = wav_t
    max_samples = int(30 * sr)
    if pitch_wav.numel() > max_samples:
        start = (pitch_wav.numel() - max_samples) // 2
        pitch_wav = pitch_wav[start : start + max_samples]

    f0, voiced = estimate_f0(pitch_wav, sr=sr)
    f0v = f0[voiced]
    ref_hz = _pitch_reference(gender)

    if f0v.numel() >= 5:
        median_hz = float(f0v.median())
        p10, p90 = torch.quantile(
            f0v, torch.tensor([0.10, 0.90], dtype=torch.float32)
        ).tolist()
        pitch_shift_st = 12.0 * math.log2(max(median_hz, 1.0) / ref_hz)
        pitch_range_st = 12.0 * math.log2(max(p90, 1.0) / max(p10, 1.0))
    else:
        pitch_shift_st = 0.0
        pitch_range_st = DEFAULT_PITCH_RANGE_SEMITONES

    pitch_shift_st = float(np.clip(pitch_shift_st, -24.0, 24.0))
    pitch_range_st = float(np.clip(pitch_range_st, 0.0, 24.0))
    return {
        "pitch_shift_raw": pitch_shift_st,
        "pitch_range_raw": pitch_range_st,
        "pitch_shift": normalize_pitch_shift(pitch_shift_st),
        "pitch_range": normalize_pitch_range(pitch_range_st),
    }


@torch.no_grad()
def estimate_prosody(
    wav: Any,
    sr: int = 24000,
    gender: int | str | None = None,
    text: str | None = None,
) -> dict[str, float]:
    """Derive raw and normalized prosody controls from audio and text."""
    wav_t = _as_tensor(wav)
    if wav_t.numel() == 0:
        return _neutral_prosody()

    syllables = count_syllables(text)
    speech_seconds = vad_speech_seconds(wav_t, sr=sr)
    speed_hz = speed_from_syllables(syllables, speech_seconds)

    return {
        "speed_raw": speed_hz,
        "speed": normalize_speed(speed_hz),
        **estimate_pitch(wav_t, sr=sr, gender=gender),
    }


def _neutral_prosody() -> dict[str, float]:
    return {
        "speed_raw": SPEED_REF_HZ,
        "pitch_shift_raw": 0.0,
        "pitch_range_raw": DEFAULT_PITCH_RANGE_SEMITONES,
        "speed": 0.0,
        "pitch_shift": 0.0,
        "pitch_range": normalize_pitch_range(DEFAULT_PITCH_RANGE_SEMITONES),
    }


def prosody_from_values(
    speed: float = 1.0,
    pitch_shift: float = 0.0,
    pitch_range: float = DEFAULT_PITCH_RANGE_SEMITONES,
) -> dict[str, float]:
    """Convert user-facing inference controls to normalized model inputs.

    Args:
        speed: speaking-rate multiplier (``1.0`` = neutral).
        pitch_shift: semitones relative to the speaker's natural pitch.
        pitch_range: intonation span in semitones.
    """
    return {
        "speed_raw": SPEED_REF_HZ * float(speed),
        "pitch_shift_raw": float(pitch_shift),
        "pitch_range_raw": float(pitch_range),
        "speed": normalize_speed(SPEED_REF_HZ * float(speed)),
        "pitch_shift": normalize_pitch_shift(pitch_shift),
        "pitch_range": normalize_pitch_range(pitch_range),
    }
