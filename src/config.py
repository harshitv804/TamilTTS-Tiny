from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

from grapheme_tokenizer import DEFAULT_TOKENIZER_PATH, GraphemeTokenizer

SRC_DIR: Path = Path(__file__).resolve().parent
PROJECT_ROOT: Path = SRC_DIR.parent


def resolve_project_path(path: str | Path) -> Path:
    """Resolve relative paths against ``PROJECT_ROOT`` (outside ``src/``)."""
    p = Path(path)
    return p if p.is_absolute() else PROJECT_ROOT / p


def resolve_input_path(path: str | Path) -> Path:
    """Resolve an input path from CWD if present, else relative to ``PROJECT_ROOT``."""
    p = Path(path)
    if p.is_absolute() or p.exists():
        return p
    candidate = PROJECT_ROOT / p
    return candidate if candidate.exists() else p


def resolve_output_path(path: str | Path) -> Path:
    """Resolve an output path, keeping relative paths outside ``src/``."""
    p = Path(path)
    if p.is_absolute():
        return p
    cwd = Path.cwd().resolve()
    if cwd == SRC_DIR or cwd.is_relative_to(SRC_DIR):
        return PROJECT_ROOT / p
    return p

SUPPORTED_LANGS: tuple[str, ...] = ("en", "tam", "hin", "tel", "mal", "kan")

# Languages kept by ``IndicTTSCollator`` when a row exposes a ``language`` field.
TRAIN_LANGS: tuple[str, ...] = ("en", "tam")

SUPPORTED_SPEAKERS: tuple[str, ...] = ("male", "female")
SPEAKER_TO_ID: dict[str, int] = {
    speaker: idx for idx, speaker in enumerate(SUPPORTED_SPEAKERS)
}

# Dataset language labels are free-form ("en", "Tamil", "Hindi", ...).
_LANG_ALIASES: dict[str, str] = {
    "en": "en",
    "eng": "en",
    "english": "en",
    "ta": "tam",
    "tam": "tam",
    "tamil": "tam",
    "hi": "hin",
    "hin": "hin",
    "hindi": "hin",
    "te": "tel",
    "tel": "tel",
    "telugu": "tel",
    "ml": "mal",
    "mal": "mal",
    "malayalam": "mal",
    "kn": "kan",
    "kan": "kan",
    "kannada": "kan",
}


def normalize_lang(value: Any) -> str | None:
    """Canonicalise a dataset language label to one of ``SUPPORTED_LANGS``."""
    if value is None:
        return None
    key = str(value).strip().lower()
    if not key:
        return None
    return _LANG_ALIASES.get(key, key)


def is_train_lang(value: Any, langs: tuple[str, ...] = TRAIN_LANGS) -> bool:
    """Return True if a dataset ``language`` label belongs to ``langs``."""
    lang = normalize_lang(value)
    return lang is not None and lang in langs


@lru_cache(maxsize=1)
def tokenizer_vocab_size() -> int:
    """Vocabulary size read from the saved grapheme tokenizer (or default)."""
    if DEFAULT_TOKENIZER_PATH.exists():
        return GraphemeTokenizer.from_file(DEFAULT_TOKENIZER_PATH).vocab_size
    return GraphemeTokenizer().vocab_size


@dataclass
class Config:
    """Single source of truth for the discrete audio-token TamilTTS-Tiny model.

    The decoder is a single autoregressive (non-dual-AR) transformer: one causal
    decoder over time predicts all ``n_codebooks`` codebooks in parallel, using a
    MusicGen-style delay pattern. Total trainable parameters are ~7.3M.
    """

    # Text & conditioning
    vocab_size: int = field(default_factory=tokenizer_vocab_size)
    n_speakers: int = len(SUPPORTED_SPEAKERS)  # male, female
    train_langs: tuple[str, ...] = TRAIN_LANGS  # collator keeps only these languages

    # Transformer backbone
    dim: int = 192
    n_heads: int = 6
    n_enc_layers: int = 3
    n_dec_layers: int = 6
    ffn_dim: int = 544
    conv_kernel: int = 5
    max_text_len: int = 512
    max_audio_len: int = 2048
    rope_theta: float = 100_000.0
    text_mem_pe_scale: float = 0.25
    norm_eps: float = 1e-6
    dropout: float = 0.1
    qk_norm: bool = True

    # Audio codec / discrete tokens (matched to the 12 Hz IndicVocoder codec)
    sample_rate: int = 24000
    hop_length: int = 256  # mel/STFT hop used by the codec front-end
    n_fft: int = 1024
    win_length: int = 1024
    n_mels: int = 80
    codec_hop_length: int = 2000  # samples per codec frame -> 12 Hz (24 kHz / 2000)
    audio_target_rms: float = 0.10
    audio_max_peak: float = 0.95
    audio_max_gain: float = 10.0
    n_codebooks: int = 8
    codebook_size: int = 2048
    audio_emb_dim: int = 64
    prenet_dropout: float = 0.1
    use_delay_pattern: bool = True
    factorize_audio_head: bool = True
    tie_audio_head: bool = True

    # Prosody conditioning (speed / pitch_shift / pitch_range)
    cond_fourier_bins: int = 4
    cond_hidden_dim: int = 128

    codec_checkpoint: str = (
        r"C:\Users\TADASHI\Desktop\IndicVocoder\runs\codec_12hz"
        r"\export_step_0234000\generator.pt"
    )
    codec_config: str | None = None
    indic_vocoder_dir: str = r"C:\Users\TADASHI\Desktop\IndicVocoder"

    @property
    def codec_frame_rate(self) -> float:
        """Codec token rate in Hz (12.0 for the 12 Hz IndicVocoder codec)."""
        return self.sample_rate / self.codec_hop_length

    @property
    def head_dim(self) -> int:
        assert self.dim % self.n_heads == 0, "dim must be divisible by n_heads"
        return self.dim // self.n_heads

    @property
    def audio_pad_id(self) -> int:
        return self.codebook_size

    @property
    def audio_bos_id(self) -> int:
        return self.codebook_size + 1

    @property
    def audio_eos_id(self) -> int:
        return self.codebook_size + 2

    @property
    def audio_vocab_size(self) -> int:
        return self.codebook_size + 3

    @property
    def max_decoder_len(self) -> int:
        delay_extra = self.n_codebooks - 1 if self.use_delay_pattern else 0
        return self.max_audio_len + 1 + delay_extra


@dataclass
class TrainingConfig:
    """Training, optimization, logging, and checkpointing configuration."""

    # Data
    train_data_dir: str = r"F:\indic_audio_mixed_train"
    val_data_dir: str = r"F:\indic_audio_mixed_val"
    batch_size: int = 8
    eval_batch_size: int = 4
    shuffle: bool = True
    # Workers do CPU preprocessing (decode, resample, F0); the codec runs on
    # the GPU in the main process. 0 keeps everything in the main process.
    num_workers: int = 4
    # "cuda" runs batched Silero VAD in the main process. "cpu" moves VAD back
    # into the workers as a per-item call.
    vad_device: str = "cuda"
    # Drop clips > max_audio_seconds in IndicTTSCollator to avoid codec VRAM spikes.
    max_audio_seconds: float | None = 60.0

    # Optimization
    seed: int = 42
    num_epochs: int = 20
    num_training_steps: int | None = 135_000
    lr_adamw: float = 2e-4
    betas: tuple[float, float] = (0.9, 0.98)
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    use_bf16: bool = True
    use_lr_scheduler: bool = True
    lr_schedule: str = "cosine"
    min_lr_ratio: float = 0.05
    num_warmup_steps: int = 3000
    label_smoothing: float = 0.0

    # Logging & Checkpoints
    log_every: int = 500
    checkpoint_every: int = 2000
    log_dir: str = "logs"
    run_id: str | None = None
    checkpoint_dir: str = "checkpoints_v2"
    # Resume v2 cosine cooldown from step 100k.
    resume_from: str | None = "checkpoints_v2/step_100000.pt"
    load_optimizer: bool = True
