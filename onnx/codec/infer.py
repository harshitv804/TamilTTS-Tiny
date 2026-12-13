
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import onnxruntime as ort

DEFAULT_CODEC_DIR = Path(__file__).resolve().parent / "models"
CPU_PROVIDERS: tuple[str, ...] = ("CPUExecutionProvider",)


@dataclass(frozen=True)
class CodecMetadata:
    sample_rate: int = 24000
    hop_length: int = 2000
    n_codebooks: int = 8
    codebook_size: int = 2048
    precision: str = "fp16"


def _build_session(
    model_path: str | Path,
    *,
    intra_threads: int | None = None,
    inter_threads: int | None = None,
) -> ort.InferenceSession:
    levels = (
        ort.GraphOptimizationLevel.ORT_ENABLE_ALL,
        ort.GraphOptimizationLevel.ORT_ENABLE_BASIC,
        ort.GraphOptimizationLevel.ORT_DISABLE_ALL,
    )
    last_exc: Exception | None = None
    for level in levels:
        opts = ort.SessionOptions()
        opts.graph_optimization_level = level
        if intra_threads is not None:
            opts.intra_op_num_threads = int(intra_threads)
        if inter_threads is not None:
            opts.inter_op_num_threads = int(inter_threads)
            if int(inter_threads) == 1:
                opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        try:
            return ort.InferenceSession(
                str(model_path),
                sess_options=opts,
                providers=list(CPU_PROVIDERS),
            )
        except Exception as exc:
            last_exc = exc
    assert last_exc is not None
    raise last_exc


def _numpy_dtype_from_ort(ort_type: str) -> np.dtype:
    if "float16" in ort_type:
        return np.dtype(np.float16)
    if "float" in ort_type:
        return np.dtype(np.float32)
    if "int64" in ort_type:
        return np.dtype(np.int64)
    if "int32" in ort_type:
        return np.dtype(np.int32)
    if "bool" in ort_type:
        return np.dtype(np.bool_)
    return np.dtype(np.float32)


def _read_codec_metadata(
    sessions: Sequence[ort.InferenceSession],
    config_path: str | Path | None = None,
) -> CodecMetadata:
    raw: dict[str, object] = {}
    for sess in sessions:
        meta = sess.get_modelmeta().custom_metadata_map
        for k in ("sample_rate", "hop_length", "n_codebooks", "codebook_size", "precision"):
            if k in meta and k not in raw:
                raw[k] = meta[k]

    if config_path is not None and Path(config_path).is_file():
        cfg_json = json.loads(Path(config_path).read_text(encoding="utf-8"))
        for k in ("sample_rate", "hop_length", "n_codebooks", "codebook_size", "precision"):
            if k in cfg_json and cfg_json[k] is not None:
                raw.setdefault(k, cfg_json[k])

    return CodecMetadata(
        sample_rate=int(raw.get("sample_rate", 24000)),
        hop_length=int(raw.get("hop_length", 2000)),
        n_codebooks=int(raw.get("n_codebooks", 8)),
        codebook_size=int(raw.get("codebook_size", 2048)),
        precision=str(raw.get("precision", "fp16")),
    )


class OnnxAudioCodec:

    def __init__(
        self,
        encoder_path: str | Path | None = None,
        decoder_path: str | Path | None = None,
        *,
        config_path: str | Path | None = None,
        intra_threads: int | None = None,
        inter_threads: int | None = None,
    ):
        if encoder_path is None and decoder_path is None:
            raise ValueError("Provide at least one of encoder_path or decoder_path")

        self.encoder_session: ort.InferenceSession | None = (
            _build_session(
                encoder_path,
                intra_threads=intra_threads,
                inter_threads=inter_threads,
            )
            if encoder_path is not None
            else None
        )
        self.decoder_session: ort.InferenceSession | None = (
            _build_session(
                decoder_path,
                intra_threads=intra_threads,
                inter_threads=inter_threads,
            )
            if decoder_path is not None
            else None
        )

        sessions = [
            s for s in (self.encoder_session, self.decoder_session) if s is not None
        ]
        if config_path is None:
            cfg_candidate = Path(encoder_path or decoder_path).parent / "codec_config.json"
            if cfg_candidate.is_file():
                config_path = cfg_candidate
        self.metadata = _read_codec_metadata(sessions, config_path=config_path)

        self._enc_in_name = (
            self.encoder_session.get_inputs()[0].name
            if self.encoder_session is not None
            else "wav"
        )
        self._enc_in_dtype = (
            _numpy_dtype_from_ort(self.encoder_session.get_inputs()[0].type)
            if self.encoder_session is not None
            else np.dtype(np.float32)
        )
        self._dec_in_name = (
            self.decoder_session.get_inputs()[0].name
            if self.decoder_session is not None
            else "codes"
        )

    @property
    def sample_rate(self) -> int:
        return self.metadata.sample_rate

    @property
    def hop_length(self) -> int:
        return self.metadata.hop_length

    @property
    def n_codebooks(self) -> int:
        return self.metadata.n_codebooks

    @property
    def codebook_size(self) -> int:
        return self.metadata.codebook_size

    @property
    def providers(self) -> list[str]:
        sess = self.decoder_session or self.encoder_session
        return sess.get_providers() if sess is not None else []

    @classmethod
    def from_dir(
        cls,
        model_dir: str | Path = DEFAULT_CODEC_DIR,
        *,
        load_encoder: bool = True,
        load_decoder: bool = True,
        intra_threads: int | None = None,
        inter_threads: int | None = None,
    ) -> OnnxAudioCodec:
        root = Path(model_dir)
        cfg_path = root / "codec_config.json"
        enc_name = "codec_encoder_fp16.onnx"
        dec_name = "codec_decoder_fp16.onnx"
        if cfg_path.is_file():
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            enc_name = cfg.get("encoder_file") or enc_name
            dec_name = cfg.get("decoder_file") or dec_name

        enc_path = root / enc_name if load_encoder else None
        dec_path = root / dec_name if load_decoder else None
        if enc_path is not None and not enc_path.is_file():
            raise FileNotFoundError(f"Codec encoder ONNX not found: {enc_path}")
        if dec_path is not None and not dec_path.is_file():
            raise FileNotFoundError(f"Codec decoder ONNX not found: {dec_path}")

        return cls(
            encoder_path=enc_path,
            decoder_path=dec_path,
            config_path=cfg_path if cfg_path.is_file() else None,
            intra_threads=intra_threads,
            inter_threads=inter_threads,
        )

    @classmethod
    def from_pretrained(
        cls,
        model_dir: str | Path | None = None,
        *,
        load_encoder: bool = True,
        load_decoder: bool = True,
        intra_threads: int | None = None,
        inter_threads: int | None = None,
    ) -> OnnxAudioCodec:
        return cls.from_dir(
            DEFAULT_CODEC_DIR if model_dir is None else model_dir,
            load_encoder=load_encoder,
            load_decoder=load_decoder,
            intra_threads=intra_threads,
            inter_threads=inter_threads,
        )

    def encode(
        self,
        wav: np.ndarray,
        *,
        pad_to_hop: bool = True,
        return_lengths: bool = False,
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
        if self.encoder_session is None:
            raise RuntimeError("Codec encoder session was not loaded")

        arr = np.asarray(wav)
        if arr.ndim == 1:
            arr = arr[None, None, :]
        elif arr.ndim == 2:
            arr = arr[:, None, :]
        elif arr.ndim != 3 or arr.shape[1] != 1:
            raise ValueError(
                f"Expected waveform of shape (N,), (B, N), or (B, 1, N); got {arr.shape}"
            )
        if arr.shape[-1] == 0:
            raise ValueError("Cannot encode empty waveform")

        hop = self.hop_length
        raw_samples = arr.shape[-1]
        rem = raw_samples % hop
        if rem != 0:
            if not pad_to_hop:
                raise ValueError(
                    f"Waveform length {raw_samples} must be divisible by hop_length {hop}"
                )
            arr = np.pad(arr, ((0, 0), (0, 0), (0, hop - rem)), mode="constant")

        wav_in = np.ascontiguousarray(arr, dtype=self._enc_in_dtype)
        codes = self.encoder_session.run(None, {self._enc_in_name: wav_in})[0]
        codes = np.asarray(codes, dtype=np.int64)
        if return_lengths:
            n_frames = int(math.ceil(raw_samples / hop))
            lengths = np.full((codes.shape[0],), n_frames, dtype=np.int64)
            return codes, lengths
        return codes

    def decode(
        self,
        codes: np.ndarray,
        audio_mask: np.ndarray | None = None,
        *,
        peak_limit: float | None = None,
    ) -> np.ndarray:
        if self.decoder_session is None:
            raise RuntimeError("Codec decoder session was not loaded")

        arr = np.asarray(codes, dtype=np.int64)
        squeeze = arr.ndim == 2
        if squeeze:
            arr = arr[None, :, :]
        elif arr.ndim != 3:
            raise ValueError(
                f"Expected codes of shape (K, T) or (B, K, T); got {arr.shape}"
            )
        if arr.shape[1] != self.n_codebooks:
            raise ValueError(
                f"Expected {self.n_codebooks} codebooks, got {arr.shape[1]}"
            )
        if arr.shape[2] == 0:
            empty_shape = (1, 0) if squeeze else (arr.shape[0], 1, 0)
            return np.zeros(empty_shape, dtype=np.float32)

        arr = np.clip(arr, 0, self.codebook_size - 1)
        arr = np.ascontiguousarray(arr, dtype=np.int64)
        wav = self.decoder_session.run(None, {self._dec_in_name: arr})[0]
        wav = np.asarray(wav, dtype=np.float32)

        if audio_mask is not None:
            mask = np.asarray(audio_mask, dtype=bool)
            if squeeze and mask.ndim == 1:
                mask = mask[None, :]
            if mask.shape != (arr.shape[0], arr.shape[2]):
                raise ValueError(
                    f"audio_mask shape {mask.shape} does not match codes {(arr.shape[0], arr.shape[2])}"
                )
            sample_mask = np.repeat(mask, self.hop_length, axis=1)[:, None, :]
            wav = wav * sample_mask.astype(np.float32)

        if peak_limit is not None and wav.size > 0:
            peak = float(np.max(np.abs(wav)))
            if peak > 1.0:
                wav = wav / peak * float(peak_limit)

        return wav[0] if squeeze else wav


def load_mono_audio(
    path: str | Path,
    *,
    target_sr: int | None = None,
) -> tuple[np.ndarray, int]:
    import soundfile as sf

    wav, sr = sf.read(str(path), dtype="float32", always_2d=False)
    wav = np.asarray(wav, dtype=np.float32)
    if wav.ndim == 2:
        wav = wav.mean(axis=1)
    sr = int(sr)
    if target_sr is not None and sr != int(target_sr):
        from scipy.signal import resample_poly

        gcd = math.gcd(sr, int(target_sr))
        wav = resample_poly(wav, int(target_sr) // gcd, sr // gcd).astype(np.float32)
        sr = int(target_sr)
    return np.ascontiguousarray(wav, dtype=np.float32), sr


def save_mono_audio(path: str | Path, wav: np.ndarray, sample_rate: int) -> Path:
    import soundfile as sf

    arr = np.asarray(wav, dtype=np.float32)
    while arr.ndim > 1 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.ndim > 1 and arr.shape[-1] == 1:
        arr = arr[..., 0]
    if arr.ndim != 1:
        raise ValueError(f"Expected mono waveform, got shape {arr.shape}")
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_path), arr, int(sample_rate))
    return out_path
