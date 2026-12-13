# AGENTS.md

Guidance for coding agents working in `IndicTTS`.

## Project Overview

`IndicTTS` is a PyTorch encoder-decoder Transformer text-to-speech (TTS) system that predicts discrete multi-codebook RFSQ audio tokens (trained with cross-entropy loss) from grapheme text tokens, binary speaker gender conditioning, and three audio-derived prosody controls (`speed`, `pitch_shift`, `pitch_range`). The decoder is a single autoregressive (non-dual-AR) transformer that predicts all codebooks in parallel via a MusicGen-style delay pattern; the full model is ~7.3M trainable parameters (`dim=192`, `n_enc_layers=3`, `n_dec_layers=6`, factorized weight-tied output head).

- **Supported languages (`SUPPORTED_LANGS`)**: `en`, `tam`, `hin`, `tel`, `mal`, `kan` (English, Tamil, Hindi/Devanagari, Telugu, Malayalam, Kannada). Training is filtered to **`TRAIN_LANGS = ("en", "tam")`** (English + Tamil) by both `load_splits` and `IndicTTSCollator`.
- **Supported speakers (`SUPPORTED_SPEAKERS`)**: `male` (`0`), `female` (`1`). `collate.parse_speaker_id` also accepts `"m"`, `"f"`, `0`, `1`.
- **Audio codec (`IndicVocoder`)**: Uses the trained ConvNeXt + Residual FSQ 12 Hz neural audio codec from `C:\Users\TADASHI\Desktop\IndicVocoder\runs\codec_12hz\export_step_0234000\generator.pt` (`24000 Hz`, `hop_length=2000` → 12 Hz token rate, `n_codebooks=8`, `codebook_size=2048`; mel front-end `n_fft=1024`, `win_length=1024`, `hop_length=256`, `n_mels=80`) to encode raw audio into tokens during collation and decode generated tokens back to waveforms in `infer.py`. The sibling `config.json` in that export folder is loaded automatically.

## Environment & Commands (Windows / PowerShell)

- **Python environment**: `.venv` (Python `3.12.14`). Use `.\.venv\Scripts\python.exe` directly.
- **Package management**: `pip` is not installed inside `.venv`; use `uv` (`uv pip list --python .\.venv\Scripts\python.exe`, `uv pip install ...`). There is no `pyproject.toml` or `requirements.txt`.
- **Optional dependencies (not installed in `.venv`, fallbacks active)**:
  - `liger-kernel`: `components/liger_ops.py` falls back to `torch.nn.RMSNorm` and `F.silu(gate) * up`.
  - `torchaudio`: `collate.py` (`_resample_1d`) falls back to `scipy.signal.resample_poly` (and then 1D linear `F.interpolate`).
- **VAD dependency**: `prosody.py` uses `silero-vad` to measure speech duration for the `speed` control. Install it with `uv pip install --no-deps silero-vad`; the package bundles a 2.2 MB JIT model and needs only `torch`. `scipy` resamples audio to the 16 kHz VAD rate. `batched_vad_speech_seconds` feeds all rows of a batch through the model at once on `vad_device` and reuses Silero's `get_speech_timestamps_from_probs` for smoothing, giving the same durations as the per-item `vad_speech_seconds`.

### Common Commands

```powershell
# Run tokenizer + model + codec roundtrip smoke test
.\.venv\Scripts\python.exe smoke_test.py

# Verify delay-pattern layout, causal masking, and KV-cache equivalence
.\.venv\Scripts\python.exe verify_paths.py

# Run training (configured via Config and TrainingConfig in src/config.py; no CLI args)
.\.venv\Scripts\python.exe src/train.py

# Run inference with the trained IndicVocoder audio codec
.\.venv\Scripts\python.exe src/infer.py `
  --checkpoint checkpoints/step_2000.pt `
  --text "Hello, this is a test of Indic text to speech." `
  --speaker female `
  --out outputs/out.wav
```

The 12 Hz codec changes `codebook_size` (`2048`), so `TrainingConfig.resume_from` defaults to `None`; checkpoints from the old 1000-token codec cannot be resumed.

## Repository Structure

- `src/` — PyTorch TTS training, evaluation, and inference package (`src/config.py`, `src/finetune_config.py`, `src/components/`, `src/grapheme_tokenizer/`, `src/collate.py`, `src/translit_collate.py`, `src/prosody.py`, `src/csv_logger.py`, `src/train.py`, `src/finetune_translit.py`, `src/infer.py`, `src/eval_wer.py`). Relative checkpoint, log, and output paths resolve against the repository root (outside `src/`).
- `src/config.py` — Single source of truth for `Config` (model dimensions, discrete codec token vocab `0..2047` + `PAD=2048`, `BOS=2049`, `EOS=2050`, 12 Hz `codec_hop_length=2000`, `train_langs=("en","tam")`, codec checkpoint paths), `TrainingConfig` (local dataset paths `F:\indic_audio_mixed_train` / `F:\indic_audio_mixed_val`, optimizer, LR warmup, label smoothing, logging/checkpoint intervals), and `PROJECT_ROOT` path resolution helpers.
- `src/grapheme_tokenizer/`
  - `normalizer.py` — `normalize_text()`: strips invisible noise (`\u200b`, `\ufeff`, `\u00ad`) while keeping ZWNJ/ZWJ (`\u200c`/`\u200d`), applies NFKC, maps curly quotes/dashes/ellipsis to ASCII, lowercases, and collapses whitespace.
  - `tokenizer.py` & `tokenizer.json` — `GraphemeTokenizer` (`vocab_size=595`, `14` special tokens: `<|pad|>`, `<|bos|>`, `<|eos|>`, `<|unk|>`, `<|unused_0|>`..`<|unused_9|>`, ASCII, Devanagari, Tamil, Telugu, Kannada, Malayalam blocks, ZWNJ, ZWJ, `₹`). Multi-char special tokens are matched atomically.
- `src/components/`
  - `model.py` — `IndicTTSEnc` (`TextEncoder`), `IndicTTSDec` (`AudioDecoder`), and `IndicTTS` (`IndicTTSTransformer`). Single-AR decoder: one causal transformer step predicts all `n_codebooks` with a parallel per-codebook head (factorized `dim -> audio_emb_dim -> audio_vocab_size` weight-tied with `AudioTokenPrenet.tok_embs` when `factorize_audio_head=True` and `tie_audio_head=True`, returning `[B, K, T_seq, audio_vocab_size]`); no depth/dual-AR transformer. Shares `RotaryEmbedding` and `speaker_emb` between encoder and decoder; uses RoPE in self-attention plus fixed non-parametric `text_mem_pe_scale * sinPE` (`0.25`, `persistent=False`) on encoder `memory` for cross-attention position cues. `IndicTTSDec` implements `prepare_inputs_and_targets` (BOS/EOS + optional MusicGen-style delay pattern) and KV + conv cached `forward_step` used by `IndicTTS.generate`, which flushes `K - 1` steps and un-delays to `[B, K, T_gen]`. Both encoder and decoder consume `speed`/`pitch_shift`/`pitch_range`.
  - `conditioning.py` — `ProsodyConditioner`: Fourier-feature embedding of the three normalized prosody scalars, projected to `dim` and broadcast over time.
  - `codec.py` — `AudioTokenPrenet` (per-codebook `nn.Embedding` lookup summed across `n_codebooks` before adding `speaker_emb`), `load_codec` (upcasts bf16-stored codec weights to fp32 because the frozen decoder computes in fp32 internally), `encode_waveforms`, and `decode_audio_tokens`.
  - `layers.py` — `EncoderLayer` (pre-norm non-causal `DepthwisePointwiseConv` -> `GatedMultiHeadAttention` -> `SwiGLU`) and `DecoderLayer` (pre-norm causal self-attn with RoPE -> cross-attn without RoPE -> causal `DepthwisePointwiseConv` -> `SwiGLU`, with optional KV + conv cache).
  - `attention.py` — `GatedMultiHeadAttention` using `F.scaled_dot_product_attention`, optional `qk_norm`, RoPE on self-attention only, per-element `sigmoid(gate_proj(x))` output gating, and `past_kv` caching.
  - `short_conv.py`, `ffn.py`, `rope.py`, `init.py`, `liger_ops.py` — `ShortConv` (token-embedding stem), `DepthwisePointwiseConv` (with causal step cache), `SwiGLU`, fp32 RoPE helpers, weight initialization (`std=0.02`, residual projections scaled by `1 / sqrt(branches * depth)`, preserving zeroed `padding_idx` rows), and Liger/PyTorch dispatch.
- `src/collate.py` — `IndicTTSCollator`, `create_dataloader`, and `encode_batch_to_tokens`. Reads HF dataset rows (`text`, `audio`, `gender`, optional `language`), drops unsupported speakers, invalid/empty text, non-`train_langs` rows, and clips `> max_audio_seconds` (`60.0` s by default), extracts mono waveforms, resamples raw audio to `24000 Hz` without silence trimming, derives `speed`/`pitch_shift`/`pitch_range` from each waveform via `prosody.estimate_prosody`, and pads audio to the 12 Hz codec `codec_hop_length=2000` (2 tail-silence + 4 codec-pad frames by default). With `encode=True` (default) it encodes with the frozen `AudioCodec` into `[B, K, T_frames]` tokens; with `encode=False` it returns padded waveforms that `encode_batch_to_tokens` encodes on the GPU in the main process, which lets DataLoader workers stay CPU-only.
- `src/prosody.py` — `estimate_prosody` computes `speed` as the syllable count from `count_syllables` divided by the Silero VAD voiced seconds from `vad_speech_seconds`, and computes `pitch_shift`/`pitch_range` from autocorrelation F0. `count_syllables` is a script-based syllabifier for Latin and Indic scripts. The collator uses it to build training targets; `infer.py` uses `prosody_from_values` to map user controls onto the same normalized scale.
- `src/train.py` — Training & validation loop (`AdamW`, optional CUDA `bf16` autocast, `Scheduler_WarmUp_Cosine` / `Scheduler_WarmUp_Constant`, masked per-codebook cross-entropy over the single-AR logits with `ignore_index=audio_pad_id`, plus free-running generation probe). Writes atomic `.pt` checkpoints (embedding `config`) to `checkpoints_v2/` (or configured `checkpoint_dir`) at the repository root.
- `src/csv_logger.py` — `CSVLogger` appending per-checkpoint training/validation rows to `<repo_root>/logs/run_<id>.csv`.
- `src/infer.py` — Autoregressive discrete token generation (`IndicTTS.generate`) in bf16 with `--speed`/`--pitch-shift`/`--pitch-range` controls, followed by `decode_audio_tokens` through the trained `IndicVocoder` codec decoder (which stays fp32 internally). Loads slim optimizer-free and full training checkpoints alike; weights are cast to bf16 for inference. When the TTS checkpoint records a `bf16_codec_checkpoint`, that codec is used automatically unless `--codec-checkpoint` is passed.
- `app.py` & `onnx/` — Root-level Gradio app and standalone FP16 ONNX runtime/exporter kept at the repository root for Hugging Face Spaces.
- `smoke_test.py` — Executable verification script for `GraphemeTokenizer`, `IndicTTS`, `IndicTTSCollator`, and codec roundtrip.
- `verify_paths.py` — Path verification for delay-pattern layout, causal masking, KV-cache equivalence, and codec encode/decode.
- `test.ipynb` — Scratch notebook demonstrating `GraphemeTokenizer` usage.
- `checkpoints/`, `checkpoints_v2/`, `checkpoints_translit/`, `logs/`, `outputs/` — Generated training checkpoints, CSV run logs, and sample WAV outputs at the repository root (outside `src/`, gitignored).

## Key Conventions & Gotchas

1. **Train/Infer BOS & EOS Parity**: Both `IndicTTSCollator.__call__` (`collate.py`) and `synthesize` (`infer.py`) call `tokenizer.batch_encode(..., add_bos=False, add_eos=True)`. Note that `GraphemeTokenizer.encode` defaults to `add_bos=True, add_eos=True`; keep `add_bos=False, add_eos=True` aligned across `collate.py` and `infer.py`.
2. **Audio Token Vocabulary & Delay Pattern**: Valid codec tokens are `0 .. codebook_size - 1` (`0..2047`), with `audio_pad_id=2048`, `audio_bos_id=2049`, `audio_eos_id=2050` (`audio_vocab_size=2051`). With `use_delay_pattern=True`, codebook `k` is delayed by `k` steps; `IndicTTS.generate` flushes the remaining `K - 1` steps after codebook `0` hits `EOS` and un-delays back to `[B, K, T_gen]` in `[0, codebook_size - 1]`.
3. **Codec Matching**: `IndicTTSCollator` validates that the loaded `IndicVocoder` `AudioCodec` matches `Config.sample_rate` (`24000`), `codec_hop_length` (`2000` = 12 Hz), `n_codebooks` (`8`), and `codebook_size` (`2048`).
4. **Saved Tokenizer Precedence**: `config.py`, `collate.py`, `train.py`, and `infer.py` load `grapheme_tokenizer/tokenizer.json` whenever it exists rather than rebuilding `_build_default_vocab()`. If you alter vocabulary definitions in `grapheme_tokenizer/tokenizer.py`, either regenerate `tokenizer.json` intentionally (note: invalidates existing checkpoints) or keep `tokenizer.json` in sync.
5. **Right-Padding Assumption**: `IndicTTSDec.forward` skips building a dense self-attention padding mask when `_is_right_padded(audio_mask)` is `True` and relies on `is_causal=True` directly. Ensure custom collators preserve right-padding (`[True..., False...]`).
6. **DataLoader & HF Audio Decoding**: `train.py` casts `"audio"` to `Audio(decode=False)`. DataLoader workers run `IndicTTSCollator` in `encode=False` mode, so they never touch CUDA; the codec runs on the GPU in the main process through `collate.encode_batch_to_tokens`. VAD placement follows `TrainingConfig.vad_device`: `"cuda"` (default) returns syllable counts and raw lengths from the collator and runs batched Silero in the main process via `collate.apply_batched_vad`; `"cpu"` runs per-item `estimate_prosody` in the workers. Measured at batch 8 with 6 workers on a 12-core machine: CPU VAD 110 ms/step, CUDA VAD 292 ms/step, because CUDA VAD sits on the critical path while worker VAD is hidden. `TrainingConfig.num_workers` defaults to 6; step time at 0 workers was ~2340 ms/step on 24-item batches. `IndicTTSCollator` handles raw bytes/paths via `soundfile` as well as `datasets >= 4.0` `torchcodec` `AudioDecoder`, without silence trimming.
7. **Git Hygiene**: `.gitignore` excludes `.venv/`, `__pycache__/`, `checkpoints/`, `checkpoints_*/`, `*.pt`, `logs/`, `outputs/`, and `*.wav` so training/runtime artifacts are not staged.
8. **Prosody Conditioning**: `speed`/`pitch_shift`/`pitch_range` are utterance-level scalars derived from audio in `collate.py` (never present in the dataset). `prosody.py` normalizes them to roughly `[-2, 2]` (`pitch_range` to `[0, 2]`); `infer.py` maps user controls through `prosody_from_values` (speed multiplier, semitones, semitone span). Keep the training derivation and inference mapping in sync so controls stay on the same scale. Because values come from the waveform, any new data pipeline must call `estimate_prosody` after loudness normalization.

## Verification Checklist

- After editing tokenizer, config, collator, or model code, always run:
  ```powershell
  .\.venv\Scripts\python.exe smoke_test.py
  .\.venv\Scripts\python.exe verify_paths.py
  ```
- If modifying `infer.py`, `components/codec.py`, or codec config, verify an end-to-end synthesis call and inspect output duration/frames.
- If modifying `collate.py` or `train.py` without full dataset access, test `IndicTTSCollator` and `compute_tts_loss` on synthetic rows (`{"text", "audio", "gender"}`) using `.\.venv\Scripts\python.exe`.
