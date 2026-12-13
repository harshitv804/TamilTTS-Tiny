from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from collate import parse_speaker_id
from components import Config, IndicTTS, decode_audio_tokens, load_codec
from config import resolve_input_path, resolve_output_path
from grapheme_tokenizer import DEFAULT_TOKENIZER_PATH, GraphemeTokenizer
from prosody import prosody_from_values


def load_tokenizer() -> GraphemeTokenizer:
    """Load the saved grapheme tokenizer, or fall back to the default vocab."""
    if DEFAULT_TOKENIZER_PATH.exists():
        return GraphemeTokenizer.from_file(DEFAULT_TOKENIZER_PATH)
    return GraphemeTokenizer()


def load_tts_model(
    checkpoint_path: str | Path,
    device: torch.device,
) -> tuple[IndicTTS, Config, GraphemeTokenizer, dict]:
    """Load `IndicTTS` weights from a training or slim (bf16) checkpoint.

    Inference always runs the TTS model in bf16, regardless of how the
    checkpoint stores its weights.
    """
    tokenizer = load_tokenizer()
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=True)
    state_dict = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    weights_dtype = next(
        (
            t.dtype
            for t in state_dict.values()
            if torch.is_tensor(t) and t.is_floating_point()
        ),
        torch.float32,
    )

    if isinstance(ckpt, dict) and isinstance(ckpt.get("config"), dict):
        cfg_dict = dict(ckpt["config"])
        if "factorize_audio_head" not in cfg_dict and "decoder.audio_head.weight" in state_dict:
            cfg_dict["factorize_audio_head"] = False
            cfg_dict["tie_audio_head"] = False
        cfg = Config(**cfg_dict)
    else:
        cfg = Config(vocab_size=tokenizer.vocab_size)

    model = IndicTTS(cfg)
    model.load_state_dict(state_dict)
    model = model.to(device=device, dtype=torch.bfloat16).eval()

    meta = dict(ckpt) if isinstance(ckpt, dict) else {}
    meta["weights_dtype"] = weights_dtype
    return model, cfg, tokenizer, meta


@torch.inference_mode()
def synthesize(
    model: IndicTTS,
    cfg: Config,
    tokenizer: GraphemeTokenizer,
    codec: torch.nn.Module,
    text: str,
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
) -> tuple[np.ndarray, torch.Tensor]:
    """Autoregressively decode discrete audio tokens and reconstruct waveform via codec."""
    device = next(model.parameters()).device

    # Match training collator: add_bos=False, add_eos=True
    batch_ids, batch_masks = tokenizer.batch_encode(
        [text],
        add_bos=False,
        add_eos=True,
        max_len=cfg.max_text_len,
    )
    text_ids = torch.tensor(batch_ids, dtype=torch.long, device=device)
    text_mask = torch.tensor(batch_masks, dtype=torch.bool, device=device)
    speaker_ids = torch.tensor(
        [parse_speaker_id(speaker)], dtype=torch.long, device=device
    )
    prosody = prosody_from_values(
        speed=speed, pitch_shift=pitch_shift, pitch_range=pitch_range
    )
    speed_t = torch.tensor([prosody["speed"]], dtype=torch.float32, device=device)
    pitch_shift_t = torch.tensor(
        [prosody["pitch_shift"]], dtype=torch.float32, device=device
    )
    pitch_range_t = torch.tensor(
        [prosody["pitch_range"]], dtype=torch.float32, device=device
    )

    audio_tokens, audio_mask = model.generate(
        text_ids,
        text_mask=text_mask,
        speaker_ids=speaker_ids,
        speed=speed_t,
        pitch_shift=pitch_shift_t,
        pitch_range=pitch_range_t,
        max_steps=max_steps,
        min_steps=min_steps,
        do_sample=do_sample,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
    )

    wav_tensor = decode_audio_tokens(codec, audio_tokens, audio_mask=audio_mask)
    wav = wav_tensor[0, 0].detach().cpu().float().numpy()
    peak = float(np.max(np.abs(wav))) if wav.size > 0 else 0.0
    if peak > 1.0:
        wav = wav / peak * 0.98
    return wav.astype(np.float32), audio_tokens[0].cpu()


def parse_args() -> argparse.Namespace:
    default_cfg = Config()
    parser = argparse.ArgumentParser(
        description="TamilTTS-Tiny discrete audio-token inference"
    )
    parser.add_argument(
        "--text",
        type=str,
        default="Hello, this is a test of TamilTTS-Tiny.",
        help="Input text to synthesize (en, tam).",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="checkpoints/step_2000.pt",
        help="Path to TamilTTS-Tiny checkpoint.",
    )
    parser.add_argument(
        "--codec-checkpoint",
        type=str,
        default=None,
        help=(
            "Path to IndicVocoder audio codec checkpoint (.pt). Defaults to the "
            "bf16 codec recorded in a slim TTS checkpoint, else Config."
        ),
    )
    parser.add_argument(
        "--codec-config",
        type=str,
        default=None,
        help="Optional path to IndicVocoder config.json (defaults to checkpoint's folder).",
    )
    parser.add_argument(
        "--speaker",
        type=str,
        default="female",
        help="Speaker gender/ID: male/female, m/f, or 0/1.",
    )
    parser.add_argument(
        "--speed",
        type=float,
        default=1.0,
        help="Speaking-rate multiplier (1.0 = neutral, >1 faster).",
    )
    parser.add_argument(
        "--pitch-shift",
        type=float,
        default=0.0,
        help="Pitch shift in semitones relative to the speaker's natural pitch.",
    )
    parser.add_argument(
        "--pitch-range",
        type=float,
        default=6.0,
        help="Intonation span in semitones (larger = more expressive).",
    )
    parser.add_argument(
        "--out",
        type=str,
        default="outputs/tts_out.wav",
        help="Output WAV file path.",
    )
    parser.add_argument(
        "--save-tokens",
        type=str,
        default=None,
        help="Optional .pt path to save predicted discrete audio tokens [K, T_frames].",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="Max audio token frames to generate (defaults to Config.max_audio_len).",
    )
    parser.add_argument(
        "--min-steps",
        type=int,
        default=1,
        help="Minimum audio token frames before EOS is allowed.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.8,
        help="Sampling temperature (set <= 0 or pass --greedy for greedy decoding).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=50,
        help="Top-k sampling cutoff (0 disables).",
    )
    parser.add_argument(
        "--top-p",
        type=float,
        default=None,
        help="Nucleus sampling cumulative probability threshold.",
    )
    parser.add_argument(
        "--greedy",
        action="store_true",
        help="Use greedy argmax decoding instead of sampling.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Device to run inference on (cuda or cpu).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    ckpt_path = resolve_input_path(args.checkpoint)

    model, cfg, tokenizer, meta = load_tts_model(ckpt_path, device)
    step_info = meta.get("step", "?")
    epoch_info = meta.get("epoch", "?")
    print(
        f"[ckpt] loaded {ckpt_path} (step={step_info}, epoch={epoch_info}, "
        f"weights={meta.get('weights_dtype', '?')}, "
        f"compute={next(model.parameters()).dtype}) on {device}"
    )

    codec_path = args.codec_checkpoint
    if codec_path is None:
        if meta.get("weights_dtype") == torch.bfloat16:
            codec_path = meta.get("bf16_codec_checkpoint")
        codec_path = codec_path or cfg.codec_checkpoint

    codec, _, codec_step = load_codec(
        codec_path,
        config_path=args.codec_config,
        device=device,
        indic_vocoder_dir=cfg.indic_vocoder_dir,
    )
    out_sr = codec.sample_rate
    print(
        f"[codec] loaded {codec_path} (step={codec_step}, "
        f"sr={out_sr}, hop={codec.hop_length}, K={codec.n_codebooks}, "
        f"dtype={next(codec.parameters()).dtype})"
    )

    wav, tokens = synthesize(
        model=model,
        cfg=cfg,
        tokenizer=tokenizer,
        codec=codec,
        text=args.text,
        speaker=args.speaker,
        speed=args.speed,
        pitch_shift=args.pitch_shift,
        pitch_range=args.pitch_range,
        max_steps=args.max_steps,
        min_steps=args.min_steps,
        do_sample=not args.greedy and args.temperature > 0.0,
        temperature=args.temperature,
        top_k=args.top_k if args.top_k > 0 else None,
        top_p=args.top_p,
    )

    out_path = resolve_output_path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(out_path, wav, out_sr)

    if args.save_tokens is not None:
        tok_path = resolve_output_path(args.save_tokens)
        tok_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(tokens, tok_path)
        print(f"[tokens] saved {tuple(tokens.shape)} -> {tok_path}")

    duration_s = len(wav) / out_sr
    print(
        f"[tts] frames={tokens.shape[-1]} | duration={duration_s:.2f}s | wav={out_path}"
    )


if __name__ == "__main__":
    main()
