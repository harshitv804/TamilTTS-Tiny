"""Per-language WER/CER for synthesized speech.

Synthesizes held-out transcripts with the TamilTTS-Tiny checkpoint (bf16 inference,
same decoder settings as ``infer.py``), transcribes the generated audio with
Whisper, and reports corpus/utterance WER plus CER separately for each
language (``en`` and ``tam`` by default).

Usage (PowerShell):
    .\\.venv\\Scripts\\python.exe eval_wer.py --samples-per-lang 50
"""

from __future__ import annotations

import argparse
import io
import json
import random
import re
import sys
import time
import unicodedata
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from components import load_codec
from config import resolve_input_path, resolve_output_path
from infer import load_tts_model, synthesize

LANG_TO_WHISPER = {"en": "en", "tam": "ta"}
TTS_SAMPLE_RATE = 24000
ASR_SAMPLE_RATE = 16000
FRAME_RATE = 12  # codec tokens per second

_PUNCT_RE = re.compile(r"[.,!?;:\"'`“”‘’()\[\]{}<>…–—\-]+")
_ZERO_WIDTH_RE = re.compile(r"[\u200b\u200c\u200d\ufeff]")


def normalize_for_wer(text: str) -> str:
    """Lowercase, NFKC, strip punctuation/invisibles, collapse whitespace."""
    text = unicodedata.normalize("NFKC", text).lower()
    text = _ZERO_WIDTH_RE.sub("", text)
    text = _PUNCT_RE.sub(" ", text)
    return " ".join(text.split())


def words(text: str) -> list[str]:
    return normalize_for_wer(text).split()


def chars(text: str) -> list[str]:
    return list(normalize_for_wer(text).replace(" ", ""))


def edit_distance(ref: list[str], hyp: list[str]) -> int:
    prev = list(range(len(hyp) + 1))
    for i, ref_unit in enumerate(ref, start=1):
        cur = [i]
        for j, hyp_unit in enumerate(hyp, start=1):
            cur.append(
                min(
                    prev[j] + 1,  # deletion
                    cur[j - 1] + 1,  # insertion
                    prev[j - 1] + (ref_unit != hyp_unit),  # substitution
                )
            )
        prev = cur
    return prev[-1]


def _to_16k(wav: np.ndarray, sample_rate: int) -> np.ndarray:
    audio = np.asarray(wav, dtype=np.float32)
    if sample_rate != ASR_SAMPLE_RATE:
        from scipy.signal import resample_poly

        audio = resample_poly(audio, ASR_SAMPLE_RATE, sample_rate).astype(np.float32)
    return audio


class WhisperASR:
    """``openai-whisper`` checkpoint (multilingual or English-only ``.en``)."""

    def __init__(self, model_name: str, device: torch.device):
        import whisper

        self.model = whisper.load_model(model_name, device=str(device))
        self.multilingual = bool(getattr(self.model, "is_multilingual", True))
        self.name = f"openai-whisper/{model_name}"

    def transcribe(self, wav, language: str, sample_rate: int = TTS_SAMPLE_RATE) -> str:
        kwargs = dict(task="transcribe", condition_on_previous_text=False, verbose=None)
        if self.multilingual:
            kwargs["language"] = language
        result = self.model.transcribe(_to_16k(wav, sample_rate), **kwargs)
        return str(result.get("text", "")).strip()


_SPECIAL_TOKEN_RE = re.compile(r"<\|[^|]*\|>")


class HFWhisperASR:
    """A Whisper fine-tune loaded with ``transformers`` from the HF hub."""

    def __init__(self, repo_id: str, device: torch.device):
        from transformers import WhisperForConditionalGeneration, WhisperProcessor

        self.device = device
        self.dtype = torch.float16 if device.type == "cuda" else torch.float32
        self.processor = WhisperProcessor.from_pretrained(repo_id)
        self.model = (
            WhisperForConditionalGeneration.from_pretrained(
                repo_id, torch_dtype=self.dtype
            )
            .to(device)
            .eval()
        )
        self.name = f"hf/{repo_id}"

    @torch.inference_mode()
    def transcribe(self, wav, language: str, sample_rate: int = TTS_SAMPLE_RATE) -> str:
        audio = _to_16k(wav, sample_rate)
        feats = self.processor(
            audio, sampling_rate=ASR_SAMPLE_RATE, return_tensors="pt"
        ).input_features.to(device=self.device, dtype=self.dtype)
        try:
            ids = self.model.generate(feats, language=language, task="transcribe")
        except Exception:
            ids = self.model.generate(feats)
        text = self.processor.batch_decode(ids, skip_special_tokens=True)[0]
        # Old fine-tunes ship tokenizer configs where skip_special_tokens misses
        # the Whisper prompt tokens (<|startoftranscript|><|ta|><|transcribe|>...).
        return _SPECIAL_TOKEN_RE.sub(" ", text).strip()


def load_asr(engine: str, model_name: str, device: torch.device):
    if engine == "hf":
        return HFWhisperASR(model_name, device)
    return WhisperASR(model_name, device)


def pick_samples(
    split_dir: str, langs: tuple[str, ...], n: int, seed: int, max_words: int
):
    ds = split_dataset(split_dir)
    texts = ds["text"]
    labels = ds["language"]
    genders = ds["gender"]
    audios = ds["audio"]

    rng = random.Random(seed)
    picked = []
    for lang in langs:
        idxs = [
            i
            for i, (lab, text) in enumerate(zip(labels, texts))
            if lab == lang and 2 <= len(text.split()) <= max_words
        ]
        rng.shuffle(idxs)
        for i in idxs[:n]:
            picked.append(
                {
                    "index": i,
                    "language": lang,
                    "gender": genders[i],
                    "text": texts[i],
                    "ref_seconds": reference_seconds(audios[i]),
                }
            )
    return picked


def items_from_report(report_path: str, langs: tuple[str, ...]) -> list[dict]:
    """Reuse the exact prompt indices of a previous report.json."""
    prev = json.loads(Path(report_path).read_text(encoding="utf-8"))
    ds = split_dataset(prev.get("split_dir") or r"F:\indic_audio_mixed_val")
    audios = ds["audio"]
    out = []
    for row in prev["samples"]:
        if row["language"] not in langs:
            continue
        i = row["index"]
        out.append(
            {
                "index": i,
                "language": row["language"],
                "gender": row["gender"],
                "text": row["text"],
                "ref_seconds": reference_seconds(audios[i]),
            }
        )
    return out


def reference_seconds(audio_entry) -> float | None:
    """Duration of the reference clip without torchcodec (bytes -> soundfile)."""
    if not isinstance(audio_entry, dict):
        return None
    data = audio_entry.get("bytes")
    if data is None:
        return None
    try:
        info = sf.info(io.BytesIO(data))
        return float(info.frames) / float(info.samplerate)
    except Exception:
        return None


_DATASET_CACHE: dict[str, object] = {}


def split_dataset(split_dir: str):
    """Load (and cache) the raw-bytes dataset split."""
    if split_dir not in _DATASET_CACHE:
        from datasets import Audio, load_from_disk

        _DATASET_CACHE[split_dir] = load_from_disk(split_dir).cast_column(
            "audio", Audio(decode=False)
        )
    return _DATASET_CACHE[split_dir]


def reference_audio(split_dir: str, index: int) -> tuple[np.ndarray, int]:
    """Human reference audio for one row, as a float32 waveform."""
    entry = split_dataset(split_dir)[index]["audio"]
    wav, sr = sf.read(io.BytesIO(entry["bytes"]), dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    return wav.astype(np.float32), int(sr)


def resolve_codec_path(args, meta: dict, cfg) -> str:
    if args.codec_checkpoint:
        return args.codec_checkpoint
    if meta.get("weights_dtype") == torch.bfloat16 and meta.get("bf16_codec_checkpoint"):
        return meta["bf16_codec_checkpoint"]
    return cfg.codec_checkpoint


def frames_cap(item: dict, cap_factor: float, hard_cap: int, floor: int = 24) -> int:
    """Per-utterance generation cap derived from the reference clip length."""
    ref_s = item.get("ref_seconds")
    if not ref_s:
        return hard_cap
    cap = int(round(ref_s * FRAME_RATE * cap_factor))
    return max(floor, min(hard_cap, cap))


def parse_speed_overrides(spec: str, langs: tuple[str, ...]) -> dict[str, float]:
    """Parse ``--speed``: either one value for all languages, or ``en=0.9,tam=1.2``."""
    spec = (spec or "").strip()
    if not spec:
        return {lang: 1.0 for lang in langs}
    if "=" not in spec:
        value = float(spec)
        return {lang: value for lang in langs}

    speeds = {lang: 1.0 for lang in langs}
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        lang, sep, value = part.partition("=")
        lang = lang.strip()
        if not sep or lang not in speeds:
            raise SystemExit(
                f"--speed: expected lang=value for one of {sorted(speeds)}, got {part!r}"
            )
        speeds[lang] = float(value)
    return speeds


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Per-language TTS WER evaluation")
    parser.add_argument(
        "--checkpoint",
        default="checkpoints_v2/step_122000_bf16.pt",
        help="TTS checkpoint to evaluate.",
    )
    parser.add_argument("--codec-checkpoint", default=None)
    parser.add_argument(
        "--split-dir",
        default=r"F:\indic_audio_mixed_val",
        help="Held-out dataset saved with datasets.save_to_disk.",
    )
    parser.add_argument(
        "--langs", default="en,tam", help="Comma-separated dataset language codes."
    )
    parser.add_argument("--samples-per-lang", type=int, default=50)
    parser.add_argument(
        "--prompt-set",
        default=None,
        help=(
            "Optional report.json whose exact prompt indices are reused, so two "
            "ASR engines are scored on the same utterances."
        ),
    )
    parser.add_argument("--max-words", type=int, default=40)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--asr-engine",
        choices=("whisper", "hf"),
        default="whisper",
        help=(
            "whisper = local openai-whisper checkpoint (multilingual or .en); "
            "hf = a Whisper fine-tune pulled from the HF hub with transformers."
        ),
    )
    parser.add_argument(
        "--asr-model",
        default="large-v3-turbo",
        help=(
            "openai-whisper model name (tiny/base/small/medium/large-v3/turbo, "
            "or *.en), or an HF repo id when --asr-engine hf."
        ),
    )
    parser.add_argument("--out-dir", default="outputs/wer_eval")
    parser.add_argument(
        "--speed",
        default="1.0",
        help=(
            "Speaking-rate control passed to the prosody conditioner, either one "
            "multiplier for every language or per language, e.g. en=0.9,tam=1.2. "
            "1.0 is neutral; >1 is faster."
        ),
    )
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument(
        "--greedy",
        action="store_true",
        help="Use greedy decoding (default is infer.py's sampling settings).",
    )
    parser.add_argument(
        "--temperature", type=float, default=0.8, help="TTS sampling temperature."
    )
    parser.add_argument("--top-k", type=int, default=50, help="TTS top-k sampling.")
    parser.add_argument(
        "--cap-factor",
        type=float,
        default=2.0,
        help="Max generated duration as a multiple of the reference clip.",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=900,
        help="Hard cap on generated frames (12 Hz).",
    )
    parser.add_argument(
        "--asr-on-reference",
        action="store_true",
        help=(
            "Control run: transcribe the human reference audio instead of the "
            "TTS output, to measure the ASR's own error floor on this data."
        ),
    )
    return parser.parse_args()


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    args = parse_args()
    device = torch.device(args.device)
    langs = tuple(x.strip() for x in args.langs.split(",") if x.strip())
    speeds = parse_speed_overrides(args.speed, langs)
    out_dir = resolve_output_path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    if args.prompt_set:
        prompt_set_path = resolve_input_path(args.prompt_set)
        samples = items_from_report(prompt_set_path, langs)
        print(f"[data] {len(samples)} prompts reused from {prompt_set_path}")
    else:
        samples = pick_samples(
            args.split_dir, langs, args.samples_per_lang, args.seed, args.max_words
        )
        print(f"[data] {len(samples)} prompts from {args.split_dir}")

    model = cfg = tokenizer = codec = codec_path = None
    meta: dict = {}
    do_sample = not args.greedy and args.temperature > 0.0
    ckpt_path = args.checkpoint
    if args.asr_on_reference:
        print(f"[mode] ASR control run on human reference audio ({args.split_dir})")
    else:
        ckpt_path = str(resolve_input_path(args.checkpoint))
        model, cfg, tokenizer, meta = load_tts_model(ckpt_path, device)
        codec_path = resolve_codec_path(args, meta, cfg)
        codec, _, codec_step = load_codec(
            codec_path,
            config_path=None,
            device=device,
            indic_vocoder_dir=cfg.indic_vocoder_dir,
        )
        print(
            f"[ckpt] {ckpt_path} (step={meta.get('step', '?')}, "
            f"compute={next(model.parameters()).dtype}) | codec={codec_path} "
            f"(step={codec_step}) | do_sample={do_sample}"
        )
    asr = load_asr(args.asr_engine, args.asr_model, device)
    print(f"[asr] {asr.name}")
    if not args.asr_on_reference:
        print(
            "[prosody] speed per language: "
            + ", ".join(f"{k}={v:g}" for k, v in speeds.items())
        )

    results = []
    per_lang: dict[str, list[dict]] = {lang: [] for lang in langs}
    for n, item in enumerate(samples, start=1):
        lang_dir = out_dir / item["language"]
        lang_dir.mkdir(parents=True, exist_ok=True)
        wav_path = lang_dir / f"{item['index']:05d}.wav"

        frames = max_steps = 0
        synth_s = 0.0
        if args.asr_on_reference:
            wav, sr = reference_audio(args.split_dir, item["index"])
            sf.write(wav_path, wav, sr)
            hyp = asr.transcribe(wav, LANG_TO_WHISPER[item["language"]], sr)
            duration_s = len(wav) / sr
        else:
            max_steps = frames_cap(item, args.cap_factor, args.max_steps)
            t0 = time.time()
            wav, tokens = synthesize(
                model=model,
                cfg=cfg,
                tokenizer=tokenizer,
                codec=codec,
                text=item["text"],
                speaker=item["gender"],
                speed=speeds[item["language"]],
                pitch_shift=0.0,
                pitch_range=6.0,
                max_steps=max_steps,
                min_steps=1,
                do_sample=do_sample,
                temperature=args.temperature,
                top_k=args.top_k if args.top_k > 0 else None,
            )
            synth_s = time.time() - t0
            sf.write(wav_path, wav, TTS_SAMPLE_RATE)
            frames = int(tokens.shape[-1])
            duration_s = len(wav) / TTS_SAMPLE_RATE
            hyp = asr.transcribe(wav, LANG_TO_WHISPER[item["language"]])

        ref_words, hyp_words = words(item["text"]), words(hyp)
        ref_chars, hyp_chars = chars(item["text"]), chars(hyp)
        word_edits = edit_distance(ref_words, hyp_words)
        char_edits = edit_distance(ref_chars, hyp_chars)
        row = {
            **item,
            "wav": str(wav_path),
            "frames": frames,
            "max_steps": max_steps,
            "hit_cap": bool(max_steps) and frames >= max_steps,
            "duration_s": round(duration_s, 2),
            "hypothesis": hyp,
            "ref_words": len(ref_words),
            "word_edits": word_edits,
            "wer": word_edits / max(1, len(ref_words)),
            "ref_chars": len(ref_chars),
            "char_edits": char_edits,
            "cer": char_edits / max(1, len(ref_chars)),
            "synth_s": round(synth_s, 2),
        }
        results.append(row)
        per_lang[item["language"]].append(row)

        print(
            f"[{n}/{len(samples)}] {item['language']} frames={frames}/{max_steps} "
            f"dur={duration_s:.2f}s ref={item['ref_seconds'] or 0:.1f}s "
            f"wer={row['wer']:.3f} cer={row['cer']:.3f} :: {hyp[:60]}"
        )

    summary = {}
    for lang, rows in per_lang.items():
        if not rows:
            continue
        ref_total = sum(r["ref_words"] for r in rows)
        edit_total = sum(r["word_edits"] for r in rows)
        cref_total = sum(r["ref_chars"] for r in rows)
        cedit_total = sum(r["char_edits"] for r in rows)
        summary[lang] = {
            "samples": len(rows),
            "ref_words": ref_total,
            "word_edits": edit_total,
            "corpus_wer": edit_total / max(1, ref_total),
            "mean_utterance_wer": float(np.mean([r["wer"] for r in rows])),
            "exact_match_rate": float(np.mean([r["wer"] == 0.0 for r in rows])),
            "ref_chars": cref_total,
            "char_edits": cedit_total,
            "corpus_cer": cedit_total / max(1, cref_total),
            "hit_cap_rate": float(np.mean([r["hit_cap"] for r in rows])),
            "mean_duration_s": float(np.mean([r["duration_s"] for r in rows])),
            "mean_ref_duration_s": float(
                np.mean([r["ref_seconds"] or 0.0 for r in rows])
            ),
            "mean_synth_s": float(np.mean([r["synth_s"] for r in rows])),
            # RTFx = seconds of audio produced per second of wall clock
            # (generation + codec decode, single stream, as scored above).
            "rtfx": float(
                sum(r["duration_s"] for r in rows) / max(1e-9, sum(r["synth_s"] for r in rows))
            ),
        }

    report = {
        "checkpoint": args.checkpoint,
        "codec_checkpoint": codec_path,
        "split_dir": args.split_dir,
        "prompt_set": args.prompt_set,
        "asr_on_reference": args.asr_on_reference,
        "speed": speeds,
        "asr_model": asr.name,
        "do_sample": do_sample,
        "temperature": args.temperature,
        "top_k": args.top_k,
        "cap_factor": args.cap_factor,
        "max_steps": args.max_steps,
        "seed": args.seed,
        "samples_per_lang": args.samples_per_lang,
        "summary": summary,
        "samples": results,
    }
    report_path = out_dir / "report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    mode = "ASR control (human reference audio)" if args.asr_on_reference else "TTS"
    print(f"\n=== {mode} intelligibility summary ===")
    header = (
        f"{'lang':<6}{'n':>4}{'corpus_WER':>12}{'utt_WER':>9}"
        f"{'corpus_CER':>12}{'exact':>8}{'cap':>7}{'dur/ref':>9}"
        + ("" if args.asr_on_reference else f"{'RTFx':>8}")
    )
    print(header)
    for lang, s in summary.items():
        ratio = s["mean_duration_s"] / max(1e-6, s["mean_ref_duration_s"])
        print(
            f"{lang:<6}{s['samples']:>4}{s['corpus_wer']:>12.3f}"
            f"{s['mean_utterance_wer']:>9.3f}{s['corpus_cer']:>12.3f}"
            f"{s['exact_match_rate']:>8.1%}{s['hit_cap_rate']:>7.0%}{ratio:>9.2f}"
            + ("" if args.asr_on_reference else f"{s['rtfx']:>8.2f}")
        )
    print(f"\n[report] {report_path}")


if __name__ == "__main__":
    main()
