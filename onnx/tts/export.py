
from __future__ import annotations

import json
import sys
from contextlib import contextmanager
from dataclasses import asdict, fields
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

_PACKAGE_ROOT = Path(__file__).resolve().parent.parent
_DEFAULT_REPO_ROOT = _PACKAGE_ROOT.parent
DEFAULT_OUT_DIR = Path(__file__).resolve().parent / "models"
DEFAULT_CODEC_OUT_DIR = _PACKAGE_ROOT / "codec" / "models"

for _candidate_src in (_DEFAULT_REPO_ROOT / "src", _DEFAULT_REPO_ROOT):
    if (_candidate_src / "components").is_dir() and str(_candidate_src) not in sys.path:
        sys.path.insert(0, str(_candidate_src))
        break

from components import Config, IndicTTS
from components.liger_ops import RMSNorm

from .tokenizer import DEFAULT_TOKENIZER_PATH, GraphemeTokenizer
from ..codec.export import _convert_onnx_to_fp16, export_codec_onnx


@contextmanager
def _onnx_rmsnorm_patch():
    orig_forward = RMSNorm.forward

    def _manual_rmsnorm(self: RMSNorm, x: torch.Tensor) -> torch.Tensor:
        eps = 1e-6 if self.eps is None else self.eps
        rms = torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + eps).to(x.dtype)
        return x * rms * self.weight

    RMSNorm.forward = _manual_rmsnorm
    try:
        yield
    finally:
        RMSNorm.forward = orig_forward


def _load_tokenizer(repo_root: Path) -> GraphemeTokenizer:
    for candidate in (
        repo_root / "src" / "grapheme_tokenizer" / "tokenizer.json",
        repo_root / "grapheme_tokenizer" / "tokenizer.json",
    ):
        if candidate.is_file():
            return GraphemeTokenizer.from_file(candidate)
    if DEFAULT_TOKENIZER_PATH.is_file():
        return GraphemeTokenizer.from_file(DEFAULT_TOKENIZER_PATH)
    return GraphemeTokenizer()


def _load_tts_for_export(
    checkpoint_path: str | Path,
    *,
    repo_root: Path = _DEFAULT_REPO_ROOT,
) -> tuple[IndicTTS, Config, GraphemeTokenizer, dict[str, Any]]:
    tokenizer = _load_tokenizer(repo_root)
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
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
        valid_keys = {f.name for f in fields(Config)}
        cfg_dict = {k: v for k, v in ckpt["config"].items() if k in valid_keys}
        if "train_langs" in cfg_dict and cfg_dict["train_langs"] is not None:
            cfg_dict["train_langs"] = tuple(cfg_dict["train_langs"])
        if (
            "factorize_audio_head" not in cfg_dict
            and "decoder.audio_head.weight" in state_dict
        ):
            cfg_dict["factorize_audio_head"] = False
            cfg_dict["tie_audio_head"] = False
        cfg = Config(**cfg_dict)
    else:
        cfg = Config(vocab_size=tokenizer.vocab_size)

    if cfg.vocab_size != tokenizer.vocab_size:
        raise ValueError(
            f"Checkpoint vocab_size ({cfg.vocab_size}) != tokenizer vocab_size ({tokenizer.vocab_size})"
        )

    model = IndicTTS(cfg)
    model.load_state_dict(state_dict)
    model = model.float().eval()
    for param in model.parameters():
        param.requires_grad_(False)

    meta = dict(ckpt) if isinstance(ckpt, dict) else {}
    meta["weights_dtype"] = str(weights_dtype)
    meta["raw_weights_dtype"] = weights_dtype
    return model, cfg, tokenizer, meta


class _TTSEncoderWrapper(nn.Module):

    def __init__(self, model: IndicTTS):
        super().__init__()
        self.model = model

    def forward(
        self,
        text_ids: torch.Tensor,
        text_mask: torch.Tensor,
        speaker_ids: torch.Tensor,
        speed: torch.Tensor,
        pitch_shift: torch.Tensor,
        pitch_range: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        memory = self.model.encode(
            text_ids,
            text_mask=text_mask,
            speaker_ids=speaker_ids,
            speed=speed,
            pitch_shift=pitch_shift,
            pitch_range=pitch_range,
        )
        bsz, seq_len, _ = memory.shape
        dec = self.model.decoder
        cond = dec.prosody(
            speed,
            pitch_shift,
            pitch_range,
            batch_size=bsz,
            device=memory.device,
            dtype=memory.dtype,
        )
        if dec.speaker_emb is not None:
            spk = dec.speaker_emb(speaker_ids)
            cond = spk if cond is None else cond + spk
        dec_cond = cond.unsqueeze(1)

        outputs: list[torch.Tensor] = [dec_cond]
        for layer in dec.layers:
            ca = layer.cross_attn
            ck = ca.k_proj(memory).view(bsz, seq_len, ca.n_heads, ca.head_dim)
            cv = ca.v_proj(memory).view(bsz, seq_len, ca.n_heads, ca.head_dim)
            if ca.k_norm is not None:
                ck = ca.k_norm(ck)
            outputs.append(ck.transpose(1, 2))
            outputs.append(cv.transpose(1, 2))
        return tuple(outputs)


class _TTSDecoderStepWrapper(nn.Module):

    def __init__(self, model: IndicTTS):
        super().__init__()
        self.model = model

    def forward(
        self,
        audio_step: torch.Tensor,
        dec_cond: torch.Tensor,
        cross_mask: torch.Tensor,
        pos: torch.Tensor,
        *all_cache: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        dec = self.model.decoder
        x = dec.prenet(audio_step, audio_mask=None) + dec_cond
        rope = dec.rope(1, offset=pos)
        cross_attn_mask = cross_mask[:, None, None, :]

        n_layers = dec.cfg.n_dec_layers
        cross_kvs = [(all_cache[2 * i], all_cache[2 * i + 1]) for i in range(n_layers)]
        base = 2 * n_layers

        next_states: list[tuple] = []
        for i, layer in enumerate(dec.layers):
            self_kv = (all_cache[base + 3 * i], all_cache[base + 3 * i + 1])
            conv_state = all_cache[base + 3 * i + 2]
            x, layer_cache = layer(
                x,
                memory=x,
                rope=rope,
                cross_mask=cross_attn_mask,
                tgt_mask=None,
                conv_mask=None,
                cache=(self_kv, cross_kvs[i], conv_state),
                use_cache=True,
            )
            next_states.append(layer_cache)

        hidden = dec.norm(x)
        logits = dec._project_audio_logits(hidden).squeeze(2)

        outputs: list[torch.Tensor] = [logits]
        for new_self_kv, _, new_conv in next_states:
            outputs.extend([new_self_kv[0], new_self_kv[1], new_conv])
        return tuple(outputs)


def export_tts_onnx(
    checkpoint_path: str | Path,
    out_dir: str | Path = DEFAULT_OUT_DIR,
    *,
    io_fp32: bool = False,
    opset_version: int = 18,
    keep_fp32: bool = False,
    verify: bool = False,
    with_codec: bool = False,
    codec_checkpoint: str | Path | None = None,
    codec_config: str | Path | None = None,
    codec_out_dir: str | Path | None = None,
    codec_io_fp16: bool = False,
    repo_root: str | Path = _DEFAULT_REPO_ROOT,
) -> dict[str, Any]:
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    model, cfg, tokenizer, meta = _load_tts_for_export(
        checkpoint_path, repo_root=Path(repo_root)
    )
    n_layers = cfg.n_dec_layers
    n_heads = cfg.n_heads
    head_dim = cfg.head_dim
    conv_state_len = cfg.conv_kernel - 1

    B, S, P = 2, 9, 3
    text_ids = torch.randint(0, cfg.vocab_size, (B, S), dtype=torch.long)
    text_mask = torch.ones(B, S, dtype=torch.bool)
    text_mask[1, 6:] = False
    speaker_ids = torch.tensor([0, 1 if cfg.n_speakers > 1 else 0], dtype=torch.long)
    speed = torch.tensor([0.1, -0.1], dtype=torch.float32)
    pitch_shift = torch.tensor([0.0, 0.2], dtype=torch.float32)
    pitch_range = torch.tensor([0.5, 0.6], dtype=torch.float32)

    enc_wrapper = _TTSEncoderWrapper(model).eval()
    step_wrapper = _TTSDecoderStepWrapper(model).eval()

    enc_out_names = ["dec_cond"]
    enc_dyn: dict[str, dict[int, str]] = {
        "text_ids": {0: "B", 1: "S"},
        "text_mask": {0: "B", 1: "S"},
        "speaker_ids": {0: "B"},
        "speed": {0: "B"},
        "pitch_shift": {0: "B"},
        "pitch_range": {0: "B"},
        "dec_cond": {0: "B"},
    }
    for i in range(n_layers):
        enc_out_names.extend([f"cross_k_{i}", f"cross_v_{i}"])
        enc_dyn[f"cross_k_{i}"] = {0: "B", 2: "S"}
        enc_dyn[f"cross_v_{i}"] = {0: "B", 2: "S"}

    audio_step = torch.full((B, cfg.n_codebooks, 1), cfg.audio_bos_id, dtype=torch.long)
    dec_cond_d = torch.randn(B, 1, cfg.dim, dtype=torch.float32)
    pos_d = torch.tensor(P, dtype=torch.long)

    step_args: list[torch.Tensor] = []
    step_in_names = ["audio_step", "dec_cond", "cross_mask", "pos"]
    step_out_names = ["logits"]
    step_dyn: dict[str, dict[int, str]] = {
        "audio_step": {0: "B"},
        "dec_cond": {0: "B"},
        "cross_mask": {0: "B", 1: "S"},
        "pos": {},
        "logits": {0: "B"},
    }
    for i in range(n_layers):
        step_args.extend(
            [
                torch.randn(B, n_heads, S, head_dim, dtype=torch.float32),
                torch.randn(B, n_heads, S, head_dim, dtype=torch.float32),
            ]
        )
        step_in_names.extend([f"cross_k_{i}", f"cross_v_{i}"])
        step_dyn[f"cross_k_{i}"] = {0: "B", 2: "S"}
        step_dyn[f"cross_v_{i}"] = {0: "B", 2: "S"}
    for i in range(n_layers):
        step_args.extend(
            [
                torch.zeros(B, n_heads, P, head_dim, dtype=torch.float32),
                torch.zeros(B, n_heads, P, head_dim, dtype=torch.float32),
                torch.zeros(B, cfg.dim, conv_state_len, dtype=torch.float32),
            ]
        )
        step_in_names.extend([f"past_k_{i}", f"past_v_{i}", f"conv_{i}"])
        step_out_names.extend([f"new_k_{i}", f"new_v_{i}", f"new_conv_{i}"])
        step_dyn[f"past_k_{i}"] = {0: "B", 2: "P"}
        step_dyn[f"past_v_{i}"] = {0: "B", 2: "P"}
        step_dyn[f"conv_{i}"] = {0: "B"}
        step_dyn[f"new_k_{i}"] = {0: "B", 2: "P"}
        step_dyn[f"new_v_{i}"] = {0: "B", 2: "P"}
        step_dyn[f"new_conv_{i}"] = {0: "B"}

    enc_fp32 = out_path / "tts_encoder_fp32.onnx"
    enc_fp16 = out_path / "tts_encoder_fp16.onnx"
    step_fp32 = out_path / "tts_decoder_step_fp32.onnx"
    step_fp16 = out_path / "tts_decoder_step_fp16.onnx"

    with _onnx_rmsnorm_patch():
        torch.onnx.export(
            enc_wrapper,
            (text_ids, text_mask, speaker_ids, speed, pitch_shift, pitch_range),
            str(enc_fp32),
            input_names=[
                "text_ids",
                "text_mask",
                "speaker_ids",
                "speed",
                "pitch_shift",
                "pitch_range",
            ],
            output_names=enc_out_names,
            dynamic_axes=enc_dyn,
            opset_version=opset_version,
            dynamo=False,
        )
        torch.onnx.export(
            step_wrapper,
            (audio_step, dec_cond_d, text_mask, pos_d, *step_args),
            str(step_fp32),
            input_names=step_in_names,
            output_names=step_out_names,
            dynamic_axes=step_dyn,
            opset_version=opset_version,
            dynamo=False,
        )

    io_dtype = "float32" if io_fp32 else "float16"
    base_meta = {
        "component": "indic_tts",
        "precision": "fp16",
        "io_dtype": io_dtype,
        "step": str(meta.get("step", -1)),
        "n_dec_layers": str(cfg.n_dec_layers),
        "n_codebooks": str(cfg.n_codebooks),
        "codebook_size": str(cfg.codebook_size),
    }
    _convert_onnx_to_fp16(
        enc_fp32,
        enc_fp16,
        keep_io_types=io_fp32,
        metadata={**base_meta, "role": "tts_encoder"},
    )
    _convert_onnx_to_fp16(
        step_fp32,
        step_fp16,
        keep_io_types=io_fp32,
        metadata={**base_meta, "role": "tts_decoder_step"},
    )
    if not keep_fp32:
        enc_fp32.unlink(missing_ok=True)
        step_fp32.unlink(missing_ok=True)

    tok_out = tokenizer.save(out_path / "tokenizer.json")
    cfg_dict = asdict(cfg)
    cfg_dict["train_langs"] = list(cfg.train_langs)
    payload = {
        "precision": "fp16",
        "io_dtype": io_dtype,
        "encoder_file": enc_fp16.name,
        "decoder_file": step_fp16.name,
        "tokenizer_file": tok_out.name,
        "checkpoint": str(checkpoint_path),
        "step": meta.get("step"),
        "epoch": meta.get("epoch"),
        "weights_dtype": meta.get("weights_dtype"),
        "bf16_codec_checkpoint": meta.get("bf16_codec_checkpoint"),
        "model_config": cfg_dict,
    }
    cfg_out = out_path / "tts_config.json"
    cfg_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    result: dict[str, Any] = {
        "out_dir": out_path,
        "precision": "fp16",
        "encoder": enc_fp16,
        "decoder_step": step_fp16,
        "config": cfg_out,
        "tokenizer": tok_out,
        "step": meta.get("step", "?"),
        "io_dtype": io_dtype,
    }

    if with_codec:
        resolved_codec = codec_checkpoint
        if resolved_codec is None:
            if meta.get("raw_weights_dtype") == torch.bfloat16:
                resolved_codec = meta.get("bf16_codec_checkpoint")
            resolved_codec = resolved_codec or cfg.codec_checkpoint
        c_out = Path(codec_out_dir) if codec_out_dir is not None else DEFAULT_CODEC_OUT_DIR
        result["codec"] = export_codec_onnx(
            checkpoint_path=resolved_codec,
            out_dir=c_out,
            config_path=codec_config or cfg.codec_config,
            indic_vocoder_dir=cfg.indic_vocoder_dir,
            io_fp16=codec_io_fp16,
            opset_version=opset_version,
            keep_fp32=keep_fp32,
            verify=verify,
        )

    if verify:
        import onnxruntime as ort

        np_io = np.float32 if io_fp32 else np.float16
        s_enc = ort.InferenceSession(str(enc_fp16), providers=["CPUExecutionProvider"])
        s_step = ort.InferenceSession(str(step_fp16), providers=["CPUExecutionProvider"])

        verify_metrics: dict[str, float] = {}
        for vb, vs, vp in ((1, 7, 0), (2, 9, 3)):
            ti_v = torch.randint(0, cfg.vocab_size, (vb, vs), dtype=torch.long)
            tm_v = torch.ones(vb, vs, dtype=torch.bool)
            if vb > 1:
                tm_v[1, 5:] = False
            spk_v = torch.tensor([i % max(1, cfg.n_speakers) for i in range(vb)], dtype=torch.long)
            sp_v = torch.full((vb,), 0.05, dtype=torch.float32)
            ps_v = torch.full((vb,), -0.1, dtype=torch.float32)
            pr_v = torch.full((vb,), 0.5, dtype=torch.float32)

            with torch.no_grad():
                pt_enc_outs = enc_wrapper(ti_v, tm_v, spk_v, sp_v, ps_v, pr_v)

            ort_enc_outs = s_enc.run(
                None,
                {
                    "text_ids": ti_v.numpy(),
                    "text_mask": tm_v.numpy(),
                    "speaker_ids": spk_v.numpy(),
                    "speed": sp_v.numpy().astype(np_io),
                    "pitch_shift": ps_v.numpy().astype(np_io),
                    "pitch_range": pr_v.numpy().astype(np_io),
                },
            )
            cond_diff = float(
                np.max(
                    np.abs(ort_enc_outs[0].astype(np.float32) - pt_enc_outs[0].numpy())
                )
            )

            audio_v = torch.full((vb, cfg.n_codebooks, 1), cfg.audio_bos_id, dtype=torch.long)
            pos_v = torch.tensor(vp, dtype=torch.long)
            past_pt = []
            step_feeds: dict[str, np.ndarray] = {
                "audio_step": audio_v.numpy(),
                "dec_cond": ort_enc_outs[0],
                "cross_mask": tm_v.numpy(),
                "pos": np.array(vp, dtype=np.int64),
            }
            for i in range(n_layers):
                step_feeds[f"cross_k_{i}"] = ort_enc_outs[1 + 2 * i]
                step_feeds[f"cross_v_{i}"] = ort_enc_outs[1 + 2 * i + 1]
            for i in range(n_layers):
                pk = torch.randn(vb, n_heads, vp, head_dim, dtype=torch.float32) * 0.1
                pv = torch.randn(vb, n_heads, vp, head_dim, dtype=torch.float32) * 0.1
                cv = torch.randn(vb, cfg.dim, conv_state_len, dtype=torch.float32) * 0.1
                past_pt.extend([pk, pv, cv])
                step_feeds[f"past_k_{i}"] = pk.numpy().astype(np_io)
                step_feeds[f"past_v_{i}"] = pv.numpy().astype(np_io)
                step_feeds[f"conv_{i}"] = cv.numpy().astype(np_io)

            with torch.no_grad():
                pt_step_outs = step_wrapper(
                    audio_v, pt_enc_outs[0], tm_v, pos_v, *pt_enc_outs[1:], *past_pt
                )
            ort_step_outs = s_step.run(None, step_feeds)
            logits_diff = float(
                np.max(
                    np.abs(ort_step_outs[0].astype(np.float32) - pt_step_outs[0].numpy())
                )
            )
            verify_metrics[f"b{vb}_p{vp}_dec_cond_max_diff"] = cond_diff
            verify_metrics[f"b{vb}_p{vp}_logits_max_diff"] = logits_diff

        result["verify"] = verify_metrics

    return result
