
from __future__ import annotations

import json
import sys
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import torch
import torch.nn as nn
import torch.nn.functional as F
from onnxruntime.transformers.float16 import convert_float_to_float16
from torch.nn.utils import parametrize

DEFAULT_OUT_DIR = Path(__file__).resolve().parent / "models"
DEFAULT_CODEC_CHECKPOINT = (
    r"C:\Users\TADASHI\Desktop\IndicVocoder\runs\codec_12hz"
    r"\export_step_0234000\generator.pt"
)
DEFAULT_INDIC_VOCODER_DIR = r"C:\Users\TADASHI\Desktop\IndicVocoder"


def _find_vocoder_root(
    checkpoint_path: Path,
    indic_vocoder_dir: str | Path | None = None,
) -> Path:
    for parent in checkpoint_path.resolve().parents:
        if (parent / "vocoder" / "__init__.py").is_file():
            return parent
    if indic_vocoder_dir is not None:
        root = Path(indic_vocoder_dir)
        if (root / "vocoder" / "__init__.py").is_file():
            return root
    raise FileNotFoundError(
        f"Could not locate the `vocoder` package near {checkpoint_path} or {indic_vocoder_dir}"
    )


def _load_vocoder_codec(
    checkpoint_path: str | Path,
    config_path: str | Path | None = None,
    indic_vocoder_dir: str | Path | None = None,
) -> tuple[nn.Module, Any, int]:
    ckpt_path = Path(checkpoint_path)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Codec checkpoint not found: {ckpt_path}")

    cfg_path = Path(config_path) if config_path else ckpt_path.parent / "config.json"
    if not cfg_path.exists():
        raise FileNotFoundError(
            f"Codec config not found at {cfg_path}; pass config_path explicitly"
        )

    vocoder_root = str(_find_vocoder_root(ckpt_path, indic_vocoder_dir))
    added = vocoder_root not in sys.path
    if added:
        sys.path.append(vocoder_root)
    try:
        from vocoder.config import (
            AudioConfig,
            CodecConfig,
            Config as VocoderFullConfig,
            DataConfig,
            TrainConfig,
        )
        from vocoder.model import AudioCodec
    finally:
        if added and vocoder_root in sys.path:
            sys.path.remove(vocoder_root)

    raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    voc_cfg = VocoderFullConfig(
        model=CodecConfig(**raw["model"]),
        audio=AudioConfig(**raw["audio"]),
        data=DataConfig(**raw.get("data", {})),
        train=TrainConfig(**raw.get("train", {})),
    )

    state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = state.get("generator", state)
    if any(k.startswith("_orig_mod.") for k in sd):
        sd = {k.removeprefix("_orig_mod."): v for k, v in sd.items()}

    codec = AudioCodec(voc_cfg.model)
    codec.load_state_dict(sd, strict=True)
    codec = codec.float().eval()
    for param in codec.parameters():
        param.requires_grad_(False)

    step = int(state.get("step", -1))
    return codec, voc_cfg, step


def _prepare_codec_for_onnx(codec: nn.Module) -> nn.Module:
    for module in codec.modules():
        if parametrize.is_parametrized(module):
            for key in list(module.parametrizations.keys()):
                parametrize.remove_parametrizations(
                    module, key, leave_parametrized=True
                )

    if hasattr(codec, "quantizer"):
        for q in codec.quantizer.quantizers:
            if getattr(q, "l2_norm", False):
                with torch.no_grad():
                    q.codebook.weight.copy_(
                        F.normalize(q.codebook.weight.float(), p=2, dim=-1, eps=1e-6)
                    )
                q._normalized_codebook = lambda self=q: self.codebook.weight.float()

    return codec.eval()


def _toposort_graph(graph: onnx.GraphProto) -> None:
    for node in graph.node:
        for attr in node.attribute:
            if attr.type == onnx.AttributeProto.GRAPH and attr.g is not None:
                _toposort_graph(attr.g)
            elif attr.type == onnx.AttributeProto.GRAPHS:
                for sub_g in attr.graphs:
                    _toposort_graph(sub_g)

    available = {""}
    available.update(inp.name for inp in graph.input)
    available.update(init.name for init in graph.initializer)
    available.update(init.name for init in graph.sparse_initializer)

    nodes = list(graph.node)
    producers: dict[str, int] = {}
    for idx, node in enumerate(nodes):
        for out_name in node.output:
            if out_name:
                producers[out_name] = idx

    indegree = [0] * len(nodes)
    dependents: list[list[int]] = [[] for _ in range(len(nodes))]
    for idx, node in enumerate(nodes):
        seen_parents: set[int] = set()
        for inp_name in node.input:
            if inp_name and inp_name not in available and inp_name in producers:
                parent_idx = producers[inp_name]
                if parent_idx not in seen_parents:
                    seen_parents.add(parent_idx)
                    indegree[idx] += 1
                    dependents[parent_idx].append(idx)

    queue = deque(idx for idx, deg in enumerate(indegree) if deg == 0)
    ordered: list[onnx.NodeProto] = []
    while queue:
        idx = queue.popleft()
        ordered.append(nodes[idx])
        for child_idx in dependents[idx]:
            indegree[child_idx] -= 1
            if indegree[child_idx] == 0:
                queue.append(child_idx)

    if len(ordered) != len(nodes):
        raise RuntimeError(
            f"ONNX graph topological sort failed ({len(ordered)} != {len(nodes)})"
        )

    del graph.node[:]
    graph.node.extend(ordered)


def _set_onnx_metadata(model: onnx.ModelProto, metadata: dict[str, str]) -> None:
    existing = {p.key: p for p in model.metadata_props}
    for key, value in metadata.items():
        if key in existing:
            existing[key].value = str(value)
        else:
            prop = model.metadata_props.add()
            prop.key = str(key)
            prop.value = str(value)


def _convert_onnx_to_fp16(
    src_path: Path,
    dst_path: Path,
    *,
    keep_io_types: bool,
    metadata: dict[str, str],
) -> None:
    model = onnx.load(str(src_path))
    model_fp16 = convert_float_to_float16(model, keep_io_types=keep_io_types)
    _toposort_graph(model_fp16.graph)
    _set_onnx_metadata(model_fp16, metadata)
    onnx.checker.check_model(model_fp16, full_check=True)
    onnx.save(model_fp16, str(dst_path))


class _CodecEncoderWrapper(nn.Module):
    def __init__(self, codec: nn.Module):
        super().__init__()
        self.codec = codec

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        z = self.codec.encoder(wav)
        return self.codec.quantizer(z, n_codebooks=self.codec.n_codebooks).codes


class _CodecDecoderWrapper(nn.Module):
    def __init__(self, codec: nn.Module):
        super().__init__()
        self.codec = codec

    def forward(self, codes: torch.Tensor) -> torch.Tensor:
        codes = codes.clamp(0, self.codec.codebook_size - 1)
        return self.codec.decode(codes)


def export_codec_onnx(
    checkpoint_path: str | Path = DEFAULT_CODEC_CHECKPOINT,
    out_dir: str | Path = DEFAULT_OUT_DIR,
    *,
    config_path: str | Path | None = None,
    indic_vocoder_dir: str | Path | None = DEFAULT_INDIC_VOCODER_DIR,
    parts: str = "both",
    io_fp16: bool = False,
    opset_version: int = 18,
    keep_fp32: bool = False,
    verify: bool = False,
) -> dict[str, Any]:
    if parts not in ("both", "encoder", "decoder"):
        raise ValueError(f"parts must be 'both', 'encoder', or 'decoder'; got {parts!r}")

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    codec_ref, _, codec_step = _load_vocoder_codec(
        checkpoint_path,
        config_path=config_path,
        indic_vocoder_dir=indic_vocoder_dir,
    )

    sample_rate = int(codec_ref.sample_rate)
    hop_length = int(codec_ref.hop_length)
    n_codebooks = int(codec_ref.n_codebooks)
    codebook_size = int(codec_ref.codebook_size)

    dummy_frames = 12
    dummy_wav = torch.randn(2, 1, dummy_frames * hop_length, dtype=torch.float32) * 0.1
    dummy_codes = torch.randint(0, codebook_size, (2, n_codebooks, dummy_frames), dtype=torch.long)

    ref_codes_pt = ref_wav_pt = None
    if verify:
        with torch.no_grad():
            ref_codes_pt = codec_ref.encode(dummy_wav).numpy()
            ref_wav_pt = codec_ref.decode(torch.from_numpy(ref_codes_pt)).numpy()

    codec = _prepare_codec_for_onnx(codec_ref)
    io_dtype = "float16" if io_fp16 else "float32"
    base_meta = {
        "component": "indic_audio_codec",
        "precision": "fp16",
        "io_dtype": io_dtype,
        "sample_rate": str(sample_rate),
        "hop_length": str(hop_length),
        "n_codebooks": str(n_codebooks),
        "codebook_size": str(codebook_size),
        "codec_step": str(codec_step),
    }

    exported: dict[str, Any] = {
        "out_dir": out_path,
        "precision": "fp16",
        "sample_rate": sample_rate,
        "hop_length": hop_length,
        "n_codebooks": n_codebooks,
        "codebook_size": codebook_size,
        "codec_step": codec_step,
        "io_dtype": io_dtype,
    }

    if parts in ("both", "encoder"):
        enc_fp32 = out_path / "codec_encoder_fp32.onnx"
        enc_fp16 = out_path / "codec_encoder_fp16.onnx"
        torch.onnx.export(
            _CodecEncoderWrapper(codec).eval(),
            (dummy_wav,),
            str(enc_fp32),
            input_names=["wav"],
            output_names=["codes"],
            dynamic_axes={"wav": {0: "B", 2: "N"}, "codes": {0: "B", 2: "T"}},
            opset_version=opset_version,
            dynamo=False,
        )
        _convert_onnx_to_fp16(
            enc_fp32,
            enc_fp16,
            keep_io_types=not io_fp16,
            metadata={**base_meta, "role": "encoder"},
        )
        if not keep_fp32:
            enc_fp32.unlink(missing_ok=True)
        exported["encoder"] = enc_fp16

    if parts in ("both", "decoder"):
        dec_fp32 = out_path / "codec_decoder_fp32.onnx"
        dec_fp16 = out_path / "codec_decoder_fp16.onnx"
        torch.onnx.export(
            _CodecDecoderWrapper(codec).eval(),
            (dummy_codes,),
            str(dec_fp32),
            input_names=["codes"],
            output_names=["wav"],
            dynamic_axes={"codes": {0: "B", 2: "T"}, "wav": {0: "B", 2: "N"}},
            opset_version=opset_version,
            dynamo=False,
        )
        _convert_onnx_to_fp16(
            dec_fp32,
            dec_fp16,
            keep_io_types=not io_fp16,
            metadata={**base_meta, "role": "decoder"},
        )
        if not keep_fp32:
            dec_fp32.unlink(missing_ok=True)
        exported["decoder"] = dec_fp16

    cfg_payload = {
        "precision": "fp16",
        "io_dtype": io_dtype,
        "sample_rate": sample_rate,
        "hop_length": hop_length,
        "n_codebooks": n_codebooks,
        "codebook_size": codebook_size,
        "codec_step": codec_step,
        "encoder_file": "codec_encoder_fp16.onnx" if "encoder" in exported else None,
        "decoder_file": "codec_decoder_fp16.onnx" if "decoder" in exported else None,
    }
    cfg_out = out_path / "codec_config.json"
    cfg_out.write_text(json.dumps(cfg_payload, indent=2), encoding="utf-8")
    exported["config"] = cfg_out

    if verify:
        import onnxruntime as ort

        np_io = np.float16 if io_fp16 else np.float32
        metrics: dict[str, float] = {}
        if "encoder" in exported and ref_codes_pt is not None:
            s_enc = ort.InferenceSession(
                str(exported["encoder"]), providers=["CPUExecutionProvider"]
            )
            ort_codes = s_enc.run(None, {"wav": dummy_wav.numpy().astype(np_io)})[0]
            metrics["encoder_code_match"] = float(np.mean(ort_codes == ref_codes_pt))
            metrics["encoder_cb0_match"] = float(
                np.mean(ort_codes[:, 0] == ref_codes_pt[:, 0])
            )
        if "decoder" in exported and ref_wav_pt is not None:
            s_dec = ort.InferenceSession(
                str(exported["decoder"]), providers=["CPUExecutionProvider"]
            )
            ort_wav = s_dec.run(None, {"codes": ref_codes_pt})[0].astype(np.float32)
            diff = ort_wav - ref_wav_pt
            sig_power = float(np.mean(ref_wav_pt**2))
            err_power = max(1e-12, float(np.mean(diff**2)))
            metrics["decoder_max_abs_diff"] = float(np.max(np.abs(diff)))
            metrics["decoder_rmse"] = float(np.sqrt(np.mean(diff**2)))
            metrics["decoder_snr_db"] = float(10.0 * np.log10(max(1e-12, sig_power) / err_power))
        exported["verify"] = metrics

    return exported
