
from __future__ import annotations

from typing import Any

__all__ = [
    "CodecMetadata",
    "DEFAULT_CODEC_DIR",
    "OnnxAudioCodec",
    "export_codec_onnx",
    "load_mono_audio",
    "save_mono_audio",
]


def __getattr__(name: str) -> Any:
    if name in (
        "CodecMetadata",
        "DEFAULT_CODEC_DIR",
        "OnnxAudioCodec",
        "load_mono_audio",
        "save_mono_audio",
    ):
        from . import infer

        return getattr(infer, name)
    if name == "export_codec_onnx":
        from . import export

        return export.export_codec_onnx
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
