
from __future__ import annotations

from typing import Any

__all__ = [
    "DEFAULT_TTS_DIR",
    "GraphemeTokenizer",
    "OnnxIndicTTS",
    "OnnxTamilTTSTiny",
    "TextChunk",
    "export_tts_onnx",
    "split_text_chunks",
    "stitch_audio_chunks",
]


def __getattr__(name: str) -> Any:
    if name in (
        "DEFAULT_TTS_DIR",
        "OnnxIndicTTS",
        "OnnxTamilTTSTiny",
        "TextChunk",
        "split_text_chunks",
        "stitch_audio_chunks",
    ):
        from . import infer

        return getattr(infer, name)
    if name == "GraphemeTokenizer":
        from . import tokenizer

        return tokenizer.GraphemeTokenizer
    if name == "export_tts_onnx":
        from . import export

        return export.export_tts_onnx
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
