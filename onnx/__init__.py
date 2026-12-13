from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

__all__ = [
    "CodecMetadata",
    "OnnxAudioCodec",
    "OnnxIndicTTS",
    "OnnxTamilTTSTiny",
    "TextChunk",
    "export_codec_onnx",
    "export_tts_onnx",
    "split_text_chunks",
    "stitch_audio_chunks",
]

_LOCAL_PKG_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _LOCAL_PKG_DIR.parent


def _find_site_onnx_init() -> Path | None:
    """Locate the third-party ``onnx`` package if installed alongside this repo package."""
    self_init = Path(__file__).resolve()
    for entry in sys.path:
        base = Path(entry or ".").resolve()
        if base == _REPO_ROOT:
            continue
        candidate = base / "onnx" / "__init__.py"
        if candidate.is_file() and candidate.resolve() != self_init:
            return candidate
    return None


_SITE_ONNX_INIT = _find_site_onnx_init()
if _SITE_ONNX_INIT is not None:
    _site_dir = str(_SITE_ONNX_INIT.parent)
    if _site_dir not in __path__:
        __path__.append(_site_dir)

_SITE_ONNX_NS: dict[str, Any] | None = None


def _load_site_onnx() -> dict[str, Any]:
    global _SITE_ONNX_NS
    if _SITE_ONNX_NS is not None:
        return _SITE_ONNX_NS
    if _SITE_ONNX_INIT is None:
        raise AttributeError("third-party 'onnx' package is not installed")
    ns: dict[str, Any] = {
        "__name__": __name__,
        "__package__": __package__,
        "__file__": str(_SITE_ONNX_INIT),
        "__path__": __path__,
    }
    _SITE_ONNX_NS = ns
    code = compile(_SITE_ONNX_INIT.read_text(encoding="utf-8"), str(_SITE_ONNX_INIT), "exec")
    exec(code, ns)
    return ns


def __getattr__(name: str) -> Any:
    if name in ("CodecMetadata", "OnnxAudioCodec", "export_codec_onnx"):
        from . import codec

        return getattr(codec, name)
    if name in (
        "OnnxIndicTTS",
        "OnnxTamilTTSTiny",
        "TextChunk",
        "export_tts_onnx",
        "split_text_chunks",
        "stitch_audio_chunks",
    ):
        from . import tts

        return getattr(tts, name)
    if _SITE_ONNX_INIT is not None:
        ns = _load_site_onnx()
        if name in ns:
            return ns[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
