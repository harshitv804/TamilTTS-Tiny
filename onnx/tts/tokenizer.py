
from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path

DEFAULT_TOKENIZER_PATH = Path(__file__).resolve().parent / "models" / "tokenizer.json"

PAD_TOKEN = "<|pad|>"
BOS_TOKEN = "<|bos|>"
EOS_TOKEN = "<|eos|>"
UNK_TOKEN = "<|unk|>"
UNUSED_TOKENS: tuple[str, ...] = tuple(f"<|unused_{i}|>" for i in range(10))
SPECIAL_TOKENS: tuple[str, ...] = (
    PAD_TOKEN,
    BOS_TOKEN,
    EOS_TOKEN,
    UNK_TOKEN,
    *UNUSED_TOKENS,
)

_INDIC_BLOCKS: tuple[tuple[int, int], ...] = (
    (0x0900, 0x097F),  # Devanagari
    (0x0B80, 0x0BFF),  # Tamil
    (0x0C00, 0x0C7F),  # Telugu
    (0x0C80, 0x0CFF),  # Kannada
    (0x0D00, 0x0D7F),  # Malayalam
)

_ASCII_CHARS: list[str] = [
    chr(cp) for cp in range(0x20, 0x7F) if not (0x41 <= cp <= 0x5A)
]
_EXTRA_INDIC_CHARS: list[str] = [
    "\u200c",  # Zero-width non-joiner
    "\u200d",  # Zero-width joiner
    "\u20b9",  # Indian Rupee sign
]

_WHITESPACE_RE = re.compile(r"\s+")
_INVISIBLE_NOISE_RE = re.compile(r"[\u200b\ufeff\u00ad]")
_PUNCT_TRANSLATION = str.maketrans(
    {
        "\u2018": "'",
        "\u2019": "'",
        "\u201a": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u201e": '"',
        "\u2013": "-",
        "\u2014": "-",
        "\u2212": "-",
        "\u2026": "...",
    }
)


def normalize_text(text: str) -> str:
    text = _INVISIBLE_NOISE_RE.sub("", text)
    text = unicodedata.normalize("NFKC", text)
    text = text.translate(_PUNCT_TRANSLATION)
    text = text.lower()
    text = _WHITESPACE_RE.sub(" ", text).strip()
    return text


def _build_default_vocab() -> list[str]:
    vocab: list[str] = list(SPECIAL_TOKENS)
    seen = set(vocab)

    def _add(ch: str) -> None:
        if ch not in seen:
            seen.add(ch)
            vocab.append(ch)

    for ch in _ASCII_CHARS:
        _add(ch)

    for start, end in _INDIC_BLOCKS:
        for cp in range(start, end + 1):
            ch = chr(cp)
            if unicodedata.category(ch) != "Cn":
                _add(ch)

    for ch in _EXTRA_INDIC_CHARS:
        _add(ch)

    return vocab


class GraphemeTokenizer:

    def __init__(self, vocab: list[str] | None = None):
        if vocab is None:
            vocab = _build_default_vocab()

        self.id_to_token: list[str] = list(vocab)
        self.token_to_id: dict[str, int] = {
            tok: idx for idx, tok in enumerate(self.id_to_token)
        }

        for tok in SPECIAL_TOKENS:
            if tok not in self.token_to_id:
                raise ValueError(f"Missing required special token {tok!r} in vocab")

        self.pad_id = self.token_to_id[PAD_TOKEN]
        self.bos_id = self.token_to_id[BOS_TOKEN]
        self.eos_id = self.token_to_id[EOS_TOKEN]
        self.unk_id = self.token_to_id[UNK_TOKEN]

        multi_char_tokens = sorted(
            (tok for tok in self.id_to_token if len(tok) > 1),
            key=len,
            reverse=True,
        )
        self._special_ids = {
            idx for idx, tok in enumerate(self.id_to_token) if len(tok) > 1
        }
        self._special_re = (
            re.compile("(" + "|".join(re.escape(t) for t in multi_char_tokens) + ")")
            if multi_char_tokens
            else None
        )

    @property
    def vocab_size(self) -> int:
        return len(self.id_to_token)

    def __len__(self) -> int:
        return self.vocab_size

    def normalize(self, text: str) -> str:
        return normalize_text(text)

    def tokenize(self, text: str) -> list[str]:
        normalized = self.normalize(text)
        if not normalized:
            return []
        if self._special_re is None:
            return list(normalized)

        tokens: list[str] = []
        for chunk in self._special_re.split(normalized):
            if not chunk:
                continue
            if chunk in self.token_to_id and len(chunk) > 1:
                tokens.append(chunk)
            else:
                tokens.extend(chunk)
        return tokens

    def encode(
        self,
        text: str,
        add_bos: bool = True,
        add_eos: bool = True,
    ) -> list[int]:
        tokens = self.tokenize(text)
        ids = [self.token_to_id.get(tok, self.unk_id) for tok in tokens]
        if add_bos and (not ids or ids[0] != self.bos_id):
            ids.insert(0, self.bos_id)
        if add_eos and (not ids or ids[-1] != self.eos_id):
            ids.append(self.eos_id)
        return ids

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        out: list[str] = []
        for idx in ids:
            if skip_special_tokens and idx in self._special_ids:
                continue
            if 0 <= idx < len(self.id_to_token):
                out.append(self.id_to_token[idx])
            else:
                out.append(UNK_TOKEN)
        return "".join(out)

    def batch_encode(
        self,
        texts: list[str],
        add_bos: bool = True,
        add_eos: bool = True,
        max_len: int | None = None,
    ) -> tuple[list[list[int]], list[list[bool]]]:
        encoded: list[list[int]] = []
        for text in texts:
            ids = self.encode(text, add_bos=add_bos, add_eos=add_eos)
            if max_len is not None:
                ids = ids[:max_len]
            encoded.append(ids)

        pad_len = max((len(seq) for seq in encoded), default=0)
        padded_ids: list[list[int]] = []
        masks: list[list[bool]] = []

        for seq in encoded:
            pad_count = pad_len - len(seq)
            padded_ids.append(seq + [self.pad_id] * pad_count)
            masks.append([True] * len(seq) + [False] * pad_count)

        return padded_ids, masks

    def save(self, path: str | Path = DEFAULT_TOKENIZER_PATH) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "type": "grapheme_tokenizer",
            "special_tokens": list(SPECIAL_TOKENS),
            "vocab": self.id_to_token,
        }
        out_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return out_path

    @classmethod
    def from_file(cls, path: str | Path = DEFAULT_TOKENIZER_PATH) -> GraphemeTokenizer:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(vocab=data["vocab"])
