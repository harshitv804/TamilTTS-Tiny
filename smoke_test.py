"""Smoke test for GraphemeTokenizer and discrete audio-token TamilTTS-Tiny."""

import sys
from pathlib import Path

_SRC_DIR = Path(__file__).resolve().parent / "src"
if _SRC_DIR.is_dir() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from config import SPEAKER_TO_ID, SUPPORTED_SPEAKERS, Config, TrainingConfig
from grapheme_tokenizer import SPECIAL_TOKENS, UNUSED_TOKENS, GraphemeTokenizer


def test_tokenizer() -> GraphemeTokenizer:
    tok = GraphemeTokenizer()
    assert len(UNUSED_TOKENS) == 10
    assert all(t.startswith("<|") and t.endswith("|>") for t in SPECIAL_TOKENS)

    samples = {
        "en": "  Hello,   WORLD!  “Indic-TTS” １２３  ",
        "tam": "வணக்கம் உலகம்!",
        "hin": "नमस्ते दुनिया! क़लम",
        "tel": "నమస్కారం ప్రపంచం!",
        "mal": "നമസ്കാരം ലോകം! അവൻ",
        "kan": "ನಮಸ್ಕಾರ ಪ್ರಪಂಚ!",
    }

    for lang, text in samples.items():
        norm = tok.normalize(text)
        ids = tok.encode(text)
        decoded = tok.decode(ids)
        assert tok.unk_id not in ids, f"Unexpected <|unk|> for {lang}: {text!r}"
        assert decoded == norm, f"Roundtrip mismatch for {lang}: {decoded!r} != {norm!r}"

    # Inline special tokens are tokenized atomically
    spl_text = "<|bos|> Hello, WORLD! नमस्ते <|unused_0|> <|eos|>"
    spl_tokens = tok.tokenize(spl_text)
    assert spl_tokens[0] == "<|bos|>" and spl_tokens[-1] == "<|eos|>"
    assert "<|unused_0|>" in spl_tokens
    spl_ids = tok.encode(spl_text, add_bos=False, add_eos=False)
    assert tok.encode(spl_text) == spl_ids  # Does not duplicate <|bos|>/<|eos|>
    assert spl_ids[0] == tok.bos_id and spl_ids[-1] == tok.eos_id
    assert tok.token_to_id["<|unused_0|>"] in spl_ids
    assert tok.decode(spl_ids).strip() == "hello, world! नमस्ते"
    assert (
        tok.decode(spl_ids, skip_special_tokens=False)
        == "<|bos|> hello, world! नमस्ते <|unused_0|> <|eos|>"
    )

    # Out-of-vocabulary language/script characters fall back cleanly to <|unk|>
    other_ids = tok.encode("বাংলা")
    assert all(i == tok.unk_id for i in other_ids[1:-1])

    batch_ids, batch_mask = tok.batch_encode(list(samples.values()))
    assert len(batch_ids) == len(samples)
    assert len(batch_mask) == len(samples)
    print(f"Tokenizer OK: vocab_size={tok.vocab_size}, special_tokens={len(SPECIAL_TOKENS)}")
    return tok


def test_model(tok: GraphemeTokenizer) -> None:
    try:
        import torch
    except ModuleNotFoundError:
        print("Skipping model smoke test: torch is not installed.")
        return

    from components import (
        AudioTokenPrenet,
        DepthwisePointwiseConv,
        IndicTTS,
        IndicTTSDec,
        IndicTTSEnc,
        ProsodyConditioner,
        decode_audio_tokens,
        load_codec,
    )
    from collate import IndicTTSCollator
    from train import compute_tts_loss

    cfg = Config(
        vocab_size=tok.vocab_size,
        n_speakers=len(SUPPORTED_SPEAKERS),
        dim=128,
        n_heads=4,
        n_enc_layers=2,
        n_dec_layers=2,
        ffn_dim=256,
        audio_emb_dim=64,
    )
    model = IndicTTS(cfg)
    assert isinstance(model.encoder, IndicTTSEnc)
    assert isinstance(model.decoder, IndicTTSDec)
    assert not hasattr(model.decoder, "depth")
    assert isinstance(model.decoder.prosody, ProsodyConditioner)
    assert isinstance(model.encoder.prosody, ProsodyConditioner)
    assert model.decoder.speaker_emb is model.encoder.speaker_emb
    assert model.decoder.rope is model.encoder.rope
    assert not hasattr(model.encoder, "pos")
    assert not hasattr(model.decoder, "pos")
    assert isinstance(model.decoder.prenet, AudioTokenPrenet)
    assert len(model.decoder.prenet.tok_embs) == cfg.n_codebooks
    assert all(
        isinstance(layer.conv, DepthwisePointwiseConv) and not layer.conv.causal
        for layer in model.encoder.layers
    )
    assert all(
        hasattr(layer, "conv") and layer.conv.causal
        for layer in model.decoder.layers
    )
    model.init_weights()
    for emb in model.decoder.prenet.tok_embs:
        assert torch.equal(
            emb.weight[cfg.audio_pad_id], torch.zeros(cfg.audio_emb_dim)
        ), "padding_idx embedding row must remain zero after init_weights"

    texts = ["Hello Indic TTS!", "வணக்கம்"]
    speakers = ["male", "female"]
    batch_ids, batch_mask = tok.batch_encode(texts, add_bos=False, add_eos=True)

    text_ids = torch.tensor(batch_ids, dtype=torch.long)
    text_mask = torch.tensor(batch_mask, dtype=torch.bool)
    speaker_ids = torch.tensor([SPEAKER_TO_ID[s] for s in speakers], dtype=torch.long)
    speed = torch.tensor([0.1, -0.2], dtype=torch.float32)
    pitch_shift = torch.tensor([0.0, 0.25], dtype=torch.float32)
    pitch_range = torch.tensor([0.5, 0.8], dtype=torch.float32)

    B, K, T_frames = len(texts), cfg.n_codebooks, 24
    audio_tokens = torch.randint(0, cfg.codebook_size, (B, K, T_frames))
    audio_mask = torch.ones(B, T_frames, dtype=torch.bool)
    audio_mask[1, -6:] = False
    audio_tokens = audio_tokens.masked_fill(~audio_mask.unsqueeze(1), cfg.audio_pad_id)

    # Standalone encoder / decoder call path
    memory = model.encoder(
        text_ids,
        text_mask=text_mask,
        speaker_ids=speaker_ids,
        speed=speed,
        pitch_shift=pitch_shift,
        pitch_range=pitch_range,
    )
    dec_in, dec_tgt, dec_mask = model.decoder.prepare_inputs_and_targets(
        audio_tokens, audio_mask=audio_mask
    )
    max_delay = (K - 1) if cfg.use_delay_pattern else 0
    expected_seq = T_frames + 1 + max_delay
    assert dec_in.shape == (B, K, expected_seq)
    assert dec_tgt.shape == (B, K, expected_seq)
    assert dec_mask.shape == (B, expected_seq)

    dec_logits = model.decoder(
        dec_in,
        memory,
        cross_mask=text_mask,
        audio_mask=dec_mask,
        speaker_ids=speaker_ids,
        speed=speed,
        pitch_shift=pitch_shift,
        pitch_range=pitch_range,
    )
    assert dec_logits.shape == (B, K, expected_seq, cfg.audio_vocab_size)

    out = model(
        text_ids=text_ids,
        audio_tokens=audio_tokens,
        text_mask=text_mask,
        audio_mask=audio_mask,
        speaker_ids=speaker_ids,
        speed=speed,
        pitch_shift=pitch_shift,
        pitch_range=pitch_range,
    )
    loss, metrics = compute_tts_loss(out, cfg, TrainingConfig())
    assert torch.isfinite(loss)
    loss.backward()
    for emb in model.decoder.prenet.tok_embs:
        assert emb.weight.grad is None or torch.equal(
            emb.weight.grad[cfg.audio_pad_id], torch.zeros(cfg.audio_emb_dim)
        ), "padding_idx embedding row must receive zero gradient when tied"
    model.zero_grad(set_to_none=True)
    print(
        "logits:",
        tuple(out["logits"].shape),
        "targets:",
        tuple(out["targets"].shape),
        "ce_loss:",
        round(metrics["loss"], 4),
    )

    model.eval()
    gen_codes, gen_mask = model.generate(
        text_ids[:1],
        text_mask=text_mask[:1],
        speaker_ids=speaker_ids[:1],
        speed=speed[:1],
        pitch_shift=pitch_shift[:1],
        pitch_range=pitch_range[:1],
        max_steps=8,
        do_sample=False,
    )
    assert gen_codes.dim() == 3 and gen_codes.shape[:2] == (1, K)
    assert gen_codes.shape[2] == gen_mask.shape[1] and 1 <= gen_codes.shape[2] <= 8
    assert int(gen_codes.min()) >= 0 and int(gen_codes.max()) < cfg.codebook_size
    print("generated codes:", tuple(gen_codes.shape))

    if Path(cfg.codec_checkpoint).exists():
        codec, _, _ = load_codec(
            cfg.codec_checkpoint,
            config_path=cfg.codec_config,
            device="cpu",
            indic_vocoder_dir=cfg.indic_vocoder_dir,
        )
        collator = IndicTTSCollator(cfg=cfg, tokenizer=tok, codec=codec)
        rows = [
            {
                "text": "Hello world",
                "audio": {"array": torch.randn(24000).numpy(), "sampling_rate": 24000},
                "gender": "female",
            },
            {
                "text": "नमस्ते",
                "audio": {"array": torch.randn(48000).numpy(), "sampling_rate": 48000},
                "gender": "male",
            },
            {
                "text": None,
                "audio": {"array": torch.randn(24000).numpy(), "sampling_rate": 24000},
                "gender": "female",
            },
            {
                "text": "Too long clip",
                "audio": {"array": torch.zeros(60 * 8000 + 1).numpy(), "sampling_rate": 8000},
                "gender": "male",
            },
        ]
        batch = collator(rows)
        assert batch["audio_tokens"].shape[1] == cfg.n_codebooks
        assert batch["audio_mask"].shape[0] == 2  # None-text and >60s rows are dropped
        empty_batch = collator([rows[-1]])
        assert empty_batch["audio_mask"].shape == (0, 0)
        wav_hat = decode_audio_tokens(codec, gen_codes, audio_mask=gen_mask)
        assert wav_hat.shape == (1, 1, gen_codes.shape[2] * cfg.codec_hop_length)
        print("codec roundtrip OK:", tuple(batch["audio_tokens"].shape), "->", tuple(wav_hat.shape))


if __name__ == "__main__":
    tokenizer = test_tokenizer()
    test_model(tokenizer)
