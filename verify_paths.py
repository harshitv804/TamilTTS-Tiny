"""Verify delay-pattern layout, causal masking, KV-cache equivalence, and codec flow."""

from __future__ import annotations

import sys
from pathlib import Path

_SRC_DIR = Path(__file__).resolve().parent / "src"
if _SRC_DIR.is_dir() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

import torch

from collate import IndicTTSCollator
from components import Config, IndicTTS, decode_audio_tokens, load_codec


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))
    if not ok:
        raise SystemExit(1)


@torch.no_grad()
def main() -> None:
    torch.manual_seed(0)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = Config()
    model = IndicTTS(cfg).to(dev).eval()

    B, K, T = 1, cfg.n_codebooks, 12
    delays = torch.arange(K, device=dev) if cfg.use_delay_pattern else torch.zeros(K, device=dev)
    max_delay = int(delays.max().item())
    T_seq = T + 1 + max_delay

    tokens = torch.randint(0, cfg.codebook_size, (B, K, T), device=dev)
    text_ids = torch.randint(1, cfg.vocab_size, (B, 8), device=dev)
    text_mask = torch.ones(B, 8, dtype=torch.bool, device=dev)
    spk = torch.zeros(B, dtype=torch.long, device=dev)
    memory = model.encode(text_ids, text_mask=text_mask, speaker_ids=spk)
    dec = model.decoder

    # ---- 1) delay-pattern layout ----
    dec_in, dec_tgt, dec_mask = dec.prepare_inputs_and_targets(tokens)
    check("decoder sequence length", dec_in.shape == (B, K, T_seq))
    check("dec_in[:, :, 0] is all BOS", bool((dec_in[:, :, 0] == cfg.audio_bos_id).all()))
    layout_ok = True
    for k in range(K):
        d = int(delays[k].item())
        layout_ok &= int(dec_in[0, k, 0]) == cfg.audio_bos_id
        layout_ok &= torch.equal(dec_in[0, k, d + 1], tokens[0, k, 0])
        layout_ok &= torch.equal(dec_tgt[0, k, d], tokens[0, k, 0])
        layout_ok &= int(dec_tgt[0, k, d + T]) == cfg.audio_eos_id
    check("per-stream delay/input/target/EOS layout", layout_ok)
    check(
        "dec_mask marks lengths+1+max_delay steps",
        int(dec_mask.sum()) == B * (T + 1 + max_delay),
    )

    dec_logits = model.decode(
        dec_in,
        memory,
        cross_mask=text_mask,
        audio_mask=dec_mask,
        speaker_ids=spk,
    )
    check(
        "logits shape [B, K, T_seq, V]",
        dec_logits.shape == (B, K, T_seq, cfg.audio_vocab_size),
    )

    # ---- 2) temporal causality: step t cannot see target frame t ----
    t = 5
    tokens2 = tokens.clone()
    tokens2[:, 0, t] = (tokens2[:, 0, t] + 17) % cfg.codebook_size
    in2, _, m2 = dec.prepare_inputs_and_targets(tokens2)
    out2 = model.decode(in2, memory, cross_mask=text_mask, audio_mask=m2, speaker_ids=spk)
    check(
        "logits[.., t] ignores frame t",
        torch.allclose(dec_logits[:, :, t], out2[:, :, t], atol=1e-5),
    )
    check(
        "logits[.., t+1] uses frame t",
        not torch.allclose(dec_logits[:, :, t + 1], out2[:, :, t + 1], atol=1e-4),
    )

    # ---- 3) delay causality: codebook 4 frame t enters the decoder at step t+5 ----
    tokens_d = tokens.clone()
    tokens_d[:, 4, t] = (tokens_d[:, 4, t] + 19) % cfg.codebook_size
    in_d, _, m_d = dec.prepare_inputs_and_targets(tokens_d)
    out_d = model.decode(in_d, memory, cross_mask=text_mask, audio_mask=m_d, speaker_ids=spk)
    check(
        "delay: step t+4 ignores codebook-4 frame t",
        torch.allclose(dec_logits[:, :, t + 4], out_d[:, :, t + 4], atol=1e-5),
    )
    check(
        "delay: step t+5 uses codebook-4 frame t",
        not torch.allclose(dec_logits[:, :, t + 5], out_d[:, :, t + 5], atol=1e-4),
    )

    # ---- 4) step 0 ignores all audio targets ----
    tokens3 = tokens.clone()
    tokens3[:, :, 0] = (tokens3[:, :, 0] + 23) % cfg.codebook_size
    in3, _, m3 = dec.prepare_inputs_and_targets(tokens3)
    out3 = model.decode(in3, memory, cross_mask=text_mask, audio_mask=m3, speaker_ids=spk)
    check(
        "logits[:, :, 0] ignores frame 0",
        torch.allclose(dec_logits[:, :, 0], out3[:, :, 0], atol=1e-5),
    )

    # ---- 5) KV-cache forward_step matches full-sequence decode ----
    cache = None
    step_logits = []
    for pos in range(T_seq):
        s_logits, cache = dec.forward_step(
            dec_in[:, :, pos : pos + 1],
            memory,
            pos=pos,
            cache=cache,
            cross_mask=text_mask,
            speaker_ids=spk,
        )
        step_logits.append(s_logits)
    cached_logits = torch.stack(step_logits, dim=2)
    check(
        "KV-cached forward_step == full decode()",
        torch.allclose(dec_logits, cached_logits, atol=1e-5),
        f"max_diff={(dec_logits - cached_logits).abs().max().item():.2e}",
    )

    # ---- 6) right-padded targets leave valid predictions unchanged ----
    mask = torch.ones(B, T, dtype=torch.bool, device=dev)
    mask[:, 8:] = False
    tokens_pad = tokens.masked_fill(~mask.unsqueeze(1), cfg.audio_pad_id)
    in_p, _, m_p = dec.prepare_inputs_and_targets(tokens_pad, audio_mask=mask)
    p_valid = model.decode(in_p, memory, cross_mask=text_mask, audio_mask=m_p, speaker_ids=spk)

    tokens_pad2 = tokens.clone()
    tokens_pad2[:, :, 8:] = (tokens_pad2[:, :, 8:] + 13) % cfg.codebook_size
    tokens_pad2 = tokens_pad2.masked_fill(~mask.unsqueeze(1), cfg.audio_pad_id)
    in_p2, _, m_p2 = dec.prepare_inputs_and_targets(tokens_pad2, audio_mask=mask)
    p_valid2 = model.decode(in_p2, memory, cross_mask=text_mask, audio_mask=m_p2, speaker_ids=spk)
    check(
        "padded targets leave valid predictions unchanged",
        torch.allclose(p_valid[:, :, :8], p_valid2[:, :, :8], atol=1e-5),
    )

    # ---- 7) generate() produces valid codec tokens and decodes through codec ----
    gen_codes, gen_mask = model.generate(
        text_ids,
        text_mask=text_mask,
        speaker_ids=spk,
        max_steps=6,
        do_sample=False,
    )
    check(
        "generate() valid token range",
        int(gen_codes.min()) >= 0 and int(gen_codes.max()) < cfg.codebook_size,
    )
    check(
        "generate() un-delayed shape",
        gen_codes.shape[0] == B
        and gen_codes.shape[1] == K
        and gen_codes.shape[2] == gen_mask.shape[1],
    )

    if Path(cfg.codec_checkpoint).exists():
        codec, _, _ = load_codec(
            cfg.codec_checkpoint,
            config_path=cfg.codec_config,
            device=dev,
            indic_vocoder_dir=cfg.indic_vocoder_dir,
        )
        collator = IndicTTSCollator(cfg=cfg, codec=codec)
        batch = collator(
            [
                {
                    "text": "Hello world",
                    "audio": {"array": torch.zeros(24000).numpy(), "sampling_rate": 24000},
                    "gender": "male",
                }
            ]
        )
        check("collator raw audio -> codes", batch["audio_tokens"].shape[1] == cfg.n_codebooks)
        check(
            "collator emits prosody controls",
            all(k in batch for k in ("speed", "pitch_shift", "pitch_range")),
        )
        wav_out = decode_audio_tokens(codec, gen_codes, audio_mask=gen_mask)
        check(
            "codec decode waveform length",
            wav_out.shape == (1, 1, gen_codes.shape[2] * cfg.codec_hop_length),
        )

    print("\nAll path checks passed.")


if __name__ == "__main__":
    main()
