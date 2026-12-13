from __future__ import annotations

import math
import random
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path

import torch
import torch.nn.functional as F
from datasets import Audio, DatasetDict, load_dataset, load_from_disk
from liger_kernel.transformers.functional import liger_cross_entropy
from torch import nn
from torch.optim import AdamW, Optimizer
from torch.optim.lr_scheduler import LambdaLR

from collate import apply_batched_vad, create_dataloader, encode_batch_to_tokens
from components import Config, IndicTTS, TrainingConfig, init_weights, load_codec
from config import TRAIN_LANGS, is_train_lang, resolve_project_path
from csv_logger import CSVLogger
from grapheme_tokenizer import DEFAULT_TOKENIZER_PATH, GraphemeTokenizer


# --------------------------------------------------------------------------- #
# LR schedule / helpers
# --------------------------------------------------------------------------- #
def Scheduler_WarmUp_Constant(
    optimizer: Optimizer,
    num_warmup_steps: int,
    num_training_steps: int | None = None,
    last_epoch: int = -1,
) -> LambdaLR:
    """Linear warmup followed by a constant learning rate."""
    if num_warmup_steps < 0:
        raise ValueError("num_warmup_steps must be >= 0")

    def lr_lambda(step: int) -> float:
        if step < num_warmup_steps:
            return step / max(1, num_warmup_steps)
        return 1.0

    return LambdaLR(optimizer, lr_lambda, last_epoch=last_epoch)


def Scheduler_WarmUp_Cosine(
    optimizer: Optimizer,
    num_warmup_steps: int,
    num_training_steps: int,
    min_lr_ratio: float = 0.05,
    last_epoch: int = -1,
) -> LambdaLR:
    """Linear warmup followed by cosine decay down to ``min_lr_ratio``."""
    if num_warmup_steps < 0:
        raise ValueError("num_warmup_steps must be >= 0")
    total = max(1, int(num_training_steps))
    min_ratio = float(min_lr_ratio)

    def lr_lambda(step: int) -> float:
        if step < num_warmup_steps:
            return step / max(1, num_warmup_steps)
        if total <= num_warmup_steps:
            return 1.0
        progress = min(1.0, (step - num_warmup_steps) / (total - num_warmup_steps))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_ratio + (1.0 - min_ratio) * cosine

    return LambdaLR(optimizer, lr_lambda, last_epoch=last_epoch)


def build_optimizer(
    model: nn.Module, tcfg: TrainingConfig, device: torch.device
) -> AdamW:
    """Single AdamW. No weight decay on embeddings, norms, or biases."""
    emb_params = {
        id(p)
        for m in model.modules()
        if isinstance(m, nn.Embedding)
        for p in m.parameters()
    }
    decay, no_decay = [], []

    for p in model.parameters():
        if not p.requires_grad:
            continue
        if p.ndim < 2 or id(p) in emb_params:
            no_decay.append(p)
        else:
            decay.append(p)

    print(
        f"[optim] AdamW decay   : {len(decay):>4d} tensors, "
        f"{sum(p.numel() for p in decay) / 1e6:8.1f}M params\n"
        f"[optim] AdamW no-decay: {len(no_decay):>4d} tensors, "
        f"{sum(p.numel() for p in no_decay) / 1e6:8.1f}M params"
    )

    kwargs = {"fused": True} if device.type == "cuda" else {}

    return AdamW(
        [
            {"params": decay, "weight_decay": tcfg.weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=tcfg.lr_adamw,
        betas=tcfg.betas,
        **kwargs,
    )


def autocast_context(device: torch.device, use_bf16: bool):
    if device.type == "cuda" and use_bf16:
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return nullcontext()


def load_tokenizer() -> GraphemeTokenizer:
    if DEFAULT_TOKENIZER_PATH.exists():
        return GraphemeTokenizer.from_file(DEFAULT_TOKENIZER_PATH)
    return GraphemeTokenizer()


def _load_single_dataset(
    path: str,
    preferred_splits: tuple[str, ...],
):
    data_path = Path(path)
    ds = (
        load_from_disk(str(data_path))
        if data_path.exists()
        else load_dataset(str(path))
    )
    if isinstance(ds, DatasetDict):
        for split_name in preferred_splits:
            if split_name in ds:
                ds = ds[split_name]
                break
        else:
            ds = next(iter(ds.values()))

    if "audio" in ds.column_names:
        ds = ds.cast_column("audio", Audio(decode=False))
    return ds


def _filter_train_languages(ds, langs: tuple[str, ...] = TRAIN_LANGS):
    """Keep only rows whose ``language`` label maps into ``langs`` (en/tam)."""
    if "language" not in ds.column_names:
        print("[data] no 'language' column; keeping all rows")
        return ds

    keep = [
        idx
        for idx, lang in enumerate(ds["language"])
        if is_train_lang(lang, langs)
    ]
    if len(keep) != len(ds):
        print(
            f"[data] language filter {list(langs)}: keeping "
            f"{len(keep):,}/{len(ds):,} rows"
        )
    return ds.select(keep)


def load_splits(tcfg: TrainingConfig, langs: tuple[str, ...] = TRAIN_LANGS):
    """Load separate train and validation datasets, filtered to ``langs``."""
    train_ds = _load_single_dataset(
        tcfg.train_data_dir,
        preferred_splits=("train",),
    )
    val_ds = _load_single_dataset(
        tcfg.val_data_dir,
        preferred_splits=("validation", "val", "test", "train"),
    )
    return (
        _filter_train_languages(train_ds, langs),
        _filter_train_languages(val_ds, langs),
    )


# --------------------------------------------------------------------------- #
# Loss
# --------------------------------------------------------------------------- #
def _cross_entropy(
    logits: torch.Tensor,
    targets: torch.Tensor,
    *,
    ignore_index: int = -100,
    label_smoothing: float = 0.0,
) -> torch.Tensor:
    if logits.is_cuda:
        return liger_cross_entropy(
            logits,
            targets,
            ignore_index=ignore_index,
            label_smoothing=label_smoothing,
            loss_dtype=torch.float32,
        )
    return F.cross_entropy(
        logits.float(),
        targets,
        ignore_index=ignore_index,
        label_smoothing=label_smoothing,
    )


def compute_tts_loss(
    out: dict[str, torch.Tensor],
    mcfg: Config,
    tcfg: TrainingConfig,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute single-AR per-codebook cross-entropy metrics."""
    logits = out["logits"]  # [B, K, T_seq, audio_vocab_size]
    targets = out["targets"]  # [B, K, T_seq]
    pad_id = mcfg.audio_pad_id

    # Compute no-grad metrics before ce_loss because Liger's CE kernel
    # overwrites requires_grad=True inputs in place with their gradients.
    with torch.no_grad():
        preds = logits.argmax(dim=-1)  # [B, K, T_seq]
        valid = targets != pad_id
        correct = (preds == targets) & valid
        n_valid = int(valid.sum())
        acc = (
            correct.sum().float() / n_valid
            if n_valid > 0
            else logits.new_zeros((), dtype=torch.float32)
        )

        valid0 = targets[:, 0] != pad_id
        n_valid0 = int(valid0.sum())
        cb0_acc = (
            correct[:, 0][valid0].float().mean()
            if n_valid0 > 0
            else logits.new_zeros((), dtype=torch.float32)
        )

        # Codebook-0 loss is a logged metric only; compute it from a detached
        # copy so the in-place Liger CE below cannot corrupt it.
        cb0_loss_val = F.cross_entropy(
            logits[:, 0].detach().float().reshape(-1, logits.size(-1)),
            targets[:, 0].reshape(-1),
            ignore_index=pad_id,
            label_smoothing=tcfg.label_smoothing,
        ).item()

    ce_loss = _cross_entropy(
        logits.reshape(-1, logits.size(-1)),
        targets.reshape(-1),
        ignore_index=pad_id,
        label_smoothing=tcfg.label_smoothing,
    )
    loss = ce_loss

    metrics = {
        "loss": ce_loss.detach().item(),
        "cb0_loss": cb0_loss_val,
        "acc": acc.item(),
        "cb0_acc": cb0_acc.item(),
    }
    return loss, metrics


# --------------------------------------------------------------------------- #
# Train / eval steps
# --------------------------------------------------------------------------- #
def _move_batch(
    batch: dict[str, torch.Tensor], device: torch.device
) -> dict[str, torch.Tensor]:
    return {
        k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v)
        for k, v in batch.items()
    }


def _worker_init(_worker_id: int) -> None:
    """Keep each DataLoader worker single-threaded to avoid CPU oversubscription."""
    torch.set_num_threads(1)


def train_step(
    model: IndicTTS,
    optimizer: AdamW,
    scheduler: LambdaLR | None,
    batch: dict[str, torch.Tensor],
    mcfg: Config,
    tcfg: TrainingConfig,
    device: torch.device,
    codec: torch.nn.Module | None = None,
    vad_device: str | torch.device = "cuda",
) -> dict[str, float] | None:
    batch = _move_batch(batch, device)
    if "syllables" in batch:
        batch = apply_batched_vad(batch, mcfg.sample_rate, vad_device)
    if "wav" in batch:
        batch = encode_batch_to_tokens(batch, codec, mcfg.audio_pad_id)
    audio_mask = batch["audio_mask"]

    if not audio_mask.any():
        print("[WARNING] Skipping batch: no valid audio frames.")
        return None

    with autocast_context(device, tcfg.use_bf16):
        out = model(**batch)
        loss, metrics = compute_tts_loss(out, mcfg, tcfg)

    if not torch.isfinite(loss):
        print(f"[WARNING] Skipping batch: non-finite loss {loss.item()}")
        optimizer.zero_grad(set_to_none=True)
        return None

    lr = optimizer.param_groups[0]["lr"]

    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), tcfg.max_grad_norm)
    optimizer.step()

    if scheduler is not None:
        scheduler.step()

    optimizer.zero_grad(set_to_none=True)

    n_frames = int(audio_mask.sum())
    return {
        **metrics,
        "lr": lr,
        "frames": n_frames,
    }


def evaluate(
    model: IndicTTS,
    val_loader,
    mcfg: Config,
    tcfg: TrainingConfig,
    device: torch.device,
    codec: torch.nn.Module | None = None,
    vad_device: str | torch.device = "cuda",
) -> dict[str, float] | None:
    """Frame-weighted mean cross-entropy metrics over validation batches."""
    totals = {
        "loss": 0.0,
        "cb0_loss": 0.0,
        "acc": 0.0,
        "cb0_acc": 0.0,
    }
    total_frames = 0
    last_batch = None
    probe: dict[str, float] = {}

    was_training = model.training
    model.eval()

    try:
        with torch.no_grad():
            for batch in val_loader:
                batch = _move_batch(batch, device)
                if "syllables" in batch:
                    batch = apply_batched_vad(batch, mcfg.sample_rate, vad_device)
                if "wav" in batch:
                    batch = encode_batch_to_tokens(batch, codec, mcfg.audio_pad_id)
                audio_mask = batch["audio_mask"]

                n_frames = int(audio_mask.sum())
                if n_frames == 0:
                    continue

                last_batch = batch
                with autocast_context(device, tcfg.use_bf16):
                    out = model(**batch)
                    _, metrics = compute_tts_loss(out, mcfg, tcfg)

                for key in totals:
                    totals[key] += metrics[key] * n_frames
                total_frames += n_frames

        if last_batch is not None and total_frames > 0:
            probe = _free_running_probe(model, last_batch)
    finally:
        if was_training:
            model.train()

    if total_frames == 0:
        return None

    metrics = {key: val / total_frames for key, val in totals.items()}
    metrics.update(probe)
    return metrics


@torch.no_grad()
def _free_running_probe(
    model: IndicTTS,
    batch: dict[str, torch.Tensor],
    steps: int | None = None,
) -> dict[str, float]:
    """Sampled validation probe on the shortest batch item to monitor EOS stopping."""
    frame_lens = batch["audio_mask"].sum(dim=1)
    idx = int(frame_lens.argmin().item())
    true_frames = int(frame_lens[idx].item())
    # 12 Hz frames: cap the probe at ~11 s (128 frames) while giving short
    # clips at least ~2.7 s (32 frames) to reach EOS.
    max_steps = (
        steps
        if steps is not None
        else min(model.cfg.max_audio_len, max(32, min(128, true_frames * 2)))
    )
    device = batch["text_ids"].device
    rng_devices = (
        [device.index if device.index is not None else torch.cuda.current_device()]
        if device.type == "cuda"
        else []
    )
    with torch.random.fork_rng(devices=rng_devices):
        torch.manual_seed(0)
        codes, mask = model.generate(
            batch["text_ids"][idx : idx + 1],
            text_mask=batch["text_mask"][idx : idx + 1],
            speaker_ids=batch["speaker_ids"][idx : idx + 1],
            speed=batch["speed"][idx : idx + 1],
            pitch_shift=batch["pitch_shift"][idx : idx + 1],
            pitch_range=batch["pitch_range"][idx : idx + 1],
            max_steps=max_steps,
            do_sample=True,
            temperature=0.8,
            top_k=50,
        )
    gen_frames = int(mask[0].sum())
    cb0_tokens = codes[0, 0, mask[0]] if gen_frames > 0 else codes.new_empty((0,))
    return {
        "gen_frames": float(gen_frames),
        "gen_eos": float(gen_frames < max_steps),
        "gen_unique_cb0": float(cb0_tokens.unique().numel()),
    }


# --------------------------------------------------------------------------- #
# Checkpointing
# --------------------------------------------------------------------------- #
def save_checkpoint(
    path: Path,
    model: IndicTTS,
    optimizer: AdamW,
    step: int,
    epoch: int,
    frames_seen: int = 0,
    mcfg: Config | None = None,
) -> None:
    """Atomically write model + optimizer state (tmp file, then rename)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    payload = {
        "step": step,
        "epoch": epoch,
        "epoch_1_based": True,
        "frames_seen": frames_seen,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
    }
    if mcfg is not None:
        payload["config"] = asdict(mcfg)
    torch.save(payload, tmp)
    tmp.replace(path)


def load_checkpoint(
    path: str | Path,
    model: IndicTTS,
    optimizer: AdamW,
    device: torch.device,
    load_optimizer: bool = True,
) -> tuple[int, int, int]:
    """Restore state; return ``(step, epoch, frames_seen)`` (epoch is 1-based)."""
    ckpt = torch.load(path, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model"])
    if load_optimizer:
        if "optimizer" not in ckpt:
            raise KeyError(
                "checkpoint has no 'optimizer' key; resume with load_optimizer=False"
            )
        optimizer.load_state_dict(ckpt["optimizer"])
    epoch = int(ckpt["epoch"])
    if not ckpt.get("epoch_1_based", False):
        epoch += 1
    return (
        int(ckpt["step"]),
        epoch,
        int(ckpt.get("frames_seen", 0)),
    )


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main(
    mcfg: Config | None = None,
    tcfg: TrainingConfig | None = None,
) -> None:
    mcfg = mcfg or Config()
    tcfg = tcfg or TrainingConfig()

    print(f"[config] model: {mcfg}")
    print(f"[config] train: {tcfg}")

    torch.set_default_dtype(torch.float32)
    random.seed(tcfg.seed)
    torch.manual_seed(tcfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(tcfg.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[device] {device}")

    tokenizer = load_tokenizer()
    mcfg.vocab_size = tokenizer.vocab_size

    # The codec runs on the compute device in the main process; DataLoader
    # workers only do CPU preprocessing (decode, resample, VAD, F0).
    codec_device = device
    codec, _, codec_step = load_codec(
        mcfg.codec_checkpoint,
        config_path=mcfg.codec_config,
        device=codec_device,
        indic_vocoder_dir=mcfg.indic_vocoder_dir,
    )
    print(
        f"[codec] loaded {mcfg.codec_checkpoint} (step={codec_step}, "
        f"sr={codec.sample_rate}, hop={codec.hop_length}, "
        f"fps={codec.sample_rate / codec.hop_length:.2f}, "
        f"K={codec.n_codebooks}, V={codec.codebook_size}) on {codec_device}"
    )

    model = IndicTTS(mcfg)
    if tcfg.resume_from is None:
        init_weights(model, mcfg)
        print("[init] initialized model weights for a fresh run")
    model = model.to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[model] {n_params / 1e6:.2f}M trainable params")

    optimizer = build_optimizer(model, tcfg, device)

    # ---- resume ---- #
    resume_step, resume_epoch, frames_seen = 0, 1, 0
    resume_path = (
        resolve_project_path(tcfg.resume_from) if tcfg.resume_from is not None else None
    )
    if resume_path is not None:
        resume_step, resume_epoch, frames_seen = load_checkpoint(
            resume_path,
            model,
            optimizer,
            device,
            load_optimizer=tcfg.load_optimizer,
        )

    train_ds, val_ds = load_splits(tcfg, mcfg.train_langs)
    train_rows = len(train_ds)
    print(f"[data] train={train_rows:,}  valid={len(val_ds):,}")
    if train_rows == 0:
        raise ValueError("training dataset is empty")

    steps_per_epoch = (train_rows + tcfg.batch_size - 1) // tcfg.batch_size

    if resume_path is not None:
        print(
            f"[ckpt📦] resumed step={resume_step} epoch={resume_epoch} "
            f"frames={frames_seen:,} from {resume_path}"
        )

    if resume_epoch > tcfg.num_epochs:
        print(
            f"[ckpt📦] checkpoint is already past the last epoch "
            f"({resume_epoch} > {tcfg.num_epochs}); nothing to train"
        )
        return

    total_steps = tcfg.num_training_steps or steps_per_epoch * tcfg.num_epochs
    print(
        f"[loop] {steps_per_epoch:,} steps/epoch, {total_steps:,} total optimizer steps"
    )

    if resume_step >= total_steps:
        print(
            f"[ckpt📦] checkpoint is already at total_steps "
            f"({resume_step} >= {total_steps}); nothing to train"
        )
        return

    # ---- LR schedule ---- #
    if tcfg.use_lr_scheduler:
        num_warmup_steps = min(tcfg.num_warmup_steps, total_steps)
        schedule_kind = getattr(tcfg, "lr_schedule", "cosine").lower()
        if schedule_kind == "cosine":
            scheduler = Scheduler_WarmUp_Cosine(
                optimizer,
                num_warmup_steps,
                total_steps,
                min_lr_ratio=getattr(tcfg, "min_lr_ratio", 0.05),
            )
            sched_desc = (
                f"warmup + cosine (min_ratio={getattr(tcfg, 'min_lr_ratio', 0.05):.2f})"
            )
        else:
            scheduler = Scheduler_WarmUp_Constant(
                optimizer, num_warmup_steps, total_steps
            )
            sched_desc = "warmup + constant"
        scheduler.last_epoch = resume_step
        for group, base_lr, lr_lambda in zip(
            optimizer.param_groups, scheduler.base_lrs, scheduler.lr_lambdas
        ):
            group["lr"] = base_lr * lr_lambda(scheduler.last_epoch)
        print(
            f"[sched] {sched_desc}: {num_warmup_steps} warmup / "
            f"{total_steps} total; peak lr={tcfg.lr_adamw:.3e}"
        )
    else:
        scheduler = None
        for group in optimizer.param_groups:
            group["lr"] = tcfg.lr_adamw
        print(f"[sched] disabled; fixed lr={tcfg.lr_adamw:.3e}")

    # ---- data loaders ---- #
    worker_init_fn = _worker_init if tcfg.num_workers > 0 else None
    vad_device = tcfg.vad_device
    if vad_device == "cuda" and device.type != "cuda":
        vad_device = "cpu"
    vad_in_workers = vad_device == "cpu"
    print(f"[vad] device={vad_device} (in workers={vad_in_workers})")
    train_loader = create_dataloader(
        train_ds,
        cfg=mcfg,
        tokenizer=tokenizer,
        codec=codec,
        codec_device=codec_device,
        batch_size=tcfg.batch_size,
        shuffle=tcfg.shuffle,
        num_workers=tcfg.num_workers,
        pin_memory=device.type == "cuda",
        encode=False,
        vad=vad_in_workers,
        worker_init_fn=worker_init_fn,
        max_audio_seconds=tcfg.max_audio_seconds,
    )
    val_loader = create_dataloader(
        val_ds,
        cfg=mcfg,
        tokenizer=tokenizer,
        codec=codec,
        codec_device=codec_device,
        batch_size=tcfg.eval_batch_size,
        shuffle=False,
        num_workers=tcfg.num_workers,
        pin_memory=device.type == "cuda",
        encode=False,
        vad=vad_in_workers,
        worker_init_fn=worker_init_fn,
        max_audio_seconds=tcfg.max_audio_seconds,
    )

    csv_logger = CSVLogger(tcfg.log_dir, tcfg.run_id)
    ckpt_dir = resolve_project_path(tcfg.checkpoint_dir)

    model.train()

    step = resume_step
    try:
        for epoch in range(resume_epoch, tcfg.num_epochs + 1):
            for batch in train_loader:
                logs = train_step(
                    model,
                    optimizer,
                    scheduler,
                    batch,
                    mcfg,
                    tcfg,
                    device,
                    codec=codec,
                    vad_device=vad_device,
                )
                if logs is None:
                    continue

                step += 1
                frames_seen += int(logs["frames"])

                if step == 1 or step % tcfg.log_every == 0:
                    print(
                        f"[train🔥] epoch: {epoch} | step: {step} | "
                        f"frames: {frames_seen:,} | "
                        f"loss: {logs['loss']:.4f} | "
                        f"cb0_loss: {logs['cb0_loss']:.4f} | "
                        f"acc: {logs['acc']:.3f} | "
                        f"cb0_acc: {logs['cb0_acc']:.3f} | "
                        f"lr: {logs['lr']:.3e}"
                    )

                next_epoch = step // steps_per_epoch + 1

                if step % tcfg.checkpoint_every == 0:
                    val_metrics = evaluate(
                        model,
                        val_loader,
                        mcfg,
                        tcfg,
                        device,
                        codec=codec,
                        vad_device=vad_device,
                    )
                    if val_metrics is not None:
                        print(
                            f"[val🧪] step: {step} | "
                            f"val_loss: {val_metrics['loss']:.4f} | "
                            f"val_cb0_loss: {val_metrics['cb0_loss']:.4f} | "
                            f"val_acc: {val_metrics['acc']:.3f} | "
                            f"val_cb0_acc: {val_metrics['cb0_acc']:.3f} | "
                            f"gen_frames: {val_metrics.get('gen_frames', 0):.0f} | "
                            f"gen_eos: {val_metrics.get('gen_eos', 0):.0f} | "
                            f"gen_unique_cb0: {val_metrics.get('gen_unique_cb0', 0):.0f}"
                        )

                    csv_logger.log(
                        epoch,
                        step,
                        loss=logs["loss"],
                        cb0_loss=logs["cb0_loss"],
                        acc=logs["acc"],
                        cb0_acc=logs["cb0_acc"],
                        lr=logs["lr"],
                        frames=frames_seen,
                        **(
                            {
                                "val_loss": val_metrics["loss"],
                                "val_cb0_loss": val_metrics["cb0_loss"],
                                "val_acc": val_metrics["acc"],
                                "val_cb0_acc": val_metrics["cb0_acc"],
                                "gen_frames": val_metrics.get("gen_frames"),
                                "gen_eos": val_metrics.get("gen_eos"),
                                "gen_unique_cb0": val_metrics.get("gen_unique_cb0"),
                            }
                            if val_metrics is not None
                            else {}
                        ),
                    )

                    ckpt_path = ckpt_dir / f"step_{step}.pt"
                    save_checkpoint(
                        ckpt_path,
                        model,
                        optimizer,
                        step,
                        next_epoch,
                        frames_seen,
                        mcfg=mcfg,
                    )
                    print(f"[ckpt📦] saved step={step} -> {ckpt_path}")

                if step >= total_steps:
                    print(f"reached total_steps={total_steps}, stopping")
                    final_path = ckpt_dir / f"step_{step}_epoch{epoch}_final.pt"
                    save_checkpoint(
                        final_path,
                        model,
                        optimizer,
                        step,
                        next_epoch,
                        frames_seen,
                        mcfg=mcfg,
                    )
                    print(f"[ckpt📦] saved final step={step} -> {final_path}")
                    return

            final_path = ckpt_dir / f"step_{step}_epoch{epoch}_final.pt"
            save_checkpoint(
                final_path,
                model,
                optimizer,
                step,
                step // steps_per_epoch + 1,
                frames_seen,
                mcfg=mcfg,
            )
            print(f"[ckpt📦] saved final step={step} -> {final_path}")

    finally:
        csv_logger.close()


if __name__ == "__main__":
    main()
