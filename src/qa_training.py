"""CPU/CUDA training and batched evaluation of the same QA head."""

from collections import defaultdict
from functools import partial
from itertools import cycle
from math import ceil
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader
from transformers import AutoConfig, AutoModelForQuestionAnswering, PreTrainedModel

from .metrics import score
from .qa import Example, apply_threshold, decode, marginal_loss


def gpu_memory(device: torch.device) -> dict:
    """Peak process allocation and reservation since reset, plus current device headroom."""
    if device.type != "cuda":
        return {}
    torch.cuda.synchronize(device)
    free, total = torch.cuda.mem_get_info(device)
    return {
        "peak_allocated_MiB": torch.cuda.max_memory_allocated(device) / 2**20,
        "peak_reserved_MiB": torch.cuda.max_memory_reserved(device) / 2**20,
        "free_MiB": free / 2**20,
        "total_MiB": total / 2**20,
    }


def check_reload(
    gold: pd.DataFrame, saved: dict, restored: dict, best: float, fp16: bool
) -> float:
    """Require identical decisions and best strings even when FP16 margins drift slightly."""
    for mode, previous in saved.items():
        before = apply_threshold(previous, 0)
        after = apply_threshold(restored[mode], 0)
        fields = ["chat_id", "best", "target_price"]
        if not before[fields].equals(after[fields]):
            raise RuntimeError(
                f"{mode}: predictions differ after loading the best checkpoint"
            )
        if not np.allclose(
            before.margin,
            after.margin,
            rtol=1e-3 if fp16 else 1e-4,
            atol=1e-2 if fp16 else 1e-5,
        ):
            raise RuntimeError(
                f"{mode}: confidence margins differ after checkpoint reload"
            )
    actual = score(gold, apply_threshold(restored["free"], 0))[0]
    if not np.isclose(actual, best, rtol=0, atol=1e-12):
        raise RuntimeError(
            f"Reloaded holdout F1 {actual} differs from best epoch {best}"
        )
    return actual


def load_model(
    source: str, revision: str | None, device: torch.device, backend: str
) -> PreTrainedModel:
    """Keep optional ModernBERT settings out of model constructor kwargs."""
    config = AutoConfig.from_pretrained(source, revision=revision)
    if hasattr(config, "reference_compile"):
        config.reference_compile = False
    model = AutoModelForQuestionAnswering.from_pretrained(
        source, revision=revision, config=config, attn_implementation=backend
    )
    return model.to(device)


def collate(batch: list[Example], pad_id: int) -> tuple[dict, list[Example]]:
    ids = pad_sequence(
        [torch.tensor(e.ids) for e in batch], batch_first=True, padding_value=pad_id
    )
    lengths = torch.tensor([len(e.ids) for e in batch])
    mask = torch.arange(ids.size(1))[None, :] < lengths[:, None]
    return {"input_ids": ids, "attention_mask": mask.long()}, batch


def loader(
    examples: list[Example], batch_size: int, pad_id: int, train: bool = False
) -> DataLoader:
    return DataLoader(
        examples,
        batch_size=batch_size,
        shuffle=train,
        collate_fn=partial(collate, pad_id=pad_id),
    )


def train_epoch(
    model: PreTrainedModel,
    batches: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    scaler: torch.amp.GradScaler,
    accumulation: int,
    *,
    epoch: int,
    max_skips: int = 10,
    streak: int = 0,
    smoke_steps: int = 0,
    loss_fn=None,
) -> dict:
    """Normalize each update by its true sample count, including a partial final group."""
    model.train()
    optimizer.zero_grad(set_to_none=True)
    if smoke_steps and (
        not len(batches)
        or len(batches) % accumulation
        or len(batches.dataset) % batches.batch_size
    ):
        raise ValueError("Smoke requires complete batches and accumulation groups")
    planned = smoke_steps or ceil(len(batches) / accumulation)
    total = group_size = seen = success = skipped = 0
    interval_loss = interval_count = 0
    shapes = set()
    if model.device.type == "cuda":
        torch.cuda.synchronize(model.device)
    started = interval_start = perf_counter()
    # Only smoke retries skipped updates. A real epoch always visits each row once.
    stream = cycle(batches) if smoke_steps else batches
    for step, (inputs, examples) in enumerate(stream, 1):
        x = {k: v.to(model.device) for k, v in inputs.items()}
        if smoke_steps:
            shapes.add(tuple(x["input_ids"].shape))
        with torch.autocast(
            model.device.type, dtype=torch.float16, enabled=scaler.is_enabled()
        ):
            out = model(**x)
        if loss_fn is not None:
            loss = loss_fn(out, x["attention_mask"], examples)
        else:
            loss = _qa_loss(out, x["attention_mask"], examples, smoke_steps)
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite train loss")
        batch_loss = loss.detach().item() * len(examples)
        total += batch_loss
        interval_loss += batch_loss
        seen += len(examples)
        interval_count += len(examples)
        group_size += len(examples)
        # Scale near the mean before backward to avoid unnecessary FP16 overflow.
        nominal = batches.batch_size * accumulation
        scaler.scale(loss * (len(examples) / nominal)).backward()
        if step % accumulation and (smoke_steps or step < len(batches)):
            continue
        scaler.unscale_(optimizer)
        for p in model.parameters():
            if p.grad is not None:
                p.grad.mul_(nominal / group_size)
        norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), 1.0, error_if_nonfinite=not scaler.is_enabled()
        )
        if smoke_steps and norm.item() == 0:
            raise FloatingPointError("No gradient")
        previous = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        scale = scaler.get_scale()
        if scale >= previous:
            if not torch.isfinite(norm):
                raise FloatingPointError(
                    "Non-finite gradient norm without a skipped update"
                )
            success += 1
            streak = 0
            scheduler.step()
        else:
            skipped += 1
            streak += 1
            if streak >= max_skips:
                raise FloatingPointError(
                    f"Epoch {epoch}: {streak} consecutive FP16 overflows, scale={scale:g}. "
                    "Training stopped. Check gradients and mixed precision."
                )
        optimizer.zero_grad(set_to_none=True)
        group_size = 0
        attempts = success + skipped
        if attempts % 50 == 0:
            memory = gpu_memory(model.device)
            now = perf_counter()
            print(
                f"epoch={epoch} attempt={attempts}/{planned} loss={interval_loss / interval_count:.5f} "
                f"lr={optimizer.param_groups[0]['lr']:.3g} scale={scale:g} "
                f"updated={success} skipped={skipped} streak={streak} "
                f"chats/s={interval_count / (now - interval_start):.1f}",
                memory,
                flush=True,
            )
            interval_loss = interval_count = 0
            interval_start = now
        if smoke_steps and success == smoke_steps:
            break
    memory = gpu_memory(model.device)
    seconds = perf_counter() - started
    return {
        "loss": total / seen,
        "train_s": seconds,
        "chats_per_s": seen / seconds,
        "attempts": success + skipped,
        "updated": success,
        "skipped": skipped,
        "streak": streak,
        "lr": optimizer.param_groups[0]["lr"],
        "scale": scaler.get_scale(),
        "smoke_shapes": sorted(shapes),
        **memory,
    }


def _qa_loss(out, mask, examples, smoke_steps):
    if smoke_steps:
        for logits in (out.start_logits, out.end_logits):
            if not torch.isfinite(logits[mask.bool()]).all():
                raise FloatingPointError("Non-finite training logits during smoke")
    return marginal_loss(
        out.start_logits, out.end_logits, mask, [e.gold for e in examples]
    )


@torch.inference_mode()
def infer(
    model: PreTrainedModel, batches: DataLoader, max_span: int, fp16: bool
) -> tuple[dict, float]:
    """One pass for both decoders. Timing includes collation, transfer and decoding."""
    if model.device.type == "cuda":
        torch.cuda.synchronize(model.device)
    start_time = perf_counter()
    model.eval()
    records = defaultdict(list)
    for inputs, examples in batches:
        with torch.autocast(model.device.type, dtype=torch.float16, enabled=fp16):
            out = model(**{k: v.to(model.device) for k, v in inputs.items()})
        start, end = [
            t.float().cpu().numpy() for t in (out.start_logits, out.end_logits)
        ]
        for e, s, t in zip(examples, start, end, strict=True):
            for mode, row in decode(e, s, t, max_span).items():
                records[mode].append(row)
    return {
        mode: pd.DataFrame(rows) for mode, rows in records.items()
    }, perf_counter() - start_time
