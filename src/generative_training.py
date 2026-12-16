"""Single-device QLoRA. One update consumes a group of complete microbatches."""

import csv
import random
import time
from dataclasses import asdict, dataclass

import torch
import torch.nn.functional as F

from .generative import MODEL, REVISION, SEED, collate
from .generative_eval import greedy, memory, synchronize

TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


@dataclass(frozen=True)
class Config:
    context: int = 1024
    max_new: int = 24
    batch: int = 4
    effective: int = 32
    eval_batch: int = 8
    rank: int = 16
    alpha: int = 32
    lr: float = 1e-4
    checkpointing: bool = True
    warmup: float = 0.05

    def __post_init__(self):
        if (
            min(self.batch, self.effective, self.eval_batch) < 1
            or self.effective % self.batch
        ):
            raise ValueError("Invalid batch sizes")
        if not 2 <= self.max_new < self.context <= 40960:
            raise ValueError("Invalid context or answer limit")

    def settings(self):
        return dict(
            **asdict(self),
            model=MODEL,
            revision=REVISION,
            seed=SEED,
            targets=list(TARGETS),
            epochs=1,
            quantization="NF4 double",
            precision="fp16 AMP",
            attention="sdpa",
            optimizer="AdamW",
            weight_decay=0.0,
            max_grad_norm=1.0,
            initial_scale=128,
            schedule="linear",
            lora_dropout=0.0,
        )


def load_base(cfg, *, snapshot=None):
    import bitsandbytes as bnb
    from peft import prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    if not torch.cuda.is_available() or torch.cuda.get_device_capability(0) < (7, 5):
        raise RuntimeError("Select one CUDA GPU (T4 or newer)")
    quant = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )
    base = AutoModelForCausalLM.from_pretrained(
        MODEL if snapshot is None else str(snapshot),
        revision=REVISION if snapshot is None else None,
        local_files_only=snapshot is not None,
        dtype=torch.float16,
        device_map={"": 0},
        attn_implementation="sdpa",
        quantization_config=quant,
        trust_remote_code=False,
    )
    layers = [m for m in base.modules() if isinstance(m, bnb.nn.Linear4bit)]
    if (
        not base.is_loaded_in_4bit
        or base.config._attn_implementation != "sdpa"
        or len(layers) != len(TARGETS) * base.config.num_hidden_layers
        or any(p.device != torch.device("cuda:0") for p in base.parameters())
        or any(
            m.weight.quant_state.quant_type != "nf4"
            or not m.weight.quant_state.nested
            or m.compute_dtype != torch.float16
            for m in layers
        )
    ):
        raise RuntimeError("Unexpected device, attention or quantization")
    base.config.use_cache = False
    base = prepare_model_for_kbit_training(
        base,
        use_gradient_checkpointing=cfg.checkpointing,
        activation_checkpointing_kwargs={"use_reentrant": False},
    )
    if base.is_gradient_checkpointing != cfg.checkpointing:
        raise RuntimeError("Checkpointing configuration mismatch")
    return base


def attach(base, cfg):
    from peft import LoraConfig, get_peft_model

    lora = LoraConfig(
        task_type="CAUSAL_LM",
        r=cfg.rank,
        lora_alpha=cfg.alpha,
        lora_dropout=0.0,
        bias="none",
        target_modules=list(TARGETS),
        revision=REVISION,
    )
    model = get_peft_model(base, lora)
    trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    if len(trainable) != 2 * len(TARGETS) * base.config.num_hidden_layers or any(
        ".lora_" not in n or p.dtype != torch.float32 for n, p in trainable
    ):
        raise RuntimeError("Expected only FP32 adapter parameters")
    return model


def groups(examples, cfg):
    # Shuffle ties, group similar lengths, then randomize microbatch order.
    rng = random.Random(SEED)
    rows = list(examples)
    rng.shuffle(rows)
    rows.sort(key=lambda e: len(e.prompt) + len(e.response))
    batches = [rows[i : i + cfg.batch] for i in range(0, len(rows), cfg.batch)]
    # Keep the short batch last so all earlier updates have exactly effective rows.
    end = len(batches) - int(len(rows) % cfg.batch != 0)
    batches[:end] = rng.sample(batches[:end], end)
    accum = cfg.effective // cfg.batch
    return [batches[i : i + accum] for i in range(0, len(batches), accum)]


def response_loss(model, inputs, labels, tail):
    # Left padding aligns EOS. The logit before the first token must be included.
    logits = (
        model(**inputs, use_cache=False, logits_to_keep=tail + 1).logits[:, :-1].float()
    )
    if not torch.isfinite(logits).all():
        raise FloatingPointError("Non-finite assistant logits")
    return F.cross_entropy(
        logits.transpose(1, 2), labels[:, -tail:], reduction="sum", ignore_index=-100
    )


class Trainer:
    def __init__(self, model, tok, cfg, steps, *, technical=False):
        from transformers import get_linear_schedule_with_warmup

        self.model, self.pad, self.cfg = model, tok.pad_token_id, cfg
        self.device = model.device
        self.params = [p for p in model.parameters() if p.requires_grad]
        self.opt = torch.optim.AdamW(self.params, lr=cfg.lr, weight_decay=0.0)
        self.scheduler = (
            None
            if technical
            else get_linear_schedule_with_warmup(
                self.opt, int(steps * cfg.warmup), steps
            )
        )
        self.scaler = torch.amp.GradScaler(
            "cuda", enabled=self.device.type == "cuda", init_scale=128
        )
        self.updates = 0

    def update(self, group, *, stress=False):
        total = sum(len(e.response) for batch in group for e in batch)
        self.model.train()
        for retry in range(11):
            self.opt.zero_grad(set_to_none=True)
            loss_sum = 0.0
            padded = 0
            for batch in group:
                inputs, labels = collate(
                    batch,
                    self.pad,
                    self.device,
                    training=True,
                    width=self.cfg.context if stress else None,
                )
                padded += labels.numel()
                with torch.autocast(
                    self.device.type,
                    dtype=torch.float16,
                    enabled=self.scaler.is_enabled(),
                ):
                    loss = (
                        response_loss(
                            self.model,
                            inputs,
                            labels,
                            max(len(e.response) for e in batch),
                        )
                        / total
                    )
                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite loss")
                loss_sum += loss.detach().item()
                self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.opt)
            if any(p.grad is None for p in self.params):
                raise RuntimeError("Disconnected adapter")
            norm = torch.nn.utils.clip_grad_norm_(self.params, 1.0)
            lr = self.opt.param_groups[0]["lr"]
            scale = self.scaler.get_scale()
            if not torch.isfinite(norm):
                # Do not step even when only the aggregate norm overflowed.
                if not self.scaler.is_enabled():
                    raise FloatingPointError("Non-finite gradients")
                self.scaler.update(new_scale=scale / 2)
                print("Retry after overflow", self.updates + 1, scale / 2)
                continue
            self.scaler.step(self.opt)
            self.scaler.update()
            if self.scaler.get_scale() < scale:
                continue
            if self.scheduler is not None:
                self.scheduler.step()
            self.updates += 1
            return {
                "step": self.updates,
                "loss": loss_sum,
                "lr": lr,
                "grad_norm": norm.item(),
                "scale": self.scaler.get_scale(),
                "retries": retry,
                "rows": sum(map(len, group)),
                "answer_tokens": total,
                "padded_tokens": padded,
            }
        raise FloatingPointError("Repeated FP16 overflow")


def train_phase(trainer, plan, name, path):
    device = trainer.device
    synchronize(device, reset=True)
    start = time.perf_counter()
    rows = []
    with path.open("a", newline="", encoding="utf8") as f:
        for i, group in enumerate(plan):
            row = trainer.update(group, stress=name == "stress")
            synchronize(device)
            row.update(
                phase=name, elapsed_s=time.perf_counter() - start, **memory(device)
            )
            if i == 0:
                writer = csv.DictWriter(f, fieldnames=row)
                if not f.tell():
                    writer.writeheader()
            writer.writerow(row)
            f.flush()
            rows.append(row)
            if (i + 1) % 20 == 0 or i + 1 == len(plan):
                print(name, i + 1, "/", len(plan), row)
    elapsed = time.perf_counter() - start
    if not rows or not any(r["lr"] > 0 and r["grad_norm"] > 0 for r in rows):
        raise RuntimeError("No effective updates")
    return dict(
        seconds=elapsed,
        updates=len(rows),
        retries=sum(r["retries"] for r in rows),
        chats_s=sum(r["rows"] for r in rows) / elapsed,
        padded_tokens_s=sum(r["padded_tokens"] for r in rows) / elapsed,
        **memory(device),
    )


def save_reload(model, tok, probe, path, cfg):
    from peft import PeftModel, get_peft_model_state_dict

    def weights(m):
        return {
            k: v.detach().cpu().clone()
            for k, v in get_peft_model_state_dict(
                m, save_embedding_layers=False
            ).items()
        }

    before = weights(model)
    if not all(torch.isfinite(t).all() for t in before.values()) or not any(
        "lora_B" in k and t.any() for k, t in before.items()
    ):
        raise RuntimeError("Invalid or unchanged adapter")
    model.save_pretrained(path, safe_serialization=True, save_embedding_layers=False)
    expected = greedy(model, tok, probe, cfg.max_new)
    base = model.unload()
    restored = PeftModel.from_pretrained(
        base, str(path), is_trainable=False, local_files_only=True
    )
    actual = weights(restored)
    if actual.keys() != before.keys() or not all(
        torch.equal(t, actual[k]) for k, t in before.items()
    ):
        raise RuntimeError("Adapter tensors changed on reload")
    obtained = greedy(restored, tok, probe, cfg.max_new)
    for a, b in zip(expected, obtained, strict=True):
        if (
            a["raw_response"] != b["raw_response"]
            or a["generation_truncated"] != b["generation_truncated"]
        ):
            raise RuntimeError("Greedy output changed on reload")
        torch.testing.assert_close(
            a["logp_generated"], b["logp_generated"], atol=0.02, rtol=0.001
        )
    return restored
