"""Optional integration test using public tokenizer files and a tiny random CPU model."""

import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from src.generative import SYSTEM, Encoder, collate
from src.generative_eval import greedy
from src.generative_training import (
    Config,
    Trainer,
    attach,
    groups,
    save_reload,
    train_phase,
)


def test_cpu_nf4_round_trip(tmp_path):
    folder = Path(os.getenv("QWEN_TOKENIZER_DIR", ".cache/qwen17"))
    if not (folder / "tokenizer.json").exists():
        pytest.skip("Set QWEN_TOKENIZER_DIR to a local copy of the pinned tokenizer")
    pytest.importorskip("bitsandbytes")
    peft = pytest.importorskip("peft")
    from transformers import (
        AutoTokenizer,
        BitsAndBytesConfig,
        Qwen3Config,
        Qwen3ForCausalLM,
    )

    torch.manual_seed(42)
    tok = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    cfg = Config(batch=1, effective=2, max_new=8)
    enc = Encoder(tok, cfg.context, cfg.max_new)
    examples = []
    for i, (text, target) in enumerate([("дам 12,5к", "12,5к"), ("Нет", "NONE")]):
        row = SimpleNamespace(
            chat_id=str(i),
            vertical="Goods",
            messages=[{"side": False, "text": text}],
            target=target,
        )
        ex = enc.encode(row, training=True)
        payload = json.dumps(
            ["Goods", ["покупатель", text]], ensure_ascii=False, separators=(",", ":")
        )
        template = tok.apply_chat_template(
            [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": payload},
                {"role": "assistant", "content": target},
            ],
            tokenize=False,
            enable_thinking=False,
            add_generation_prompt=False,
        )
        assert template.endswith("<|im_end|>\n")
        assert (
            tok.encode(template[:-1], add_special_tokens=False)
            == ex.prompt + ex.response
        )
        examples.append(ex)

    base = Qwen3ForCausalLM(
        Qwen3Config(
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=32,
            vocab_size=151936,
            tie_word_embeddings=True,
        )
    )
    base.save_pretrained(tmp_path / "base")
    quant = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float32,
        bnb_4bit_use_double_quant=True,
    )
    base = Qwen3ForCausalLM.from_pretrained(
        tmp_path / "base",
        device_map={"": "cpu"},
        dtype=torch.float32,
        quantization_config=quant,
    )
    assert base.is_loaded_in_4bit
    base = peft.prepare_model_for_kbit_training(
        base, activation_checkpointing_kwargs={"use_reentrant": False}
    )
    model = attach(base, cfg)
    trainer = Trainer(model, tok, cfg, steps=2)
    stats = train_phase(
        trainer, groups(examples, cfg) * 2, "smoke", tmp_path / "history.csv"
    )
    assert stats["updates"] == 2 and stats["retries"] == 0
    restored = save_reload(model, tok, examples, tmp_path / "adapter", cfg)
    results = greedy(restored, tok, examples, cfg.max_new)
    # Compare the cached NONE branch to a direct teacher-forced forward.
    none, eos = examples[1].response
    for ex, pred in zip(examples, results, strict=True):
        inputs, _ = collate([ex], tok.pad_token_id, "cpu", training=False)
        ids = torch.cat([inputs["input_ids"], torch.tensor([[none]])], -1)
        with torch.inference_mode():
            logits = restored(
                input_ids=ids, use_cache=False, logits_to_keep=2
            ).logits.log_softmax(-1)
        assert pred["logp_none"] == pytest.approx(
            (logits[0, 0, none] + logits[0, 1, eos]).item(), abs=1e-4
        )
