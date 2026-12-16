import json
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import pandas as pd
import pytest

from src import submission as sub
from src.ensemble import aligned, read_csv
from src.final_ensemble import LONG, Q, answers, combine, predict_final

CONFIG = Path("configs/selected_config.json")


def source(tmp_path):
    path = tmp_path / "test.csv"
    pd.DataFrame(
        {
            "chat_id": ["007", "NA", "012"],
            "vertical": ["Goods"] * 3,
            "payload": [json.dumps([{"side": False, "text": "12,5к"}])] * 3,
        }
    ).to_csv(path, index=False)
    return path


def test_unlabeled(tmp_path):
    path = source(tmp_path)
    chats = sub.load_chats(path)
    assert list(chats) == ["chat_id", "vertical", "messages"]
    assert chats.chat_id.tolist() == ["007", "NA", "012"]
    assert chats.messages[0] == [{"side": False, "text": "12,5к"}]
    read_csv(path).assign(target="NONE").to_csv(path, index=False)
    with pytest.raises(ValueError):
        sub.load_chats(path)


def test_submission(tmp_path):
    chats = sub.load_chats(source(tmp_path))
    result = chats[["chat_id"]].assign(
        target_price=["NONE", '12,5к "₽"', "10  000 ТыС"]
    )
    path = tmp_path / "answer.csv"
    sub.write_answer(path, chats, result)
    assert read_csv(path).equals(result)
    assert path.read_bytes().startswith(b"chat_id,target_price")
    for invalid in ["", " ", None, "none", "NaN", float("nan")]:
        with pytest.raises(ValueError):
            sub.write_answer(path, chats, result.assign(target_price=invalid))
    assert aligned(chats, result.iloc[::-1]).equals(result)
    for invalid in [
        result.iloc[:2],
        result.assign(chat_id=["007", "007", "012"]),
        result.assign(chat_id=["007", "NA", "extra"]),
    ]:
        with pytest.raises(ValueError):
            aligned(chats, invalid)
        with pytest.raises(ValueError):
            sub.write_answer(path, chats, invalid)


def test_frozen(tmp_path):
    cfg = sub.frozen(CONFIG)
    frame = pd.DataFrame(
        [
            ["12", "NONE", "NONE", "NONE", "12"],
            ["12", "13", "13", "14", "14"],
            ["NONE", "12", "12", "13", "13"],
            ["NONE", "12", "12", "12", "13"],
        ],
        columns=sub.MODELS,
    )
    assert combine(frame, cfg).tolist() == ["NONE", "12", "NONE", "12"]
    x = pd.DataFrame({"m_best": ["", "12", "13"], "m_margin": [1, 0, -1]})
    assert answers(x, {"m": 0}).m.tolist() == ["NONE", "12", "NONE"]
    cfg["weights"][0] = 2
    path = tmp_path / "bad.json"
    sub.save_json(path, cfg)
    with pytest.raises(ValueError):
        sub.frozen(path)
    with pytest.raises(ValueError):
        predict_final(sub.frozen(CONFIG), None, {})
    with pytest.raises(ValueError):
        sub.Submission(
            mode="assemble", source=None, config=CONFIG, work=tmp_path, reuse={}
        )


def writer(monkeypatch, **kwargs):
    # Import legacy CSVs into the Stage 7 artifact format without hardware.
    with monkeypatch.context() as patch:
        patch.setattr(sub.Submission, "check_checkpoint", lambda *_: None)
        patch.setattr(sub, "environment", lambda _: {})
        return sub.Submission(mode="full", **kwargs)


def test_resume(tmp_path, monkeypatch):
    monkeypatch.setitem(sub.COUNTS, "test", 3)
    run = writer(monkeypatch, source=source(tmp_path), config=CONFIG, work=tmp_path)
    name = LONG[0]
    frame = run.chats[["chat_id"]].assign(
        best="12", best_score=1, null_score=0, margin=1
    )
    path = run.store(name, frame)
    for invalid in [frame.iloc[::-1], frame.iloc[:2]]:
        with pytest.raises(ValueError):
            run.store(name, invalid)
    run.store(name, frame)
    for field in ["model", "input_sha256", "inference", "rows", "ensemble_sha256"]:
        meta = run.metadata(name, path)
        meta[field] = None
        sub.save_json(path.with_suffix(".json"), meta)
        with pytest.raises(ValueError):
            run.verify(name, path)
    run.store(name, frame)
    path.write_bytes(path.read_bytes()[:-2])
    with pytest.raises(ValueError):
        run.verify(name, path)


def test_smoke_isolated(tmp_path, monkeypatch):
    path = source(tmp_path)
    rows = read_csv(path).iloc[[0] * 64].reset_index(drop=True)
    rows["chat_id"] = [f"{i:03}" for i in range(64)]
    rows["payload"] = [
        json.dumps([{"side": False, "text": "x" * (i + 1)}]) for i in range(64)
    ]
    rows.to_csv(path, index=False)
    monkeypatch.setitem(sub.COUNTS, "test", 64)
    monkeypatch.setattr(sub.Submission, "check_checkpoint", lambda *_: None)
    monkeypatch.setattr(sub, "environment", lambda _: {})
    kwargs = {"mode": "smoke", "source": path, "config": CONFIG, "work": tmp_path}
    run = sub.Submission(**kwargs)
    assert len(run.chats) == 48
    assert set(rows.chat_id.tail(16)) <= set(run.chats.chat_id)
    assert run.chats.equals(sub.Submission(**kwargs).chats)
    assert run.answer.name == "smoke_answer.csv"
    assert run.answer.parent.name == "smoke"
    with pytest.raises(ValueError):
        run.assemble()
    with pytest.raises(ValueError):
        sub.Submission(**kwargs, reuse={Q: path})


def test_validation_assemble(tmp_path, monkeypatch):
    cfg = sub.frozen(CONFIG)
    ref = Path("artifacts/final_ensemble/val_predictions.csv")
    if not ref.exists() or not all(
        Path(c["archive"]).exists() for c in cfg["checkpoints"].values()
    ):
        pytest.skip("Private Stage 6C results required")
    assert cfg == sub.frozen(ref.with_name("selected_config.json"))
    kwargs = {
        "source": Path("data/val.csv"),
        "split": "val",
        "config": CONFIG,
        "work": tmp_path,
    }
    imported = writer(monkeypatch, **kwargs)
    paths, raw = {}, {}
    for name, info in cfg["checkpoints"].items():
        file = "val_predictions.csv" if name == Q else "val_predictions_free.csv"
        with ZipFile(info["archive"]) as z:
            frame = read_csv(
                BytesIO(z.read((Path(info["checkpoint"]).parent / file).as_posix()))
            )
        if name != Q:
            frame = frame.drop(columns="target_price")
        raw[name] = frame.iloc[::-1]
        paths[name] = imported.store(name, aligned(imported.chats, frame))
    run = sub.Submission(mode="assemble", reuse=paths, **kwargs)
    for name in sub.MODELS:
        run.run(name)
    result = run.assemble()
    checks = run.finish(result)
    assert checks["macro_f1"] == pytest.approx(0.8879876360150382, abs=1e-14, rel=0)
    assert len(result) == 3621
    expected = aligned(run.chats, read_csv(ref))["1024q_zero"]
    assert result.target_price.equals(expected)
    assert predict_final(cfg, run.chats, raw).equals(result)
    with pytest.raises(ValueError):
        predict_final(cfg, run.chats.assign(target="NONE"), raw)


def test_retrained_package(tmp_path):
    from src.submission_package import trained_configs

    original = sub.frozen(CONFIG)
    fingerprints = json.loads(CONFIG.with_name("checkpoint_files.json").read_text())
    for name, item in original["checkpoints"].items():
        path = tmp_path / item["checkpoint"]
        path.mkdir(parents=True)
        if name == Q:
            meta = {
                "mode": "sft",
                "settings": {
                    "model": item["model"],
                    "revision": item["revision"],
                    "context": 1024,
                    "max_new": 24,
                    "eval_batch": 8,
                },
            }
            folder = path.parent
            file = path / "adapter_model.safetensors"
        else:
            meta = {
                "mode": "full",
                "source": item["model"],
                "commit": item["revision"],
                "max_length": 1024,
                "max_span": 10,
                "smoke": False,
                "stress": False,
            }
            folder = path
            file = path / "model.safetensors"
        file.write_bytes(b"synthetic")
        for key in fingerprints[name]:
            (folder / key).write_text("{}")
        (path.parent / "config.json").write_text(json.dumps(meta))
    bundle = trained_configs(tmp_path)
    for key, obj in bundle.items():
        (tmp_path / key).write_text(json.dumps(obj))
    copy = sub.frozen(tmp_path / CONFIG.name)
    assert copy["retrained"] and original == sub.frozen(CONFIG)
    assert (
        copy["checkpoints"][Q]["weights_crc32"]
        != original["checkpoints"][Q]["weights_crc32"]
    )
    assert bundle["checkpoint_files.json"][Q]["config.json"] == sub.sha(
        folder / "config.json"
    )
    (folder / "config.json").write_text(json.dumps(dict(meta, partial=True)))
    with pytest.raises(ValueError, match="full 1024"):
        trained_configs(tmp_path)
