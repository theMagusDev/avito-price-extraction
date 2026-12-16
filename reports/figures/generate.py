"""Build the README charts from the checked-in aggregates."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import FixedLocator, FuncFormatter

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results"
BLUE, TEAL, ORANGE = "#375897", "#008475", "#b65030"
GREY = "#637286"


def fmt(value, digits):
    return f"{value:.{digits}f}".replace(".", ",")


def save(fig, name):
    fig.savefig(HERE / f"{name}.png", dpi=160, facecolor="white")
    plt.close(fig)


def quality_plot(individual, validation, classical, inputs):
    methods = [
        ("Максимум из кандидатов", inputs["max_candidate_validation_macro_f1"]),
        ("TF-IDF + LR · порог 0,25", classical.at["LR_hold", "Macro-F1"]),
        ("BIO NER 1024 · порог 0", individual.at[("ner_1024", "zero"), "macro"]),
        ("Qwen3 SFT · checked", individual.at[("qwen_sft", "checked"), "macro"]),
        ("MTS QA 1024 · порог 0", individual.at[("mts_1024", "zero"), "macro"]),
        ("1024q_zero · финал", validation.at["1024q_zero", "macro"]),
    ]
    labels, values = zip(*methods, strict=True)
    fig, ax = plt.subplots(figsize=(8, 3.1), layout="constrained")
    bars = ax.barh(
        labels, values, color=[GREY, GREY, BLUE, BLUE, BLUE, TEAL], height=0.63
    )
    ax.bar_label(bars, labels=[fmt(value, 3) for value in values], padding=5)
    ax.invert_yaxis()
    ax.set(xlim=(0, 1), xlabel="Macro-F1 · official validation (3 621 диалог)")
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: fmt(value, 1)))
    save(fig, "validation-quality")


def bootstrap_plot():
    boot = pd.read_csv(RESULTS / "final_ensemble/bootstrap_results.csv")
    boot = boot.query("split == 'holdout' and vertical == 'macro'").set_index(
        ["reference", "method"]
    )
    pairs = [
        ("1024_zero", "1024q_zero", "4 энкодера → добавить Qwen"),
        ("1024q_zero", "lr", "Финал → LR-селектор"),
        ("1024q_zero", "gate_weak", "Финал → Qwen при слабом согласии"),
        ("1024q_zero", "all9", "Финал → 9 моделей"),
    ]
    fig, ax = plt.subplots(figsize=(8, 2.65), layout="constrained")
    ax.axvline(0, color="#8b98a6", ls="--", lw=1)
    for i, (reference, method, _) in enumerate(pairs):
        delta, low, high = boot.loc[(reference, method), ["delta", "low", "high"]]
        ax.errorbar(
            delta,
            i,
            xerr=[[delta - low], [high - delta]],
            fmt="o",
            capsize=4,
            color=TEAL if i == 0 else BLUE,
        )
    ax.set(
        yticks=range(len(pairs)),
        yticklabels=[label for _, _, label in pairs],
        ylim=(len(pairs) - 0.45, -0.55),
        xlabel="Δ macro-F1 на pooled OOF · парный 95% ДИ",
    )
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: fmt(value, 3)))
    save(fig, "ensemble-bootstrap")


def timing_plot(individual, validation, timings):
    seconds = timings["seconds"]
    encoders = sum(
        duration for model, duration in seconds.items() if model != "qwen_sft"
    )
    data = [
        (
            "VK Small QA",
            seconds["vk_small_1024"],
            individual.at[("vk_small_1024", "zero"), "macro"],
            (9, 1),
            "left",
        ),
        (
            "MTS TripleMerge QA",
            seconds["mts_1024"],
            individual.at[("mts_1024", "zero"), "macro"],
            (-4, 12),
            "left",
        ),
        (
            "Четыре энкодера",
            encoders,
            validation.at["1024_zero", "macro"],
            (6, -13),
            "left",
        ),
        (
            "Финал + Qwen",
            sum(seconds.values()),
            validation.at["1024q_zero", "macro"],
            (5, 12),
            "right",
        ),
    ]
    fig, ax = plt.subplots(figsize=(8, 3.05), layout="constrained")
    for name, elapsed, f1, offset, align in data:
        color = TEAL if name == "Финал + Qwen" else BLUE
        ax.scatter(elapsed, f1, color=color, s=38)
        ax.annotate(
            f"{name}\n{fmt(elapsed, 2)} с · {fmt(f1, 6)}",
            (elapsed, f1),
            xytext=offset,
            textcoords="offset points",
            ha=align,
            va="top" if offset[1] < 0 else "bottom",
            color=color,
        )
    dialogues = f"{timings['dialogues']:_}".replace("_", " ")
    ax.set(
        xscale="log",
        xlim=(13, 1250),
        ylim=(0.82, 0.905),
        xlabel=f"Время моделей на {dialogues} диалогах test, с · {timings['gpu']} (лог. шкала)",
        ylabel="Macro-F1 на validation",
    )
    ax.xaxis.set_major_locator(FixedLocator([20, 50, 100, 200, 500, 1000]))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: fmt(value, 2)))
    ax.grid(axis="y", color="#e0e5ec")
    ax.set_axisbelow(True)
    save(fig, "quality-and-time")


def errors_plot():
    errors = pd.read_csv(RESULTS / "vertical_ensemble/val_diagnosis.csv")
    errors = errors.query("model == '1024q_zero'").set_index("vertical")
    counts = errors[["miss", "extra", "wrong"]].copy()
    counts.columns = ["Пропуск", "Лишняя цена", "Неверная строка"]
    counts.index = [f"{v} · {n} с ценой" for v, n in errors["positive"].items()]
    fig, ax = plt.subplots(figsize=(8, 2.75), layout="constrained")
    counts.plot.barh(stacked=True, width=0.62, color=[BLUE, ORANGE, TEAL], ax=ax)
    for bars in ax.containers:
        ax.bar_label(bars, label_type="center", color="white")
    ax.invert_yaxis()
    ax.set(xlabel="Число ошибок · 1024q_zero на official validation", ylabel="")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1), ncol=3, frameon=False)
    save(fig, "validation-errors")


def main():
    plt.rcParams.update(
        {"axes.spines.top": False, "axes.spines.right": False, "font.size": 11}
    )
    individual = pd.read_csv(RESULTS / "final_ensemble/individual_metrics.csv")
    individual = individual.query("split == 'val'").set_index(["model", "policy"])
    validation = pd.read_csv(
        RESULTS / "final_ensemble/validation_results.csv", index_col="method"
    )
    classical = pd.read_csv(RESULTS / "qa_mts_1024.csv", index_col=0)
    inputs = json.loads((HERE / "source_values.json").read_text(encoding="utf8"))
    quality_plot(individual, validation, classical, inputs)
    bootstrap_plot()
    timing_plot(individual, validation, inputs["stage_7_full_model_timings"])
    errors_plot()


if __name__ == "__main__":
    main()
