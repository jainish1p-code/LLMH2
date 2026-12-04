"""Recreate the learning and scaling figures included in the HW2 PDF."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("outputs/nanolm"))
    parser.add_argument("--out", type=Path, default=Path("outputs/nanolm/hw2_report/pdf_figures"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    colors = ["#5a6575", "#235c9d", "#b66c23", "#16796c"]
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(7.05, 2.75), layout="constrained")
    recipes = [
        ("textbook_gpt", "Textbook GPT"),
        ("rmsnorm_rope", "RMSNorm/RoPE"),
        ("wsd_adamw", "AdamW + WSD"),
        ("muon_wsd", "Muon + WSD"),
    ]
    for (name, label), color in zip(recipes, colors):
        seed_curves = []
        for seed in (42, 1337):
            log = args.runs / "sweeps" / "hw2_recipe" / f"{name}_s{seed}" / "eval_log.jsonl"
            seed_curves.append(pd.read_json(log, lines=True).set_index("train_tokens")["bpb"])
        scores = pd.concat(seed_curves, axis=1, join="inner")
        x = scores.index.to_numpy() / 1e6
        ax.plot(x, scores.mean(axis=1), "o-", color=color, lw=1.8, ms=3.4, label=label)
        ax.fill_between(x, scores.min(axis=1), scores.max(axis=1), color=color, alpha=.2)
    ax.set(xlabel="Training tokens processed (millions)", ylabel="Validation bpb")
    ax.grid(alpha=.22)
    ax.legend(frameon=False, ncol=2)
    fig.savefig(args.out / "recipe.png", dpi=240)
    plt.close(fig)

    table = pd.read_csv(args.runs / "hw2_report" / "scaling_table.csv")
    table = table.sort_values("params_non_embedding")
    fig, axes = plt.subplots(1, 2, figsize=(7.05, 2.6), layout="constrained", sharey=True)
    scaling_axes = [
        ("params_non_embedding", 1e6, "Non-embedding parameters (millions)"),
        ("train_flops", 1e15, "Estimated training FLOPs (PF)"),
    ]
    for ax, (column, denominator, label) in zip(axes, scaling_axes):
        ax.plot(table[column] / denominator, table["val_bpb"], "o-", color=colors[-1], lw=1.8, ms=5)
        ax.grid(alpha=.22)
        ax.set_xlabel(label)
    axes[0].set_ylabel("Final validation bpb")
    fig.savefig(args.out / "scaling.png", dpi=240)
    plt.close(fig)


if __name__ == "__main__":
    main()
