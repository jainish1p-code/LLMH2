"""Aggregate HW2 results and make the required scaling plots.

Usage:
  python -m nanolm.hw2_report outputs/nanolm/sweeps/laptop_tokenizers \
      outputs/nanolm/sweeps/hw2_recipe outputs/nanolm/sweeps/hw2_scaling
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import pandas as pd


def write_results(df: pd.DataFrame, out: Path) -> None:
    expected = {"hw2_tokenizers": 5, "hw2_tokenizer_fix": 1, "hw2_recipe": 8,
                "hw2_scaling": 4, "hw2_more_tokens": 1}
    counts = df.groupby("study").size()
    if not all(counts.get(study, 0) == count for study, count in expected.items()):
        return
    tokenizer = df[df.study.isin(["hw2_tokenizers", "hw2_tokenizer_fix"])].set_index("name")
    baseline = tokenizer.loc["word_8192"]
    dropout = tokenizer.loc["word_8192_dropout_03"]
    baseline_gap = baseline.val_bpb - baseline.best_val_bpb
    dropout_gap = dropout.val_bpb - dropout.best_val_bpb
    paired = pd.read_csv(out / "recipe_paired_differences.csv")
    effects = paired.groupby(["variant", "control"], sort=False).delta_bpb.mean()
    scaling = df[df.study == "hw2_scaling"].sort_values("params_non_embedding").set_index("name")
    slopes = [
        (left.val_bpb - right.val_bpb) / math.log2(right.params_non_embedding / left.params_non_embedding)
        for (_, left), (_, right) in zip(scaling.iloc[:-1].iterrows(), scaling.iloc[1:].iterrows())
    ]
    reference = scaling.loc["d256_l4"]
    larger = scaling.loc["d320_l5"]
    longer = df[df.study == "hw2_more_tokens"].iloc[0]
    preferred = min([("the larger model", larger.val_bpb), ("more tokens", longer.val_bpb)],
                    key=lambda choice: choice[1])[0]
    lines = [
        "# HW2 measured results",
        "",
        "See the [experiment setup](../../../HW2_report.md) for the controls and evaluation protocol.",
        "",
        "## Tokenizers",
        "",
        "| Run | Final bpb | Best bpb | Best step | Training-set passes |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, row in tokenizer.iterrows():
        lines.append(f"| {name} | {row.val_bpb:.4f} | {row.best_val_bpb:.4f} | {row.best_step:.0f} | {row.passes_over_train:.2f} |")
    lines += [
        "",
        f"The 8,192-entry word baseline's final-minus-best gap was {baseline_gap:.4f} bpb. "
        f"With stronger dropout the gap was {dropout_gap:.4f} bpb, and final bpb changed "
        f"by {dropout.val_bpb - baseline.val_bpb:+.4f}. This comparison uses one seed.",
        "",
        "Per-token loss depends on how much text each token represents. Bits per byte divides "
        "the total coding cost by the UTF-8 bytes scored, giving the tokenizer comparisons a common unit.",
        "",
        "## FineWeb recipe",
        "",
        "[Validation curves](../sweeps/hw2_recipe/curves.png) · "
        "[Final bpb by recipe](../sweeps/hw2_recipe/summary.md) · "
        "[Per-seed differences](recipe_paired_differences.csv)",
        "",
    ]
    for (variant, control), effect in effects.items():
        lines.append(f"- {variant} versus {control}: {effect:+.4f} bpb on average.")
    gains = effects[effects < 0]
    if len(gains):
        lines += ["", f"{gains.idxmin()[0]} gave the largest measured gain, {gains.min():+.4f} bpb."]
    missing = effects[effects >= 0]
    if len(missing):
        names = ", ".join(missing.index.get_level_values("variant"))
        lines += ["", f"The tutorial's gain did not reproduce for {names} by the two-seed mean."]
    else:
        lines += ["", "All three tested changes improved the two-seed mean, matching the tutorial's direction."]
    lines += [
        "The smaller model, shorter token budget, and different MLP and learning-rate settings "
        "limit direct comparisons with the tutorial's larger runs. Two seeds provide limited evidence.",
        "",
        "## Scaling and compute allocation",
        "",
        "![Validation bpb versus parameters and estimated FLOPs](scaling.png)",
        "",
        "The bpb gains per doubling of non-embedding parameters were "
        + ", ".join(f"{s:+.4f}" for s in slopes) + " across successive size intervals. "
        + ("The final interval flattened relative to the previous interval."
           if slopes[-1] < slopes[-2] else "The final interval showed no flattening relative to the previous interval."),
        "",
        f"The baseline reached {reference.val_bpb:.4f} bpb. The larger model reached "
        f"{larger.val_bpb:.4f} bpb at {larger.train_flops / reference.train_flops:.2f}× the baseline FLOPs. "
        f"Doubling tokens reached {longer.val_bpb:.4f} bpb at "
        f"{longer.train_flops / reference.train_flops:.2f}× the baseline FLOPs. "
        f"At this budget I would choose {preferred} based on the measured bpb.",
    ]
    (out / "results.md").write_text("\n".join(lines) + "\n")


def runs(root: str) -> pd.DataFrame:
    rows = []
    for f in sorted(Path(root).rglob("metrics.json")):
        row = json.loads(f.read_text())
        row["run_dir"] = str(f.parent)
        ev = f.parent / "eval_log.jsonl"
        vals = [json.loads(line) for line in ev.read_text().splitlines() if line.strip()] if ev.exists() else []
        best = min(vals, key=lambda x: x["bpb"]) if vals else None
        row["best_val_bpb"] = best["bpb"] if best else row.get("val_bpb")
        row["best_step"] = best["step"] if best else row.get("steps")
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("roots", nargs="+")
    ap.add_argument("--out", default="outputs/nanolm/hw2_report")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    frames = []
    for root in args.roots:
        frame = runs(root)
        if len(frame):
            frame["study"] = Path(root).name
            frames.append(frame)
    if not frames:
        raise SystemExit("no metrics.json files found")
    df = pd.concat(frames, ignore_index=True)
    df.to_csv(out / "hw2_runs.csv", index=False)

    tok = df[df.study.str.contains("tokenizer")].copy()
    if len(tok):
        cols = [c for c in ["name", "seed", "tokenizer", "params", "passes_over_train",
                            "val_bpb", "best_val_bpb", "best_step"] if c in tok]
        tok[cols].sort_values(["name", "seed"]).to_csv(out / "tokenizer_table.csv", index=False)

    recipe = df[df.study == "hw2_recipe"]
    if len(recipe):
        by_seed = recipe.pivot(index="seed", columns="name", values="val_bpb")
        transitions = [
            ("rmsnorm_rope", "textbook_gpt"),
            ("wsd_adamw", "rmsnorm_rope"),
            ("muon_wsd", "wsd_adamw"),
        ]
        rows = []
        for variant, control in transitions:
            if not {variant, control}.issubset(by_seed.columns):
                continue
            for seed, delta in (by_seed[variant] - by_seed[control]).dropna().items():
                rows.append({"variant": variant, "control": control, "seed": seed, "delta_bpb": delta})
        if rows:
            pd.DataFrame(rows).to_csv(out / "recipe_paired_differences.csv", index=False)

    scaling = df[df.study.str.contains("scaling")].copy()
    if len(scaling):
        cols = [c for c in ["name", "seed", "params_non_embedding", "train_flops",
                            "val_bpb", "best_val_bpb"] if c in scaling]
        scaling[cols].sort_values(["params_non_embedding", "seed"]).to_csv(out / "scaling_table.csv", index=False)
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        grouped = scaling.groupby("params_non_embedding", as_index=False).agg(
            val_bpb=("val_bpb", "mean"), best_val_bpb=("best_val_bpb", "mean"),
            train_flops=("train_flops", "mean"))
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        for x, ax, label in [("params_non_embedding", axes[0], "non-embedding parameters"),
                             ("train_flops", axes[1], "training FLOPs")]:
            ax.plot(grouped[x], grouped["val_bpb"], "o-", label="final")
            ax.plot(grouped[x], grouped["best_val_bpb"], "s--", label="best")
            ax.set_xlabel(label)
            ax.set_ylabel("validation bpb")
            ax.grid(alpha=.3)
            ax.legend()
            ax.ticklabel_format(axis="x", style="sci", scilimits=(0, 0))
        fig.tight_layout()
        fig.savefig(out / "scaling.png", dpi=160)
        plt.close(fig)

    more_tokens = df[df.study == "hw2_more_tokens"]
    if len(more_tokens) and len(scaling):
        comparison = pd.concat([scaling[scaling.name.isin(["d256_l4", "d320_l5"])], more_tokens])
        columns = ["name", "seed", "tokens_seen", "params_non_embedding", "train_flops", "val_bpb"]
        comparison[columns].to_csv(out / "model_vs_tokens.csv", index=False)
    write_results(df, out)
    print(f"wrote {out / 'hw2_runs.csv'}")


if __name__ == "__main__":
    main()
