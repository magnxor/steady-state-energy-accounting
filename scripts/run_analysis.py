#!/usr/bin/env python3
from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from energy_accounting.analysis import (
    MAIN, load_all, subsets, summarize, resource_table, batch_tables, md_table
)

OUT = ROOT / "results"
LABELS = {
    "Qwen3-8B_0shot": "Qwen3-8B (main, zero-shot)",
    "Qwen3-8B": "Qwen3-8B (secondary)",
    "Qwen3-14B": "Qwen3-14B (secondary)",
    "Llama-3.1-8B": "Llama-3.1-8B (secondary)",
    "Llama-3.1-70B": "Llama-3.1-70B (secondary)",
}


def fmt(x):
    return "undefined" if x is None else f"{x:.2f}"


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", dpi=160, bbox_inches="tight",
                metadata={"Software": "matplotlib"})
    plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    data = load_all()
    summary = {m: {name: summarize(s) for name, s in subsets(d).items()}
               for m, d in data.items()}
    cols = [
        "model", "language", "language_name", "resource_level", "completed",
        "total_input_tokens", "total_output_tokens", "duration", "steady_state_duration",
        "window_fraction", "steady_energy_J", "outside_window_J", "inferred_window_tokens",
        "steady_J_per_token", "measured_J_per_token", "extrapolated_J", "measured_J",
        "difference_J", "extrapolated_over_measured", "extrapolated_over_english",
        "measured_over_english", "english_ratio_change", "rank_extrapolated",
        "rank_measured", "rank_change", "rank_steady_per_token", "rank_measured_per_token",
        "incomplete", "time_cap", "no_window",
    ]
    combined = pd.concat(data.values(), ignore_index=True)[cols]
    combined.to_csv(OUT / "per_language.csv", index=False, float_format="%.10g")
    flags = combined[combined.incomplete | combined.time_cap | combined.no_window]
    flags.to_csv(OUT / "timeouts_and_missing_windows.csv", index=False, float_format="%.10g")
    resources = resource_table(data)
    resources.to_csv(OUT / "by_resource_level.csv", index=False, float_format="%.10g")
    rtx, batch = batch_tables()
    rtx.to_csv(OUT / "rtx6000_batch_sweep.csv", index=False, float_format="%.10g")
    batch.to_csv(OUT / "batch_sweep_summary.csv", index=False, float_format="%.10g")

    bins = [0, .2, .5, .8, .9, 1.0, 1.000000000001, float("inf")]
    names = ["<0.2", "0.2–<0.5", "0.5–<0.8", "0.8–<0.9", "0.9–<1.0", "=1.0", ">1.0"]
    dist_rows, rows = [], []
    for m, d in data.items():
        q = d.extrapolated_over_measured
        counts = [
            (q < .2).sum(), ((q >= .2) & (q < .5)).sum(),
            ((q >= .5) & (q < .8)).sum(), ((q >= .8) & (q < .9)).sum(),
            ((q >= .9) & (q < 1)).sum(), (q == 1).sum(), (q > 1).sum(),
        ]
        dist_rows.append({"model": m, **{n: int(c) for n, c in zip(names, counts)}})
        for name, s in summary[m].items():
            r = s["total_ranking"]
            rows.append({
                "model": m, "subset": name, "n": s["n"],
                "extrapolated_MJ": s["extrapolated_MJ"], "measured_MJ": s["measured_MJ"],
                "sum_ratio": s["sum_extrapolated_over_measured"],
                "median_ratio": s["ratio_quantiles"]["0.5"],
                "incomplete": s["incomplete"], "no_window": s["no_window"],
                **r,
                "per_token_spearman": s["per_token_ranking"]["spearman"],
            })
    dist = pd.DataFrame(dist_rows)
    dist.to_csv(OUT / "ratio_distribution.csv", index=False)
    pd.DataFrame(rows).to_csv(OUT / "model_summary.csv", index=False, float_format="%.10g")

    total = {
        "n": int(len(combined)),
        "extrapolated_MJ": float(combined.extrapolated_J.sum() / 1e6),
        "measured_MJ": float(combined.measured_J.sum() / 1e6),
        "incomplete": int(combined.incomplete.sum()),
        "no_window": int(combined.no_window.sum()),
    }
    (OUT / "summary.json").write_text(
        json.dumps({"models": summary, "combined": total}, indent=2, allow_nan=False) + "\n"
    )

    sec = []
    S = {m: summary[m]["all"] for m in data}
    sec.append("## Aggregate and per-language comparison\n")
    sec.append(md_table(
        ["Experiment", "n", "Extrapolated (MJ)", "Measured (MJ)", "Sum ratio", "Median language ratio", "Min", "P10", "P90", "Max"],
        [[LABELS[m], s["n"], f'{s["extrapolated_MJ"]:.3f}', f'{s["measured_MJ"]:.3f}',
          f'{s["sum_extrapolated_over_measured"]:.3f}',
          *[f'{s["ratio_quantiles"][p]:.3f}' for p in ("0.5", "0", "0.1", "0.9", "1")]]
         for m, s in S.items()]))
    sec.append("\n" + md_table(
        ["Experiment", "Under", "Over", "Under >10%", "Under >20%", "Under >50%", "Over >10%"],
        [[LABELS[m], s["underestimated"], s["overestimated"], s["under_by_gt10pct"],
          s["under_by_gt20pct"], s["under_by_gt50pct"], s["over_by_gt10pct"]]
         for m, s in S.items()]))

    sec.append("\n## Rankings and ratios\n")
    sec.append(md_table(
        ["Experiment", "n", "Spearman", "Kendall τ", "Changed rank", "≥10 places", "≥20 places", "Max change", "Reversed pairs", "Top-10 overlap", "Per-token Spearman"],
        [[LABELS[m], s["n"], f'{r["spearman"]:.4f}', f'{r["kendall_tau_b"]:.4f}',
          r["rank_changed"], r["rank_changed_ge10"], r["rank_changed_ge20"],
          f'{r["max_abs_rank_change"]:g}', f'{r["reversed_pairs"]}/{r["pairs"]}',
          f'{r["top10_overlap"]}/10', f'{s["per_token_ranking"]["spearman"]:.4f}']
         for m, s in S.items() for r in [s["total_ranking"]]]))

    def ext(e, scale=1):
        return f'{e["max_language"]} / {e["min_language"]}: {fmt(e["max_over_min"])}×'

    sec.append("\n" + md_table(
        ["Experiment", "Total extrapolated max/min", "Total measured max/min", "Per-token steady max/min", "Per-token measured max/min"],
        [[LABELS[m], *[ext(s["extremes"][c]) for c in
          ("extrapolated_J", "measured_J", "steady_J_per_token", "measured_J_per_token")]]
         for m, s in S.items()]))
    sec.append("\n" + md_table(
        ["Experiment", "Median absolute change in ratio to English", "Ratio to English changes >20%", ">50%", "Pair ratios distorted ≥2×", "Pair ratios distorted ≥4×"],
        [[LABELS[m], f'{s["ratios_to_english"]["median_abs_relative_change"]:.1%}',
          f'{s["ratios_to_english"]["changed_gt20pct"]}/{s["ratios_to_english"]["n"]}',
          f'{s["ratios_to_english"]["changed_gt50pct"]}/{s["ratios_to_english"]["n"]}',
          f'{s["pairwise_ratios"]["factor_ge2"]}/{s["pairwise_ratios"]["n_positive_pairs"]}',
          f'{s["pairwise_ratios"]["factor_ge4"]}/{s["pairwise_ratios"]["n_positive_pairs"]}']
         for m, s in S.items()]))

    sec.append("\n## Sensitivity to incomplete runs and missing windows\n")
    sec.append(md_table(
        ["Experiment", "Subset", "n", "Extrapolated (MJ)", "Measured (MJ)", "Sum ratio", "Spearman", "Max/min extrapolated", "Max/min measured"],
        [[LABELS[m], name, s["n"], f'{s["extrapolated_MJ"]:.3f}', f'{s["measured_MJ"]:.3f}',
          f'{s["sum_extrapolated_over_measured"]:.3f}', f'{s["total_ranking"]["spearman"]:.4f}',
          fmt(s["extremes"]["extrapolated_J"]["max_over_min"]),
          fmt(s["extremes"]["measured_J"]["max_over_min"])]
         for m, group in summary.items() for name, s in group.items()]))
    sec.append("\n" + md_table(
        ["Experiment", "Language", "Completed", "Duration (s)", "Window (s)", "Steady J/token", "Measured J/token", "Extrapolated (kJ)", "Measured (kJ)"],
        [[LABELS[r.model], f"{r.language_name} ({r.language})", r.completed,
          f"{r.duration:.1f}", f"{r.steady_state_duration:.3f}",
          f"{r.steady_J_per_token:.3f}", f"{r.measured_J_per_token:.3f}",
          f"{r.extrapolated_J/1e3:.1f}", f"{r.measured_J/1e3:.1f}"]
         for r in flags.itertuples()]))

    sec.append("\n## Resource groups\n")
    sec.append(md_table(
        ["Experiment", "Resource", "n", "Extrapolated (MJ)", "Measured (MJ)", "Sum ratio", "Median language ratio"],
        [[LABELS[r.model], r.resource_level, r.n, f"{r.extrapolated_MJ:.3f}",
          f"{r.measured_MJ:.3f}", f"{r.sum_ratio:.3f}", f"{r.median_ratio:.3f}"]
         for r in resources.itertuples()]))
    sec.append("\n## Batch-size sweeps\n")
    sec.append(md_table(
        ["max_num_seqs", "RTX 6000 n", "RTX steady/whole per-token min", "Median", "Max", "RTX Spearman", "RTX median window fraction", "L40S n", "L40S incomplete"],
        [[r.max_num_seqs, r.rtx_n, f"{r.rtx_min_ss_over_bench:.3f}",
          f"{r.rtx_median_ss_over_bench:.3f}", f"{r.rtx_max_ss_over_bench:.3f}",
          f"{r.rtx_spearman:.3f}", f"{r.rtx_median_window_fraction:.3f}",
          r.l40s_n, r.l40s_incomplete] for r in batch.itertuples()]))
    (OUT / "tables.md").write_text("# Results\n\n" + "\n".join(sec) + "\n")

    plt.rcParams.update({"font.size": 10, "svg.hashsalt": "energy"})
    palette = dict(zip(data, ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]))

    fig, axes = plt.subplots(1, 5, figsize=(20, 4.5), sharex=True, sharey=True)
    positive_min = combined.loc[combined.extrapolated_J > 0, "extrapolated_J"].min() / 1e3
    for ax, (m, d) in zip(axes, data.items()):
        x, y = d.extrapolated_J / 1e3, d.measured_J / 1e3
        normal = ~(d.incomplete | d.no_window)
        ax.scatter(x[normal], y[normal], s=20, alpha=.7, color=palette[m])
        bad = ~normal & (x > 0)
        ax.scatter(x[bad], y[bad], s=65, marker="X", color="black", label="Incomplete / no window")
        lo, hi = positive_min * .7, max(combined.extrapolated_J.max(), combined.measured_J.max()) / 1e3 * 1.4
        ax.plot([lo, hi], [lo, hi], "k--", lw=1)
        ax.set(xscale="log", yscale="log", xlim=(lo, hi), ylim=(lo, hi),
               title=LABELS[m].replace(" (", "\n("), xlabel="Extrapolated energy (kJ)")
        zero = int((x == 0).sum())
        if zero:
            ax.text(.04, .95, f"{zero} zero-valued extrapolation\nomitted from log plot",
                    transform=ax.transAxes, va="top", fontsize=9)
        ax.grid(alpha=.2)
    axes[0].set_ylabel("Measured whole-run GPU energy (kJ)")
    axes[2].legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    save(fig, "extrapolated_vs_measured")

    fig, ax = plt.subplots(figsize=(8, 4.8))
    for m, d in data.items():
        q = np.sort(d.extrapolated_over_measured.to_numpy())
        ax.step(q, np.arange(1, len(q)+1)/len(q), where="post", label=LABELS[m], color=palette[m])
    ax.axvline(1, color="black", ls="--", lw=1)
    ax.set(xlim=(0, 1.3), xlabel="Extrapolated / measured energy", ylabel="Cumulative fraction of languages")
    ax.text(.99, .05, "Axis limited to 1.3; one Qwen3-14B run = 9.46", transform=ax.transAxes,
            ha="right", fontsize=8)
    ax.legend(fontsize=8, loc="center right")
    ax.grid(alpha=.2)
    save(fig, "ratio_distribution")

    fig, ax = plt.subplots(figsize=(8, 4.8))
    for m, d in data.items():
        g = d[(~d.no_window)]
        ax.scatter(g.window_fraction, g.extrapolated_over_measured, s=20, alpha=.65,
                   label=LABELS[m], color=palette[m])
    ax.axhline(1, color="black", ls="--", lw=1)
    ax.set(xlabel="Recorded steady-state duration / whole-run duration",
           ylabel="Extrapolated / measured energy", title="Runs with a recorded steady-state window")
    ax.legend(fontsize=8)
    ax.grid(alpha=.2)
    save(fig, "window_fraction")

    d = data[MAIN]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    colors = {"High": "#1f77b4", "Low": "#d95f02"}
    for level, g in d.groupby("resource_level"):
        axes[0].scatter(g.rank_extrapolated, g.rank_measured, s=28, alpha=.8,
                        color=colors.get(level, "gray"), label=f"{level}-resource")
        o = g[g.language != "eng_Latn"]
        axes[1].scatter(o.measured_over_english, o.extrapolated_over_english, s=28, alpha=.8,
                        color=colors.get(level, "gray"), label=f"{level}-resource")
    axes[0].plot([1, len(d)], [1, len(d)], "k--", lw=1)
    axes[0].set(xlabel="Rank by extrapolated energy (1 = highest)",
                ylabel="Rank by measured energy", title="Main experiment: language rankings")
    lim = [0.5, max(d.measured_over_english.max(), d.extrapolated_over_english.max()) * 1.3]
    axes[1].plot(lim, lim, "k--", lw=1)
    axes[1].set(xscale="log", yscale="log", xlim=lim, ylim=lim,
                xlabel="Measured energy / English", ylabel="Extrapolated energy / English",
                title="Main experiment: ratios relative to English")
    changed = d.loc[d.rank_change.abs().nlargest(5).index]
    for _, r in changed.iterrows():
        axes[0].annotate(r.language, (r.rank_extrapolated, r.rank_measured),
                         xytext=(4, -10), textcoords="offset points", fontsize=8)
    for ax in axes:
        ax.legend(fontsize=8)
        ax.grid(alpha=.2)
    fig.tight_layout()
    save(fig, "main_rankings_and_english_ratios")


if __name__ == "__main__":
    main()
