"""Compare steady-state extrapolation with whole-run GPU energy."""
from __future__ import annotations

import ast
import csv
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, kendalltau

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
MODELS = [
    "Qwen3-8B_0shot",
    "Qwen3-8B",
    "Qwen3-14B",
    "Llama-3.1-8B",
    "Llama-3.1-70B",
]
MAIN = MODELS[0]
EXPECTED_REQUESTS = 900


def parse_energy(value) -> float:
    """Parse a scalar or a serialized {GPU index: joules} dictionary."""
    text = str(value).strip()
    if text.startswith("{"):
        parts = ast.literal_eval(text)
        total = sum(float(v) for v in parts.values())
    else:
        total = float(text)
    if not math.isfinite(total):
        raise ValueError(f"Non-finite energy: {value!r}")
    return total


def spearman(a, b) -> float:
    if len(a) < 3:
        return float("nan")
    return float(spearmanr(a, b).statistic)


def load(model: str, data: Path = DATA) -> pd.DataFrame:
    path = data / f"belebele_canonical_{model}.csv"
    with path.open(newline="", encoding="utf-8") as fh:
        raw = list(csv.DictReader(fh))
    d = pd.read_csv(path)
    d["model"] = model
    d["measured_J"] = [parse_energy(r["whole_gpu_energy_J"]) for r in raw]
    d["extrapolated_J"] = d["steady_energy_per_token_J"] * d["total_output_tokens"]
    d["difference_J"] = d["measured_J"] - d["extrapolated_J"]
    d["extrapolated_over_measured"] = d["extrapolated_J"] / d["measured_J"]
    d["steady_J_per_token"] = d["steady_energy_per_token_J"]
    d["measured_J_per_token"] = d["measured_J"] / d["total_output_tokens"]
    d["window_fraction"] = d["steady_state_duration"] / d["duration"]
    d["incomplete"] = d["completed"] != EXPECTED_REQUESTS
    d["time_cap"] = d["duration"] >= 21600
    d["no_window"] = d["steady_state_duration"] <= 1.0
    if "steady_energy_J" not in d:
        d["steady_energy_J"] = np.nan
    d["outside_window_J"] = d["measured_J"] - d["steady_energy_J"]
    with np.errstate(divide="ignore", invalid="ignore"):
        d["inferred_window_tokens"] = np.where(
            d["steady_J_per_token"] > 0,
            d["steady_energy_J"] / d["steady_J_per_token"],
            np.nan,
        )
    main = pd.read_csv(data / f"belebele_canonical_{MAIN}.csv").set_index("language")
    d["language_name"] = d["language"].map(main["language_name"]).fillna(d["language"])
    d["resource_level"] = d["language"].map(main["resource_level"]).fillna("Unknown")
    eng = d.loc[d.language == "eng_Latn"].iloc[0]
    for kind in ("extrapolated", "measured"):
        d[f"{kind}_over_english"] = d[f"{kind}_J"] / eng[f"{kind}_J"]
    d["english_ratio_change"] = d["extrapolated_over_english"] / d["measured_over_english"] - 1
    d["rank_extrapolated"] = descending_rank(d["extrapolated_J"])
    d["rank_measured"] = descending_rank(d["measured_J"])
    d["rank_change"] = d["rank_measured"] - d["rank_extrapolated"]
    d["rank_steady_per_token"] = descending_rank(d["steady_J_per_token"])
    d["rank_measured_per_token"] = descending_rank(d["measured_J_per_token"])
    if d.language.duplicated().any():
        raise ValueError(f"Duplicate language in {path}")
    return d


def load_all(data: Path = DATA) -> dict[str, pd.DataFrame]:
    return {m: load(m, data) for m in MODELS}


def descending_rank(s: pd.Series) -> pd.Series:
    """Rank 1 is the highest energy; ties receive average ranks."""
    return s.rank(ascending=False, method="average")


def ranking(a: pd.Series, b: pd.Series) -> dict:
    ra, rb = descending_rank(a), descending_rank(b)
    delta = (rb - ra).abs()
    x, y = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    i, j = np.triu_indices(len(x), k=1)
    sx, sy = np.sign(x[i] - x[j]), np.sign(y[i] - y[j])
    k = min(10, len(a))
    top_a = set(a.sort_values(ascending=False, kind="stable").index[:k])
    top_b = set(b.sort_values(ascending=False, kind="stable").index[:k])
    return {
        "spearman": spearman(a, b),
        "kendall_tau_b": float(kendalltau(x, y).statistic),
        "rank_changed": int((delta > 0).sum()),
        "rank_changed_ge5": int((delta >= 5).sum()),
        "rank_changed_ge10": int((delta >= 10).sum()),
        "rank_changed_ge20": int((delta >= 20).sum()),
        "median_abs_rank_change": float(delta.median()),
        "max_abs_rank_change": float(delta.max()),
        "pairs": int(len(i)),
        "reversed_pairs": int((sx * sy < 0).sum()),
        "top10_overlap": int(len(top_a & top_b)),
    }


def extremes(d: pd.DataFrame, col: str) -> dict:
    lo, hi = d[col].idxmin(), d[col].idxmax()
    minimum, maximum = float(d.loc[lo, col]), float(d.loc[hi, col])
    return {
        "min_language": str(d.loc[lo, "language"]),
        "min": minimum,
        "max_language": str(d.loc[hi, "language"]),
        "max": maximum,
        "max_over_min": maximum / minimum if minimum > 0 else None,
    }


def subsets(d: pd.DataFrame) -> dict[str, pd.DataFrame]:
    return {
        "all": d,
        "valid_window": d[~d.no_window],
        "complete_valid_window": d[(~d.no_window) & (~d.incomplete)],
    }


def summarize(d: pd.DataFrame) -> dict:
    e, w = d["extrapolated_J"], d["measured_J"]
    q = e / w
    eng = d[d.language == "eng_Latn"].iloc[0]
    other = d[d.language != "eng_Latn"]
    rel = other["english_ratio_change"]
    positive = d[(d.extrapolated_J > 0) & (d.measured_J > 0)]
    i, j = np.triu_indices(len(positive), k=1)
    pe = positive.extrapolated_J.to_numpy()
    pw = positive.measured_J.to_numpy()
    distortion = np.abs(np.log((pe[i] / pe[j]) / (pw[i] / pw[j])))
    out = {
        "n": int(len(d)),
        "extrapolated_MJ": float(e.sum() / 1e6),
        "measured_MJ": float(w.sum() / 1e6),
        "difference_MJ": float((w.sum() - e.sum()) / 1e6),
        "sum_extrapolated_over_measured": float(e.sum() / w.sum()),
        "sum_abs_difference_MJ": float((w - e).abs().sum() / 1e6),
        "ratio_quantiles": {
            str(p): float(q.quantile(p)) for p in (0, 0.1, 0.25, 0.5, 0.75, 0.9, 1)
        },
        "underestimated": int((e < w).sum()),
        "overestimated": int((e > w).sum()),
        "under_by_gt10pct": int((q < 0.9).sum()),
        "under_by_gt20pct": int((q < 0.8).sum()),
        "under_by_gt50pct": int((q < 0.5).sum()),
        "over_by_gt10pct": int((q > 1.1).sum()),
        "incomplete": int(d.incomplete.sum()),
        "incomplete_requests": int((EXPECTED_REQUESTS - d.completed).sum()),
        "time_cap": int(d.time_cap.sum()),
        "no_window": int(d.no_window.sum()),
        "window_fraction_median": float(d.window_fraction.median()),
        "window_fraction_min": float(d.window_fraction.min()),
        "window_fraction_max": float(d.window_fraction.max()),
        "spearman_window_fraction_vs_ratio": spearman(d.window_fraction, q),
        "extremes": {
            c: extremes(d, c)
            for c in ("extrapolated_J", "measured_J", "steady_J_per_token", "measured_J_per_token")
        },
        "total_ranking": ranking(e, w),
        "per_token_ranking": ranking(d["steady_J_per_token"], d["measured_J_per_token"]),
        "english": {
            "extrapolated_J": float(eng.extrapolated_J),
            "measured_J": float(eng.measured_J),
        },
        "ratios_to_english": {
            "n": int(len(other)),
            "median_abs_relative_change": float(rel.abs().median()),
            "max_abs_relative_change": float(rel.abs().max()),
            "max_language": str(other.loc[rel.abs().idxmax(), "language"]),
            "changed_gt20pct": int((rel.abs() > 0.2).sum()),
            "changed_gt50pct": int((rel.abs() > 0.5).sum()),
            "extrapolated_higher": int((rel > 0).sum()),
            "extrapolated_lower": int((rel < 0).sum()),
        },
        "pairwise_ratios": {
            "n_positive_pairs": int(len(i)),
            "factor_ge1p5": int((distortion >= math.log(1.5)).sum()),
            "factor_ge2": int((distortion >= math.log(2)).sum()),
            "factor_ge4": int((distortion >= math.log(4)).sum()),
        },
    }
    if d.steady_energy_J.notna().all():
        out["window_measured_MJ"] = float(d.steady_energy_J.sum() / 1e6)
        out["outside_window_MJ"] = float(d.outside_window_J.sum() / 1e6)
    return out


def resource_table(all_data: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for model, d in all_data.items():
        for level, g in d.groupby("resource_level", sort=True):
            rows.append({
                "model": model,
                "resource_level": level,
                "n": len(g),
                "extrapolated_MJ": g.extrapolated_J.sum() / 1e6,
                "measured_MJ": g.measured_J.sum() / 1e6,
                "sum_ratio": g.extrapolated_J.sum() / g.measured_J.sum(),
                "median_ratio": g.extrapolated_over_measured.median(),
                "min_ratio": g.extrapolated_over_measured.min(),
                "max_ratio": g.extrapolated_over_measured.max(),
                "median_extrapolated_kJ": g.extrapolated_J.median() / 1e3,
                "median_measured_kJ": g.measured_J.median() / 1e3,
            })
    return pd.DataFrame(rows)


def batch_tables(data: Path = DATA) -> tuple[pd.DataFrame, pd.DataFrame]:
    rtx = pd.read_csv(data / "seqsweep_belebele_v1_qwen8b_RTX6000_all8.csv")
    rtx["extrapolated_J"] = rtx.ss_jpt * rtx.out_tok
    rtx["whole_benchmark_J"] = rtx.bench_jpt * rtx.out_tok
    rtx["steady_over_benchmark"] = rtx.ss_jpt / rtx.bench_jpt
    l40 = pd.read_csv(data / "belebele_seqsweep_l40s_0shot.csv")
    rows = []
    for bs, g in rtx.groupby("bsz"):
        eng = g[g.lang == "eng_Latn"].iloc[0]
        l = l40[l40.max_num_seqs == bs]
        rows.append({
            "max_num_seqs": int(bs),
            "rtx_n": len(g),
            "rtx_min_ss_over_bench": g.steady_over_benchmark.min(),
            "rtx_median_ss_over_bench": g.steady_over_benchmark.median(),
            "rtx_max_ss_over_bench": g.steady_over_benchmark.max(),
            "rtx_spearman": spearman(g.ss_jpt, g.bench_jpt),
            "rtx_steady_max_over_min": g.ss_jpt.max() / g.ss_jpt.min(),
            "rtx_bench_max_over_min": g.bench_jpt.max() / g.bench_jpt.min(),
            "rtx_median_window_fraction": (g.ss_dur / g.total_dur).median(),
            "rtx_english_ss_jpt": eng.ss_jpt,
            "rtx_english_bench_jpt": eng.bench_jpt,
            "l40s_n": len(l),
            "l40s_incomplete": int((l.completed != (1800 if bs == 512 else EXPECTED_REQUESTS)).sum()),
            "l40s_max_over_min": l.jpt.max() / l.jpt.min(),
        })
    return rtx, pd.DataFrame(rows)


def md_table(headers: list[str], rows: list[list]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" if i == 0 else "---:" for i in range(len(headers))) + " |",
    ]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)
