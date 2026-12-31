import ast
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.stats import rankdata

from energy_accounting.analysis import (
    DATA, ROOT, MAIN, MODELS, load_all, parse_energy, summarize, subsets, batch_tables
)


@pytest.fixture(scope="module")
def data():
    return load_all()


@pytest.fixture(scope="module")
def recorded():
    return json.loads((ROOT / "results" / "summary.json").read_text())


def raw(model):
    with (DATA / f"belebele_canonical_{model}.csv").open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def energy(value):
    # Independent of the analysis parser.
    value = value.strip()
    if value.startswith("{"):
        return sum(ast.literal_eval(value).values())
    return float(value)


def test_data_checksums():
    rows = (DATA / "SHA256SUMS").read_text().splitlines()
    assert len(rows) == 9
    for line in rows:
        digest, name = line.split()
        assert hashlib.sha256((DATA / name).read_bytes()).hexdigest() == digest


def test_energy_parser():
    assert parse_energy("{'0': 1.5, '1': 2.25}") == 3.75
    assert parse_energy("4.0") == 4.0
    with pytest.raises(ValueError):
        parse_energy("nan")


# Values printed in Table 1 of arXiv:2606.21869v3: extrapolated joules.
@pytest.mark.parametrize("language,published", [
    ("eng_Latn", 17588), ("zho_Hans", 36983), ("fra_Latn", 29420),
    ("rus_Cyrl", 43560), ("tir_Ethi", 2413328), ("shn_Mymr", 2948722),
    ("bod_Tibt", 3002867), ("pbt_Arab", 3146541),
])
def test_published_main_table(data, language, published):
    d = data[MAIN].set_index("language")
    assert abs(d.loc[language, "extrapolated_J"] - published) <= 0.5


EXPECTED = {
    # n, extrapolated MJ, measured MJ, Spearman, changed ranks
    "Qwen3-8B_0shot": (122, 27.119, 43.661, 0.9062, 113),
    "Qwen3-8B": (116, 50.324, 73.063, 0.8966, 102),
    "Qwen3-14B": (116, 89.299, 61.235, 0.8427, 110),
    "Llama-3.1-8B": (116, 48.915, 74.335, 0.9637, 107),
    "Llama-3.1-70B": (36, 50.881, 74.310, 0.8342, 30),
}


@pytest.mark.parametrize("model", MODELS)
def test_independent_reproduction(model, recorded):
    rows = raw(model)
    est = np.array([float(r["steady_energy_per_token_J"]) * float(r["total_output_tokens"]) for r in rows])
    measured = np.array([energy(r["whole_gpu_energy_J"]) for r in rows])
    re, rm = rankdata(-est), rankdata(-measured)
    rho = np.corrcoef(re, rm)[0, 1]
    n, se, sm, expected_rho, changed = EXPECTED[model]
    assert len(rows) == n
    assert est.sum() / 1e6 == pytest.approx(se, abs=0.0005)
    assert measured.sum() / 1e6 == pytest.approx(sm, abs=0.0005)
    assert rho == pytest.approx(expected_rho, abs=0.00005)
    assert int((re != rm).sum()) == changed
    s = recorded["models"][model]["all"]
    assert s["extrapolated_MJ"] == pytest.approx(est.sum() / 1e6)
    assert s["measured_MJ"] == pytest.approx(measured.sum() / 1e6)
    assert s["total_ranking"]["spearman"] == pytest.approx(rho)
    assert np.all(measured > 0)


@pytest.mark.parametrize("model", MODELS)
def test_regenerated_summary_matches_record(model, data, recorded):
    for name, subset in subsets(data[model]).items():
        assert json.loads(json.dumps(summarize(subset))) == recorded["models"][model][name]


@pytest.mark.parametrize("model", MODELS[1:])
def test_window_decomposition(model, data):
    d = data[model]
    assert (d.steady_energy_J >= 0).all()
    assert (d.steady_energy_J <= d.measured_J).all()
    np.testing.assert_allclose(d.steady_energy_J + d.outside_window_J, d.measured_J)
    valid = d.steady_J_per_token > 0
    np.testing.assert_allclose(
        d.loc[valid, "inferred_window_tokens"] * d.loc[valid, "steady_J_per_token"],
        d.loc[valid, "steady_energy_J"],
    )


def test_main_comparison(data):
    s = summarize(data[MAIN])
    ext = s["extremes"]
    assert ext["extrapolated_J"]["max_over_min"] == pytest.approx(178.902, abs=.001)
    assert ext["measured_J"]["max_over_min"] == pytest.approx(166.445, abs=.001)
    assert ext["steady_J_per_token"]["max_over_min"] == pytest.approx(8.306, abs=.001)
    assert (s["underestimated"], s["overestimated"], s["under_by_gt50pct"]) == (121, 1, 45)
    assert s["total_ranking"]["reversed_pairs"] == 844
    assert s["total_ranking"]["top10_overlap"] == 6


def test_timeouts_and_missing_windows(data):
    all_rows = pd.concat(data.values(), ignore_index=True)
    assert len(all_rows) == 506
    inc = all_rows[all_rows.incomplete]
    assert len(inc) == 6
    assert (all_rows.incomplete == all_rows.time_cap).all()
    assert not data[MAIN].incomplete.any()
    missing = all_rows[all_rows.no_window].set_index("language")
    assert set(missing.index) == {"bod_Tibt", "fuv_Latn"}
    assert set(missing.model) == {"Qwen3-14B"}
    assert missing.loc["fuv_Latn", "extrapolated_J"] == 0
    assert missing.loc["fuv_Latn", "measured_J"] == pytest.approx(5934740.549, abs=.01)
    tib = missing.loc["bod_Tibt"]
    assert tib.extrapolated_over_measured == pytest.approx(9.465, abs=.001)
    assert tib.measured_J_per_token == pytest.approx(2.90, abs=.005)
    reduced = summarize(subsets(data["Qwen3-14B"])["valid_window"])
    assert reduced["n"] == 114
    assert summarize(data["Qwen3-14B"])["sum_extrapolated_over_measured"] > 1
    assert reduced["sum_extrapolated_over_measured"] < 1


def test_saved_tables(data, recorded):
    saved = pd.read_csv(ROOT / "results" / "per_language.csv")
    for model, d in data.items():
        g = saved[saved.model == model].reset_index(drop=True)
        assert list(g.language) == list(d.language)
        for c in ("extrapolated_J", "measured_J", "rank_extrapolated", "rank_measured"):
            np.testing.assert_allclose(g[c], d[c], rtol=1e-8, atol=1e-8)
    flags = pd.read_csv(ROOT / "results" / "timeouts_and_missing_windows.csv")
    assert len(flags) == 6
    dist = pd.read_csv(ROOT / "results" / "ratio_distribution.csv", index_col="model")
    for model in MODELS:
        assert int(dist.loc[model].sum()) == len(data[model])
    assert recorded["combined"]["measured_MJ"] == pytest.approx(326.603, abs=.0005)


def test_batch_sweeps():
    rtx, summary = batch_tables()
    assert len(rtx) == 48
    assert set(rtx.max_num_seqs if "max_num_seqs" in rtx else rtx.bsz) == {16, 32, 64, 128, 256, 512}
    assert (summary.l40s_incomplete == [0, 0, 0, 0, 0, 1]).all()
    saved = pd.read_csv(ROOT / "results" / "batch_sweep_summary.csv")
    pd.testing.assert_frame_equal(summary, saved, check_dtype=False, rtol=1e-8, atol=1e-8)


def test_figures_exist():
    for name in ("extrapolated_vs_measured", "ratio_distribution", "window_fraction",
                 "main_rankings_and_english_ratios"):
        p = ROOT / "results" / f"{name}.png"
        assert p.read_bytes()[:8] == bytes([137, 80, 78, 71, 13, 10, 26, 10])
