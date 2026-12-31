# Steady-State Energy Accounting for Multilingual LLM Inference

Reproducible comparison of steady-state extrapolated energy and measured whole-run GPU energy, using the published data of [The Language–Energy Divide: Measuring Energy Costs of Multilingual LLM Inference](https://arxiv.org/abs/2606.21869v3). This is an offline reanalysis; no new GPU measurements were run.

## Main result

The paper describes per-response energy as "the end-to-end energy a user pays per query" (Figure 3). Its Table 1 and Table 5 values are reproduced exactly by multiplying the steady-state energy per output token by the total number of output tokens. The same published CSVs also contain the GPU energy measured over each entire benchmark run.

| Experiment | n | Extrapolated (MJ) | Measured (MJ) | Sum ratio | Median language ratio | Min | P10 | P90 | Max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3-8B (main, zero-shot) | 122 | 27.119 | 43.661 | 0.621 | 0.855 | 0.154 | 0.242 | 0.931 | 1.012 |
| Qwen3-8B (secondary) | 116 | 50.324 | 73.063 | 0.689 | 0.856 | 0.026 | 0.236 | 0.954 | 0.991 |
| Qwen3-14B (secondary) | 116 | 89.299 | 61.235 | 1.458 | 0.879 | 0.000 | 0.224 | 0.971 | 9.465 |
| Llama-3.1-8B (secondary) | 116 | 48.915 | 74.335 | 0.658 | 0.350 | 0.182 | 0.235 | 0.902 | 1.075 |
| Llama-3.1-70B (secondary) | 36 | 50.881 | 74.310 | 0.685 | 0.793 | 0.197 | 0.250 | 0.924 | 0.979 |

| Experiment | Under | Over | Under >10% | Under >20% | Under >50% | Over >10% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3-8B (main, zero-shot) | 121 | 1 | 83 | 53 | 45 | 0 |
| Qwen3-8B (secondary) | 116 | 0 | 68 | 51 | 43 | 0 |
| Qwen3-14B (secondary) | 112 | 4 | 67 | 39 | 31 | 1 |
| Llama-3.1-8B (secondary) | 114 | 2 | 103 | 86 | 69 | 0 |
| Llama-3.1-70B (secondary) | 36 | 0 | 24 | 18 | 12 | 0 |

Ratios are extrapolated / measured. Across the 122 languages of the main Qwen3-8B experiment, extrapolation gives **27.119 MJ**, compared with **43.661 MJ** measured: **37.9% less**. All 122 main runs completed 900 requests. For 45 of the 122 languages, the extrapolated value is less than half of the measured one.

![Extrapolated versus measured energy](results/extrapolated_vs_measured.png)

The broad cross-language disparity remains: English is still the cheapest language and Southern Pashto the most expensive in the main experiment, with the gap changing from **178.90×** to **166.45×**. Individual languages and intermediate rankings change substantially, however:

- 113 of 122 languages change rank; 64 change by at least 10 places and 21 by at least 20 (maximum 44). Spearman's ρ = 0.906.
- Only 6 of the 10 highest-energy languages are shared between the two rankings. Maltese, Sindhi, Nigerian Fulfulde, and Zulu enter the measured top 10.
- Summed over the resource groups, the low-/high-resource energy ratio is 5.95× when extrapolated and 4.30× when measured.
- For the secondary Qwen3-8B experiment, French completes all 900 requests but has 77.9 kJ extrapolated and 2,960.8 kJ measured. It moves from rank 63 to rank 7. Its recorded duration is 10,542 s, of which only 125 s are in the steady-state window. The published data do not explain the cause.

![Main rankings and ratios](results/main_rankings_and_english_ratios.png)

## How the values are calculated

The [source repository at commit aea8e55](https://github.com/MichiganNLP/language-energy-divide/tree/aea8e554f6db03bfbacd5580da9d7c2ef120d4d8) contains aggregation and plotting code, but not the measurement driver. Its [aggregator](https://github.com/MichiganNLP/language-energy-divide/blob/aea8e554f6db03bfbacd5580da9d7c2ef120d4d8/analysis/aggregate_belebele_0shot.py#L254-L265) copies `steady_state_energy_per_token` into `steady_energy_per_token_J` and `entire_benchmark_measurement.gpu_energy` into `whole_gpu_energy_J`. The multiplication by total output tokens is verified numerically against the paper's tables.

The measurement implementation is traced through the [ML.ENERGY Benchmark](https://github.com/ml-energy/benchmark/tree/c1d6557fbf7c7c495749b0fcf649f71774eabde9), which the source repository identifies as the tool used to rerun measurements. The source repository does not pin a benchmark version; the commit analyzed here is the latest one on its main branch at the time of this analysis, dated 2026-05-09.

In that implementation ([measurement loop and results](https://github.com/ml-energy/benchmark/blob/c1d6557fbf7c7c495749b0fcf649f71774eabde9/mlenergy/benchmark/llm/benchmark.py#L863-L965)):

```text
steady J/token       = sum over GPUs of steady-window energy / max(tokens generated during the steady window, 1)
extrapolated energy  = steady J/token × total output tokens of the whole run
measured energy      = sum over GPUs of entire-benchmark energy
```

- **Measurement scope.** The entire-benchmark window starts immediately before requests are dispatched and ends after all requests finish. The vLLM server is already started and healthy before the benchmark begins, so model loading and server startup are outside both measurements.
- **Ramp-up, prefill, and ramp-down.** The [window tracker](https://github.com/ml-energy/benchmark/blob/c1d6557fbf7c7c495749b0fcf649f71774eabde9/mlenergy/benchmark/llm/benchmark.py#L208-L272) starts when B = `max_num_seqs` cumulative requests have returned their first output token. It ends when N − B − 1 requests have finished. For N = 900 and B = 256, the end is therefore at 643 finished requests. The tracker does not sample the actual running batch size. Later requests can still be prefilled inside the window, so neither phase is a pure prefill-only or decode-only interval.
- **Warm-up.** No separate LLM warm-up phase appears in this benchmark path. The initial ramp-up consists of the experiment's own requests, and their energy and tokens are included in whole-run accounting.
- **Idle energy.** Both metrics accumulate Zeus GPU energy across GPUs. The benchmark subtracts no idle baseline. Whole-run energy is consequently gross GPU energy, not necessarily dynamic energy above idle.
- **Why the totals differ.** The extrapolated value assigns the energy-per-token rate of the middle window to every output token. It equals measured energy only if the rate outside the window is the same. The two windows can also differ slightly because the per-token denominator counts streamed tokens, whereas final output totals and input totals include only successful requests. The direction is not fixed: seven of the 506 released runs have extrapolated energy above measured energy.
- **Batch size.** B controls both boundaries. The paper notes that the 900-request window collapses at B = 512, so the L40S sweep uses 1,800 requests for that batch size. Memory-constrained languages need not reach the configured concurrency; the paper itself describes reduced effective batch sizes.
- **Timeouts.** The benchmark client timeout is six hours ([line 70](https://github.com/ml-energy/benchmark/blob/c1d6557fbf7c7c495749b0fcf649f71774eabde9/mlenergy/benchmark/llm/benchmark.py#L70)). Every request, successful or failed, [signals completion in a finally block](https://github.com/ml-energy/benchmark/blob/c1d6557fbf7c7c495749b0fcf649f71774eabde9/mlenergy/benchmark/llm/benchmark.py#L430-L445). If the end threshold is reached before the start condition, reaching the end also releases the start event, producing a near-empty window.

## Timeout and missing-window cases

Six of 506 runs reached the six-hour limit and completed fewer than 900 requests. Four still recorded a steady-state window. Two Qwen3-14B runs recorded windows of only 0.008 s:

| Qwen3-14B language | Completed | Extrapolated | Measured |
| --- | ---: | ---: | ---: |
| Tibetan | 226/900 | 57,453.8 kJ | 6,070.4 kJ |
| Fulfulde | 202/900 | 0 kJ | 5,934.7 kJ |

The Tibetan value comes from one effective token in the published window (27.472 J divided by one token), multiplied by 2,091,358 output tokens. These two failures make the raw Qwen3-14B extrapolated sum higher than the measured sum. Excluding them, Qwen3-14B gives 31.845 MJ extrapolated versus 49.230 MJ measured.

The source code already recognizes some of these cases: the [cross-model figure](https://github.com/MichiganNLP/language-energy-divide/blob/aea8e554f6db03bfbacd5580da9d7c2ef120d4d8/analysis/fig_cross_model_canonical.py#L29-L42) filters to windows longer than one second and substitutes a whole-run value of 2.90 J/token for Tibetan on Qwen3-14B. The CSV itself retains the raw values. Here, "all" means the values as published, without silent correction. Sensitivity tables exclude missing windows and, separately, all incomplete runs. This analysis does not assume that the paper's reported figures used the two invalid Qwen3-14B values.

## Rankings

Rank 1 is the highest total energy. Ties would receive average ranks.

| Experiment | n | Spearman | Kendall τ | Changed rank | ≥10 places | ≥20 places | Max change | Reversed pairs | Top-10 overlap | Per-token Spearman |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3-8B (main, zero-shot) | 122 | 0.9062 | 0.7713 | 113 | 64 | 21 | 44 | 844/7381 | 6/10 | 0.6115 |
| Qwen3-8B (secondary) | 116 | 0.8966 | 0.7745 | 102 | 44 | 19 | 56 | 752/6670 | 9/10 | 0.5336 |
| Qwen3-14B (secondary) | 116 | 0.8427 | 0.7310 | 110 | 58 | 35 | 113 | 897/6670 | 7/10 | 0.4836 |
| Llama-3.1-8B (secondary) | 116 | 0.9637 | 0.8501 | 107 | 27 | 9 | 25 | 500/6670 | 8/10 | 0.4252 |
| Llama-3.1-70B (secondary) | 36 | 0.8342 | 0.6984 | 30 | 5 | 0 | 13 | 95/630 | 7/10 | 0.4574 |

The change in the ratio to English is `abs((E_l / E_en) / (M_l / M_en) - 1)`, with English itself excluded. A pair ratio is distorted by a factor of at least 2 when `(E_i / E_j) / (M_i / M_j)` or its reciprocal is at least 2; pairs involving a zero extrapolation are excluded from that statistic.

## Additional batch-size results

The RTX 6000 Pro Blackwell sweep reports fairly similar steady-state and whole-benchmark per-token values, but its per-token columns are rounded to two decimals. The L40S sweep stores only steady-state values, so it cannot support the same comparison. One of its 512-sequence runs, Southern Pashto, completed 1,587 of 1,800 requests.

![Ratio distribution](results/ratio_distribution.png)
![Window fraction](results/window_fraction.png)

## Interpretation and limitations

A steady-state rate is a legitimate measure of efficiency under sustained load, and the paper explains its choice: it avoids penalizing short runs for cold-start overhead. The discrepancy concerns extending that rate to **total energy** and **end-to-end energy per response**. Reporting measured whole-run totals alongside steady-state rates would preserve both interpretations.

- Whole-run measurements can include stalls or other overheads. The CSVs do not separate prefill, decoding, ramp-down, or idle energy, and none of those components is estimated here.
- Incomplete runs consumed energy for requests that did not complete. Their recorded totals are not the energy required to finish all 900 requests.
- The four non-main canonical files are labeled "secondary" here. Their input-token counts and values differ from the main zero-shot file. They are not necessarily the same runs used for the paper's cross-model Table 3.
- Resource labels come from the main file and are transferred to other files by language code.
- Qwen3-32B and Gemma 3 27B do not have canonical per-language CSVs with whole-run energy in the pinned repository.

## Files and reproduction

```bash
python -m venv .venv
. .venv/bin/activate
pip install -e '.[dev]'
python scripts/run_analysis.py
pytest -q
```

- `data/`: unchanged copies of all nine result CSVs from the pinned source commit, with `SHA256SUMS`.
- `src/energy_accounting/` and `scripts/run_analysis.py`: analysis and report generation.
- `results/tables.md`: all aggregate, ranking, sensitivity, resource-group, and batch-sweep tables.
- `results/per_language.csv`: calculated values and ranks for all 506 runs.
- `results/summary.json` and other `results/*.{csv,png}`: machine-readable summaries and figures.
- `tests/`: reconstruction of published table values, independent checksum and ranking checks, and regression tests.

## Sources and licensing

- Paper: *The Language–Energy Divide: Measuring Energy Costs of Multilingual LLM Inference*, [arXiv:2606.21869v3](https://arxiv.org/abs/2606.21869v3).
- Data: [`language-energy-divide`, commit `aea8e554f6db03bfbacd5580da9d7c2ef120d4d8`](https://github.com/MichiganNLP/language-energy-divide/tree/aea8e554f6db03bfbacd5580da9d7c2ef120d4d8). The source repository is Apache-2.0. Its companion [Hugging Face dataset](https://huggingface.co/datasets/MichiganNLP/language-energy-divide) lists CC-BY-SA-4.0. Derived data in `results/` retain attribution to these sources and are provided under CC-BY-SA-4.0.
- Measurement benchmark: [ML.ENERGY Benchmark, commit `c1d6557`](https://github.com/ml-energy/benchmark/tree/c1d6557fbf7c7c495749b0fcf649f71774eabde9).

Code in this repository is available under the [Apache License 2.0](LICENSE).
