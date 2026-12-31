# Results

## Aggregate and per-language comparison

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

## Rankings and ratios

| Experiment | n | Spearman | Kendall τ | Changed rank | ≥10 places | ≥20 places | Max change | Reversed pairs | Top-10 overlap | Per-token Spearman |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3-8B (main, zero-shot) | 122 | 0.9062 | 0.7713 | 113 | 64 | 21 | 44 | 844/7381 | 6/10 | 0.6115 |
| Qwen3-8B (secondary) | 116 | 0.8966 | 0.7745 | 102 | 44 | 19 | 56 | 752/6670 | 9/10 | 0.5336 |
| Qwen3-14B (secondary) | 116 | 0.8427 | 0.7310 | 110 | 58 | 35 | 113 | 897/6670 | 7/10 | 0.4836 |
| Llama-3.1-8B (secondary) | 116 | 0.9637 | 0.8501 | 107 | 27 | 9 | 25 | 500/6670 | 8/10 | 0.4252 |
| Llama-3.1-70B (secondary) | 36 | 0.8342 | 0.6984 | 30 | 5 | 0 | 13 | 95/630 | 7/10 | 0.4574 |

| Experiment | Total extrapolated max/min | Total measured max/min | Per-token steady max/min | Per-token measured max/min |
| --- | ---: | ---: | ---: | ---: |
| Qwen3-8B (main, zero-shot) | pbt_Arab / eng_Latn: 178.90× | pbt_Arab / eng_Latn: 166.45× | bod_Tibt / zho_Hans: 8.31× | pbt_Arab / zho_Hans: 8.06× |
| Qwen3-8B (secondary) | bod_Tibt / eng_Latn: 380.54× | bod_Tibt / eng_Latn: 357.80× | bod_Tibt / eng_Latn: 6.86× | fra_Latn / zho_Hans: 91.72× |
| Qwen3-14B (secondary) | bod_Tibt / fuv_Latn: undefined× | shn_Mymr / eng_Latn: 235.07× | bod_Tibt / fuv_Latn: undefined× | fuv_Latn / zho_Hans: 9.57× |
| Llama-3.1-8B (secondary) | shn_Mymr / zho_Hans: 335.21× | shn_Mymr / zho_Hans: 288.27× | shn_Mymr / eng_Latn: 7.19× | est_Latn / eng_Latn: 7.07× |
| Llama-3.1-70B (secondary) | fuv_Latn / ars_Arab: 80.82× | fuv_Latn / ars_Arab: 70.90× | fuv_Latn / eng_Latn: 7.40× | ary_Arab / eng_Latn: 9.89× |

| Experiment | Median absolute change in ratio to English | Ratio to English changes >20% | >50% | Pair ratios distorted ≥2× | Pair ratios distorted ≥4× |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3-8B (main, zero-shot) | 8.6% | 50/121 | 44/121 | 3332/7381 | 650/7381 |
| Qwen3-8B (secondary) | 8.5% | 49/115 | 39/115 | 2944/6670 | 878/6670 |
| Qwen3-14B (secondary) | 9.6% | 38/115 | 32/115 | 2596/6555 | 970/6555 |
| Llama-3.1-8B (secondary) | 57.4% | 77/115 | 68/115 | 3035/6670 | 326/6670 |
| Llama-3.1-70B (secondary) | 11.7% | 14/35 | 12/35 | 274/630 | 36/630 |

## Sensitivity to incomplete runs and missing windows

| Experiment | Subset | n | Extrapolated (MJ) | Measured (MJ) | Sum ratio | Spearman | Max/min extrapolated | Max/min measured |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3-8B (main, zero-shot) | all | 122 | 27.119 | 43.661 | 0.621 | 0.9062 | 178.90 | 166.45 |
| Qwen3-8B (main, zero-shot) | valid_window | 122 | 27.119 | 43.661 | 0.621 | 0.9062 | 178.90 | 166.45 |
| Qwen3-8B (main, zero-shot) | complete_valid_window | 122 | 27.119 | 43.661 | 0.621 | 0.9062 | 178.90 | 166.45 |
| Qwen3-8B (secondary) | all | 116 | 50.324 | 73.063 | 0.689 | 0.8966 | 380.54 | 357.80 |
| Qwen3-8B (secondary) | valid_window | 116 | 50.324 | 73.063 | 0.689 | 0.8966 | 380.54 | 357.80 |
| Qwen3-8B (secondary) | complete_valid_window | 114 | 38.596 | 60.875 | 0.634 | 0.8911 | 256.47 | 241.96 |
| Qwen3-14B (secondary) | all | 116 | 89.299 | 61.235 | 1.458 | 0.8427 | undefined | 235.07 |
| Qwen3-14B (secondary) | valid_window | 114 | 31.845 | 49.230 | 0.647 | 0.8864 | 266.42 | 235.07 |
| Qwen3-14B (secondary) | complete_valid_window | 113 | 25.535 | 42.862 | 0.596 | 0.8834 | 167.20 | 141.30 |
| Llama-3.1-8B (secondary) | all | 116 | 48.915 | 74.335 | 0.658 | 0.9637 | 335.21 | 288.27 |
| Llama-3.1-8B (secondary) | valid_window | 116 | 48.915 | 74.335 | 0.658 | 0.9637 | 335.21 | 288.27 |
| Llama-3.1-8B (secondary) | complete_valid_window | 116 | 48.915 | 74.335 | 0.658 | 0.9637 | 335.21 | 288.27 |
| Llama-3.1-70B (secondary) | all | 36 | 50.881 | 74.310 | 0.685 | 0.8342 | 80.82 | 70.90 |
| Llama-3.1-70B (secondary) | valid_window | 36 | 50.881 | 74.310 | 0.685 | 0.8342 | 80.82 | 70.90 |
| Llama-3.1-70B (secondary) | complete_valid_window | 35 | 31.680 | 53.503 | 0.592 | 0.8196 | 28.71 | 28.58 |

| Experiment | Language | Completed | Duration (s) | Window (s) | Steady J/token | Measured J/token | Extrapolated (kJ) | Measured (kJ) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3-8B (secondary) | Tibetan (bod_Tibt) | 402 | 21600.7 | 9223.197 | 1.348 | 1.393 | 5960.2 | 6161.3 |
| Qwen3-8B (secondary) | Wolof (wol_Latn) | 716 | 21600.7 | 19291.832 | 1.282 | 1.340 | 5768.6 | 6026.4 |
| Qwen3-14B (secondary) | Tibetan (bod_Tibt) | 226 | 21600.7 | 0.008 | 27.472 | 2.903 | 57453.8 | 6070.4 |
| Qwen3-14B (secondary) | Fulfulde (fuv_Latn) | 202 | 21600.8 | 0.008 | 0.000 | 3.079 | 0.0 | 5934.7 |
| Qwen3-14B (secondary) | Shan (shn_Mymr) | 654 | 21600.8 | 14414.834 | 2.731 | 2.756 | 6310.5 | 6367.7 |
| Llama-3.1-70B (secondary) | Fulfulde (fuv_Latn) | 454 | 21601.3 | 9536.242 | 11.976 | 12.977 | 19200.7 | 20806.6 |

## Resource groups

| Experiment | Resource | n | Extrapolated (MJ) | Measured (MJ) | Sum ratio | Median language ratio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3-8B (main, zero-shot) | High | 56 | 3.903 | 8.239 | 0.474 | 0.893 |
| Qwen3-8B (main, zero-shot) | Low | 66 | 23.216 | 35.422 | 0.655 | 0.504 |
| Qwen3-8B (secondary) | High | 53 | 4.109 | 13.394 | 0.307 | 0.903 |
| Qwen3-8B (secondary) | Low | 63 | 46.215 | 59.669 | 0.775 | 0.802 |
| Qwen3-14B (secondary) | High | 53 | 4.408 | 8.288 | 0.532 | 0.874 |
| Qwen3-14B (secondary) | Low | 63 | 84.892 | 52.946 | 1.603 | 0.884 |
| Llama-3.1-8B (secondary) | High | 53 | 6.402 | 15.393 | 0.416 | 0.306 |
| Llama-3.1-8B (secondary) | Low | 63 | 42.513 | 58.941 | 0.721 | 0.372 |
| Llama-3.1-70B (secondary) | High | 19 | 8.926 | 14.700 | 0.607 | 0.909 |
| Llama-3.1-70B (secondary) | Low | 17 | 41.954 | 59.610 | 0.704 | 0.517 |

## Batch-size sweeps

| max_num_seqs | RTX 6000 n | RTX steady/whole per-token min | Median | Max | RTX Spearman | RTX median window fraction | L40S n | L40S incomplete |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 8 | 0.971 | 1.000 | 1.000 | 0.988 | 0.982 | 8 | 0 |
| 32 | 8 | 0.955 | 1.000 | 1.000 | 0.988 | 0.974 | 8 | 0 |
| 64 | 8 | 0.938 | 0.980 | 1.000 | 0.988 | 0.945 | 8 | 0 |
| 128 | 8 | 0.900 | 0.975 | 1.000 | 0.994 | 0.921 | 8 | 0 |
| 256 | 8 | 0.938 | 1.000 | 1.100 | 0.994 | 0.905 | 8 | 0 |
| 512 | 8 | 0.889 | 1.000 | 1.167 | 0.988 | 0.783 | 8 | 1 |
