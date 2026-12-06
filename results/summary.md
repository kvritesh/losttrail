| Experiment | Strategy | Found | Detection AUC | Mean time if found (min) | Distance (km) |
|---|---|---|---|---|---|
| A | Bayesian agent | 39.7% | 0.249 | 179 | 41.0 |
| A | Expanding square | 28.3% | 0.157 | 213 | 37.4 |
| A | Lawnmower sweep | 11.7% | 0.074 | 175 | 34.0 |
| B | Bayesian agent | 34.0% | 0.192 | 209 | 43.6 |
| B | Expanding square | 19.7% | 0.110 | 212 | 39.2 |
| B | Lawnmower sweep | 9.3% | 0.066 | 138 | 34.2 |

| Experiment | Bayesian vs | Success diff (95 % CI) | AUC diff (95 % CI) | McNemar p | Wilcoxon p |
|---|---|---|---|---|---|
| A | Expanding square | +11.3% (+6.7%, +16.0%) | +0.091 (+0.059, +0.124) | 8.2e-06 | 5.4e-08 |
| A | Lawnmower sweep | +28.0% (+22.0%, +34.0%) | +0.175 (+0.137, +0.214) | 2e-17 | 4.8e-15 |
| B | Expanding square | +14.3% (+9.3%, +19.0%) | +0.082 (+0.053, +0.112) | 1.8e-08 | 1.1e-07 |
| B | Lawnmower sweep | +24.7% (+19.0%, +30.7%) | +0.126 (+0.088, +0.164) | 1.3e-14 | 3.7e-09 |

| Ablation variant | Found | AUC | Drop vs full (95 % CI) | McNemar p |
|---|---|---|---|---|
| Full agent | 39.7% | 0.249 | — | — |
| No travel cost (greedy max P·pd) | 28.7% | 0.174 | +11.0% (+7.0%, +15.3%) | 1.1e-06 |
| Naive detection (assume pd = 1) | 39.3% | 0.231 | +0.3% (-4.3%, +5.0%) | 1 |
| Distance-only prior | 39.3% | 0.256 | +0.3% (-2.7%, +3.3%) | 1 |
| Shortlist by P·pd only | 35.3% | 0.214 | +4.3% (+0.7%, +8.0%) | 0.029 |
| Exclusive coordination | 39.0% | 0.251 | +0.7% (-1.7%, +3.0%) | 0.77 |

| Factor | Level | Bayesian | Expanding square | Lawnmower |
|---|---|---|---|---|
| Time budget (hours) | 4 | 23% | 18% | 7% |
| Time budget (hours) | 8 | 36% | 23% | 10% |
| Time budget (hours) | 12 | 47% | 34% | 11% |
| Model mismatch level | 0 | 36% | 23% | 10% |
| Model mismatch level | 0.3 | 33% | 22% | 10% |
| Model mismatch level | 0.6 | 27% | 17% | 9% |
| Number of search teams | 1 | 20% | 17% | 0% |
| Number of search teams | 2 | 29% | 21% | 6% |
| Number of search teams | 3 | 36% | 23% | 10% |
| Number of search teams | 4 | 48% | 26% | 11% |

| Historical-prior variant (mismatch +30 %) | Found | AUC | Gain vs model only (95 % CI) | weight w |
|---|---|---|---|---|
| Model only | 34.0% | 0.192 | — | 0 |
| 10 relevant records | 32.3% | 0.194 | -1.7% (-4.3%, +1.0%) | 0.17 |
| 50 relevant records | 33.0% | 0.200 | -1.0% (-4.0%, +2.0%) | 0.36 |
| 200 relevant records | 30.3% | 0.181 | -3.7% (-6.7%, -1.0%) | 0.45 |
| 50 records, wrong population | 31.7% | 0.188 | -2.3% (-6.0%, +1.3%) | 0.36 |
