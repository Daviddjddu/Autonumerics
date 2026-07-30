# Hard25 Execution-Only Ablation Aggregation

This sidecar uses frozen execution records only. No solver generation or experiment execution was repeated, no residual was recomputed, and residual validity is not an eligibility criterion.

## Stability Awareness

Execution-only paired problems: **25/25**.

| Metric | Baseline | No stability | Delta | W/T/L |
|---|---:|---:|---:|---:|
| Mean candidate completion | 0.6080 | 0.5520 | +0.0560 | 11/8/6 |
| Mean restart-penalized execution score | 0.5888 | 0.5440 | +0.0448 | 12/6/7 |
| Mean successful plans (of 5) | 2.9200 | 2.7600 | +0.1600 | 10/8/7 |

Intention-to-treat completion is **22/25** for baseline and **21/25** without stability.
Mean ITT condition wall time is **341.2 s** for baseline and **357.1 s** without stability. The condition timer excludes shared formulation and planner generation but includes condition-specific scoring, selection, code generation, execution, repair, and final selection.

### Both-Condition-Completed Sensitivity

Completed-condition pairs: **18/25**.

| Metric | Baseline | No stability | Delta | W/T/L |
|---|---:|---:|---:|---:|
| Mean candidate completion | 0.7889 | 0.6667 | +0.1222 | 7/8/3 |
| Mean restart-penalized execution score | 0.7689 | 0.6556 | +0.1133 | 8/6/4 |
| Mean successful plans (of 5) | 3.7778 | 3.3333 | +0.4444 | 6/8/4 |

Mean condition wall time on this completed subset is **277.4 s** for baseline and **332.5 s** without stability.

## Coarse-to-Fine Design B

| Metric | Hard25 |
|---|---:|
| Completed runtime pairs | 14/25 |
| Mean runtime delta (direct - coarse) | +94.88 s |
| Median runtime delta (direct - coarse) | +74.25 s |
| Runtime reduction vs direct dense | +68.02% |
| Faster/tie/slower | 11/0/3 |
| Coarse rejections | 16/69 |

Intention-to-treat branch completion is **19/25** for coarse-to-dense and **15/25** for direct dense.

Hard25 residual-quality pass counts are intentionally not reported. The `7/22` versus `8/22` quality safeguard must not be used.
