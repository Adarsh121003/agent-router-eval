# Results on the test set (1,000 requests: 800 in-scope, 200 out-of-scope)

| Router | Accuracy, all (95% CI) | Accuracy, in-scope | Macro-F1 (agents) | `none` recall | `none` precision | Invalid outputs | p50 ms | p95 ms | LLM calls / 1,000 |
|---|---|---|---|---|---|---|---|---|---|
| R1 keywords | 82.2% (79.9%-84.4%) | 79.2% | 0.831 | 94.0% | 70.9% | 0 | 0.0 | 0.1 | 0 |
| R2 LLM zero-shot | 86.4% (84.2%-88.6%) | 84.5% | 0.858 | 94.0% | 88.7% | 0 | 1371.1 | 2095.2 | 1000 |
| R3 LLM few-shot | 85.2% (82.9%-87.3%) | 81.9% | 0.838 | 98.5% | 83.8% | 0 | 1372.2 | 1986.0 | 1000 |
| R4 embedding centroid | 84.3% (82.1%-86.5%) | 81.2% | 0.818 | 96.5% | 93.7% | 0 | 35.8 | 54.9 | 0 |
| R5 logreg (10/intent) | 84.7% (82.5%-87.0%) | 87.5% | 0.900 | 73.5% | 77.0% | 0 | 36.3 | 53.4 | 0 |
| R5 logreg (50/intent) | 87.8% (85.9%-89.9%) | 93.2% | 0.951 | 66.0% | 81.0% | 0 | 36.1 | 57.9 | 0 |
| R5 logreg (all) | 89.7% (87.7%-91.7%) | 92.1% | 0.952 | 80.0% | 75.5% | 0 | 36.1 | 57.9 | 0 |
| R6 cascade (R5 -> R3) | 92.2% (90.6%-93.7%) | 94.9% | 0.955 | 81.5% | 94.2% | 0 | 38.3 | 1393.2 | 222 |
| R7 gate + cascade | 94.6% (93.2%-95.9%) | 94.9% | 0.955 | 93.5% | 94.9% | 0 | 36.5 | 1131.6 | 75 |

Exact McNemar tests (Holm-corrected):

- R2 LLM zero-shot vs R5 logreg (all): only first right 69, only second right 102, p = 0.014, Holm p = 0.014
- R3 LLM few-shot vs R5 logreg (all): only first right 67, only second right 112, p = 0.00095, Holm p = 0.0019
- R6 cascade (R5 -> R3) vs R5 logreg (all): only first right 29, only second right 4, p = 1.1e-05, Holm p = 3.3e-05
- R7 gate + cascade vs R6 cascade (R5 -> R3): only first right 24, only second right 0, p = 1.2e-07, Holm p = 4.8e-07
