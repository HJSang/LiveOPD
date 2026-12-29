# LiveOPD Experiment Results

Sanitized summary tables and per-checkpoint evaluation logs backing the 70-run math study (`65` runs at `LR=1e-6` + `5` higher-LR controls) and the 64k multi-turn Terminal-Bench 2.1 (`tmax-4k`) suite in [`../paper/liveopd-arxiv-v2.pdf`](../paper/liveopd-arxiv-v2.pdf).

## Files
- `n2_curve.csv`, `b300_curve.csv`, `gb3_curve.csv` — Pair 1 (`Qwen3-4B-RL-Math -> Qwen3-1.7B`, `dapo-math-17k`, 279 steps). All timing/speedup numbers come exclusively from `n2` (`8xH200`).
- `gb2_curve.csv`, `srn_curve.csv`, `5090_curve.csv` — Pair 2 (`JustRL-1.5B -> R1-Distill-Qwen-1.5B`, untied, `dapo-math-17k`, 279 steps). Accuracy-only; do not compare `5090` drift magnitudes against `gb2`/`srn`.
- `drift_and_n2_perf.json` — Post-step-50 drift quantiles (`N=229`, steps 50–278) and `8xH200` (`n2`) step/wait/train timing breakdowns.
- `results_tb21_tmax4k.tsv` — Audited Terminal-Bench 2.1 (`89 tasks x 8 = 712 trials`) `tmax-4k sub4k` summary rows across `N1/N2/N3` (`8xH200`).
