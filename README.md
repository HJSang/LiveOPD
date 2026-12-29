<div align="center">

# LiveOPD: Advantage Freshness Governs Stability in Asynchronous On-Policy Distillation

**Hejian Sang**<sup>1,\*</sup> &nbsp;·&nbsp; **Yuanda Xu**<sup>2</sup> &nbsp;·&nbsp; **Zhengze Zhou**<sup>3</sup> &nbsp;·&nbsp; **Zhichen Zeng**<sup>1</sup>

<sup>1</sup>RadixArk &nbsp;&nbsp; <sup>2</sup>Princeton University &nbsp;&nbsp; <sup>3</sup>Cornell University

<sup>\*</sup>Corresponding author: `hejian.sang@radixark.ai`

[![Project Page](https://img.shields.io/badge/Project_Page-LiveOPD-1f7a6f?style=flat-square)](https://hjsang.github.io/LiveOPD/)
[![Paper PDF](https://img.shields.io/badge/Paper-arXiv_v2_PDF-2b6cb0?style=flat-square)](paper/liveopd-arxiv-v2.pdf)
[![License](https://img.shields.io/badge/License-Apache_2.0-5a6772?style=flat-square)](LICENSE)

</div>

> **Core takeaway:** In single-pass, one-token reverse-KL asynchronous on-policy distillation (OPD), **the advantage baseline — not the rollout KV cache — governs stability**. Keeping the student probability live inside the advantage ($\alpha \ge 1$) eliminates KL repulsion from the sampling policy, cuts off-policy drift **569×** on non-thinking math, avoids KV-rebuild crashes and truncation bloat, and unlocks **2.12×–2.25× speedups on 7k math** and **6.06×–6.31× speedups on 64k multi-turn agents** (`8×H200`).

---

## Default Minimal LiveOPD Recipe

$$\mathcal{L}(\theta) = -\frac{1}{|I(\mathcal{B})|}\sum_{i\in I(\mathcal{B})}\mathrm{sg}\!\left[\min\!\left(\frac{p_i}{q_i},\,2\right)\cdot\bigl(\log t_i - \alpha\log p_i - (1-\alpha)\log q_i\bigr)\right]\log p_\theta(y_i\mid x_i)$$

| Setting | Default |
| --- | --- |
| **Advantage baseline** | $\alpha = 1.25$ (math, $\mathrm{LR}=10^{-6}$, shifting toward $\alpha=2.0$ at $10^{-5}$); $\alpha = 1.0$ (64k agents) |
| **Importance weight** | Truncated IS: $w = \min(p/q, 2)$ (no PPO clip, not $w=1$) |
| **Rollout KV cache** | Retain (`in_place`); no KV rebuild required |
| **Score centering** | Off (regime-dependent at $\alpha=0$) |
| **Teacher feedback** | 1 scalar $\log t(y)$ per sampled token |
| **Sync gap & pass** | $U = 4\text{--}16$, fused single forward/backward pass, constant $\mathrm{LR}=10^{-6}$ |

---

## Headline Results (`8×H200` timings; 70 math runs + 64k TB2.1)

| Suite | Baseline ($\alpha=0$, Retain) | Rebuild KV ($\alpha=0$) | Sync ($\alpha=1, U=1$) | **LiveOPD (Retain KV)** | Speedup (`8×H200`) |
| --- | :---: | :---: | :---: | :---: | :---: |
| **Pair 1: Non-thinking math** (`4B→1.7B`) | 63.3% (141 caps) | 67.8% (**283 caps**) | 66.7% (15 caps) | **67.0%** (18 caps, $\alpha=1.25$) | **2.12×–2.25×** |
| **Pair 2: Thinking math** (`1.5B→1.5B`) | 55.6% (43 caps) | 55.4% (77 caps) | 58.3% (10 caps) | **58.1%** (13 caps, $\alpha=1.25$) | — *(acc-only)* |
| **Pillar 3: 64k agents** (`27B→9B`, TB2.1) | **5.5%** ($U=16$, unc.) | — | 25.9% (573.9 s) | **25.7%** ($U=4$, 91.0 s) / **25.0%** ($U=16$, 94.7 s) | **6.06×–6.31×** |

Complete per-run CSVs, benchmark splits, drift quantiles, and `8×H200` breakdowns live in [`results/`](results/) and [`paper/liveopd-arxiv-v2.pdf`](paper/liveopd-arxiv-v2.pdf).

---

## Quick Start

### 1. Run standalone LiveOPD equation & proof tests (pure Python, no GPU)
```bash
python3 -m unittest tests/fast/test_liveopd_advantage.py -v
```
Tests Eq. (1) and Eq. (3) exact KL-repulsion decomposition, Proposition 1 agreement uniqueness (including the two-token `+0.264` counterexample), Proposition 2 Lyapunov descent, the TIS vs. $w=1$ centering residual, and input validation. Eq. (2) PyTorch loss tests (`liveopd_token_loss_torch`) run automatically when `torch` is installed.

### 2. Inspect / run the Miles-based score-centering & OPD tests (PyTorch environment)
```bash
python -m pytest \
  tests/fast/backends/training_utils/test_score_centering.py \
  tests/fast/backends/training_utils/test_score_centering_pipeline.py \
  tests/fast/backends/training_utils/loss/test_opd.py
```

### 3. Example launchers
- **Math drift & async OPD (legacy $\alpha \in \{0, 1\}$ baselines):** [`examples/on_policy_distillation/sc_async/`](examples/on_policy_distillation/sc_async/) (`run_math_drift.py` uses `--run-root`; `run_sc_async.py`, `hooks.py`)
- **64k multi-turn Terminal-Bench 2.1 (`tmax-4k`):** [`examples/experimental/tmax_score_centering/`](examples/experimental/tmax_score_centering/) (`run_tmax_opd.py`, `opd_hooks.py`)
- **Core loss & fused OPD hooks:** [`miles/backends/training_utils/loss/hub/opd.py`](miles/backends/training_utils/loss/hub/opd.py) and [`miles/backends/training_utils/loss/hub/score_centering_loss.py`](miles/backends/training_utils/loss/hub/score_centering_loss.py)

Set environment variables (`E2B_API_URL`, `E2B_SANDBOX_URL`, `E2B_API_KEY_FILE`, `WANDB_API_KEY`, etc.) and pass `--model-dir`, `--data-dir`, and `--run-root` / `--output-dir` explicitly when running on your cluster.

---

## Repository Layout

```text
LiveOPD/
├── liveopd/                 # Standalone reference impl (Eq. 1–3, Props. 1–2, residual r_v)
├── miles/                   # Clean Miles training/rollout runtime (fused OPD, score centering, TIS)
├── examples/                # Math drift (sc_async) and 64k TB2.1 (tmax_score_centering) launchers
├── tests/                   # Pure-Python LiveOPD tests + Miles score-centering/OPD test suites
├── results/                 # 70-run math CSVs, drift/perf JSON, TB2.1 TSV
├── paper/                   # arXiv v2 PDF (27 pp.) + 14 active LaTeX source files
├── docs/                    # Interactive GitHub Pages project website
├── PROVENANCE.md            # Export lineage, exclusions, and sanitization notes
└── LICENSE                  # Apache-2.0 (preserving upstream Miles notices)
```

See [`PROVENANCE.md`](PROVENANCE.md) for exact lineage and what is included vs. excluded relative to upstream [Miles](https://github.com/radixark/miles).

---

## Citation

```bibtex
@misc{sang2026liveopd,
  title        = {LiveOPD: Advantage Freshness Governs Stability in Asynchronous On-Policy Distillation},
  author       = {Sang, Hejian and Xu, Yuanda and Zhou, Zhengze and Zeng, Zhichen},
  year         = {2026},
  howpublished = {arXiv preprint},
  url          = {https://hjsang.github.io/LiveOPD/}
}
```

## License

Released under the [Apache License 2.0](LICENSE). Upstream Miles copyright notices are retained in [`NOTICE`](NOTICE).
