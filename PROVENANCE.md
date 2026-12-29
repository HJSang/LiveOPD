# Source Provenance

This repository is a clean public research release of **LiveOPD** built on a snapshot of [Miles](https://github.com/radixark/miles), structured after the same standalone research-export pattern as [Delta-MOPD](https://github.com/HJSang/Delta-MOPD).

## Lineage & Contents
- **Base snapshot:** `miles` fork commit `1e281e9ff` (December 26, 2026), exported into a clean commit history with no internal workspace configs, `.claude`/`.agents` directories, CI workflows, or legacy paper drafts.
- **Included framework code:**
  - `miles/backends/training_utils/loss/hub/opd.py`: sampled-token OPD advantage hook.
  - `miles/backends/training_utils/loss/hub/score_centering/` and `score_centering_loss.py`: single-pass fused OPD (`MILES_FUSE_OPD_LOG_PROBS`), top-$K$ tail score centering, TIS/MIS importance weighting, and diagnostic logging (`sc_correction`, head masses, tail ratios).
  - `examples/on_policy_distillation/sc_async/`: math drift launchers (`run_math_drift.py`, `run_sc_async.py`, `hooks.py`).
  - `examples/experimental/tmax_score_centering/`: 64k multi-turn Terminal-Bench 2.1 (`tmax-4k`) launchers and hooks.
  - `tests/fast/backends/training_utils/test_score_centering*.py`: dense-oracle and distributed correctness tests.
- **Added in this public export:**
  - `liveopd/advantage.py` + `tests/fast/test_liveopd_advantage.py`: pure-Python (plus optional PyTorch) reference implementation and unit tests for Eqs. (1)–(3), Propositions 1–2, and the Appendix B.1 centering residual.
  - `paper/`: arXiv v2 PDF (`liveopd-arxiv-v2.pdf`, 2026-12-29, 27 pp.) and its 14 active LaTeX source files.
  - `results/`: per-checkpoint evaluation curve CSVs from all six cluster nodes (`n2`, `b300`, `gb3`, `gb2`, `srn`, `5090`), `drift_and_n2_perf.json`, and `results_tb21_tmax4k.tsv`.
  - `docs/`: GitHub Pages project website (`https://hjsang.github.io/LiveOPD/`).
- **Explicitly excluded:**
  - Internal workspace files (`.claude/`, `.agents/`, `AGENTS.md`, `REVIEW.md`), inherited CI workflows (`.github/`), legacy `paper/` drafts and queue files (`*.queue`, `*.mqueue`), personal credentials/key paths, internal Tailscale URLs, checkpoints, and raw rollout traces.
  - The continuous $\alpha\in[0,2]$ sweep patches used on transient GPU devboxes during the December 2026 70-run study are documented by the standalone reference `liveopd/advantage.py`, `paper/`, and `results/`, while `examples/on_policy_distillation/sc_async/` and `miles/` retain the `alpha in {0, 1}` baseline paths (`use_rollout_logprobs` on vs. off).

## Sanitization
Machine-specific defaults in the LiveOPD launchers (`run_tmax_opd.py`, `run_qwen3_5_9b.py`, `run_sc_async.py`, `run_math_drift.py`) were replaced with environment-variable lookups (`E2B_API_URL`, `E2B_SANDBOX_URL`, `E2B_API_KEY_FILE`, `WANDB_API_KEY_FILE`) and relative directory defaults (`./models`, `./data`, `./runs`). `megatron_path` keeps `/root/Megatron-LM` to match standard Miles container images.

## License
The upstream Miles Apache-2.0 `LICENSE` and `NOTICE` are preserved unchanged. This release does not grant additional rights over external models, datasets, SGLang, or benchmark verifiers beyond their respective licenses.
