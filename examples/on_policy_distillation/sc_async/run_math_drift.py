"""Drift robustness of OPD estimators on single-turn math (paper appendix setup), Qwen3-8B -> Qwen3-1.7B.

DAPO-Math-17k, one epoch (136 updates x 128 prompts, one sample each), non-thinking template, temperature 1.0,
top-p 1.0, top-k -1, 30k responses, lr 1e-6, fully async with weight sync every update, AIME24 avg@32 at
updates 68 and 136. 2 trainer GPUs (TP2 + SP), 4 rollout engines; the teacher runs outside Ray on GPU 7.

Every arm shares this setup and differs only in its loss. The drift level is set per run:
    --noise-std s       rollout engines get theta + delta, delta ~ N(0, s^2) fixed per tensor (MILES_ROLLOUT_WEIGHT_NOISE_STD)
    --rollout-quant kv8     rollout engines keep bf16 weights with an FP8 KV cache
    --rollout-quant w8kv8   rollout engines load an FP8 checkpoint and an FP8 KV cache
                            (fails in the current sglang build for dense Qwen3 block-FP8, official checkpoint too)

usage:
    python examples/on_policy_distillation/sc_async/run_math_drift.py --arm sc_opd --noise-std 0.02 --run-id ...
"""

from dataclasses import dataclass

import os
import typer

from miles.utils.external_utils import command_utils

HOOKS = "examples.on_policy_distillation.sc_async.hooks"
_SC = "--loss-type score_centering --rollout-top-logprobs-num 128 --disable-grpo-std-normalization "
# arm -> (loss args, centering disabled)
ARMS = {
    "sc_opd": (_SC + "--score-centering-is tis ", False),  # LiveOPD: TIS + score centering
    "sc_opd_gate": (_SC + "--score-centering-is tis ", False),  # LiveOPD with the drift gate (MILES_SC_DRIFT_GATE)
    "sc_uncentered": (_SC + "--score-centering-is tis ", True),  # TIS, centering term logged but not applied
    "sc_none_is": (_SC + "--score-centering-is none ", False),  # score centering alone, no importance sampling
    "async_opd_style": (_SC + "--score-centering-is mis --score-centering-mis-low 1e-30 --score-centering-mis-high 1e30 ", True),
    # OPD advantage from the sampler: A = log t - log q (rollout log-probs) instead of the trainer's log p
    "sc_opd_qadv": (_SC + "--score-centering-is tis --use-rollout-logprobs ", False),
    "sc_uncentered_qadv": (_SC + "--score-centering-is tis --use-rollout-logprobs ", True),
    "sc_none_unc": (_SC + "--score-centering-is none ", True),  # unit weights, no centering
    "sc_opd_randgate": (_SC + "--score-centering-is tis ", False),  # centering kept on a random 88% of tokens
    "sc_opd_noeos": (_SC + "--score-centering-is tis ", False),  # centering dropped where the sampled token is <|im_end|>
    "sc_opd_randx": (_SC + "--score-centering-is tis ", False),  # centering dropped on a random 0.067% of tokens (rate of sampled <|im_end|>)
    "sc_uncentered_persample": (_SC + "--score-centering-is tis ", True),  # per-sample loss averaging
    # Async GRPO (DAPO answer reward, 16 prompts x 8 samples, unnormalized group baseline)
    "grpo_none": (_SC + "--score-centering-is none ", True),
    "grpo_none_sc": (_SC + "--score-centering-is none ", False),
    "grpo_tis": (_SC + "--score-centering-is tis ", True),
    "grpo_tis_sc": (_SC + "--score-centering-is tis ", False),
    "ppo_clip": ("--eps-clip 0.2 --eps-clip-high 0.28 --use-rollout-logprobs --disable-grpo-std-normalization ", False),
}


@dataclass
class ScriptArgs(command_utils.ExecuteTrainConfig):
    run_id: str = command_utils.create_run_id()
    arm: str = "sc_opd"
    noise_std: float = 0.0
    noise_relative: bool = False  # noise std is noise_std * rms(tensor) instead of absolute
    rollout_quant: str = ""
    seed: int = 1234
    model_dir: str = "./models"
    data_dir: str = "./data"
    run_root: str = "./runs"
    megatron_path: str = "/root/Megatron-LM"
    teacher_url: str = "http://127.0.0.1:30100/generate"
    num_rollout: int = 136
    rollout_batch_size: int = 128
    max_response_len: int = 30720
    eval_interval: int = 68
    eval_samples: int = 32
    learning_rate: float = 1e-6
    update_weights_interval: int = 1  # staleness knob: rollouts use weights up to this many updates old
    trainer_gpus: int = 2
    rollout_engines: int = 4


def execute(args: ScriptArgs):
    # <arm>_diag: same arm, 68 steps, Megatron + HF checkpoints every 34 steps and every rollout saved (collapse diagnosis)
    # <arm>_diag4: 40 steps with checkpoints every 4 steps (EOS-margin replay through the first stale window)
    save_interval = 4 if args.arm.endswith("_diag4") else 34
    diag = args.arm.endswith(("_diag", "_diag4"))
    if diag:
        args.arm, args.num_rollout = args.arm.rsplit("_", 1)[0], 40 if save_interval == 4 else 68
    if args.arm not in ARMS:
        raise ValueError(f"Unknown arm: {args.arm}")
    if args.rollout_quant not in ("", "kv8", "w8kv8"):
        raise ValueError(f"Unknown rollout quant: {args.rollout_quant}")
    if args.rollout_quant == "w8kv8" and args.noise_std:
        raise ValueError("Weight noise on a quantized rollout would perturb its FP8 scales")
    loss_args, uncentered = ARMS[args.arm]
    sampling = "--rollout-temperature 1.0 --rollout-top-p 1.0 --rollout-top-k -1 "
    ckpt_args = (
        f"--hf-checkpoint {args.model_dir}/Qwen3-1.7B{'-FP8' if args.rollout_quant == 'w8kv8' else ''} "
        f"--ref-load {args.model_dir}/Qwen3-1.7B_torch_dist --seed {args.seed} "
    )
    rollout_args = (
        f"--prompt-data {args.data_dir}/dapo-math-17k/dapo-math-17k.jsonl --input-key prompt --label-key label "
        "--apply-chat-template --apply-chat-template-kwargs '{\"enable_thinking\":false}' --rollout-shuffle "
        f"--num-rollout {args.num_rollout} --rollout-batch-size {args.rollout_batch_size} "
        f"--n-samples-per-prompt 1 --global-batch-size {args.rollout_batch_size} "
        f"--rollout-max-response-len {args.max_response_len} {sampling}"
        f"--fully-async --update-weights-interval {args.update_weights_interval} --async-max-concurrent-samples 256 "
    )
    grpo = args.arm.startswith("grpo_")
    opd_args = (
        "--use-opd --opd-type sglang --opd-kl-coef 1 "
        f"--rm-url {args.teacher_url} --custom-rm-path {HOOKS}.reward_func "
        "--custom-reward-post-process-path miles.rollout.on_policy_distillation.post_process_rewards "
    )
    if grpo:  # answer reward only; no teacher
        opd_args = f"--custom-rm-path {HOOKS}.grade_func "
        rollout_args = rollout_args.replace(
            f"--rollout-batch-size {args.rollout_batch_size} --n-samples-per-prompt 1",
            f"--rollout-batch-size {args.rollout_batch_size // 8} --n-samples-per-prompt 8",
        )
        assert "--n-samples-per-prompt 8" in rollout_args
    algo_args = "--advantage-estimator grpo --entropy-coef 0 --kl-loss-coef 0 --calculate-per-token-loss " + loss_args
    if args.arm.endswith("_persample"):
        algo_args = algo_args.replace("--calculate-per-token-loss ", "")
    optimizer_args = (
        f"--optimizer adam --lr {args.learning_rate} --lr-decay-style constant --weight-decay 0 "
        "--adam-beta1 0.9 --adam-beta2 0.999 --clip-grad 1.0 "
    )
    perf_args = (
        "--tensor-model-parallel-size 2 --sequence-parallel --pipeline-model-parallel-size 1 "
        "--context-parallel-size 1 --use-dynamic-batch-size --max-tokens-per-gpu 32768 --log-probs-backend fused "
    )
    sglang_args = (
        "--rollout-num-gpus-per-engine 1 --sglang-mem-fraction-static 0.8 "
        f"--sglang-context-length {args.max_response_len + 2048} --router miles "
        + ("--sglang-kv-cache-dtype fp8_e4m3 " if args.rollout_quant else "")
    )
    eval_config_text = f"""
eval:
  defaults:
    n_samples_per_eval_prompt: {args.eval_samples}
    temperature: 1.0
    top_p: 1.0
    top_k: -1
    max_response_len: {args.max_response_len}
  datasets:
    - name: aime24
      path: {args.data_dir}/aime-2024/aime-2024.jsonl
      input_key: prompt
      label_key: label
      metadata_overrides:
        aime_eval: true
""".strip()
    run_dir = f"{args.run_root}/{args.run_id}"
    save_args = (
        f"--save {run_dir}/checkpoints --save-hf {run_dir}/hf_checkpoints/step_{{rollout_id}} --save-interval {save_interval} "
        f"--save-debug-rollout-data {run_dir}/rollouts/{{rollout_id}}.pt "
        if diag
        else ""
    )
    eval_args = f"--eval-interval {args.eval_interval} --eval-config {command_utils.encode_pseudo_file(eval_config_text)} "
    num_gpus = args.trainer_gpus + args.rollout_engines
    misc_args = (
        "--attention-dropout 0.0 --hidden-dropout 0.0 "
        "--accumulate-allreduce-grads-in-fp32 --attention-softmax-in-fp32 "
        f"--actor-num-nodes 1 --actor-num-gpus-per-node {args.trainer_gpus} "
        f"--num-gpus-per-node {num_gpus} --rollout-num-gpus {args.rollout_engines} "
    )
    if _wandb_key_valid():
        misc_args += command_utils.get_default_wandb_args(__file__, run_id=args.run_id)
    env = {"TRITON_CACHE_DIR": f"/tmp/triton-cache-{args.run_id}"}
    if uncentered:
        env["MILES_SC_DISABLE_CENTERING"] = "1"
    if args.arm.endswith("_qadv"):
        env["MILES_ALLOW_SC_OPD_ABLATION"] = "1"  # score centering refuses a sampler-based OPD advantage otherwise
    if args.arm == "sc_opd_randx":
        env["MILES_SC_RANDOM_GATE"] = "0.99933"  # rate-matched control for sc_opd_noeos
    if args.arm == "sc_opd_randgate":
        env["MILES_SC_RANDOM_GATE"] = "0.88"  # keep fraction of the drift-gated run at u34+lr1e-5
    if args.arm == "sc_opd_noeos":
        env["MILES_SC_NO_CENTER_TOKEN"] = "151645"  # Qwen3 <|im_end|>
    if args.arm == "sc_opd_gate":
        env["MILES_SC_DRIFT_GATE"] = "1"
    if os.environ.get("MILES_SC_INSTRUMENT") == "1":
        env["MILES_SC_INSTRUMENT"] = "1"  # Abar, clipped-mass and update-norm diagnostics (estimator.py)
    if args.noise_std:
        env["MILES_ROLLOUT_WEIGHT_NOISE_STD"] = str(args.noise_std)
        if args.noise_relative:
            env["MILES_ROLLOUT_WEIGHT_NOISE_RELATIVE"] = "1"
    args.create_backend().execute_train(
        train_args=(
            f"{ckpt_args} {rollout_args} {opd_args} {algo_args} {optimizer_args} {perf_args} "
            f"{sglang_args} {eval_args} {save_args}{misc_args}"
        ),
        num_gpus_per_node=num_gpus,
        megatron_model_type="qwen3-1.7B",
        train_script="train_async.py",
        extra_env_vars=env,
        megatron_path=args.megatron_path,
    )



def _wandb_key_valid() -> bool:
    """False when the configured W&B key is rejected; the run then logs metrics only to its log file."""
    import wandb

    try:
        return bool(wandb.Api(timeout=30).viewer)
    except Exception:
        print("W&B key rejected; running without W&B")
        return False

@command_utils.dataclass_cli
def main(args: ScriptArgs):
    execute(args)


if __name__ == "__main__":
    typer.run(main)
