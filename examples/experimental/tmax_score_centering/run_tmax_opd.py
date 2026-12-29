"""Fully-async TMax-4K OPD launcher (Qwen3.6-27B -> Qwen3.5-4B / 9B) on 8x H200.

Teacher runs outside Ray on GPU 7 (port 30100). GPUs 0-6 host Trainer + Rollout.
"""

import os
import re
import shlex
from dataclasses import dataclass, field
from typing import Literal

import typer

from miles.utils.external_utils import command_utils


ARMS = ("sc_opd", "ppo_clip", "tis_uncentered", "sync_opd",
        "sc_sampler", "sc_sampler_uncentered", "sc_per_sample", "sc_multi_step", "sc_none_is", "sc_uncentered", "sc_uncentered_none", "async_opd_style",
        "retract_train", "retract_train_nogate", "retract_train_adaptive")


@dataclass
class ScriptArgs(command_utils.ExecuteTrainConfig):
    run_id: str = field(default_factory=lambda: command_utils.create_run_id())
    seed: int = 0
    # A base arm from ARMS, optionally with _lr<value> and _n<rollouts> suffixes (see main).
    arm: str = "sc_opd"
    # Rollout-side mismatch for the robustness grid: "kv8" = FP8 KV cache, "w8kv8" = FP8 weights + FP8 KV cache.
    rollout_quant: str = ""
    model_dir: str = "./models"
    data_dir: str = "./data"
    output_dir: str = "./runs"
    megatron_path: str = "/root/Megatron-LM"
    model_name: str = "Qwen3.5-4B"
    megatron_model_type: str = "qwen3.5-4B"
    teacher_url: str = "http://127.0.0.1:30100/generate"
    trainer_gpus: int = 2
    rollout_gpus: int = 5
    tp_size: int = 1
    num_rollout: int = 4
    save_interval: int = 20
    rollout_batch_size: int = 4
    samples_per_prompt: int = 1
    max_concurrent_samples: int = 16
    update_weights_interval: int = 1
    pause_generation_mode: Literal["in_place", "retract"] = "in_place"
    max_steps: int = 16
    max_seq_len: int = 32768
    max_response_len: int = 16384
    max_tokens_per_gpu: int = 16384
    learning_rate: float = 1e-5
    lr_decay_style: str = "constant"
    min_lr: float = 0.0
    e2b_api_key_file: str = field(default_factory=lambda: os.environ.get("E2B_API_KEY_FILE", ""))
    e2b_api_url: str = field(default_factory=lambda: os.environ.get("E2B_API_URL", ""))
    e2b_sandbox_url: str = field(default_factory=lambda: os.environ.get("E2B_SANDBOX_URL", ""))
    wandb_project: str = "tmax-async-opd"
    wandb_team: str = ""
    use_wandb: bool = True
    extra_args: str = ""

    @property
    def run_dir(self) -> str:
        return f"{self.output_dir}/{self.run_id}"

    @property
    def total_gpus(self) -> int:
        return self.trainer_gpus + self.rollout_gpus

    @property
    def server_concurrency(self) -> int:
        return max(1, (self.max_concurrent_samples + self.rollout_gpus - 1) // self.rollout_gpus)


def execute(args: ScriptArgs):
    U = args.create_backend()
    checkpoint = (
        f"--hf-checkpoint {args.model_dir}/{args.model_name}{'-FP8' if args.rollout_quant == 'w8kv8' else ''} "
        f"--ref-load {args.model_dir}/{args.model_name}_torch_dist "
        f"--load {args.run_dir}/checkpoints --save {args.run_dir}/checkpoints --save-hf {args.run_dir}/hf_checkpoints/step_{{rollout_id}} "
        f"--save-interval {args.save_interval} "
    )

    is_async = args.arm != "sync_opd"
    async_flags = (
        f"--fully-async --update-weights-interval {args.update_weights_interval} "
        f"--async-max-concurrent-samples {args.max_concurrent_samples} "
        "--async-data-buffer-capacity-factor 2 "
        if is_async
        else ""
    )

    rollout = (
        f"{async_flags}"
        f"--prompt-data {args.data_dir}/train.jsonl --input-key prompt --metadata-key metadata "
        f"--num-rollout {args.num_rollout} --rollout-batch-size {args.rollout_batch_size} "
        f"--n-samples-per-prompt {args.samples_per_prompt} "
        f"--global-batch-size {(args.rollout_batch_size * args.samples_per_prompt) // (2 if args.arm == 'sc_multi_step' else 1)} "
        f"--rollout-max-response-len {args.max_response_len} --max-seq-len {args.max_seq_len} "
        "--rollout-temperature 1 --rollout-top-p 1 --rollout-top-k -1 "
        f"--pause-generation-mode {args.pause_generation_mode} "
        "--custom-generate-function-path miles.rollout.generate_hub.agentic_tool_call.generate "
        "--custom-agent-function-path examples.experimental.tmax_score_centering.opd_hooks.run "
        "--custom-rm-path examples.experimental.tmax_score_centering.opd_hooks.reward_func "
        "--custom-reward-post-process-path miles.rollout.on_policy_distillation.post_process_rewards "
        "--dynamic-sampling-filter-path miles.rollout.filter_hub.dynamic_sampling_filters.check_no_aborted "
        "--tito-model qwen35 --use-session-server v2 --session-server-workers 1 "
        "--rollout-shuffle "
        f"--save-debug-rollout-data {args.run_dir}/rollouts/{{rollout_id}}.pt "
        f"--save-debug-trajectory-data {args.run_dir}/trajectories/{{rollout_id}}.jsonl "
    )

    opd = f"--use-opd --opd-type sglang --opd-kl-coef 1 --rm-url {args.teacher_url} "

    if args.arm in ("sc_opd", "sc_uncentered", "sc_per_sample", "sc_multi_step", "retract_train", "retract_train_nogate", "retract_train_adaptive"):
        arm_loss = (
            "--loss-type score_centering --score-centering-is tis "
            "--rollout-top-logprobs-num 128 --disable-grpo-std-normalization "
        )
    elif args.arm in ("sc_sampler", "sc_sampler_uncentered"):
        arm_loss = (
            "--loss-type score_centering --score-centering-is tis "
            "--rollout-top-logprobs-num 128 --use-rollout-logprobs --disable-grpo-std-normalization "
        )
    elif args.arm == "sc_uncentered_none":
        arm_loss = (
            "--loss-type score_centering --score-centering-is none "
            "--rollout-top-logprobs-num 128 --disable-grpo-std-normalization "
        )
    elif args.arm == "async_opd_style":
        # AsyncOPD-style: learner-time log p_theta advantage, unclipped IS (MIS with unreachable bounds), no centering.
        arm_loss = (
            "--loss-type score_centering --score-centering-is mis "
            "--score-centering-mis-low 1e-30 --score-centering-mis-high 1e30 "
            "--rollout-top-logprobs-num 128 --disable-grpo-std-normalization "
        )
    elif args.arm == "sc_none_is":
        arm_loss = (
            "--loss-type score_centering --score-centering-is none "
            "--rollout-top-logprobs-num 128 --disable-grpo-std-normalization "
        )
    elif args.arm == "ppo_clip":
        arm_loss = "--eps-clip 0.2 --eps-clip-high 0.28 --use-rollout-logprobs --disable-grpo-std-normalization "
    elif args.arm == "tis_uncentered":
        arm_loss = "--use-tis --tis-clip 2.0 --disable-grpo-std-normalization "
    elif args.arm == "sync_opd":
        arm_loss = "--eps-clip 0.2 --eps-clip-high 0.28 --disable-grpo-std-normalization "
    else:
        raise ValueError(f"Unknown arm: {args.arm}")

    per_token_flag = "" if args.arm == "sc_per_sample" else "--calculate-per-token-loss "
    algorithm = (
        f"--advantage-estimator grpo {per_token_flag}"
        "--kl-coef 0 --kl-loss-coef 0 --entropy-coef 0 " + arm_loss
    )
    if args.seed:
        algorithm += f"--seed {args.seed} --rollout-seed {args.seed} "
    _rmode = os.environ.get("MILES_RECOMPUTE_MODE", "full")
    _recomp = (
        "--recompute-granularity selective "
        if _rmode == "selective"
        else (
            f"--recompute-granularity full --recompute-method block --recompute-num-layers {_rmode.split(':')[1]} "
            if _rmode.startswith("block:")
            else ("" if _rmode == "none" else "--recompute-granularity full --recompute-method uniform --recompute-num-layers 1 ")
        )
    )
    perf = (
        f"--tensor-model-parallel-size {args.tp_size} --pipeline-model-parallel-size 1 --context-parallel-size 1 "
        "--expert-model-parallel-size 1 --expert-tensor-parallel-size 1 "
        + _recomp
        + f"--use-dynamic-batch-size --max-tokens-per-gpu {args.max_tokens_per_gpu} "
        "--log-probs-chunk-size 256 --recompute-loss-function "
    )
    optimizer = (
        f"--optimizer adam --lr {args.learning_rate} --lr-decay-style {args.lr_decay_style} --min-lr {args.min_lr} "
        "--weight-decay 0 --clip-grad 1 --adam-beta1 0.9 --adam-beta2 0.98 "
    )
    sglang = (
        f"--rollout-num-gpus-per-engine 1 --sglang-mem-fraction-static {os.environ.get('MILES_SGLANG_MEM_FRAC', '0.7')} "
        f"--sglang-server-concurrency {args.server_concurrency} "
        "--sglang-reasoning-parser qwen3 --sglang-tool-call-parser qwen3_coder "
        f"--sglang-context-length {args.max_seq_len} "
        f"--sglang-max-running-requests {args.max_concurrent_samples} "
        + ("--sglang-kv-cache-dtype fp8_e4m3 " if args.rollout_quant else "")
    )
    wandb_key = _valid_wandb_key() if args.use_wandb else ""
    wandb_team_flag = f"--wandb-team {shlex.quote(args.wandb_team)} " if args.wandb_team else ""
    wandb_flags = (
        f"--use-wandb --wandb-project {shlex.quote(args.wandb_project)} {wandb_team_flag}"
        f"--wandb-group {shlex.quote(args.run_id)} --wandb-always-use-train-step "
        if (args.use_wandb and wandb_key)
        else ""
    )
    misc = (
        "--attention-dropout 0 --hidden-dropout 0 "
        "--accumulate-allreduce-grads-in-fp32 --attention-softmax-in-fp32 --attention-backend flash "
        f"--actor-num-nodes 1 --actor-num-gpus-per-node {args.trainer_gpus} "
        f"--num-gpus-per-node {args.total_gpus} --rollout-num-gpus {args.rollout_gpus} "
    )

    U.execute_train(
        train_args=" ".join([checkpoint, rollout, opd, algorithm, perf, optimizer, sglang, wandb_flags, misc, args.extra_args]),
        num_gpus_per_node=args.total_gpus,
        megatron_model_type=args.megatron_model_type,
        train_script="train_async.py" if is_async else "train.py",
        megatron_path=args.megatron_path,
        extra_env_vars={
            **({"MILES_OPD_ADV_MASK_THRESHOLD": os.environ["MILES_OPD_ADV_MASK_THRESHOLD"]} if os.environ.get("MILES_OPD_ADV_MASK_THRESHOLD") else {}),
            # System ablation: fused trainer log probs (also needs --skip-actor-forward-only in extra_args).
            **({"MILES_FUSE_OPD_LOG_PROBS": "1"} if os.environ.get("MILES_FUSE_OPD_LOG_PROBS") == "1" else {}),
            **({"MILES_OPD_TEACHER_PREFIX_CACHE": "1"} if os.environ.get("MILES_OPD_TEACHER_PREFIX_CACHE") == "1" else {}),
            **({"MILES_OPD_TOPK_TEACHER": os.environ["MILES_OPD_TOPK_TEACHER"]} if os.environ.get("MILES_OPD_TOPK_TEACHER", "0") not in ("", "0") else {}),
            "PYTHONPATH": f"{command_utils.repo_base_dir}:{command_utils.repo_base_dir}/examples/experimental/harbor:{args.megatron_path}",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "HARBOR_ENV_TYPE": "e2b",
            "HARBOR_TASKS_DIR": f"{args.data_dir}/tasks",
            "HARBOR_TRIALS_DIR": f"{args.run_dir}/trials",
            "AGENT_MODEL_NAME": args.model_name,
            "AGENT_TIMEOUT": "600",
            "AGENT_TRIAL_TIMEOUT": "900",
            "TMAX_MAX_STEPS": str(args.max_steps),
            "HARBOR_OVERRIDE_CPUS": "1",
            "HARBOR_OVERRIDE_MEMORY_MB": "2048",
            "HARBOR_VERIFIER_TIMEOUT_SEC": "300",
            "HARBOR_TIMEOUT_MULTIPLIER": "1",
            "E2B_API_KEY_FILE": args.e2b_api_key_file,
            "E2B_API_URL": args.e2b_api_url,
            "E2B_SANDBOX_URL": args.e2b_sandbox_url,
            **({"WANDB_API_KEY": wandb_key} if wandb_key else {}),
            **({"MILES_SC_DISABLE_CENTERING": "1"} if args.arm in ("sc_uncentered", "sc_uncentered_none", "async_opd_style", "sc_sampler_uncentered") else {}),
            **(
                {"MILES_ALLOW_SC_OPD_ABLATION": "1"}
                if args.arm in ("sc_sampler", "sc_sampler_uncentered", "sc_multi_step")
                else {}
            ),
            **(
                {"MILES_PARTIAL_OPD_EMIT": "1", "MILES_FUSE_OPD_LOG_PROBS": os.environ.get("MILES_FUSE_OPD_LOG_PROBS", "0"), "MILES_PARTIAL_OPD_MIN_TOKENS": "2048", "MILES_PARTIAL_OPD_GAMMA": "0.5"}
                if args.arm == "retract_train"
                else {}
            ),
            **(
                {
                    "MILES_PARTIAL_OPD_EMIT": "1", "MILES_FUSE_OPD_LOG_PROBS": os.environ.get("MILES_FUSE_OPD_LOG_PROBS", "0"),
                    "MILES_PARTIAL_OPD_ADAPTIVE": "1",
                    "MILES_PARTIAL_OPD_MIN_TOKENS": os.environ.get("MILES_PARTIAL_OPD_MIN_TOKENS", "2048"),
                    "MILES_PARTIAL_OPD_GAMMA": os.environ.get("MILES_PARTIAL_OPD_GAMMA", "0.5"),
                    "MILES_PARTIAL_OPD_GAMMA_MIN": "0.25",
                    "MILES_PARTIAL_OPD_GAMMA_MAX": "1.0",
                    "MILES_PARTIAL_OPD_MAX_AGE": str(args.update_weights_interval),
                    "MILES_PARTIAL_OPD_FLOOR_TOKENS": "512",
                }
                if args.arm == "retract_train_adaptive"
                else {}
            ),
            **(
                {"MILES_PARTIAL_OPD_EMIT": "1", "MILES_FUSE_OPD_LOG_PROBS": os.environ.get("MILES_FUSE_OPD_LOG_PROBS", "0"), "MILES_PARTIAL_OPD_MIN_TOKENS": "1", "MILES_PARTIAL_OPD_GAMMA": "0.0"}
                if args.arm == "retract_train_nogate"
                else {}
            ),
        },
    )



def _valid_wandb_key() -> str:
    """First W&B key (key file, then env) that authenticates; empty disables W&B (metrics stay in the run log)."""
    candidates = []
    key_file = os.environ.get("WANDB_API_KEY_FILE", "")
    if key_file and os.path.exists(key_file):
        try:
            with open(key_file, encoding="utf-8") as f:
                candidates.append(f.read().strip())
        except OSError:
            pass
    candidates.append(os.environ.get("WANDB_API_KEY", "").strip())
    keys = [key for key in candidates if key]
    if not keys:
        return ""
    try:
        import wandb
    except ImportError:
        return ""
    for key in keys:
        try:
            if wandb.Api(api_key=key, timeout=30).viewer:
                return key
        except Exception:
            pass
    print("W&B key rejected; running without W&B")
    return ""

@command_utils.dataclass_cli
def main(args: ScriptArgs):
    # The queue runner fixes --learning-rate and --num-rollout; arm suffixes (_lr<x>, _kv8|_w8kv8, _n<k>) override them and stay in the run id.
    m = re.fullmatch(r"(?P<arm>[a-z_]+?)(?:_lr(?P<lr>[0-9.]+e-?[0-9]+))?(?:_(?P<quant>kv8|w8kv8))?(?:_n(?P<n>[0-9]+))?", args.arm)
    if not m or m["arm"] not in ARMS:
        raise ValueError(f"Unknown arm: {args.arm}")
    args.arm = m["arm"]
    if m["lr"]:
        args.learning_rate = float(m["lr"])
    if m["n"]:
        args.num_rollout = int(m["n"])
    if m["quant"]:
        args.rollout_quant = m["quant"]
    execute(args)


if __name__ == "__main__":
    typer.run(main)
