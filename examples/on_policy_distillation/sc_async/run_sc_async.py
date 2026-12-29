"""Score-centering OPD against the PPO-clip OPD baseline, Qwen3-8B -> Qwen3-1.7B on one 8-GPU node.

One epoch of DAPO-Math-17k (136 updates x 128 prompts, one sample each), non-thinking chat template,
temperature 1.0 with top-p 1.0 and top-k -1, 8k responses, AIME24 avg@16 every 34 updates.

    baseline  4 trainer GPUs, 3 rollout engines, PPO clip on rollout log probs, weight sync every update
    sc        2 trainer GPUs, 5 rollout engines, 256 concurrent rollouts, weight sync every update, no staleness
              filter, score centering (TIS) with the OPD advantage on trainer log probs

The teacher runs outside Ray on --teacher-url (GPU 7).

usage:
    python examples/on_policy_distillation/sc_async/run_sc_async.py prepare
    python examples/on_policy_distillation/sc_async/run_sc_async.py execute --arm sc --run-id sc-async
"""

import shlex
from dataclasses import dataclass
from typing import Literal

import typer

from miles.utils.external_utils import command_utils

HOOKS = "examples.on_policy_distillation.sc_async.hooks"


@dataclass(frozen=True)
class _Arm:
    trainer_gpus: int
    rollout_engines: int
    update_weights_interval: int
    loss_args: str
    async_args: str
    max_tokens_per_gpu: int = 32768


_ARMS = {
    "baseline": _Arm(
        trainer_gpus=4,
        rollout_engines=3,
        update_weights_interval=1,
        loss_args="--eps-clip 0.2 --eps-clip-high 0.28 --use-rollout-logprobs ",
        async_args="",
    ),
    "sc": _Arm(
        trainer_gpus=2,
        rollout_engines=5,
        update_weights_interval=1,
        loss_args=(
            "--loss-type score_centering --score-centering-is tis --rollout-top-logprobs-num 128 "
            "--disable-grpo-std-normalization "
        ),
        async_args="--async-max-concurrent-samples 256 ",
        # one H200 trainer: 32768-token micro-batches with 128 candidates per token ran out of memory
        max_tokens_per_gpu=16384,
    ),
}


@dataclass
class ScriptArgs(command_utils.ExecuteTrainConfig):
    run_id: str = command_utils.create_run_id()
    arm: Literal["baseline", "sc"] = "sc"
    model_dir: str = "./models"
    data_dir: str = "./data"
    megatron_path: str = "/root/Megatron-LM"
    teacher_url: str = "http://127.0.0.1:30100/generate"
    num_rollout: int = 136
    rollout_batch_size: int = 128
    max_response_len: int = 8192
    temperature: float = 1.0
    eval_interval: int = 34
    eval_samples: int = 16
    learning_rate: float = 1e-5
    dump_dir: str = ""
    extra_args: str = ""


def prepare(args: ScriptArgs):
    U = args.create_backend()
    for repo in ("Qwen/Qwen3-1.7B", "Qwen/Qwen3-8B"):
        local_dir = f"{args.model_dir}/{repo.split('/')[-1]}"
        U.exec_command_cpu(f"hf download {shlex.quote(repo)} --local-dir {shlex.quote(local_dir)}")
    U.hf_download_dataset("zhuzilin/dapo-math-17k", data_dir=args.data_dir)
    U.hf_download_dataset("zhuzilin/aime-2024", data_dir=args.data_dir)
    U.convert_checkpoint(
        model_name="Qwen3-1.7B",
        megatron_model_type="qwen3-1.7B",
        num_gpus_per_node=1,
        dir_dst=args.model_dir,
        hf_checkpoint=f"{args.model_dir}/Qwen3-1.7B",
        megatron_path=args.megatron_path,
    )


def execute(args: ScriptArgs):
    arm = _ARMS[args.arm]
    sampling = f"--rollout-temperature {args.temperature} --rollout-top-p 1.0 --rollout-top-k -1 "
    ckpt_args = f"--hf-checkpoint {args.model_dir}/Qwen3-1.7B --ref-load {args.model_dir}/Qwen3-1.7B_torch_dist "
    rollout_args = (
        f"--prompt-data {args.data_dir}/dapo-math-17k/dapo-math-17k.jsonl --input-key prompt --label-key label "
        "--apply-chat-template --apply-chat-template-kwargs '{\"enable_thinking\":false}' --rollout-shuffle "
        f"--num-rollout {args.num_rollout} --rollout-batch-size {args.rollout_batch_size} "
        f"--n-samples-per-prompt 1 --global-batch-size {args.rollout_batch_size} "
        f"--rollout-max-response-len {args.max_response_len} {sampling}"
        f"--fully-async --update-weights-interval {arm.update_weights_interval} {arm.async_args}"
    )
    opd_args = (
        "--use-opd --opd-type sglang --opd-kl-coef 1 "
        f"--rm-url {args.teacher_url} --custom-rm-path {HOOKS}.reward_func "
        "--custom-reward-post-process-path miles.rollout.on_policy_distillation.post_process_rewards "
    )
    algo_args = (
        "--advantage-estimator grpo --entropy-coef 0 --kl-loss-coef 0 --calculate-per-token-loss " + arm.loss_args
    )
    optimizer_args = (
        f"--optimizer adam --lr {args.learning_rate} --lr-decay-style constant --weight-decay 0 "
        "--adam-beta1 0.9 --adam-beta2 0.999 --clip-grad 1.0 "
    )
    perf_args = (
        "--tensor-model-parallel-size 1 --pipeline-model-parallel-size 1 --context-parallel-size 1 "
        f"--use-dynamic-batch-size --max-tokens-per-gpu {arm.max_tokens_per_gpu} --log-probs-backend fused "
    )
    sglang_args = (
        "--rollout-num-gpus-per-engine 1 --sglang-mem-fraction-static 0.8 "
        f"--sglang-context-length {args.max_response_len + 2048} --router miles "
    )
    eval_config_text = f"""
eval:
  defaults:
    n_samples_per_eval_prompt: {args.eval_samples}
    temperature: {args.temperature}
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
    eval_args = (
        f"--eval-interval {args.eval_interval} --eval-config {command_utils.encode_pseudo_file(eval_config_text)} "
    )
    num_gpus = arm.trainer_gpus + arm.rollout_engines
    misc_args = (
        "--attention-dropout 0.0 --hidden-dropout 0.0 "
        "--accumulate-allreduce-grads-in-fp32 --attention-softmax-in-fp32 "
        f"--actor-num-nodes 1 --actor-num-gpus-per-node {arm.trainer_gpus} "
        f"--num-gpus-per-node {num_gpus} --rollout-num-gpus {arm.rollout_engines} "
    )
    if args.dump_dir:
        misc_args += f"--dump-details {args.dump_dir}/{args.run_id} "
    misc_args += command_utils.get_default_wandb_args(__file__, run_id=args.run_id)

    train_args = (
        f"{ckpt_args} {rollout_args} {opd_args} {algo_args} {optimizer_args} {perf_args} "
        f"{sglang_args} {eval_args} {misc_args} {args.extra_args}"
    )
    args.create_backend().execute_train(
        train_args=train_args,
        num_gpus_per_node=num_gpus,
        megatron_model_type="qwen3-1.7B",
        train_script="train_async.py",
        extra_env_vars={"TRITON_CACHE_DIR": f"/tmp/triton-cache-{args.run_id}"},
        megatron_path=args.megatron_path,
    )


@command_utils.dataclass_cli
def _prepare(args: ScriptArgs):
    prepare(args)


@command_utils.dataclass_cli
def _execute(args: ScriptArgs):
    execute(args)


if __name__ == "__main__":
    import sys

    typer.run({"prepare": _prepare, "execute": _execute}[sys.argv.pop(1)])
