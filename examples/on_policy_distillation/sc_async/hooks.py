"""Reward hooks for the score-centering OPD comparison.

Training samples keep the teacher response as the reward (what sampled-token OPD post-processing reads) and log
the boxed-answer grade as metadata raw_reward. AIME eval samples (metadata aime_eval) are only graded. Non-thinking
responses carry no reasoning delimiter, so the grade reads the final boxed answer of the whole response.
"""

from miles.rollout import on_policy_distillation as opd
from miles.rollout.rm_hub.math_utils import grade_answer_verl


def _grade(sample) -> float:
    return 1.0 if grade_answer_verl(sample.response or "", sample.label) else 0.0


async def reward_func(args, sample, **kwargs):
    if sample.metadata.get("aime_eval"):
        return _grade(sample)
    sample.metadata["raw_reward"] = _grade(sample)
    return await opd.reward_func(args, sample, **kwargs)


async def grade_func(args, sample, **kwargs):
    return _grade(sample)
