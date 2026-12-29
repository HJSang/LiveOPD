"""Agent and reward hooks bridging TMax Harbor trials with SGLang teacher OPD scoring."""

import asyncio

from examples.experimental.tmax_score_centering import agent as tmax_agent
from miles.rollout import on_policy_distillation as opd


async def run(base_url: str, prompt: list[dict], request_kwargs: dict, metadata: dict, **kwargs) -> dict:
    verdict = await tmax_agent.run(base_url, prompt, request_kwargs, metadata, **kwargs)
    # Under session-server v2, a "reward" key in the agent dict is copied onto sample.reward
    # directly, which bypasses --custom-rm-path. Move it to harbor_reward so OPD teacher scoring runs.
    if metadata.get("split") != "eval" and isinstance(verdict, dict) and "reward" in verdict:
        verdict["harbor_reward"] = verdict.pop("reward")
    return verdict


async def _score_one(args, sample, **kwargs):
    if sample.metadata.get("split") == "eval":
        return sample.metadata.get("reward", 0.0)
    sample.metadata["raw_reward"] = sample.metadata.get("harbor_reward", sample.metadata.get("reward", 0.0))
    return await opd.reward_func(args, sample, **kwargs)


async def reward_func(args, samples, **kwargs):
    if isinstance(samples, list):
        return await asyncio.gather(*(_score_one(args, s, **kwargs) for s in samples))
    return await _score_one(args, samples, **kwargs)
