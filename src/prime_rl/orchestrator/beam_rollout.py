"""Bridge between PRIME-RL's scheduler and external beam-search agents.

When ``rollout_mode='beam'``, the scheduler delegates rollout generation
to :func:`run_beam_rollout` instead of dispatching N independent
``run_rollout`` calls.  This module:

1. Instantiates a beam agent via a user-provided factory import path.
2. Calls the agent's ``classify_beam()`` method for a single example.
3. Converts the resulting trajectories into ``vf.RolloutOutput`` dicts
   that the downstream pipeline (buffer, advantage, trainer) consumes
   unchanged.
"""

from __future__ import annotations

import importlib
import time
import uuid
from typing import Any

import verifiers as vf

from prime_rl.configs.orchestrator import BeamRolloutConfig
from prime_rl.utils.logger import get_logger


def _import_factory(dotted_path: str):
    """Import a callable from a dotted module path (e.g. 'my_pkg.agent:create_agent')."""
    if ":" in dotted_path:
        module_path, attr_name = dotted_path.rsplit(":", 1)
    elif "." in dotted_path:
        module_path, attr_name = dotted_path.rsplit(".", 1)
    else:
        raise ValueError(
            f"agent_import_path must be a dotted path like 'pkg.mod.func' or 'pkg.mod:func', got {dotted_path!r}"
        )
    module = importlib.import_module(module_path)
    return getattr(module, attr_name)


def create_beam_agent(config: BeamRolloutConfig):
    """Create a beam agent from the configured factory path."""
    factory = _import_factory(config.agent_import_path)
    return factory(**config.agent_kwargs)


def _messages_to_trajectory_steps(
    messages: list[dict[str, Any]],
) -> list[vf.TrajectoryStep]:
    """Segment a flat chat message list into verifiers TrajectoryStep dicts.

    Each step consists of the messages that form the prompt for an assistant
    turn, plus the assistant's completion.  For tool-calling agents the pattern
    is: [system, user, (assistant+tool_calls, tool)*... , assistant].

    We produce one step per assistant message so the downstream tokeniser can
    reconstruct prompt/completion boundaries.
    """
    steps: list[vf.TrajectoryStep] = []
    prompt_buffer: list[dict[str, Any]] = []
    trajectory_id = str(uuid.uuid4())

    for msg in messages:
        if msg.get("role") == "assistant":
            completion = [msg]
            response_dict = {
                "id": f"beam-{uuid.uuid4().hex[:12]}",
                "created": int(time.time()),
                "model": "beam",
                "usage": None,
                "message": {
                    "role": "assistant",
                    "content": msg.get("content"),
                    "tool_calls": msg.get("tool_calls"),
                    "finish_reason": "tool_calls" if msg.get("tool_calls") else "stop",
                    "is_truncated": False,
                },
            }
            step: vf.TrajectoryStep = {
                "prompt": list(prompt_buffer),
                "completion": completion,
                "response": response_dict,
                "tokens": None,
                "reward": None,
                "advantage": None,
                "is_truncated": False,
                "trajectory_id": trajectory_id,
                "extras": {},
            }
            steps.append(step)
            prompt_buffer = list(prompt_buffer) + completion
        else:
            prompt_buffer.append(msg)

    return steps


def _beam_to_rollout_output(
    beam_result,  # ClassificationResult from hts_agent
    example: dict,
    reward: float,
    metrics: dict[str, float],
    sampling_args: dict[str, Any],
    beam_messages: list[dict[str, Any]],
) -> vf.RolloutOutput:
    """Convert one beam trajectory to a ``vf.RolloutOutput``."""
    trajectory = _messages_to_trajectory_steps(beam_messages)
    prompt_messages = []
    if beam_messages:
        for msg in beam_messages:
            if msg.get("role") in ("system", "user"):
                prompt_messages.append(msg)
            else:
                break

    completion_messages = []
    if beam_messages:
        for msg in reversed(beam_messages):
            if msg.get("role") == "assistant":
                completion_messages = [msg]
                break

    output = vf.RolloutOutput(
        example_id=example["example_id"],
        task=example["task"],
        prompt=prompt_messages or None,
        completion=completion_messages or None,
        reward=reward,
        timing={"total_ms": 0.0},
        is_completed=beam_result.status.value == "complete" if hasattr(beam_result.status, "value") else True,
        is_truncated=False,
        metrics=metrics,
        error=None,
        stop_condition=None,
        trajectory=trajectory,
        sampling_args=sampling_args,
    )
    if "answer" in example:
        output["answer"] = example["answer"]
    if "info" in example:
        output["info"] = example["info"]
    return output


async def run_beam_rollout(
    agent,
    client: vf.ClientConfig,
    model_name: str,
    example: dict,
    beam_width: int,
    branch_factor: int,
    temperature: float = 0.0,
    judge_temperature: float = 0.0,
    scoring_fn=None,
    sampling_args: dict[str, Any] | None = None,
) -> list[vf.RolloutOutput]:
    """Run beam-search rollout for one example, returning N ``RolloutOutput`` dicts.

    Parameters
    ----------
    agent
        An object that implements ``classify_beam(product_description, client,
        model, beam_width, branch_factor, temperature, judge_temperature) -> BeamResult``.
    client
        The verifiers ClientConfig pointing at the vLLM inference server.
    model_name
        Model name to pass to the agent.
    example
        A buffer example dict with at minimum ``prompt``, ``example_id``,
        ``task``, and optionally ``answer`` and ``info``.
    beam_width
        Number of surviving beams after each prune step.
    branch_factor
        Top-K picks to fork at each ``select_option``.
    temperature
        Sampling temperature for beam LLM calls.
    judge_temperature
        Temperature for judge prune / final selection.
    scoring_fn
        Optional ``async def scoring_fn(beam_result, example) -> (reward, metrics)``
        for computing per-beam rewards.  If None, reward defaults to 0.0.
    sampling_args
        Sampling args dict to embed in each RolloutOutput.
    """
    logger = get_logger()
    sampling_args = sampling_args or {"temperature": temperature}

    product_description = _extract_product_description(example)

    from openai import AsyncOpenAI
    oai_client = AsyncOpenAI(
        base_url=client.api_base_url,
        api_key="not-needed",
        timeout=client.timeout,
    )

    start = time.perf_counter()
    beam_result = await agent.classify_beam(
        product_description=product_description,
        client=oai_client,
        model=model_name,
        beam_width=beam_width,
        branch_factor=branch_factor,
        temperature=temperature,
        judge_temperature=judge_temperature,
    )
    elapsed_ms = (time.perf_counter() - start) * 1000

    all_results = beam_result.all_results
    if not all_results:
        logger.warning(
            f"Beam search produced no results for example {example.get('example_id')}. "
            f"Method: {beam_result.method}. Returning winner only."
        )
        all_results = [beam_result.winner]

    rollouts: list[vf.RolloutOutput] = []
    for result in all_results:
        if scoring_fn is not None:
            reward, metrics = await scoring_fn(result, example)
        else:
            reward = 0.0
            metrics = {}

        beam_msgs = result.messages if hasattr(result, "messages") else []
        output = _beam_to_rollout_output(
            beam_result=result,
            example=example,
            reward=reward,
            metrics=metrics,
            sampling_args=sampling_args,
            beam_messages=beam_msgs,
        )
        output["timing"] = {"total_ms": elapsed_ms}
        rollouts.append(output)

    logger.info(
        f"Beam rollout for example {example.get('example_id')}: "
        f"{len(rollouts)} trajectories in {elapsed_ms:.0f}ms "
        f"(method={beam_result.method})"
    )
    return rollouts


def _extract_product_description(example: dict) -> str:
    """Extract the product description from a buffer example.

    The example's ``prompt`` field is a list of chat messages.  We pull the
    product description from the first ``user`` message content.
    """
    prompt = example.get("prompt", [])
    if isinstance(prompt, list):
        for msg in prompt:
            role = msg.get("role", "") if isinstance(msg, dict) else getattr(msg, "role", "")
            content = msg.get("content", "") if isinstance(msg, dict) else getattr(msg, "content", "")
            if role == "user" and content:
                return content if isinstance(content, str) else str(content)
    info = example.get("info", {})
    if isinstance(info, dict):
        return info.get("product_description", "") or info.get("description", "")
    return str(info) if info else ""
