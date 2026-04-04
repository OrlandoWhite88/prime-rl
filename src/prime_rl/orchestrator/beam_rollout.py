"""Bridge between PRIME-RL's scheduler and external beam-search agents.

When ``rollout_mode='beam'``, the scheduler delegates rollout generation
to :func:`run_beam_rollout` instead of dispatching N independent
``run_rollout`` calls.  This module:

1. Instantiates a beam agent via a user-provided factory import path.
2. Calls the agent's ``classify_beam()`` method for a single example.
3. Scores each completed beam against the gold answer.
4. Converts the resulting trajectories into ``vf.RolloutOutput`` dicts
   that the downstream pipeline (buffer, advantage, trainer) consumes
   unchanged.
"""

from __future__ import annotations

import importlib
import json
import time
import uuid
from typing import Any

import verifiers as vf

from prime_rl.configs.orchestrator import BeamRolloutConfig
from prime_rl.utils.logger import get_logger


def _import_factory(dotted_path: str):
    """Import a callable from a dotted module path (e.g. 'my_pkg.agent:func')."""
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


def _serialize_tool_calls(tool_calls: list | None) -> list[dict] | None:
    """Ensure tool_calls are plain JSON-serializable dicts."""
    if not tool_calls:
        return tool_calls
    serialized = []
    for tc in tool_calls:
        if isinstance(tc, dict):
            serialized.append(tc)
        elif hasattr(tc, "model_dump"):
            serialized.append(tc.model_dump())
        else:
            serialized.append(dict(tc))
    return serialized


def _serialize_message(msg: dict[str, Any]) -> dict[str, Any]:
    """Normalize a single chat message to plain JSON-serializable dict."""
    out = {"role": msg.get("role", "user")}
    content = msg.get("content")
    if content is not None:
        out["content"] = content if isinstance(content, (str, list)) else str(content)
    tool_calls = msg.get("tool_calls")
    if tool_calls:
        out["tool_calls"] = _serialize_tool_calls(tool_calls)
    tool_call_id = msg.get("tool_call_id")
    if tool_call_id is not None:
        out["tool_call_id"] = tool_call_id
    reasoning = msg.get("reasoning_content")
    if reasoning is not None:
        out["reasoning_content"] = reasoning
    return out


def _messages_to_trajectory_steps(
    messages: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Segment a flat chat message list into verifiers TrajectoryStep dicts.

    Produces one step per assistant message.  Each step's ``prompt`` is the
    full conversation up to that assistant turn; ``completion`` is the
    assistant message itself.  ``tokens`` is None so the downstream
    ``pretokenize_rollout_trajectory`` reconstructs token IDs from the
    message text.
    """
    steps: list[dict[str, Any]] = []
    prompt_buffer: list[dict[str, Any]] = []
    trajectory_id = str(uuid.uuid4())

    for msg in messages:
        msg = _serialize_message(msg)
        if msg["role"] == "assistant":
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
            step = {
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


def _compute_beam_reward(
    beam_result,
    example: dict,
    agent,
    prefix_weight: float = 0.8,
    exact_weight: float = 0.2,
) -> tuple[float, dict[str, float]]:
    """Score one beam trajectory against the gold answer.

    Uses the same reward formula as the HTS classification environment:
    ``prefix_weight * prefix_reward + exact_weight * exact_match_reward``.

    The agent's navigator is used to build the gold trace for prefix matching.
    """
    logger = get_logger()

    gold_code = example.get("answer", "")
    if not gold_code:
        info = example.get("info", {})
        if isinstance(info, dict):
            gold_code = info.get("gold_code", "") or info.get("hts_code", "") or info.get("answer", "")
        elif isinstance(info, str):
            try:
                info_d = json.loads(info)
                gold_code = info_d.get("gold_code", "") or info_d.get("hts_code", "")
            except (json.JSONDecodeError, TypeError):
                gold_code = ""

    if not gold_code:
        logger.warning(
            f"Beam reward: no gold_code found. example keys={list(example.keys())}, "
            f"answer={example.get('answer', '<MISSING>')!r}, "
            f"info type={type(example.get('info')).__name__}"
        )
        return 0.0, {"prefix_reward": 0.0, "exact_match_reward": 0.0, "reward": 0.0}

    state = beam_result.state if hasattr(beam_result, "state") else None
    final_code = ""
    pred_trace = []
    if state is not None:
        final_code = getattr(state, "final_code", "") or ""
        pred_trace = getattr(state, "pred_trace", []) or []
    elif hasattr(beam_result, "code"):
        final_code = beam_result.code or ""
    elif hasattr(beam_result, "trace"):
        pred_trace = beam_result.trace or []

    if not final_code and not pred_trace:
        logger.warning(
            f"Beam reward: beam_result has no final_code and no pred_trace. "
            f"state={state is not None}, has_code={hasattr(beam_result, 'code')}"
        )

    prefix_score = 0.0
    exact_score = 0.0

    has_navigator = agent is not None and hasattr(agent, "navigator")
    if not has_navigator:
        logger.warning("Beam reward: agent has no navigator, cannot compute reward")
        return 0.0, {"prefix_reward": 0.0, "exact_match_reward": 0.0, "reward": 0.0}

    try:
        from hts_support import build_gold_trace, compute_leaf_reward, compute_exact_match_reward, normalize_code
    except Exception:
        try:
            from environments.hts_classification.hts_support import (
                build_gold_trace, compute_leaf_reward, compute_exact_match_reward, normalize_code,
            )
        except Exception:
            logger.error("Beam reward: failed to import hts_support scoring functions")
            return 0.0, {"prefix_reward": 0.0, "exact_match_reward": 0.0, "reward": 0.0}

    try:
        gold_trace = build_gold_trace(gold_code, agent.navigator)
        prefix_score = compute_leaf_reward(pred_trace, gold_trace)
        exact_score = compute_exact_match_reward(final_code, gold_code)
    except Exception:
        logger.exception(
            f"Beam reward: scoring raised exception. gold={gold_code!r}, "
            f"final={final_code!r}, pred_trace_len={len(pred_trace)}"
        )
        return 0.0, {"prefix_reward": 0.0, "exact_match_reward": 0.0, "reward": 0.0}

    reward = prefix_weight * prefix_score + exact_weight * exact_score

    logger.info(
        f"Beam reward: gold={gold_code}, final={final_code}, "
        f"pred_trace_len={len(pred_trace)}, gold_trace_len={len(gold_trace)}, "
        f"prefix={prefix_score:.4f}, exact={exact_score:.1f}, reward={reward:.4f}"
    )

    metrics = {
        "prefix_reward": prefix_score,
        "exact_match_reward": exact_score,
        "reward": reward,
    }
    return reward, metrics


def _beam_to_rollout_output(
    beam_result,
    example: dict,
    reward: float,
    metrics: dict[str, float],
    sampling_args: dict[str, Any],
    beam_messages: list[dict[str, Any]],
    timing: dict[str, float],
) -> vf.RolloutOutput:
    """Convert one beam trajectory to a ``vf.RolloutOutput``.

    Matches the field set produced by ``verifiers.utils.save_utils.state_to_output``.
    """
    trajectory = _messages_to_trajectory_steps(beam_messages)

    prompt_messages = None
    if beam_messages:
        p = []
        for msg in beam_messages:
            if msg.get("role") in ("system", "user"):
                p.append(_serialize_message(msg))
            else:
                break
        prompt_messages = p or None

    completion_messages = None
    if beam_messages:
        for msg in reversed(beam_messages):
            if msg.get("role") == "assistant":
                completion_messages = [_serialize_message(msg)]
                break

    is_completed = True
    if hasattr(beam_result, "status"):
        status = beam_result.status
        is_completed = (status.value if hasattr(status, "value") else str(status)) == "complete"

    output = vf.RolloutOutput(
        example_id=example.get("example_id", 0),
        task=example.get("task", "default"),
        prompt=prompt_messages,
        completion=completion_messages,
        reward=reward,
        timing=timing,
        is_completed=is_completed,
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
    sampling_args: dict[str, Any] | None = None,
) -> list[vf.RolloutOutput]:
    """Run beam-search rollout for one example, returning N ``RolloutOutput`` dicts.

    Each beam trajectory is scored against the gold answer using the same
    prefix + exact match reward formula as the HTS classification environment.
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
    try:
        beam_result = await agent.classify_beam(
            product_description=product_description,
            client=oai_client,
            model=model_name,
            beam_width=beam_width,
            branch_factor=branch_factor,
            temperature=temperature,
            judge_temperature=judge_temperature,
        )
    except Exception as e:
        logger.error(f"Beam search failed for example {example.get('example_id')}: {e}")
        error_output = vf.RolloutOutput(
            example_id=example.get("example_id", 0),
            task=example.get("task", "default"),
            prompt=None,
            completion=None,
            reward=0.0,
            timing={"total_ms": (time.perf_counter() - start) * 1000},
            is_completed=False,
            is_truncated=False,
            metrics={},
            error={"error": type(e).__name__, "error_chain_repr": repr(e), "error_chain_str": str(e)},
            stop_condition="error",
            trajectory=[],
            sampling_args=sampling_args,
        )
        return [error_output]

    elapsed_ms = (time.perf_counter() - start) * 1000
    timing = {"total_ms": elapsed_ms}

    all_results = beam_result.all_results
    if not all_results:
        logger.warning(
            f"Beam search produced no results for example {example.get('example_id')}. "
            f"Method: {beam_result.method}. Returning winner only."
        )
        all_results = [beam_result.winner]

    logger.info(
        f"Beam scoring: example_id={example.get('example_id')}, "
        f"example_keys={sorted(example.keys())}, "
        f"answer={example.get('answer', '<MISSING>')!r:.80}, "
        f"num_results={len(all_results)}"
    )

    rollouts: list[vf.RolloutOutput] = []
    for result in all_results:
        reward, metrics = _compute_beam_reward(result, example, agent)
        beam_msgs = result.messages if hasattr(result, "messages") else []
        output = _beam_to_rollout_output(
            beam_result=result,
            example=example,
            reward=reward,
            metrics=metrics,
            sampling_args=sampling_args,
            beam_messages=beam_msgs,
            timing=timing,
        )
        rollouts.append(output)

    rewards_str = ", ".join(f"{r['reward']:.3f}" for r in rollouts)
    codes_str = ", ".join(
        (r.state.final_code if hasattr(r, "state") and r.state else "?")
        for r in all_results
    )
    logger.info(
        f"Beam rollout example={example.get('example_id')}: "
        f"{len(rollouts)} trajectories in {elapsed_ms:.0f}ms, "
        f"method={beam_result.method}, rewards=[{rewards_str}], codes=[{codes_str}]"
    )
    return rollouts


def _extract_product_description(example: dict) -> str:
    """Extract the product description from a buffer example.

    Prefer structured fields from ``info`` because HTSClassificationEnv stores
    the raw product text there. Falling back to the rendered user prompt would
    otherwise pass the full chapter list / task instructions into
    ``HTSAgent.classify_beam()``, effectively double-wrapping the prompt.
    """
    info = example.get("info", {})
    if isinstance(info, dict):
        for key in ("product_description", "short_product_description", "description"):
            value = info.get(key)
            if isinstance(value, str) and value.strip():
                return value

    prompt = example.get("prompt", [])
    if isinstance(prompt, list):
        for msg in prompt:
            role = msg.get("role", "") if isinstance(msg, dict) else getattr(msg, "role", "")
            content = msg.get("content", "") if isinstance(msg, dict) else getattr(msg, "content", "")
            if role == "user" and content:
                if isinstance(content, str):
                    marker = "Product: "
                    if marker in content:
                        after_marker = content.split(marker, 1)[1]
                        return after_marker.split("\n\n", 1)[0].strip()
                    return content
                return str(content)
    return str(info) if info else ""
