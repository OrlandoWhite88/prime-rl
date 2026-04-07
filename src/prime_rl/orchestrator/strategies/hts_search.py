from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from typing import Any, cast

from openai import BadRequestError
from verifiers.types import Messages, Response, ResponseMessage, SamplingArgs, State, Tool, ToolCall, UserMessage

from prime_rl.orchestrator.rollout_strategy import RolloutStrategyContext


@dataclass(slots=True)
class HTSBranch:
    state: State
    prompt: Messages | None = None


@dataclass(slots=True)
class BranchPoint:
    branch: HTSBranch
    prompt: Messages
    response: Response
    native_response: Any


@dataclass(slots=True)
class FirstErrorTrace:
    branch: HTSBranch
    divergence_point: BranchPoint | None = None
    select_points: list[BranchPoint] | None = None


@dataclass(slots=True)
class TrainingCandidate:
    branch: HTSBranch
    option_number: int | None
    is_on_policy_child: bool
    is_forced_child: bool
    branched_from_depth: int | None = None


MAX_INVALID_TOOL_CALL_RETRIES = 8


def _is_retryable_tool_parse_error(exc: Exception) -> bool:
    if not isinstance(exc, BadRequestError):
        return False
    response = getattr(exc, "response", None)
    body = getattr(response, "text", "") if response is not None else ""
    if not isinstance(body, str):
        body = str(body)
    body = body.lower()
    return "invalid json" in body and "function-wrap" in body


def _merge_sampling_args(base: SamplingArgs, overrides: dict[str, Any] | None = None, **extra: Any) -> SamplingArgs:
    merged = dict(base)
    extra_body = dict(cast(dict[str, Any], merged.get("extra_body", {})))

    if overrides:
        override_extra = overrides.get("extra_body")
        if override_extra is not None:
            if not isinstance(override_extra, dict):
                raise TypeError("sampling override extra_body must be a dict")
            extra_body.update(override_extra)
        for key, value in overrides.items():
            if key != "extra_body":
                merged[key] = value

    override_extra = extra.pop("extra_body", None)
    if override_extra is not None:
        if not isinstance(override_extra, dict):
            raise TypeError("sampling override extra_body must be a dict")
        extra_body.update(override_extra)

    for key, value in extra.items():
        if value is not None:
            merged[key] = value

    if extra_body:
        merged["extra_body"] = extra_body
    elif "extra_body" in merged:
        merged.pop("extra_body")

    return cast(SamplingArgs, merged)


def _content_to_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict):
                if item.get("type") == "text":
                    parts.append(str(item.get("text", "")))
            else:
                text = getattr(item, "text", None)
                if text is not None:
                    parts.append(str(text))
        return "".join(parts)
    return "" if content is None else str(content)


def _extract_select_option(response: Response) -> tuple[int, str] | None:
    tool_calls = response.message.tool_calls or []
    if len(tool_calls) != 1:
        return None

    tool_call = tool_calls[0]
    if tool_call.name != "select_option":
        return None

    try:
        args = json.loads(tool_call.arguments)
    except json.JSONDecodeError:
        return None
    if not isinstance(args, dict):
        return None

    option_number = args.get("option_number")
    if not isinstance(option_number, int):
        try:
            option_number = int(option_number)
        except (TypeError, ValueError):
            return None

    reasoning = args.get("reasoning", "")
    return option_number, str(reasoning)


def _response_has_malformed_tool_calls(response: Response) -> bool:
    tool_calls = response.message.tool_calls or []
    for tool_call in tool_calls:
        try:
            parsed = json.loads(tool_call.arguments)
        except json.JSONDecodeError:
            return True
        if not isinstance(parsed, dict):
            return True
    return False


def _preview_response_from_native_choice(native_response: Any, choice_idx: int = 0) -> tuple[Response, bool]:
    choices = getattr(native_response, "choices", None)
    if choices is None:
        if choice_idx != 0:
            raise IndexError("choice_idx must be 0 for single-choice native responses")
        choice = native_response
    else:
        if choice_idx < 0 or choice_idx >= len(choices):
            raise IndexError(f"choice_idx {choice_idx} out of range for {len(choices)} choices")
        choice = choices[choice_idx]

    if isinstance(choice, Response):
        return choice, _response_has_malformed_tool_calls(choice)

    message = getattr(choice, "message", None)
    raw_tool_calls = getattr(message, "tool_calls", None)
    parsed_tool_calls: list[ToolCall] = []
    malformed_tool_call = False
    if raw_tool_calls is not None:
        raw_tool_call_iter = raw_tool_calls if isinstance(raw_tool_calls, list) else [raw_tool_calls]
        for raw_tool_call in raw_tool_call_iter:
            function_obj = getattr(raw_tool_call, "function", None)
            tool_call_id = getattr(raw_tool_call, "id", None)
            name = getattr(function_obj, "name", None) if function_obj is not None else getattr(raw_tool_call, "name", None)
            arguments = (
                getattr(function_obj, "arguments", None)
                if function_obj is not None
                else getattr(raw_tool_call, "arguments", None)
            )
            if not (
                isinstance(tool_call_id, str)
                and isinstance(name, str)
                and isinstance(arguments, str)
            ):
                malformed_tool_call = True
                continue
            parsed_tool_calls.append(ToolCall(id=tool_call_id, name=name, arguments=arguments))

    preview = Response(
        id=str(getattr(native_response, "id", "")),
        created=int(getattr(native_response, "created", 0) or 0),
        model=str(getattr(native_response, "model", "")),
        usage=None,
        message=ResponseMessage(
            content=getattr(message, "content", None),
            reasoning_content=None,
            finish_reason=getattr(choice, "finish_reason", None),
            is_truncated=getattr(choice, "finish_reason", None) == "length",
            tokens=None,
            tool_calls=parsed_tool_calls or None,
        ),
    )
    return preview, malformed_tool_call or _response_has_malformed_tool_calls(preview)


def _normalize_code(value: Any) -> str:
    return re.sub(r"\D+", "", "" if value is None else str(value))


def _gold_prefix_depth(state: State) -> int:
    pred_trace = cast(list[dict[str, Any]], state.get("pred_trace", []))
    gold_trace = cast(list[dict[str, Any]], state.get("gold_trace", []))
    matched = 0

    for pred_step, gold_step in zip(pred_trace, gold_trace):
        if pred_step.get("kind") != gold_step.get("kind"):
            break
        if pred_step.get("kind") == "group":
            if pred_step.get("node_id") != gold_step.get("node_id"):
                break
        elif _normalize_code(pred_step.get("code")) != _normalize_code(gold_step.get("code")):
            break
        matched += 1

    return matched


def _state_prefix_matches_gold(state: State) -> bool:
    pred_trace = cast(list[dict[str, Any]], state.get("pred_trace", []))
    return _gold_prefix_depth(state) == len(pred_trace)


def _state_is_exact_match(state: State) -> bool:
    gold_code = _normalize_code(state.get("gold_code"))
    final_code = _normalize_code(state.get("final_code"))
    if gold_code:
        return bool(final_code) and final_code == gold_code

    gold_trace = cast(list[dict[str, Any]], state.get("gold_trace", []))
    return bool(gold_trace) and _gold_prefix_depth(state) == len(gold_trace)


def _response_usage(response: Response) -> tuple[float, float]:
    if response.usage is None:
        return 0.0, 0.0
    return float(response.usage.prompt_tokens), float(response.usage.completion_tokens)


def _pick_branch_summary(state: State, navigator: Any) -> str:
    parts: list[str] = []
    for step in cast(list[dict[str, Any]], state.get("pred_trace", [])):
        kind = step.get("kind")
        if kind == "chapter":
            code = step.get("code", "")
            parts.append(f"ch {code}")
            continue
        if kind == "group":
            parts.append(str(step.get("description", ""))[:60])
            continue

        code = str(step.get("code", ""))
        desc = str(step.get("description", ""))
        node_id = step.get("node_id")
        if not desc and navigator is not None and isinstance(node_id, int) and node_id >= 0:
            node = navigator.get_node_by_id(node_id)
            if node is not None:
                desc = str(getattr(node, "description", ""))
        if desc:
            parts.append(f"{code} {desc[:60]}")
        else:
            parts.append(code)
    return " -> ".join(part for part in parts if part)


def _choice_sort_key(branch: HTSBranch) -> tuple[int, int, int]:
    state = branch.state
    return (
        int(bool(state.get("done"))),
        len(cast(list[dict[str, Any]], state.get("pred_trace", []))),
        int(bool(state.get("final_code"))),
    )


def _state_has_terminal_code(state: State) -> bool:
    return bool(state.get("done")) and bool(_normalize_code(state.get("final_code")))


def _training_branch_sort_key(branch: HTSBranch) -> tuple[int, int, int, int, int]:
    state = branch.state
    pred_trace = cast(list[dict[str, Any]], state.get("pred_trace", []))
    return (
        int(_state_is_exact_match(state)),
        int(_state_has_terminal_code(state)),
        int(bool(state.get("done") or state.get("is_completed"))),
        _gold_prefix_depth(state),
        len(pred_trace),
        int(bool(state.get("final_code"))),
    )


def _branch_point_depth(branch_point: BranchPoint) -> int:
    pred_trace = cast(list[dict[str, Any]], branch_point.branch.state.get("pred_trace", []))
    return len(pred_trace)


def _state_signature(state: State) -> str:
    final_code = _normalize_code(state.get("final_code"))
    if final_code:
        return f"final:{final_code}"

    pred_trace = cast(list[dict[str, Any]], state.get("pred_trace", []))
    trace_parts: list[str] = []
    for step in pred_trace:
        kind = str(step.get("kind", ""))
        if kind == "chapter":
            trace_parts.append(f"chapter:{_normalize_code(step.get('code'))}")
        elif kind == "group":
            trace_parts.append(f"group:{step.get('node_id')}")
        else:
            trace_parts.append(f"code:{_normalize_code(step.get('code'))}:{step.get('node_id')}")
    if trace_parts:
        return "trace:" + "|".join(trace_parts)

    return f"incomplete:{bool(state.get('done'))}:{len(cast(list[Any], state.get('trajectory', [])))}"


def _candidate_sort_key(candidate: TrainingCandidate) -> tuple[int, int, int, int, int, int, int, int]:
    branch_sort_key = _training_branch_sort_key(candidate.branch)
    return (
        branch_sort_key[0],
        branch_sort_key[1],
        branch_sort_key[2],
        branch_sort_key[3],
        branch_sort_key[4],
        int(candidate.is_on_policy_child),
        int(not candidate.is_forced_child),
        candidate.branched_from_depth or -1,
    )


def _get_legal_option_numbers(env: Any, state: State) -> list[int]:
    if state.get("phase") == "chapter":
        chapter_options = getattr(env, "chapter_options", None)
        if isinstance(chapter_options, list):
            return list(range(1, len(chapter_options) + 1))
        return []

    option_node_ids = state.get("option_node_ids", [])
    if isinstance(option_node_ids, list):
        return list(range(1, len(option_node_ids) + 1))
    return []


def _response_text(response: Response) -> str:
    return _content_to_text(response.message.content).strip()


def _parse_ranked_indices(raw_text: str, limit: int) -> list[int]:
    indices: list[int] = []
    for match in re.finditer(r"\d+", raw_text):
        idx = int(match.group()) - 1
        if idx < 0 or idx in indices:
            continue
        indices.append(idx)
        if len(indices) >= limit:
            break
    return indices


async def _state_is_completed(context: RolloutStrategyContext, state: State) -> bool:
    if state.get("is_completed"):
        return True
    return await context.is_completed(state)


async def _ensure_prompt(context: RolloutStrategyContext, branch: HTSBranch) -> Messages | None:
    if branch.prompt is not None:
        return branch.prompt
    if await _state_is_completed(context, branch.state):
        return None
    branch.prompt = await context.get_prompt_messages(branch.state)
    if await _state_is_completed(context, branch.state):
        branch.prompt = None
        return None
    return branch.prompt


async def _ensure_completion_rendered(context: RolloutStrategyContext, state: State) -> None:
    if state.get("prime_completion_rendered"):
        return
    await context.render_completion(state)
    state["prime_completion_rendered"] = True


def _update_strategy_metrics(
    state: State,
    *,
    policy: str,
    divergence_found: bool,
    branched_from_depth: int | None = None,
    returned_rank: int | None = None,
    branch_option_number: int | None = None,
    is_on_policy_child: bool | None = None,
    is_forced_child: bool | None = None,
) -> None:
    metrics = state.get("metrics")
    if not isinstance(metrics, dict):
        metrics = {}
        state["metrics"] = metrics

    gold_trace = cast(list[dict[str, Any]], state.get("gold_trace", []))
    prefix_depth = _gold_prefix_depth(state)
    state["prime_rollout_policy"] = policy
    metrics["strategy/divergence_found"] = float(divergence_found)
    metrics["strategy/prefix_match_depth"] = float(prefix_depth)
    metrics["strategy/prefix_match_frac"] = float(prefix_depth / max(len(gold_trace), 1))
    metrics["strategy/exact_match"] = float(_state_is_exact_match(state))
    if branched_from_depth is not None:
        metrics["strategy/branched_from_depth"] = float(branched_from_depth)
    if returned_rank is not None:
        metrics["strategy/returned_rank"] = float(returned_rank)
    if branch_option_number is not None:
        metrics["strategy/branch_option_number"] = float(branch_option_number)
    if is_on_policy_child is not None:
        metrics["strategy/is_on_policy_child"] = float(is_on_policy_child)
    if is_forced_child is not None:
        metrics["strategy/is_forced_child"] = float(is_forced_child)


async def _get_env_native_response(
    context: RolloutStrategyContext,
    state: State,
    prompt: Messages,
    sampling_args: SamplingArgs,
) -> Any:
    tool_defs = cast(list[Tool] | None, state.get("tool_defs"))
    effective_sampling_args = sampling_args
    if tool_defs:
        effective_sampling_args = _merge_sampling_args(sampling_args, {"tool_choice": "required"})
    return await context.get_native_response(
        prompt,
        sampling_args=effective_sampling_args,
        tools=tool_defs,
        state=state,
    )


async def _sample_valid_native_response(
    context: RolloutStrategyContext,
    state: State,
    prompt: Messages,
    sampling_args: SamplingArgs,
) -> tuple[Any, Response]:
    last_parse_error: Exception | None = None
    preview: Response | None = None
    native_response: Any | None = None

    for _ in range(MAX_INVALID_TOOL_CALL_RETRIES + 1):
        try:
            native_response = await _get_env_native_response(context, state, prompt, sampling_args)
        except Exception as exc:
            if _is_retryable_tool_parse_error(exc):
                last_parse_error = exc
                continue
            raise

        preview, malformed = _preview_response_from_native_choice(native_response)
        if not malformed:
            return native_response, preview

    if last_parse_error is not None:
        raise ValueError("Exceeded retry budget for malformed tool-call generations.") from last_parse_error
    if preview is not None and _response_has_malformed_tool_calls(preview):
        raise ValueError("Exceeded invalid tool call retries while sampling HTS response.")
    raise RuntimeError("Failed to sample a valid HTS response.")


async def _commit_native_choice_in_place(
    context: RolloutStrategyContext,
    branch: HTSBranch,
    prompt: Messages,
    native_response: Any,
    choice_idx: int = 0,
) -> Response:
    branch.prompt = None
    response = await context.add_native_response(branch.state, prompt, native_response, choice_idx=choice_idx)
    if not await _state_is_completed(context, branch.state):
        branch.prompt = await context.get_prompt_messages(branch.state)
        if await _state_is_completed(context, branch.state):
            branch.prompt = None
    return response


async def _commit_response_in_place(
    context: RolloutStrategyContext,
    branch: HTSBranch,
    prompt: Messages,
    response: Response,
) -> Response:
    branch.prompt = None
    await context.add_model_response(branch.state, prompt, response)
    if not await _state_is_completed(context, branch.state):
        branch.prompt = await context.get_prompt_messages(branch.state)
        if await _state_is_completed(context, branch.state):
            branch.prompt = None
    return response


async def _branch_from_native_choice(
    context: RolloutStrategyContext,
    base_state: State,
    prompt: Messages,
    native_response: Any,
    choice_idx: int = 0,
) -> HTSBranch:
    branched_state = context.clone_state(base_state)
    branch = HTSBranch(state=branched_state)
    await _commit_native_choice_in_place(context, branch, prompt, native_response, choice_idx=choice_idx)
    return branch


def _build_forced_select_response(option_number: int, reasoning: str) -> Response:
    timestamp = time.time_ns()
    return Response(
        id=f"prime-forced-{option_number}-{timestamp}",
        created=int(time.time()),
        model="prime-rl-forced",
        usage=None,
        message=ResponseMessage(
            role="assistant",
            content=reasoning,
            reasoning_content=None,
            finish_reason="tool_calls",
            is_truncated=False,
            tokens=None,
            tool_calls=[
                ToolCall(
                    id=f"prime-tool-{option_number}-{timestamp}",
                    name="select_option",
                    arguments=json.dumps({"option_number": option_number, "reasoning": reasoning}),
                )
            ],
        ),
    )


async def _branch_from_forced_select(
    context: RolloutStrategyContext,
    base_state: State,
    prompt: Messages,
    option_number: int,
    reasoning: str,
) -> HTSBranch:
    branch = HTSBranch(state=context.clone_state(base_state))
    await _commit_response_in_place(
        context,
        branch,
        prompt,
        _build_forced_select_response(option_number=option_number, reasoning=reasoning),
    )
    return branch


async def _finish_branch(
    context: RolloutStrategyContext,
    branch: HTSBranch,
    sampling_args: SamplingArgs,
) -> HTSBranch:
    generation_sampling_args = _merge_sampling_args(sampling_args, {"n": 1})
    while not await _state_is_completed(context, branch.state):
        prompt = await _ensure_prompt(context, branch)
        if prompt is None:
            break
        native_response, _preview = await _sample_valid_native_response(
            context,
            branch.state,
            prompt,
            generation_sampling_args,
        )
        await _commit_native_choice_in_place(context, branch, prompt, native_response)
    await _ensure_completion_rendered(context, branch.state)
    return branch


async def _run_fresh_on_policy_branch(
    context: RolloutStrategyContext,
    generation_sampling_args: SamplingArgs,
) -> HTSBranch:
    branch = HTSBranch(state=await context.init_state(context.group_inputs[0], sampling_args=generation_sampling_args))
    return await _finish_branch(context, branch, generation_sampling_args)


def _select_training_candidates(
    candidates: list[TrainingCandidate],
    target_rollouts: int,
    *,
    allow_duplicate_states: bool,
) -> list[TrainingCandidate]:
    ranked = sorted(candidates, key=_candidate_sort_key, reverse=True)

    selected: list[TrainingCandidate] = []
    seen_signatures: set[str] = set()
    duplicates: list[TrainingCandidate] = []
    for candidate in ranked:
        signature = _state_signature(candidate.branch.state)
        if signature in seen_signatures:
            duplicates.append(candidate)
            continue
        seen_signatures.add(signature)
        selected.append(candidate)
        if len(selected) >= target_rollouts:
            break

    if any(candidate.is_on_policy_child for candidate in ranked) and not any(
        candidate.is_on_policy_child for candidate in selected
    ):
        on_policy_candidate = next(candidate for candidate in ranked if candidate.is_on_policy_child)
        selected = [candidate for candidate in selected if _state_signature(candidate.branch.state) != _state_signature(on_policy_candidate.branch.state)]
        if len(selected) >= target_rollouts:
            selected = selected[: target_rollouts - 1]
        selected.append(on_policy_candidate)
        selected = sorted(selected, key=_candidate_sort_key, reverse=True)

    if allow_duplicate_states and len(selected) < target_rollouts:
        for candidate in duplicates:
            selected.append(candidate)
            if len(selected) >= target_rollouts:
                break

    return selected[:target_rollouts]


async def _run_on_policy_until_first_error(
    context: RolloutStrategyContext,
    generation_sampling_args: SamplingArgs,
) -> FirstErrorTrace:
    branch = HTSBranch(state=await context.init_state(context.group_inputs[0], sampling_args=generation_sampling_args))
    select_points: list[BranchPoint] = []

    while not await _state_is_completed(context, branch.state):
        prompt = await _ensure_prompt(context, branch)
        if prompt is None:
            break

        native_response, response = await _sample_valid_native_response(
            context,
            branch.state,
            prompt,
            _merge_sampling_args(generation_sampling_args, {"n": 1}),
        )
        if _extract_select_option(response) is None:
            await _commit_native_choice_in_place(context, branch, prompt, native_response)
            continue

        branch_point = BranchPoint(
            branch=HTSBranch(state=context.clone_state(branch.state)),
            prompt=prompt,
            response=response,
            native_response=native_response,
        )
        probe_branch = await _branch_from_native_choice(
            context,
            branch.state,
            prompt,
            native_response,
        )
        if not _state_prefix_matches_gold(probe_branch.state):
            return FirstErrorTrace(
                branch=probe_branch,
                divergence_point=branch_point,
                select_points=select_points,
            )

        select_points.append(branch_point)
        branch = probe_branch

    finished_branch = await _finish_branch(context, branch, generation_sampling_args)
    return FirstErrorTrace(branch=finished_branch, select_points=select_points)


async def _judge_prune(
    context: RolloutStrategyContext,
    candidates: list[HTSBranch],
    keep: int,
    judge_temperature: float,
) -> list[HTSBranch]:
    if len(candidates) <= keep:
        return candidates

    navigator = getattr(context.env, "navigator", None)
    product = str(
        candidates[0].state.get("enriched_description")
        or candidates[0].state.get("product_description")
        or ""
    )
    lines = []
    for index, branch in enumerate(candidates, start=1):
        code = str(branch.state.get("final_code") or branch.state.get("chapter_code") or "?")
        trace = _pick_branch_summary(branch.state, navigator)
        lines.append(f"{index}. [{code}] {trace}")

    prompt = (
        "You are pruning HTS classification search trajectories.\n\n"
        f"Product: {product}\n\n"
        "Keep the trajectories most likely to reach the correct HTS code.\n"
        "Prefer deeper, specific paths over shallow generic residual categories.\n"
        "Reply with ONLY the path numbers, comma-separated, best first.\n\n"
        + "\n".join(lines)
    )
    judge_state: State = {"trajectory": []}
    response = await context.client.get_response(
        prompt=[UserMessage(content=prompt)],
        model=context.model,
        sampling_args={"temperature": judge_temperature, "max_tokens": 64},
        state=judge_state,
    )
    ranked_indices = _parse_ranked_indices(_response_text(response), keep)
    if ranked_indices:
        return [candidates[idx] for idx in ranked_indices if idx < len(candidates)]

    return sorted(candidates, key=_choice_sort_key, reverse=True)[:keep]


async def _judge_final(
    context: RolloutStrategyContext,
    candidates: list[HTSBranch],
    keep: int,
    judge_temperature: float,
) -> list[HTSBranch]:
    if len(candidates) <= keep:
        return candidates

    navigator = getattr(context.env, "navigator", None)
    product = str(
        candidates[0].state.get("enriched_description")
        or candidates[0].state.get("product_description")
        or ""
    )
    lines = []
    for index, branch in enumerate(candidates, start=1):
        final_code = str(branch.state.get("final_code") or "?")
        trace = _pick_branch_summary(branch.state, navigator)
        lines.append(f"{index}. Final code: {final_code}\n   Path: {trace}")

    prompt = (
        "You are selecting the best final HTS trajectories.\n\n"
        f"Product: {product}\n\n"
        "Pick the strongest completed rollouts.\n"
        "Reply with ONLY the path numbers, comma-separated, best first.\n\n"
        + "\n".join(lines)
    )
    judge_state: State = {"trajectory": []}
    response = await context.client.get_response(
        prompt=[UserMessage(content=prompt)],
        model=context.model,
        sampling_args={"temperature": judge_temperature, "max_tokens": 64},
        state=judge_state,
    )
    ranked_indices = _parse_ranked_indices(_response_text(response), keep)
    if ranked_indices:
        return [candidates[idx] for idx in ranked_indices if idx < len(candidates)]

    return sorted(candidates, key=_choice_sort_key, reverse=True)[:keep]


def _find_gold_option_number(env: Any, state: State) -> int | None:
    gold_trace = cast(list[dict[str, Any]], state.get("gold_trace", []))
    prefix_depth = _gold_prefix_depth(state)
    if prefix_depth >= len(gold_trace):
        return None
    next_gold = gold_trace[prefix_depth]

    if state.get("phase") == "chapter":
        chapter_options = getattr(env, "chapter_options", None)
        if not isinstance(chapter_options, list):
            return None
        target_code = _normalize_code(next_gold.get("code"))
        for idx, chapter in enumerate(chapter_options, start=1):
            if _normalize_code(chapter.get("code")) == target_code:
                return idx
        return None

    option_node_ids = state.get("option_node_ids", [])
    if not isinstance(option_node_ids, list):
        return None
    target_node_id = next_gold.get("node_id")
    for idx, node_id in enumerate(option_node_ids, start=1):
        if node_id == target_node_id:
            return idx
    return None


async def _collect_select_choices(
    context: RolloutStrategyContext,
    base_state: State,
    prompt: Messages,
    desired: int,
    on_policy_response: Response,
    on_policy_native_response: Any,
    branch_sampling_args: SamplingArgs,
    max_branch_rounds: int,
    enforce_distinct_children: bool,
) -> list[tuple[Any, int, int, str]]:
    collected: list[tuple[Any, int, int, str]] = []
    seen_options: set[int] = set()

    on_policy_pick = _extract_select_option(on_policy_response)
    if on_policy_pick is not None:
        seen_options.add(on_policy_pick[0])
        collected.append((on_policy_native_response, 0, on_policy_pick[0], on_policy_pick[1]))

    max_attempts = max(desired * max(max_branch_rounds, 1), desired)
    attempts = 0
    while len(collected) < desired and attempts < max_attempts:
        attempts += 1
        try:
            native_response, response = await _sample_valid_native_response(
                context,
                base_state,
                prompt,
                _merge_sampling_args(branch_sampling_args, {"n": 1}),
            )
        except ValueError:
            continue

        select_pick = _extract_select_option(response)
        if select_pick is None:
            continue
        option_number, reasoning = select_pick
        if enforce_distinct_children and option_number in seen_options:
            continue
        seen_options.add(option_number)
        collected.append((native_response, 0, option_number, reasoning))

    return collected[:desired]


async def _expand_branch_point(
    context: RolloutStrategyContext,
    branch_point: BranchPoint,
    *,
    desired: int,
    generation_sampling_args: SamplingArgs,
    branch_sampling_args: SamplingArgs,
    max_branch_rounds: int,
    enforce_distinct_children: bool,
    force_gold_branch: bool,
    force_legal_siblings: bool,
) -> list[TrainingCandidate]:
    on_policy_pick = _extract_select_option(branch_point.response)
    on_policy_option = on_policy_pick[0] if on_policy_pick is not None else None
    gold_option = _find_gold_option_number(context.env, branch_point.branch.state)
    branch_depth = _branch_point_depth(branch_point)

    choices = await _collect_select_choices(
        context=context,
        base_state=branch_point.branch.state,
        prompt=branch_point.prompt,
        desired=max(desired, 1),
        on_policy_response=branch_point.response,
        on_policy_native_response=branch_point.native_response,
        branch_sampling_args=branch_sampling_args,
        max_branch_rounds=max_branch_rounds,
        enforce_distinct_children=enforce_distinct_children,
    )

    candidates: list[TrainingCandidate] = []
    sampled_options: set[int] = set()
    for native_response, choice_idx, option_number, _ in choices:
        finished = await _finish_branch(
            context,
            await _branch_from_native_choice(
                context,
                branch_point.branch.state,
                branch_point.prompt,
                native_response,
                choice_idx=choice_idx,
            ),
            generation_sampling_args,
        )
        sampled_options.add(option_number)
        candidates.append(
            TrainingCandidate(
                branch=finished,
                option_number=option_number,
                is_on_policy_child=option_number == on_policy_option,
                is_forced_child=False,
                branched_from_depth=branch_depth,
            )
        )

    if force_gold_branch and gold_option is not None and gold_option not in sampled_options:
        forced_gold_branch = await _finish_branch(
            context,
            await _branch_from_forced_select(
                context,
                branch_point.branch.state,
                branch_point.prompt,
                option_number=gold_option,
                reasoning="Exploring the gold branch at the first divergence for targeted HTS training.",
            ),
            generation_sampling_args,
        )
        sampled_options.add(gold_option)
        candidates.append(
            TrainingCandidate(
                branch=forced_gold_branch,
                option_number=gold_option,
                is_on_policy_child=gold_option == on_policy_option,
                is_forced_child=True,
                branched_from_depth=branch_depth,
            )
        )

    if force_legal_siblings and len(candidates) < desired:
        legal_options = _get_legal_option_numbers(context.env, branch_point.branch.state)
        for option_number in legal_options:
            if option_number in sampled_options:
                continue
            if len(candidates) >= desired:
                break
            forced_branch = await _finish_branch(
                context,
                await _branch_from_forced_select(
                    context,
                    branch_point.branch.state,
                    branch_point.prompt,
                    option_number=option_number,
                    reasoning="Exploring an alternate legal child from the same HTS branch point for training.",
                ),
                generation_sampling_args,
            )
            sampled_options.add(option_number)
            candidates.append(
                TrainingCandidate(
                    branch=forced_branch,
                    option_number=option_number,
                    is_on_policy_child=option_number == on_policy_option,
                    is_forced_child=True,
                    branched_from_depth=branch_depth,
                )
            )

    return candidates


async def _advance_to_next_select(
    context: RolloutStrategyContext,
    branch: HTSBranch,
    generation_sampling_args: SamplingArgs,
) -> BranchPoint | None:
    while not await _state_is_completed(context, branch.state):
        prompt = await _ensure_prompt(context, branch)
        if prompt is None:
            return None

        native_response, response = await _sample_valid_native_response(
            context,
            branch.state,
            prompt,
            generation_sampling_args,
        )
        if _extract_select_option(response) is not None:
            return BranchPoint(branch=branch, prompt=prompt, response=response, native_response=native_response)

        await _commit_native_choice_in_place(context, branch, prompt, native_response)

    return None


def _group_inputs_match(context: RolloutStrategyContext) -> bool:
    first = context.group_inputs[0]
    for other in context.group_inputs[1:]:
        if other.get("example_id") != first.get("example_id"):
            return False
        if other.get("task") != first.get("task"):
            return False
    return True


async def _run_agent_beam(
    context: RolloutStrategyContext,
    target_rollouts: int,
    beam_width: int,
    branch_factor: int,
    generation_sampling_args: SamplingArgs,
    branch_sampling_args: SamplingArgs,
    judge_temperature: float,
    max_branch_rounds: int,
    enforce_distinct_children: bool,
) -> list[State]:
    root_branch = HTSBranch(state=await context.init_state(context.group_inputs[0], sampling_args=generation_sampling_args))
    active: list[HTSBranch] = [root_branch]
    completed: list[HTSBranch] = []
    max_levels = max(beam_width * 4, target_rollouts * 2)

    for _ in range(max_levels):
        if not active:
            break

        expanded_pool: list[HTSBranch] = []
        for branch in active:
            branch_point = await _advance_to_next_select(context, branch, generation_sampling_args)
            if branch_point is None:
                await _ensure_completion_rendered(context, branch.state)
                completed.append(branch)
                continue

            choices = await _collect_select_choices(
                context=context,
                base_state=branch_point.branch.state,
                prompt=branch_point.prompt,
                desired=max(branch_factor, 1),
                on_policy_response=branch_point.response,
                on_policy_native_response=branch_point.native_response,
                branch_sampling_args=branch_sampling_args,
                max_branch_rounds=max_branch_rounds,
                enforce_distinct_children=enforce_distinct_children,
            )
            if not choices:
                await _commit_native_choice_in_place(
                    context,
                    branch_point.branch,
                    branch_point.prompt,
                    branch_point.native_response,
                )
                expanded_pool.append(branch_point.branch)
                continue

            for native_response, choice_idx, _, _ in choices:
                expanded_pool.append(
                    await _branch_from_native_choice(
                        context,
                        branch_point.branch.state,
                        branch_point.prompt,
                        native_response,
                        choice_idx=choice_idx,
                    )
                )

        pool = completed + expanded_pool
        if len(pool) > beam_width:
            pool = await _judge_prune(context, pool, keep=beam_width, judge_temperature=judge_temperature)

        active = []
        completed = []
        for branch in pool:
            if await _state_is_completed(context, branch.state):
                await _ensure_completion_rendered(context, branch.state)
                completed.append(branch)
            else:
                active.append(branch)

        if len(completed) >= target_rollouts and not active:
            break

    final_pool = completed + [await _finish_branch(context, branch, generation_sampling_args) for branch in active]
    final_pool = await _judge_final(
        context,
        final_pool,
        keep=min(target_rollouts, len(final_pool)),
        judge_temperature=judge_temperature,
    )

    if not final_pool:
        fallback_states = await context.default_group(
            [context.group_inputs[0] for _ in range(target_rollouts)],
            sampling_args=generation_sampling_args,
        )
        for state in fallback_states:
            await _ensure_completion_rendered(context, state)
        return fallback_states[:target_rollouts]

    if len(final_pool) < target_rollouts:
        best_branch = final_pool[0]
        while len(final_pool) < target_rollouts:
            duplicated = context.clone_state(best_branch.state)
            await _ensure_completion_rendered(context, duplicated)
            final_pool.append(HTSBranch(state=duplicated))

    return [branch.state for branch in final_pool[:target_rollouts]]


async def _run_first_error_branch(
    context: RolloutStrategyContext,
    target_rollouts: int,
    branch_factor: int,
    generation_sampling_args: SamplingArgs,
    branch_sampling_args: SamplingArgs,
    max_branch_rounds: int,
    enforce_distinct_children: bool,
    force_gold_branch: bool,
) -> list[State]:
    trace = await _run_on_policy_until_first_error(context, generation_sampling_args)
    divergence_point = trace.divergence_point
    candidates: list[TrainingCandidate] = []

    if divergence_point is not None:
        candidates.extend(
            await _expand_branch_point(
                context,
                divergence_point,
                desired=max(branch_factor, target_rollouts, 1),
                generation_sampling_args=generation_sampling_args,
                branch_sampling_args=branch_sampling_args,
                max_branch_rounds=max_branch_rounds,
                enforce_distinct_children=enforce_distinct_children,
                force_gold_branch=force_gold_branch,
                force_legal_siblings=True,
            )
        )
        branch_seed_points = list(reversed(trace.select_points or []))
    else:
        candidates.append(
            TrainingCandidate(
                branch=trace.branch,
                option_number=None,
                is_on_policy_child=True,
                is_forced_child=False,
                branched_from_depth=None,
            )
        )
        branch_seed_points = list(reversed(trace.select_points or []))

    selected = _select_training_candidates(candidates, target_rollouts, allow_duplicate_states=False)
    for branch_point in branch_seed_points:
        if len(selected) >= target_rollouts:
            break
        candidates.extend(
            await _expand_branch_point(
                context,
                branch_point,
                desired=max(branch_factor, target_rollouts, 1),
                generation_sampling_args=generation_sampling_args,
                branch_sampling_args=branch_sampling_args,
                max_branch_rounds=max_branch_rounds,
                enforce_distinct_children=enforce_distinct_children,
                force_gold_branch=False,
                force_legal_siblings=True,
            )
        )
        selected = _select_training_candidates(candidates, target_rollouts, allow_duplicate_states=False)

    backfill_attempts = 0
    while len(selected) < target_rollouts and backfill_attempts < target_rollouts * 2:
        backfill_attempts += 1
        backfill_branch = await _run_fresh_on_policy_branch(context, generation_sampling_args)
        candidates.append(
            TrainingCandidate(
                branch=backfill_branch,
                option_number=None,
                is_on_policy_child=divergence_point is None,
                is_forced_child=False,
                branched_from_depth=None,
            )
        )
        selected = _select_training_candidates(candidates, target_rollouts, allow_duplicate_states=False)

    if len(selected) < target_rollouts:
        selected = _select_training_candidates(candidates, target_rollouts, allow_duplicate_states=True)

    gold_option = _find_gold_option_number(context.env, divergence_point.branch.state) if divergence_point is not None else None
    sampled_options = {
        candidate.option_number
        for candidate in candidates
        if candidate.option_number is not None and not candidate.is_forced_child
    }
    gold_child_sampled = float(gold_option in sampled_options) if gold_option is not None else 0.0
    return_states: list[State] = []
    for rank, candidate in enumerate(selected[:target_rollouts], start=1):
        _update_strategy_metrics(
            candidate.branch.state,
            policy="first_error_branch",
            divergence_found=divergence_point is not None,
            branched_from_depth=candidate.branched_from_depth,
            returned_rank=rank,
            branch_option_number=candidate.option_number,
            is_on_policy_child=candidate.is_on_policy_child,
            is_forced_child=candidate.is_forced_child,
        )
        metrics = candidate.branch.state.get("metrics")
        if isinstance(metrics, dict):
            metrics["strategy/gold_option_number"] = float(gold_option) if gold_option is not None else -1.0
            metrics["strategy/gold_child_sampled"] = gold_child_sampled
        return_states.append(candidate.branch.state)
    return return_states


async def run_hts_search(
    context: RolloutStrategyContext,
    *,
    policy: str = "agent_beam",
    beam_width: int | None = None,
    branch_factor: int | None = None,
    branch_temperature: float | None = None,
    judge_temperature: float = 0.0,
    sampling_overrides: dict[str, Any] | None = None,
    branch_sampling_overrides: dict[str, Any] | None = None,
    max_branch_rounds: int = 3,
    enforce_distinct_children: bool = True,
    force_gold_branch: bool = True,
) -> list[State]:
    if not _group_inputs_match(context):
        raise ValueError("HTS custom rollout strategies expect all group inputs to refer to the same example.")

    target_rollouts = context.rollouts_per_example
    beam_width = beam_width or target_rollouts
    branch_factor = branch_factor or target_rollouts

    generation_sampling_args = _merge_sampling_args(context.sampling_args, sampling_overrides, n=1)
    branch_sampling_args = _merge_sampling_args(
        generation_sampling_args,
        branch_sampling_overrides,
        temperature=branch_temperature if branch_temperature is not None else generation_sampling_args.get("temperature"),
    )

    if policy == "agent_beam":
        states = await _run_agent_beam(
            context=context,
            target_rollouts=target_rollouts,
            beam_width=beam_width,
            branch_factor=branch_factor,
            generation_sampling_args=generation_sampling_args,
            branch_sampling_args=branch_sampling_args,
            judge_temperature=judge_temperature,
            max_branch_rounds=max_branch_rounds,
            enforce_distinct_children=enforce_distinct_children,
        )
    elif policy == "first_error_branch":
        states = await _run_first_error_branch(
            context=context,
            target_rollouts=target_rollouts,
            branch_factor=branch_factor,
            generation_sampling_args=generation_sampling_args,
            branch_sampling_args=branch_sampling_args,
            max_branch_rounds=max_branch_rounds,
            enforce_distinct_children=enforce_distinct_children,
            force_gold_branch=force_gold_branch,
        )
    else:
        raise ValueError(f"Unsupported HTS rollout policy: {policy}")

    for state in states:
        metrics = state.get("metrics")
        if not isinstance(metrics, dict):
            metrics = {}
            state["metrics"] = metrics

        timing = state.get("timing")
        if isinstance(timing, dict) and timing.get("start_time") is not None:
            metrics["strategy/elapsed_ms"] = (time.time() - timing["start_time"]) * 1000
        await _ensure_completion_rendered(context, state)
    return states


async def run_agent_beam(context: RolloutStrategyContext, **kwargs) -> list[State]:
    return await run_hts_search(context, policy="agent_beam", **kwargs)


async def run_first_error_branch(context: RolloutStrategyContext, **kwargs) -> list[State]:
    return await run_hts_search(context, policy="first_error_branch", **kwargs)
