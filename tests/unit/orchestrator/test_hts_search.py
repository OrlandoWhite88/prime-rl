from __future__ import annotations

import json
import time
from copy import deepcopy
from dataclasses import dataclass
from typing import Any

import pytest
from verifiers.types import Response, ResponseMessage, State, ToolCall, Usage

from prime_rl.orchestrator.strategies.hts_search import (
    HTSBranch,
    TrainingCandidate,
    _select_training_candidates,
    _training_branch_sort_key,
    run_hts_search,
)


def make_select_response(option_number: int, reasoning: str = "") -> Response:
    return Response(
        id=f"resp-{option_number}",
        created=0,
        model="fake-model",
        usage=Usage(
            prompt_tokens=10,
            reasoning_tokens=0,
            completion_tokens=5,
            total_tokens=15,
        ),
        message=ResponseMessage(
            role="assistant",
            content=reasoning,
            tool_calls=[
                ToolCall(
                    id=f"tool-{option_number}",
                    name="select_option",
                    arguments=json.dumps(
                        {
                            "option_number": option_number,
                            "reasoning": reasoning or f"pick {option_number}",
                        }
                    ),
                )
            ],
            finish_reason="tool_calls",
            is_truncated=False,
            tokens=None,
        ),
    )


def make_invalid_select_response(arguments: str) -> Response:
    return Response(
        id="resp-invalid",
        created=0,
        model="fake-model",
        usage=Usage(
            prompt_tokens=10,
            reasoning_tokens=0,
            completion_tokens=5,
            total_tokens=15,
        ),
        message=ResponseMessage(
            role="assistant",
            content="invalid",
            tool_calls=[
                ToolCall(
                    id="tool-invalid",
                    name="select_option",
                    arguments=arguments,
                )
            ],
            finish_reason="tool_calls",
            is_truncated=False,
            tokens=None,
        ),
    )


def make_text_response(content: str) -> Response:
    return Response(
        id="text-response",
        created=0,
        model="fake-model",
        usage=Usage(
            prompt_tokens=4,
            reasoning_tokens=0,
            completion_tokens=2,
            total_tokens=6,
        ),
        message=ResponseMessage(
            role="assistant",
            content=content,
            tool_calls=None,
            finish_reason="stop",
            is_truncated=False,
            tokens=None,
        ),
    )


@dataclass
class FakeNativeResponse:
    choices: list[Response]

    def model_copy(self, update: dict[str, Any]):
        return FakeNativeResponse(choices=update.get("choices", self.choices))


class FakeJudgeClient:
    def __init__(self, replies: list[str] | None = None):
        self.replies = replies or []

    async def get_response(self, prompt, model, sampling_args, tools=None, **kwargs):
        reply = self.replies.pop(0) if self.replies else "1"
        return make_text_response(reply)


class FakeHTSContext:
    def __init__(self, group_inputs: list[dict[str, Any]], judge_replies: list[str] | None = None):
        self.group_inputs = group_inputs
        self.client = FakeJudgeClient(judge_replies)
        self.env = type(
            "FakeEnv",
            (),
            {
                "navigator": None,
                "chapter_options": [
                    {"code": "01", "description": "chapter 1"},
                    {"code": "02", "description": "chapter 2"},
                    {"code": "03", "description": "chapter 3"},
                ],
            },
        )()
        self.model = "fake-model"
        self.sampling_args = {"temperature": 1.0}
        self.rollouts_per_example = len(group_inputs)
        self.prompt_calls: dict[str, int] = {}

    async def init_state(self, rollout_input, sampling_args=None):
        state = State(input=deepcopy(rollout_input))
        state["cursor"] = "root"
        state["pred_trace"] = []
        state["gold_trace"] = [
            {"kind": "chapter", "code": "01", "node_id": -1},
            {"kind": "code", "code": "0101", "node_id": 101},
        ]
        state["phase"] = "chapter"
        state["option_node_ids"] = []
        state["done"] = False
        state["final_code"] = ""
        state["is_completed"] = False
        state["tool_defs"] = []
        state["trajectory"] = []
        state["completion"] = None
        state["metrics"] = {}
        state["sampling_args"] = sampling_args or {}
        state["timing"] = {"start_time": time.time()}
        state["enriched_description"] = "test product"
        state["product_description"] = "test product"
        return state

    def clone_state(self, state):
        return deepcopy(state)

    async def is_completed(self, state):
        return bool(state.get("is_completed"))

    async def get_prompt_messages(self, state):
        return [{"role": "user", "content": state["cursor"]}]

    async def get_native_response(self, prompt_messages, sampling_args=None, tools=None, state=None, **kwargs):
        prompt_key = prompt_messages[0]["content"]
        n = int((sampling_args or {}).get("n", 1))
        self.prompt_calls[prompt_key] = self.prompt_calls.get(prompt_key, 0) + 1
        call_idx = self.prompt_calls[prompt_key]
        if prompt_key == "root":
            if n == 1:
                option = [1, 1, 2, 3][min(call_idx - 1, 3)]
                options = [option]
            else:
                options = [1, 2, 3][:n]
        elif prompt_key == "second":
            if n == 1:
                option = [2, 2, 1, 3][min(call_idx - 1, 3)]
                options = [option]
            else:
                options = [2, 1, 3][:n]
        else:
            options = [1]
        return FakeNativeResponse(
            choices=[make_select_response(option, reasoning=f"choose {option}") for option in options]
        )

    async def response_from_native(self, native_response, choice_idx=0):
        return native_response.choices[choice_idx]

    async def responses_from_native(self, native_response):
        return list(native_response.choices)

    async def add_native_response(self, state, prompt_messages, native_response, choice_idx=0):
        response = native_response.choices[choice_idx]
        return await self.add_model_response(state, prompt_messages, response)

    async def add_model_response(self, state, prompt_messages, response):
        tool_call = response.message.tool_calls[0]
        args = json.loads(tool_call.arguments)
        option_number = int(args["option_number"])

        if state["cursor"] == "root":
            state["pred_trace"].append({"kind": "chapter", "code": f"{option_number:02d}", "node_id": -1})
            if option_number == 1:
                state["cursor"] = "second"
                state["phase"] = "navigate"
                state["option_node_ids"] = [101, 199, 188]
            else:
                state["done"] = True
                state["final_code"] = f"{option_number:02d}"
                state["is_completed"] = True
        elif state["cursor"] == "second":
            code_map = {1: "0101", 2: "0199", 3: "0188"}
            node_map = {1: 101, 2: 199, 3: 188}
            state["pred_trace"].append({"kind": "code", "code": code_map[option_number], "node_id": node_map[option_number]})
            state["done"] = True
            state["final_code"] = code_map[option_number]
            state["is_completed"] = True
            state["option_node_ids"] = []

        state["trajectory"].append(
            {
                "prompt": prompt_messages,
                "completion": [response.message],
                "response": response,
                "tokens": None,
                "reward": None,
                "advantage": None,
                "is_truncated": False,
                "trajectory_id": "fake",
                "extras": {},
            }
        )
        return response

    async def render_completion(self, state):
        state["completion"] = [{"role": "assistant", "content": state.get("final_code", "")}]
        state["prime_completion_rendered"] = True

    async def default_group(self, group_inputs, sampling_args=None):
        outputs = []
        for rollout_input in group_inputs:
            state = await self.init_state(rollout_input, sampling_args=sampling_args)
            state["pred_trace"] = deepcopy(state["gold_trace"])
            state["done"] = True
            state["final_code"] = "0101"
            state["is_completed"] = True
            await self.render_completion(state)
            outputs.append(state)
        return outputs


class PerfectOnPolicyHTSContext(FakeHTSContext):
    def __init__(self, group_inputs: list[dict[str, Any]]):
        super().__init__(group_inputs)
        self.branch_sampled = False
        self.state_prompt_history: dict[int, set[str]] = {}

    async def get_native_response(self, prompt_messages, sampling_args=None, tools=None, state=None, **kwargs):
        prompt_key = prompt_messages[0]["content"]
        n = int((sampling_args or {}).get("n", 1))
        if state is not None:
            state_id = id(state)
            seen_prompts = self.state_prompt_history.setdefault(state_id, set())
            if prompt_key in seen_prompts:
                self.branch_sampled = True
            seen_prompts.add(prompt_key)
        if prompt_key == "root":
            options = [1] * n
        elif prompt_key == "second":
            options = [1] * n
        else:
            options = [1] * n
        return FakeNativeResponse(
            choices=[make_select_response(option, reasoning=f"choose {option}") for option in options]
        )


class MalformedBranchChoiceHTSContext(FakeHTSContext):
    async def get_native_response(self, prompt_messages, sampling_args=None, tools=None, state=None, **kwargs):
        prompt_key = prompt_messages[0]["content"]
        n = int((sampling_args or {}).get("n", 1))
        self.prompt_calls[prompt_key] = self.prompt_calls.get(prompt_key, 0) + 1
        call_idx = self.prompt_calls[prompt_key]
        if prompt_key == "root":
            options = [1] if n == 1 else [1, 2, 3][:n]
            return FakeNativeResponse(
                choices=[make_select_response(option, reasoning=f"choose {option}") for option in options]
            )
        if prompt_key == "second" and n == 1:
            if call_idx == 1:
                return FakeNativeResponse(choices=[make_select_response(2, reasoning="choose 2")])
            if call_idx == 2:
                return FakeNativeResponse(choices=[make_invalid_select_response('{"option_number": 2, "reasoning": "bad')])
            if call_idx == 3:
                return FakeNativeResponse(choices=[make_select_response(1, reasoning="choose 1")])
            return FakeNativeResponse(choices=[make_select_response(2, reasoning="choose 2")])
        if prompt_key == "second" and n > 1:
            return FakeNativeResponse(
                choices=[
                    make_invalid_select_response('{"option_number": 2, "reasoning": "bad'),
                    make_select_response(1, reasoning="choose 1"),
                    make_select_response(2, reasoning="choose 2"),
                ][:n]
            )
        return await super().get_native_response(prompt_messages, sampling_args=sampling_args, tools=tools, state=state, **kwargs)


class MissesGoldChildHTSContext(FakeHTSContext):
    async def get_native_response(self, prompt_messages, sampling_args=None, tools=None, state=None, **kwargs):
        prompt_key = prompt_messages[0]["content"]
        self.prompt_calls[prompt_key] = self.prompt_calls.get(prompt_key, 0) + 1
        call_idx = self.prompt_calls[prompt_key]
        if prompt_key == "root":
            return FakeNativeResponse(choices=[make_select_response(1, reasoning="choose 1")])
        if prompt_key == "second":
            option = [2, 3, 2, 3][min(call_idx - 1, 3)]
            return FakeNativeResponse(choices=[make_select_response(option, reasoning=f"choose {option}")])
        return await super().get_native_response(prompt_messages, sampling_args=sampling_args, tools=tools, state=state, **kwargs)


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.mark.anyio
async def test_run_hts_search_rejects_mixed_group_inputs():
    context = FakeHTSContext(
        [
            {"example_id": 1, "task": "hts", "prompt": []},
            {"example_id": 2, "task": "hts", "prompt": []},
        ]
    )

    with pytest.raises(ValueError, match="same example"):
        await run_hts_search(context)


@pytest.mark.anyio
async def test_first_error_branch_branches_at_first_divergence():
    context = FakeHTSContext(
        [{"example_id": 1, "task": "hts", "prompt": []} for _ in range(3)],
    )

    states = await run_hts_search(
        context,
        policy="first_error_branch",
        branch_factor=3,
        max_branch_rounds=2,
    )

    assert len(states) == 3
    assert [state["final_code"] for state in states] == ["0101", "0199", "0188"]
    assert [state["metrics"]["strategy/exact_match"] for state in states] == [1.0, 0.0, 0.0]
    assert all(state["metrics"]["strategy/divergence_found"] == 1.0 for state in states)
    assert all(state["completion"] for state in states)


@pytest.mark.anyio
async def test_agent_beam_keeps_multiple_open_rollouts():
    context = FakeHTSContext(
        [{"example_id": 1, "task": "hts", "prompt": []} for _ in range(3)],
        judge_replies=["4,1,2"],
    )

    states = await run_hts_search(
        context,
        policy="agent_beam",
        beam_width=5,
        branch_factor=3,
        max_branch_rounds=2,
    )

    assert len(states) == 3
    assert [state["final_code"] for state in states] == ["0101", "02", "03"]
    assert all(state["completion"] for state in states)


@pytest.mark.anyio
async def test_first_error_branch_branches_from_deepest_correct_state_when_on_policy_path_is_correct():
    context = PerfectOnPolicyHTSContext(
        [{"example_id": 1, "task": "hts", "prompt": []} for _ in range(3)],
    )

    states = await run_hts_search(
        context,
        policy="first_error_branch",
        branch_factor=5,
        max_branch_rounds=3,
    )

    assert len(states) == 3
    assert [state["final_code"] for state in states] == ["0101", "0199", "0188"]
    assert context.branch_sampled is True
    assert all(state["metrics"]["strategy/divergence_found"] == 0.0 for state in states)


@pytest.mark.anyio
async def test_first_error_branch_skips_malformed_branch_choices():
    context = MalformedBranchChoiceHTSContext(
        [{"example_id": 1, "task": "hts", "prompt": []} for _ in range(3)],
    )

    states = await run_hts_search(
        context,
        policy="first_error_branch",
        branch_factor=3,
        max_branch_rounds=2,
    )

    assert len(states) == 3
    assert [state["final_code"] for state in states] == ["0101", "0199", "0188"]
    assert all(state["completion"] for state in states)


@pytest.mark.anyio
async def test_first_error_branch_forces_gold_child_when_sampling_misses_it():
    context = MissesGoldChildHTSContext(
        [{"example_id": 1, "task": "hts", "prompt": []} for _ in range(3)],
    )

    states = await run_hts_search(
        context,
        policy="first_error_branch",
        branch_factor=3,
        max_branch_rounds=2,
        force_gold_branch=True,
    )

    assert len(states) == 3
    assert [state["final_code"] for state in states] == ["0101", "0199", "0188"]
    assert states[0]["metrics"]["strategy/is_forced_child"] == 1.0
    assert states[0]["metrics"]["strategy/exact_match"] == 1.0


def test_training_branch_sort_key_prefers_completed_rollouts():
    incomplete_state = State(
        pred_trace=[
            {"kind": "chapter", "code": "29", "node_id": -1},
            {"kind": "code", "code": "2935", "node_id": 2935},
            {"kind": "code", "code": "293590", "node_id": 293590},
        ],
        gold_trace=[
            {"kind": "chapter", "code": "29", "node_id": -1},
            {"kind": "code", "code": "2935", "node_id": 2935},
            {"kind": "code", "code": "2935909500", "node_id": 2935909500},
        ],
        final_code="",
        done=False,
        is_completed=True,
        gold_code="2935.90.9500",
    )
    complete_wrong_state = State(
        pred_trace=[
            {"kind": "chapter", "code": "29", "node_id": -1},
            {"kind": "code", "code": "2905", "node_id": 2905},
            {"kind": "code", "code": "2905440000", "node_id": 2905440000},
        ],
        gold_trace=incomplete_state["gold_trace"],
        final_code="2905.44.0000",
        done=True,
        is_completed=True,
        gold_code="2935.90.9500",
    )

    assert _training_branch_sort_key(HTSBranch(state=complete_wrong_state)) > _training_branch_sort_key(
        HTSBranch(state=incomplete_state)
    )


def test_select_training_candidates_prefers_unique_terminal_states():
    exact_branch = TrainingCandidate(
        branch=HTSBranch(
            state=State(
                pred_trace=[{"kind": "code", "code": "0101", "node_id": 101}],
                gold_trace=[{"kind": "code", "code": "0101", "node_id": 101}],
                final_code="0101",
                done=True,
                is_completed=True,
                gold_code="0101",
            )
        ),
        option_number=1,
        is_on_policy_child=True,
        is_forced_child=False,
        branched_from_depth=1,
    )
    duplicate_exact = TrainingCandidate(
        branch=HTSBranch(
            state=State(
                pred_trace=[{"kind": "code", "code": "0101", "node_id": 101}],
                gold_trace=[{"kind": "code", "code": "0101", "node_id": 101}],
                final_code="0101",
                done=True,
                is_completed=True,
                gold_code="0101",
            )
        ),
        option_number=1,
        is_on_policy_child=False,
        is_forced_child=True,
        branched_from_depth=1,
    )
    alternate_branch = TrainingCandidate(
        branch=HTSBranch(
            state=State(
                pred_trace=[{"kind": "code", "code": "0199", "node_id": 199}],
                gold_trace=[{"kind": "code", "code": "0101", "node_id": 101}],
                final_code="0199",
                done=True,
                is_completed=True,
                gold_code="0101",
            )
        ),
        option_number=2,
        is_on_policy_child=False,
        is_forced_child=False,
        branched_from_depth=1,
    )

    selected = _select_training_candidates(
        [exact_branch, duplicate_exact, alternate_branch],
        target_rollouts=2,
        allow_duplicate_states=False,
    )

    assert [candidate.branch.state["final_code"] for candidate in selected] == ["0101", "0199"]
