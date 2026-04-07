import asyncio
from typing import Any

import pytest
import verifiers as vf
from datasets import Dataset
from pydantic import BaseModel, ValidationError
from verifiers.clients.client import Client
from verifiers.envs.multiturn_env import MultiTurnEnv
from verifiers.types import Response, ResponseMessage, ResponseTokens, RolloutInput, Tool, Usage

from prime_rl.configs.orchestrator import CustomRolloutStrategyConfig, EnvConfig, OrchestratorConfig
from prime_rl.orchestrator.rollout_strategy import (
    PRIME_ROLLOUT_STRATEGY_ATTR,
    RolloutStrategyContext,
    apply_verifiers_rollout_strategy_patch,
    resolve_import_path,
)

apply_verifiers_rollout_strategy_patch()


class FakeNativeLogprob(BaseModel):
    logprob: float


class FakeNativeLogprobs(BaseModel):
    content: list[FakeNativeLogprob]


class FakeNativeMessage(BaseModel):
    content: str


class FakeNativeChoice(BaseModel):
    message: FakeNativeMessage
    finish_reason: str | None = "stop"
    token_ids: list[int]
    logprobs: FakeNativeLogprobs | None = None


class FakeNativeUsage(BaseModel):
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


class FakeNativeResponse(BaseModel):
    id: str = "resp_1"
    created: int = 0
    model: str = "fake-model"
    usage: FakeNativeUsage | None = None
    prompt_token_ids: list[int] = []
    choices: list[FakeNativeChoice]


class FakeClient(Client[object, list[dict[str, Any]], FakeNativeResponse, dict[str, Any]]):
    def setup_client(self, config):
        return object()

    async def to_native_tool(self, tool: Tool) -> dict[str, Any]:
        return {"name": tool.name}

    async def to_native_prompt(self, messages) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        native_messages = []
        for message in messages:
            role = message["role"] if isinstance(message, dict) else message.role
            content = message["content"] if isinstance(message, dict) else message.content
            native_messages.append({"role": role, "content": content})
        return native_messages, {}

    async def get_native_response(
        self,
        prompt: list[dict[str, Any]],
        model: str,
        sampling_args: dict[str, Any],
        tools: list[dict[str, Any]] | None = None,
        **kwargs,
    ) -> FakeNativeResponse:
        del model, sampling_args, tools, kwargs
        prompt_text = str(prompt[-1]["content"])
        return FakeNativeResponse(
            prompt_token_ids=[101, 102],
            usage=FakeNativeUsage(prompt_tokens=2, completion_tokens=1, total_tokens=3),
            choices=[
                FakeNativeChoice(
                    message=FakeNativeMessage(content=f"{prompt_text} -> completion"),
                    token_ids=[len(prompt_text)],
                    logprobs=FakeNativeLogprobs(content=[FakeNativeLogprob(logprob=-0.25)]),
                )
            ],
        )

    async def raise_from_native_response(self, response: FakeNativeResponse) -> None:
        if len(response.choices) != 1:
            raise ValueError("expected exactly one choice")
        if not response.choices[0].message.content:
            raise ValueError("missing completion content")

    async def from_native_response(self, response: FakeNativeResponse) -> Response:
        choice = response.choices[0]
        usage = None
        if response.usage is not None:
            usage = Usage(
                prompt_tokens=response.usage.prompt_tokens,
                reasoning_tokens=0,
                completion_tokens=response.usage.completion_tokens,
                total_tokens=response.usage.total_tokens,
            )
        return Response(
            id=response.id,
            created=response.created,
            model=response.model,
            usage=usage,
            message=ResponseMessage(
                content=choice.message.content,
                reasoning_content=None,
                finish_reason=choice.finish_reason,
                is_truncated=choice.finish_reason == "length",
                tokens=ResponseTokens(
                    prompt_ids=response.prompt_token_ids,
                    prompt_mask=[0] * len(response.prompt_token_ids),
                    completion_ids=choice.token_ids,
                    completion_mask=[1] * len(choice.token_ids),
                    completion_logprobs=[
                        logprob.logprob for logprob in (choice.logprobs.content if choice.logprobs else [])
                    ],
                    routed_experts=None,
                ),
                tool_calls=None,
            ),
        )

    async def close(self) -> None:
        return None


class DummySearchEnv(MultiTurnEnv):
    def __init__(self):
        dataset = Dataset.from_list(
            [{"prompt": [{"role": "user", "content": "seed"}], "task": "test", "example_id": 0}]
        )
        super().__init__(dataset=dataset, max_turns=1, score_rollouts=False, env_id="test-env")

    async def env_response(self, messages, state, **kwargs):
        del messages, state, kwargs
        return []


class SetupTrackingEnv(DummySearchEnv):
    async def setup_state(self, state):
        state["setup_called"] = True
        state["setup_marker"] = "ready"
        return await super().setup_state(state)


def make_rollout_input(example_id: int, prompt_text: str) -> RolloutInput:
    return RolloutInput(
        prompt=[{"role": "user", "content": prompt_text}],
        task="test",
        example_id=example_id,
    )


async def _dummy_custom_rollout_strategy(
    context: RolloutStrategyContext,
    beam_width: int = 2,
) -> list[vf.State]:
    del beam_width
    states = []
    for rollout_input in context.group_inputs:
        state = await context.init_state(rollout_input)
        prompt_messages = await context.get_prompt_messages(state)
        native_response = await context.get_native_response(
            prompt_messages,
            sampling_args=context.merge_sampling_args(
                n=1,
                extra_body={"use_beam_search": True, "best_of": 2},
            ),
            state=state,
        )
        await context.add_native_response(state, prompt_messages, native_response)
        assert await context.is_completed(state)
        await context.render_completion(state)
        states.append(state)
    return states


def test_custom_rollout_strategy_rejects_external_env_servers():
    with pytest.raises(ValidationError):
        OrchestratorConfig(
            env=[EnvConfig(address="tcp://127.0.0.1:7777")],
            rollout_strategy=CustomRolloutStrategyConfig(
                import_path="tests.unit.orchestrator.test_rollout_strategy._dummy_custom_rollout_strategy"
            ),
        )


def test_resolve_import_path_supports_colon_syntax():
    resolved = resolve_import_path("tests.unit.orchestrator.test_rollout_strategy:_dummy_custom_rollout_strategy")
    assert callable(resolved)
    assert resolved.__name__ == "_dummy_custom_rollout_strategy"


def test_rollout_strategy_context_splits_multi_choice_native_responses():
    async def run() -> None:
        env = DummySearchEnv()
        client = FakeClient(object())
        context = RolloutStrategyContext(
            env=env,
            client=client,
            model="fake-model",
            sampling_args={"temperature": 1.0, "extra_body": {"return_token_ids": True}},
            group_inputs=[],
        )

        native_response = FakeNativeResponse(
            usage=FakeNativeUsage(prompt_tokens=2, completion_tokens=3, total_tokens=5),
            prompt_token_ids=[11, 12],
            choices=[
                FakeNativeChoice(
                    message=FakeNativeMessage(content="alpha"),
                    token_ids=[21, 22],
                    logprobs=FakeNativeLogprobs(content=[FakeNativeLogprob(logprob=-0.1), FakeNativeLogprob(logprob=-0.2)]),
                ),
                FakeNativeChoice(
                    message=FakeNativeMessage(content="beta"),
                    token_ids=[31],
                    logprobs=FakeNativeLogprobs(content=[FakeNativeLogprob(logprob=-0.3)]),
                ),
            ],
        )

        responses = await context.responses_from_native(native_response)

        assert len(responses) == 2
        assert responses[0].message.content == "alpha"
        assert responses[0].message.tokens is not None
        assert responses[0].message.tokens.completion_ids == [21, 22]
        assert responses[0].usage is not None
        assert responses[0].usage.prompt_tokens == 2
        assert responses[0].usage.completion_tokens == 2
        assert responses[1].message.content == "beta"
        assert responses[1].message.tokens is not None
        assert responses[1].message.tokens.completion_ids == [31]
        assert responses[1].usage is not None
        assert responses[1].usage.prompt_tokens == 2
        assert responses[1].usage.completion_tokens == 1

    asyncio.run(run())


def test_rollout_strategy_context_clone_state_handles_usage_tracker():
    async def run() -> None:
        env = DummySearchEnv()
        client = FakeClient(object())
        rollout_input = make_rollout_input(example_id=7, prompt_text="branch me")
        context = RolloutStrategyContext(
            env=env,
            client=client,
            model="fake-model",
            sampling_args={"temperature": 1.0, "extra_body": {"return_token_ids": True}},
            group_inputs=[rollout_input],
        )
        state = await context.init_state(rollout_input)
        prompt_messages = await context.get_prompt_messages(state)
        native_response = await context.get_native_response(prompt_messages, state=state)
        await context.add_native_response(state, prompt_messages, native_response)

        cloned = context.clone_state(state)

        assert cloned is not state
        assert cloned["client"] is state["client"]
        assert cloned["trajectory"] is not state["trajectory"]
        assert cloned["trajectory_id"] != state["trajectory_id"]
        assert cloned["trajectory"][0]["trajectory_id"] == cloned["trajectory_id"]
        assert cloned["usage"]["input_tokens"] == state["usage"]["input_tokens"] == 2.0
        assert cloned["usage"]["output_tokens"] == state["usage"]["output_tokens"] == 1.0

    asyncio.run(run())


def test_rollout_strategy_context_init_state_runs_env_setup():
    async def run() -> None:
        env = SetupTrackingEnv()
        client = FakeClient(object())
        rollout_input = make_rollout_input(example_id=11, prompt_text="needs setup")
        context = RolloutStrategyContext(
            env=env,
            client=client,
            model="fake-model",
            sampling_args={"temperature": 1.0},
            group_inputs=[rollout_input],
        )

        state = await context.init_state(rollout_input)

        assert state["setup_called"] is True
        assert state["setup_marker"] == "ready"

    asyncio.run(run())


def test_environment_run_group_uses_custom_rollout_strategy():
    async def run() -> None:
        env = DummySearchEnv()
        client = FakeClient(object())
        setattr(
            env,
            PRIME_ROLLOUT_STRATEGY_ATTR,
            {
                "type": "custom",
                "import_path": "tests.unit.orchestrator.test_rollout_strategy._dummy_custom_rollout_strategy",
                "kwargs": {"beam_width": 4},
            },
        )

        outputs = await env.run_group(
            [
                make_rollout_input(example_id=3, prompt_text="alpha"),
                make_rollout_input(example_id=3, prompt_text="beta"),
            ],
            client=client,
            model="fake-model",
            sampling_args={"temperature": 1.0, "extra_body": {"return_token_ids": True}},
            state_columns=["sampling_args"],
        )

        assert len(outputs) == 2
        assert [output["completion"][0]["content"] for output in outputs] == [
            "alpha -> completion",
            "beta -> completion",
        ]
        assert all(output["token_usage"]["input_tokens"] == 2.0 for output in outputs)
        assert all(output["token_usage"]["output_tokens"] == 1.0 for output in outputs)
        assert all(output["sampling_args"]["extra_body"]["use_beam_search"] is True for output in outputs)
        assert all(output["sampling_args"]["extra_body"]["best_of"] == 2 for output in outputs)

    asyncio.run(run())
