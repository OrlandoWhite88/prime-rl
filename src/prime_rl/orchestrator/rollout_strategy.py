from __future__ import annotations

import asyncio
from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, cast
from uuid import uuid4

import verifiers as vf
from verifiers.clients import Client, resolve_client
from verifiers.envs.environment import Environment
from verifiers.serve import EnvClient, ZMQEnvServer
from verifiers.types import (
    ClientConfig,
    Messages,
    Response,
    RolloutInput,
    RolloutOutput,
    SamplingArgs,
    State,
    Tool,
    Usage,
)
from verifiers.utils.async_utils import maybe_retry
from verifiers.utils.client_utils import resolve_client_config
from verifiers.utils.save_utils import state_to_output
from verifiers.utils.usage_utils import StateUsageTracker

PRIME_ROLLOUT_STRATEGY_ATTR = "prime_rollout_strategy"

RolloutStrategyFn = Callable[..., Awaitable[list[State]]]

_PATCHED = False


def resolve_import_path(import_path: str) -> Any:
    """Resolve `module.attr` and `module:attr` import paths."""
    if ":" in import_path:
        module_path, _, attr = import_path.partition(":")
    else:
        module_path, _, attr = import_path.rpartition(".")
    if not module_path:
        raise ValueError(f"Invalid import path: {import_path}")
    module = __import__(module_path, fromlist=[attr])
    return getattr(module, attr)


def _resolve_rollout_strategy(env: Environment) -> tuple[RolloutStrategyFn, dict[str, Any]] | None:
    spec = getattr(env, PRIME_ROLLOUT_STRATEGY_ATTR, None)
    if spec is None:
        return None

    if callable(spec):
        return cast(RolloutStrategyFn, spec), {}

    if isinstance(spec, dict):
        if spec.get("type", "default") == "default":
            return None
        import_path = spec.get("import_path")
        if not isinstance(import_path, str):
            raise TypeError(f"{PRIME_ROLLOUT_STRATEGY_ATTR}.import_path must be a string")
        kwargs = spec.get("kwargs", {})
        if kwargs is None:
            kwargs = {}
        if not isinstance(kwargs, dict):
            raise TypeError(f"{PRIME_ROLLOUT_STRATEGY_ATTR}.kwargs must be a dict")
        return cast(RolloutStrategyFn, resolve_import_path(import_path)), cast(dict[str, Any], kwargs)

    raise TypeError(
        f"{PRIME_ROLLOUT_STRATEGY_ATTR} must be a callable or a dict, got {type(spec).__name__}"
    )


@dataclass(slots=True)
class RolloutStrategyContext:
    env: Environment
    client: Client
    model: str
    sampling_args: SamplingArgs
    group_inputs: list[RolloutInput]

    @property
    def rollouts_per_example(self) -> int:
        return len(self.group_inputs)

    def merge_sampling_args(self, **overrides: Any) -> SamplingArgs:
        """Merge overrides into the current sampling args, deep-merging extra_body."""
        merged = cast(dict[str, Any], deepcopy(self.sampling_args))
        extra_body = cast(dict[str, Any], deepcopy(merged.get("extra_body", {})))
        override_extra_body = overrides.pop("extra_body", None)
        if override_extra_body is not None:
            if not isinstance(override_extra_body, dict):
                raise TypeError("extra_body overrides must be a dict")
            extra_body.update(override_extra_body)
        for key, value in overrides.items():
            merged[key] = value
        if extra_body:
            merged["extra_body"] = extra_body
        elif "extra_body" in merged:
            merged.pop("extra_body")
        return cast(SamplingArgs, merged)

    async def init_state(
        self,
        rollout_input: RolloutInput,
        sampling_args: SamplingArgs | None = None,
    ) -> State:
        state = await self.env.init_state(
            rollout_input,
            self.client,
            self.model,
            sampling_args if sampling_args is not None else self.sampling_args,
        )
        try:
            state = await self.env.setup_state(state)
        except vf.Error as e:
            state["error"] = e
        return state

    async def default_rollout(
        self,
        rollout_input: RolloutInput,
        sampling_args: SamplingArgs | None = None,
    ) -> State:
        return await self.env.rollout(
            rollout_input,
            self.client,
            self.model,
            sampling_args if sampling_args is not None else self.sampling_args,
        )

    async def default_group(
        self,
        group_inputs: list[RolloutInput] | None = None,
        sampling_args: SamplingArgs | None = None,
    ) -> list[State]:
        inputs = group_inputs if group_inputs is not None else self.group_inputs
        return await asyncio.gather(
            *[
                self.default_rollout(
                    rollout_input,
                    sampling_args=sampling_args,
                )
                for rollout_input in inputs
            ]
        )

    async def get_prompt_messages(self, state: State) -> Messages:
        return await self.env.get_prompt_messages(state)

    async def get_model_response(
        self,
        state: State,
        prompt_messages: Messages,
        sampling_args: SamplingArgs | None = None,
    ) -> Response:
        if sampling_args is not None:
            state["sampling_args"] = deepcopy(sampling_args)
        return await self.env.get_model_response(
            state,
            prompt_messages,
            client=self.client,
            model=self.model,
            sampling_args=sampling_args if sampling_args is not None else self.sampling_args,
        )

    async def add_model_response(self, state: State, prompt_messages: Messages, response: Response) -> None:
        await self.env.add_model_response(state, prompt_messages, response)

    async def add_native_response(
        self,
        state: State,
        prompt_messages: Messages,
        native_response: Any,
        choice_idx: int = 0,
    ) -> Response:
        response = await self.response_from_native(native_response, choice_idx=choice_idx)
        self.env.increment_state_usage_from_response(state, response)
        await self.env.add_model_response(state, prompt_messages, response)
        return response

    async def is_completed(self, state: State) -> bool:
        return await self.env.is_completed(state)

    async def render_completion(self, state: State) -> None:
        await self.env.render_completion(state)

    async def get_native_response(
        self,
        prompt_messages: Messages,
        sampling_args: SamplingArgs | None = None,
        tools: list[Tool] | None = None,
        state: State | None = None,
        **kwargs,
    ) -> Any:
        if state is not None and sampling_args is not None:
            state["sampling_args"] = deepcopy(sampling_args)
        native_prompt, extra_kwargs = await self.client.to_native_prompt(prompt_messages)
        native_tools = await self.client.to_native_tools(tools)
        return await self.client.get_native_response(
            native_prompt,
            self.model,
            sampling_args if sampling_args is not None else self.sampling_args,
            native_tools,
            **extra_kwargs,
            state=state,
            **kwargs,
        )

    async def response_from_native(self, native_response: Any, choice_idx: int = 0) -> Response:
        if hasattr(native_response, "choices"):
            choices = getattr(native_response, "choices")
            if not choices:
                raise ValueError("Native response does not contain any choices")
            if choice_idx < 0 or choice_idx >= len(choices):
                raise IndexError(f"choice_idx {choice_idx} out of range for {len(choices)} choices")
            if len(choices) > 1:
                if not hasattr(native_response, "model_copy"):
                    raise TypeError(
                        "Native response must support model_copy() to split multi-choice responses into vf.Responses"
                    )
                native_response = native_response.model_copy(update={"choices": [choices[choice_idx]], "usage": None})

        elif choice_idx != 0:
            raise IndexError("choice_idx must be 0 for single-choice native responses")

        await self.client.raise_from_native_response(native_response)
        response = await self.client.from_native_response(native_response)
        if response.usage is None and response.message.tokens is not None:
            tokens = response.message.tokens
            response = response.model_copy(
                update={
                    "usage": Usage(
                        prompt_tokens=len(tokens.prompt_ids),
                        reasoning_tokens=0,
                        completion_tokens=len(tokens.completion_ids),
                        total_tokens=len(tokens.prompt_ids) + len(tokens.completion_ids),
                    )
                }
            )
        return response

    async def responses_from_native(self, native_response: Any) -> list[Response]:
        if hasattr(native_response, "choices"):
            choices = getattr(native_response, "choices")
            if not choices:
                return []
            return [await self.response_from_native(native_response, choice_idx=i) for i in range(len(choices))]
        return [await self.response_from_native(native_response, choice_idx=0)]

    def clone_state(self, state: State) -> State:
        usage = self.env.get_state_usage(state)
        cloned = State()
        for key, value in state.items():
            if key in {"usage", "usage_tracker"}:
                continue
            if key == "client":
                cloned[key] = value
                continue
            try:
                cloned[key] = deepcopy(value)
            except Exception:
                cloned[key] = value

        usage_tracker = StateUsageTracker()
        if usage is not None:
            usage_tracker.increment(
                usage.get("input_tokens", 0.0),
                usage.get("output_tokens", 0.0),
                mark_seen=True,
            )
        cloned["usage_tracker"] = usage_tracker
        cloned["usage"] = usage_tracker.usage

        trajectory_id = uuid4().hex
        cloned["trajectory_id"] = trajectory_id
        for step in cloned.get("trajectory", []):
            step["trajectory_id"] = trajectory_id
        return cloned


async def _default_group_rollout_states(
    env: Environment,
    group_inputs: list[RolloutInput],
    client: Client,
    model: str,
    sampling_args: SamplingArgs,
) -> list[State]:
    return await asyncio.gather(
        *[
            env.rollout(
                rollout_input,
                client,
                model,
                sampling_args,
            )
            for rollout_input in group_inputs
        ]
    )


def apply_verifiers_rollout_strategy_patch() -> None:
    global _PATCHED
    if _PATCHED:
        return

    async def _patched_run_group(
        self: Environment,
        group_inputs: list[RolloutInput],
        client: Client | ClientConfig,
        model: str,
        sampling_args: SamplingArgs,
        max_retries: int = 0,
        state_columns: list[str] | None = None,
        env_client: EnvClient | None = None,
        **kwargs,
    ) -> list[RolloutOutput]:
        resolved_client_config: ClientConfig | None = None
        if isinstance(client, ClientConfig):
            resolved_client_config = resolve_client_config(client)

        env_client = env_client or self.env_client
        if env_client is not None:
            if resolved_client_config is None:
                raise ValueError(f"client must be have type ClientConfig in server mode, got {type(client)}")
            return await env_client.run_group(
                group_inputs,
                resolved_client_config,
                model,
                sampling_args,
                max_retries,
                state_columns,
            )

        resolved_client = resolve_client(client)

        async def run_group_attempt() -> list[State]:
            strategy = _resolve_rollout_strategy(self)
            if strategy is None:
                group_states = await _default_group_rollout_states(
                    env=self,
                    group_inputs=group_inputs,
                    client=resolved_client,
                    model=model,
                    sampling_args=sampling_args,
                )
            else:
                rollout_strategy, strategy_kwargs = strategy
                context = RolloutStrategyContext(
                    env=self,
                    client=resolved_client,
                    model=model,
                    sampling_args=sampling_args,
                    group_inputs=group_inputs,
                )
                group_states = await rollout_strategy(context, **strategy_kwargs)

            if len(group_states) != len(group_inputs):
                raise ValueError(
                    "Custom rollout strategies must return exactly one completed state per group input. "
                    f"Expected {len(group_inputs)}, got {len(group_states)}."
                )

            if self.score_rollouts:
                await self.rubric.score_group(group_states)
            else:
                await self.rubric.dummy_score_group(group_states)

            for state in group_states:
                await self.rubric.cleanup(state)

            return group_states

        group_states = await maybe_retry(run_group_attempt, max_retries=max_retries)()
        return [state_to_output(state, state_columns or []) for state in group_states]

    Environment.run_group = _patched_run_group  # type: ignore[method-assign]
    _PATCHED = True


def run_server_with_rollout_strategy_patch(*args, **kwargs):
    apply_verifiers_rollout_strategy_patch()
    return ZMQEnvServer.run_server(*args, **kwargs)
