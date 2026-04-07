from __future__ import annotations

import argparse
import asyncio
from statistics import mean

import verifiers as vf
from verifiers.clients import resolve_client
from verifiers.types import RolloutInput

from hts_classification_primerl_local import load_environment
from prime_rl.orchestrator.rollout_strategy import RolloutStrategyContext
from prime_rl.orchestrator.strategies.hts_search import (
    _collect_select_choices,
    _extract_select_option,
    _gold_prefix_depth,
    _run_on_policy_until_first_error,
)


def find_gold_option_number(env, state) -> int | None:
    gold_trace = state.get("gold_trace", [])
    prefix_depth = _gold_prefix_depth(state)
    if prefix_depth >= len(gold_trace):
        return None
    next_gold = gold_trace[prefix_depth]
    if state.get("phase") == "chapter":
        next_code = str(next_gold.get("code", ""))
        for idx, chapter in enumerate(env.chapter_options, start=1):
            if str(chapter.get("code", "")) == next_code:
                return idx
        return None
    node_ids = state.get("option_node_ids", []) or []
    next_node_id = next_gold.get("node_id")
    for idx, node_id in enumerate(node_ids, start=1):
        if node_id == next_node_id:
            return idx
    return None


async def probe(args: argparse.Namespace) -> None:
    env = load_environment(
        local_env_root=args.local_env_root,
        split="train",
        max_turns=args.max_turns,
        max_questions=args.max_questions,
        max_desc_chars=args.max_desc_chars,
    )
    client_cfg = vf.ClientConfig(
        client_type="openai_chat_completions",
        api_base_url=args.base_url,
        api_key_var=args.api_key_var,
        timeout=1200,
        connect_timeout=30.0,
    )
    client = resolve_client(client_cfg)

    sampling_args = {"max_tokens": args.max_tokens, "temperature": args.temperature, "n": 1}
    branch_sampling_args = {"max_tokens": args.branch_max_tokens, "temperature": args.branch_temperature, "n": 1}

    results: list[dict] = []
    for idx in range(min(args.num_examples, len(env.dataset))):
        row = dict(env.dataset[idx])
        row["example_id"] = idx
        row["task"] = "hts-classification-primerl-local"
        context = RolloutStrategyContext(
            env=env,
            client=client,
            model=args.model,
            sampling_args=sampling_args,
            group_inputs=[RolloutInput(**row) for _ in range(args.rollouts_per_example)],
        )
        trace = await _run_on_policy_until_first_error(context, sampling_args)
        divergence = trace.divergence_point
        if divergence is None:
            results.append(
                {
                    "ruling_id": row["info"].get("ruling_id"),
                    "status": "no_divergence",
                    "prefix_depth": _gold_prefix_depth(trace.branch.state),
                    "gold_depth": len(trace.branch.state.get("gold_trace", [])),
                    "final_code": trace.branch.state.get("final_code"),
                }
            )
            continue

        gold_option = find_gold_option_number(env, divergence.branch.state)
        choices = await _collect_select_choices(
            context=context,
            base_state=divergence.branch.state,
            prompt=divergence.prompt,
            desired=args.desired_choices,
            on_policy_response=divergence.response,
            on_policy_native_response=divergence.native_response,
            branch_sampling_args=branch_sampling_args,
            max_branch_rounds=args.max_branch_rounds,
            enforce_distinct_children=True,
        )
        option_numbers = [option_number for _, _, option_number, _ in choices]
        on_policy_pick = _extract_select_option(divergence.response)
        results.append(
            {
                "ruling_id": row["info"].get("ruling_id"),
                "status": "diverged",
                "phase": divergence.branch.state.get("phase"),
                "branch_depth": len(divergence.branch.state.get("pred_trace", [])),
                "gold_option": gold_option,
                "on_policy_option": on_policy_pick[0] if on_policy_pick is not None else None,
                "sampled_options": option_numbers,
                "gold_sampled": gold_option in option_numbers if gold_option is not None else False,
            }
        )

    diverged = [result for result in results if result["status"] == "diverged"]
    print(f"Probed {len(results)} examples")
    if diverged:
        gold_sample_rate = mean(1.0 if result["gold_sampled"] else 0.0 for result in diverged)
        print(f"Diverged examples: {len(diverged)}")
        print(f"Gold child sampled: {gold_sample_rate:.3f}")
    for result in results:
        print(result)


def main() -> None:
    parser = argparse.ArgumentParser(description="Probe first-error HTS branch sampling against the live inference server.")
    parser.add_argument("--num-examples", type=int, default=8)
    parser.add_argument("--rollouts-per-example", type=int, default=3)
    parser.add_argument("--desired-choices", type=int, default=8)
    parser.add_argument("--max-branch-rounds", type=int, default=8)
    parser.add_argument("--max-tokens", type=int, default=320)
    parser.add_argument("--branch-max-tokens", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=0.45)
    parser.add_argument("--branch-temperature", type=float, default=0.55)
    parser.add_argument("--model", default="Qwen/Qwen3-14B")
    parser.add_argument("--base-url", default="http://localhost:8000/v1")
    parser.add_argument("--api-key-var", default="VLLM_API_KEY")
    parser.add_argument("--local-env-root", default="/root/uni")
    parser.add_argument("--max-turns", type=int, default=10)
    parser.add_argument("--max-questions", type=int, default=5)
    parser.add_argument("--max-desc-chars", type=int, default=2000)
    args = parser.parse_args()
    asyncio.run(probe(args))


if __name__ == "__main__":
    main()
