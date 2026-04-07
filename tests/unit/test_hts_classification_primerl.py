from __future__ import annotations

import asyncio
from pathlib import Path

from hts_classification_primerl import _apply_reward_shaping, _tree_similarity_from_traces, load_environment


def test_load_environment_resolves_repo_root(tmp_path: Path):
    repo_root = tmp_path / "uni"
    env_root = repo_root / "environments" / "hts_classification"
    env_root.mkdir(parents=True)
    (env_root / "hts_classification.py").write_text(
        "def load_environment(**kwargs):\n"
        "    return {'loaded': True, 'kwargs': kwargs}\n",
        encoding="utf-8",
    )

    loaded = load_environment(local_env_root=str(repo_root), chapter="84")

    assert loaded == {"loaded": True, "kwargs": {"chapter": "84"}}


def test_tree_similarity_from_traces_rewards_same_chapter_more_than_cross_chapter():
    gold_trace = [
        {"kind": "chapter", "code": "85", "node_id": -1},
        {"kind": "code", "code": "8543", "node_id": 8543},
        {"kind": "code", "code": "8543709860", "node_id": 8543709860},
    ]
    same_chapter_trace = [
        {"kind": "chapter", "code": "85", "node_id": -1},
        {"kind": "code", "code": "8531", "node_id": 8531},
        {"kind": "code", "code": "8531100045", "node_id": 8531100045},
    ]
    cross_chapter_trace = [
        {"kind": "chapter", "code": "01", "node_id": -1},
        {"kind": "code", "code": "0106", "node_id": 106},
        {"kind": "code", "code": "0106900180", "node_id": 106900180},
    ]

    same_chapter_score, same_chapter_metrics = _tree_similarity_from_traces(
        same_chapter_trace,
        gold_trace,
        tau=5.0,
    )
    cross_chapter_score, cross_chapter_metrics = _tree_similarity_from_traces(
        cross_chapter_trace,
        gold_trace,
        tau=5.0,
    )
    exact_score, _ = _tree_similarity_from_traces(gold_trace, gold_trace, tau=5.0)

    assert exact_score == 1.0
    assert same_chapter_score > cross_chapter_score > 0.0
    assert same_chapter_metrics["shared_prefix_frac"] > cross_chapter_metrics["shared_prefix_frac"]


def test_reward_shaping_zeros_incomplete_rollouts():
    class FakeEnv:
        rubric = object()

    env = _apply_reward_shaping(
        FakeEnv(),
        prefix_weight=0.15,
        exact_weight=0.60,
        tree_weight=0.25,
        tree_distance_tau=5.0,
    )

    gold_trace = [
        {"kind": "chapter", "code": "85", "node_id": -1},
        {"kind": "code", "code": "8543", "node_id": 8543},
        {"kind": "code", "code": "8543709860", "node_id": 8543709860},
    ]
    partial_trace = [
        {"kind": "chapter", "code": "85", "node_id": -1},
        {"kind": "code", "code": "8543", "node_id": 8543},
    ]

    incomplete_state = {
        "prompt": [],
        "completion": [],
        "task": "hts",
        "info": {},
        "answer": "8543.70.9860",
        "timing": {"scoring_ms": 0.0, "total_ms": 0.0},
        "pred_trace": partial_trace,
        "gold_trace": gold_trace,
        "gold_code": "8543.70.9860",
        "final_code": "",
        "done": False,
    }
    complete_wrong_state = {
        **incomplete_state,
        "pred_trace": [
            {"kind": "chapter", "code": "85", "node_id": -1},
            {"kind": "code", "code": "8531", "node_id": 8531},
            {"kind": "code", "code": "8531100045", "node_id": 8531100045},
        ],
        "final_code": "8531.10.0045",
        "done": True,
    }
    exact_state = {
        **incomplete_state,
        "pred_trace": gold_trace,
        "final_code": "8543.70.9860",
        "done": True,
    }

    asyncio.run(env.rubric.score_rollout(incomplete_state))
    asyncio.run(env.rubric.score_rollout(complete_wrong_state))
    asyncio.run(env.rubric.score_rollout(exact_state))

    assert incomplete_state["reward"] == 0.0
    assert complete_wrong_state["reward"] > 0.0
    assert exact_state["reward"] == 1.0
