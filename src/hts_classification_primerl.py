from __future__ import annotations

import importlib.util
import math
import os
import re
import sys
from functools import lru_cache
from pathlib import Path
from types import ModuleType
from typing import Any

import verifiers as vf

DEFAULT_ENV_ROOT_ENV_VAR = "PRIME_RL_HTS_ENV_ROOT"
DEFAULT_PREFIX_WEIGHT = 0.55
DEFAULT_EXACT_WEIGHT = 0.25
DEFAULT_TREE_WEIGHT = 0.20
DEFAULT_TREE_DISTANCE_TAU = 5.0


def _candidate_env_roots(explicit_root: str | None = None) -> list[Path]:
    src_root = Path(__file__).resolve().parent
    project_root = src_root.parent
    candidates: list[Path] = []

    for raw_root in (
        explicit_root,
        os.environ.get(DEFAULT_ENV_ROOT_ENV_VAR),
        "/root/uni/environments/hts_classification",
        str(project_root.parent / "uni" / "environments" / "hts_classification"),
        str(project_root / "vendor" / "hts_classification"),
    ):
        if raw_root:
            candidates.append(Path(raw_root).expanduser())

    return candidates


def _normalize_env_root(root: Path) -> Path | None:
    root = root.resolve()
    direct_module = root / "hts_classification.py"
    if direct_module.exists():
        return root

    nested_root = root / "environments" / "hts_classification"
    if (nested_root / "hts_classification.py").exists():
        return nested_root

    return None


def _resolve_env_root(explicit_root: str | None = None) -> Path:
    for candidate in _candidate_env_roots(explicit_root):
        resolved = _normalize_env_root(candidate)
        if resolved is not None:
            return resolved

    searched = "\n".join(f"  - {candidate}" for candidate in _candidate_env_roots(explicit_root))
    raise FileNotFoundError(
        "Could not find a local HTS environment checkout.\n"
        f"Set {DEFAULT_ENV_ROOT_ENV_VAR} or pass local_env_root to load_environment().\n"
        "Searched:\n"
        f"{searched}"
    )


@lru_cache(maxsize=None)
def _load_local_hts_module(env_root: str) -> ModuleType:
    env_root_path = Path(env_root)
    module_path = env_root_path / "hts_classification.py"
    if not module_path.exists():
        raise FileNotFoundError(f"Missing HTS environment module: {module_path}")

    env_root_str = str(env_root_path)
    if env_root_str not in sys.path:
        sys.path.insert(0, env_root_str)

    module_name = f"_prime_rl_local_hts_{abs(hash(env_root_str))}"
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load module spec for {module_path}")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _patch_prompt_injection_hooks(
    module: ModuleType,
    *,
    disable_notes_injection: bool,
    disable_subtree_injection: bool,
) -> None:
    if not hasattr(module, "_prime_rl_original_load_chapter_context"):
        setattr(module, "_prime_rl_original_load_chapter_context", getattr(module, "load_chapter_context", None))
    if not hasattr(module, "_prime_rl_original_build_chapter_subtree_context"):
        setattr(
            module,
            "_prime_rl_original_build_chapter_subtree_context",
            getattr(module, "build_chapter_subtree_context", None),
        )

    original_notes = getattr(module, "_prime_rl_original_load_chapter_context", None)
    original_subtree = getattr(module, "_prime_rl_original_build_chapter_subtree_context", None)

    if disable_notes_injection and original_notes is not None:
        setattr(module, "load_chapter_context", lambda _chapter_num: "")
    elif original_notes is not None:
        setattr(module, "load_chapter_context", original_notes)

    if disable_subtree_injection and original_subtree is not None:
        setattr(module, "build_chapter_subtree_context", lambda _navigator, _chapter_code: "")
    elif original_subtree is not None:
        setattr(module, "build_chapter_subtree_context", original_subtree)


def _normalize_code(code: str) -> str:
    return re.sub(r"\D", "", code or "")


def _build_trace_path(trace: list[dict[str, Any]]) -> list[str]:
    path: list[str] = []
    for step in trace:
        kind = step.get("kind")
        if kind == "chapter":
            chapter_code = _normalize_code(str(step.get("code", "")))[:2]
            if chapter_code:
                path.append(f"chapter:{chapter_code}")
            continue
        node_id = step.get("node_id")
        if isinstance(node_id, int) and node_id >= 0:
            path.append(f"node:{node_id}")
            continue
        if kind == "code":
            code = _normalize_code(str(step.get("code", "")))
            if code:
                path.append(f"code:{code}")
    return path


def _prefix_score(pred_trace: list[dict[str, Any]], gold_trace: list[dict[str, Any]]) -> float:
    if not gold_trace:
        return 0.0
    matched = 0
    for pred_step, gold_step in zip(pred_trace, gold_trace):
        if pred_step.get("kind") != gold_step.get("kind"):
            break
        if pred_step.get("kind") == "group":
            if pred_step.get("node_id") != gold_step.get("node_id"):
                break
        elif _normalize_code(str(pred_step.get("code", ""))) != _normalize_code(str(gold_step.get("code", ""))):
            break
        matched += 1
    return matched / len(gold_trace)


def _tree_similarity_from_traces(
    pred_trace: list[dict[str, Any]],
    gold_trace: list[dict[str, Any]],
    *,
    tau: float,
) -> tuple[float, dict[str, float]]:
    pred_path = _build_trace_path(pred_trace)
    gold_path = _build_trace_path(gold_trace)
    if not pred_path or not gold_path:
        return 0.0, {
            "distance": 0.0,
            "distance_similarity": 0.0,
            "shared_prefix_frac": 0.0,
        }

    lca_depth = 0
    for pred_step, gold_step in zip(pred_path, gold_path):
        if pred_step != gold_step:
            break
        lca_depth += 1

    distance = (len(pred_path) - lca_depth) + (len(gold_path) - lca_depth)
    distance_similarity = math.exp(-distance / max(tau, 1e-6))
    shared_prefix_frac = lca_depth / max(len(gold_path), 1)
    score = 0.8 * distance_similarity + 0.2 * shared_prefix_frac
    return score, {
        "distance": float(distance),
        "distance_similarity": float(distance_similarity),
        "shared_prefix_frac": float(shared_prefix_frac),
    }


def _exact_match_score(final_code: str, gold_code: str) -> float:
    final_norm = _normalize_code(final_code)
    gold_norm = _normalize_code(gold_code)
    return 1.0 if final_norm and gold_norm and final_norm == gold_norm else 0.0


def _is_completed_classification(state: dict[str, Any]) -> bool:
    return bool(state.get("done")) and bool(_normalize_code(str(state.get("final_code", ""))))


def _ensure_metrics_dict(state: dict[str, Any]) -> dict[str, Any]:
    metrics = state.get("metrics")
    if isinstance(metrics, dict):
        return metrics
    metrics = {}
    state["metrics"] = metrics
    return metrics


def _apply_reward_shaping(
    env: Any,
    *,
    prefix_weight: float,
    exact_weight: float,
    tree_weight: float,
    tree_distance_tau: float,
) -> Any:
    if not hasattr(env, "rubric"):
        return env

    async def prefix_reward(state: dict[str, Any]) -> float:
        pred_trace = list(state.get("pred_trace", []))
        gold_trace = list(state.get("gold_trace", []))
        raw_score = _prefix_score(pred_trace, gold_trace)
        completed = _is_completed_classification(state)
        score = raw_score if completed else 0.0
        metrics = _ensure_metrics_dict(state)
        metrics["reward/is_complete"] = float(completed)
        metrics["reward/prefix_raw"] = float(raw_score)
        metrics["reward/prefix"] = float(score)
        print(
            f"REWARD ruling={state.get('ruling_id', '?')} prefix={score:.4f} "
            f"prefix_raw={raw_score:.4f} complete={completed} stop={state.get('stop_condition', '')} "
            f"pred_depth={len(pred_trace)} gold_depth={len(gold_trace)} "
            f"final={state.get('final_code', '')} gold={state.get('gold_code', '')} "
            f"done={state.get('done')} turns={state.get('questions_asked', 0)} "
            f"rulings_used={state.get('used_lookup_rulings')}",
            flush=True,
        )
        return score

    async def exact_match_reward(state: dict[str, Any], answer: str) -> float:
        completed = _is_completed_classification(state)
        score = _exact_match_score(str(state.get("final_code", "")), answer or str(state.get("gold_code", "")))
        metrics = _ensure_metrics_dict(state)
        metrics["reward/is_complete"] = float(completed)
        metrics["reward/exact"] = float(score)
        print(
            f"REWARD ruling={state.get('ruling_id', '?')} exact={score:.1f} "
            f"complete={completed} stop={state.get('stop_condition', '')} "
            f"final={state.get('final_code', '')} gold={answer or state.get('gold_code', '')}",
            flush=True,
        )
        return score

    async def tree_distance_reward(state: dict[str, Any], answer: str) -> float:
        pred_trace = list(state.get("pred_trace", []))
        gold_trace = list(state.get("gold_trace", []))
        raw_score, tree_metrics = _tree_similarity_from_traces(pred_trace, gold_trace, tau=tree_distance_tau)
        completed = _is_completed_classification(state)
        score = raw_score if completed else 0.0
        metrics = _ensure_metrics_dict(state)
        metrics["reward/is_complete"] = float(completed)
        metrics["reward/tree_backup_raw"] = float(raw_score)
        metrics["reward/tree_backup"] = float(score)
        metrics["reward/tree_distance"] = tree_metrics["distance"]
        metrics["reward/tree_distance_similarity"] = tree_metrics["distance_similarity"]
        metrics["reward/tree_shared_prefix_frac"] = tree_metrics["shared_prefix_frac"]
        print(
            f"REWARD ruling={state.get('ruling_id', '?')} tree={score:.4f} "
            f"tree_raw={raw_score:.4f} complete={completed} stop={state.get('stop_condition', '')} "
            f"distance={tree_metrics['distance']:.1f} shared={tree_metrics['shared_prefix_frac']:.4f} "
            f"final={state.get('final_code', '')} gold={answer or state.get('gold_code', '')}",
            flush=True,
        )
        return score

    funcs = [prefix_reward, exact_match_reward]
    weights = [prefix_weight, exact_weight]
    if tree_weight > 0:
        funcs.append(tree_distance_reward)
        weights.append(tree_weight)
    env.rubric = vf.Rubric(funcs=funcs, weights=weights)
    return env


def load_environment(
    *,
    local_env_root: str = "",
    reward_profile: str = "distance_backup",
    prefix_weight: float = DEFAULT_PREFIX_WEIGHT,
    exact_weight: float = DEFAULT_EXACT_WEIGHT,
    tree_weight: float = DEFAULT_TREE_WEIGHT,
    tree_distance_tau: float = DEFAULT_TREE_DISTANCE_TAU,
    disable_notes_injection: bool = False,
    disable_subtree_injection: bool = False,
    **kwargs,
):
    env_root = _resolve_env_root(local_env_root or None)
    module = _load_local_hts_module(env_root.as_posix())
    if not hasattr(module, "load_environment"):
        raise AttributeError(f"{module.__name__} does not expose load_environment()")
    _patch_prompt_injection_hooks(
        module,
        disable_notes_injection=disable_notes_injection,
        disable_subtree_injection=disable_subtree_injection,
    )
    env = module.load_environment(**kwargs)
    if reward_profile == "upstream":
        return env
    return _apply_reward_shaping(
        env,
        prefix_weight=prefix_weight,
        exact_weight=exact_weight,
        tree_weight=tree_weight,
        tree_distance_tau=tree_distance_tau,
    )


__all__ = [
    "DEFAULT_ENV_ROOT_ENV_VAR",
    "DEFAULT_EXACT_WEIGHT",
    "DEFAULT_PREFIX_WEIGHT",
    "DEFAULT_TREE_DISTANCE_TAU",
    "DEFAULT_TREE_WEIGHT",
    "_tree_similarity_from_traces",
    "load_environment",
]
