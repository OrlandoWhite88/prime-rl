from __future__ import annotations

import argparse
import math
import random
import re
from pathlib import Path
from statistics import mean, pstdev
from typing import Any

from hts_classification_primerl_local import load_environment


def normalize_code(code: str) -> str:
    return re.sub(r"\D", "", code or "")


def get_path(node: Any, normalized_code: str) -> list[str]:
    path: list[str] = []
    if len(normalized_code) >= 2:
        path.append(f"chapter:{normalized_code[:2]}")
    current = node
    while current is not None and getattr(current, "node_id", 0) != 0:
        path.append(f"node:{int(current.node_id)}")
        current = current.parent
    if len(path) > 1:
        chapter = path[0]
        tail = list(reversed(path[1:]))
        return [chapter, *tail]
    return path


def get_code_node(navigator: Any, code: str) -> Any | None:
    normalized = normalize_code(code)
    if not normalized:
        return None
    for raw_code, node in navigator.code_index.items():
        if normalize_code(raw_code) == normalized:
            return node
    return None


def tree_metrics(navigator: Any, pred_code: str, gold_code: str) -> dict[str, int] | None:
    pred_norm = normalize_code(pred_code)
    gold_norm = normalize_code(gold_code)
    pred_node = get_code_node(navigator, pred_norm)
    gold_node = get_code_node(navigator, gold_norm)
    if pred_node is None or gold_node is None:
        return None

    pred_path = get_path(pred_node, pred_norm)
    gold_path = get_path(gold_node, gold_norm)
    lca_depth = 0
    for pred_step, gold_step in zip(pred_path, gold_path):
        if pred_step != gold_step:
            break
        lca_depth += 1

    return {
        "distance": (len(pred_path) - lca_depth) + (len(gold_path) - lca_depth),
        "pred_len": len(pred_path),
        "gold_len": len(gold_path),
        "lca_depth": lca_depth,
    }


def similarity_candidates(metrics: dict[str, int]) -> dict[str, float]:
    distance = float(metrics["distance"])
    pred_len = float(metrics["pred_len"])
    gold_len = float(metrics["gold_len"])
    lca_depth = float(metrics["lca_depth"])
    return {
        "inv_1pd": 1.0 / (1.0 + distance),
        "exp4": math.exp(-distance / 4.0),
        "exp6": math.exp(-distance / 6.0),
        "exp8": math.exp(-distance / 8.0),
        "lca_over_max": lca_depth / max(pred_len, gold_len, 1.0),
    }


def parse_observed_pairs(log_path: Path) -> list[tuple[str, str]]:
    pattern = re.compile(r"REWARD ruling=.* final=([0-9.]+) gold=([0-9.]+)")
    pairs: list[tuple[str, str]] = []
    for line in log_path.read_text(encoding="utf-8").splitlines():
        match = pattern.search(line)
        if match is None:
            continue
        pred_code, gold_code = match.groups()
        if "." in pred_code and pred_code.count(".") >= 2:
            # exact-reward log lines reuse the same final/gold payload; keep one copy per pair
            pass
        pairs.append((pred_code, gold_code))
    deduped: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for pair in pairs:
        if pair in seen:
            continue
        seen.add(pair)
        deduped.append(pair)
    return deduped


def summarize(values: list[float]) -> dict[str, float]:
    return {
        "mean": round(mean(values), 4),
        "std": round(pstdev(values), 4),
        "min": round(min(values), 4),
        "max": round(max(values), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Probe HTS distance-based backup reward candidates.")
    parser.add_argument("--sample-size", type=int, default=500)
    parser.add_argument("--group-size", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--log-path", type=Path, default=None)
    parser.add_argument("--local-env-root", default="/root/uni")
    args = parser.parse_args()

    env = load_environment(
        local_env_root=args.local_env_root,
        split="train",
        max_turns=10,
        max_questions=5,
        max_desc_chars=2000,
    )
    navigator = env.navigator
    all_codes = sorted({normalize_code(code) for code in navigator.code_index if normalize_code(code)})

    rows = [dict(env.dataset[i]) for i in range(min(args.sample_size, len(env.dataset)))]
    rng = random.Random(args.seed)
    formulas = ["inv_1pd", "exp4", "exp6", "exp8", "lca_over_max"]
    all_scores = {formula: [] for formula in formulas}
    group_stds = {formula: [] for formula in formulas}

    for row in rows:
        gold_code = normalize_code(row["answer"])
        wrong_pool = [code for code in all_codes if code != gold_code]
        sampled_codes = rng.sample(wrong_pool, args.group_size)
        group_scores = {formula: [] for formula in formulas}
        for pred_code in sampled_codes:
            metrics = tree_metrics(navigator, pred_code, gold_code)
            assert metrics is not None
            candidates = similarity_candidates(metrics)
            for formula, score in candidates.items():
                all_scores[formula].append(score)
                group_scores[formula].append(score)
        for formula, values in group_scores.items():
            group_stds[formula].append(pstdev(values))

    print(f"Random wrong-code probe across {len(rows)} problems x {args.group_size} wrong codes")
    for formula in formulas:
        stats = summarize(all_scores[formula])
        stats["group_std_mean"] = round(mean(group_stds[formula]), 4)
        print(f"{formula}: {stats}")

    if args.log_path is not None:
        observed_pairs = parse_observed_pairs(args.log_path)
        print(f"\nObserved rollout pairs from {args.log_path} ({len(observed_pairs)} unique pairs)")
        for pred_code, gold_code in observed_pairs:
            metrics = tree_metrics(navigator, pred_code, gold_code)
            if metrics is None:
                print(f"{pred_code} vs {gold_code}: missing tree node")
                continue
            candidates = similarity_candidates(metrics)
            rounded = {formula: round(score, 4) for formula, score in candidates.items()}
            print(f"{pred_code} vs {gold_code}: metrics={metrics} scores={rounded}")


if __name__ == "__main__":
    main()
