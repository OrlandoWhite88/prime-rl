# HTS Custom Rollouts

These configs run against the copied Prime-RL tree and resolve the HTS environment locally from `../uni` by default, or from `PRIME_RL_HTS_ENV_ROOT` if set.

## Prereqs

```bash
cd /root/prime-rl-custom-rollouts
uv sync --all-extras
export CEREBRAS_API_KEY=...
```

Optional if the cloned HTS repo lives somewhere else:

```bash
export PRIME_RL_HTS_ENV_ROOT=/abs/path/to/uni
```

## Run

Agent-style beam search:

```bash
uv run rl @ configs/hts_classification/agent_beam.toml
```

On-policy first-error branching:

```bash
uv run rl @ configs/hts_classification/first_error_branch.toml
```

Detached `nohup` run:

```bash
scripts/run_hts_first_error_nohup.sh
```

Append-sync W&B for an existing run directory:

```bash
scripts/run_wandb_sync_append.sh /abs/path/to/run_dir
```

## Notes

- Both configs use the same strategy entry point: `prime_rl.orchestrator.strategies.hts_search:run_hts_search`.
- Switch behavior by changing `orchestrator.rollout_strategy.kwargs.policy`.
- The local env ID is `hts-classification-primerl-local`; the loader module in this repo resolves the cloned `uni` environment without publishing it.
- Set `PRIME_RL_HTS_ENV_ROOT` if the HTS env checkout is not in `../uni` relative to this repo.
- If you want vLLM beam parameters at the branch point, add them under `orchestrator.rollout_strategy.kwargs.branch_sampling_overrides.extra_body`.
