# Build tasks with Taskforge

Start here to turn a notebook, repository snapshot or paper's data into a
Taskforge input. The [source-to-task guide](../../docs/tutorials/build-science-tasks.md)
covers source selection, proposal writing, isolated execution, Zephyr launch,
inspection and recovery.

Taskforge authors a `TaskSpec`, runs controls, solver trials and adversarial
checks, then accepts, modifies, abandons or holds the workpiece. Source acquisition
and proposal selection happen before that lifecycle. This branch does not provide
an automatic notebook/repo/PDF crawler or source-to-proposal model driver.

## Try the input path without credentials or paid calls

From the repository root, with Python 3.12 or 3.13 and `uv` installed:

```bash
uv sync --frozen --package marin-taskforge --package marin-zephyr --group test

# Use a NEW directory for every preparation; existing artifacts are never replaced.
LOCAL=$(mktemp -d)
uv run --frozen --no-sync --package marin-taskforge python -m \
  experiments.taskforge.science_banks prepare-source \
  --proposal experiments/taskforge/examples/notebook.proposal.json \
  --source-directory experiments/taskforge/examples/source_packet \
  --label notebook-demo --destination "$LOCAL/inputs" \
  --published-root "$LOCAL/inputs" --output "$LOCAL/results" \
  --policy "$PWD/experiments/taskforge/examples/local-policy.json"

uv run --frozen --no-sync --package marin-taskforge --group test python -m pytest \
  -c lib/taskforge/pyproject.toml --confcutdir=experiments/taskforge \
  experiments/taskforge/tests/test_science_banks.py -q
```

`inputs/rows.json` is the Zephyr input manifest. Preparation parses the proposal,
hashes the attachments, binds them to replay identity, and writes a native proposal
plus an author-only workspace. It does not execute the notebook or generated code.
The tests exercise the CLI, hydration, tamper detection and a local Zephyr graph.
A paid Taskforge lifecycle still requires Iris and model/storage access; follow
the [cluster smoke steps](../../docs/tutorials/build-science-tasks.md#run-one-cluster-smoke).
The synthetic demo and all its derivatives are excluded from training/evaluation.

## Entry points

| Entry point | Use |
|---|---|
| `science_banks.py prepare-source` | Package a new curated source directory and a native proposal; no model calls |
| `science_banks.py prepare` | Convert the historical frozen bank archive format; see [SCIENCE_BANKS.md](SCIENCE_BANKS.md) |
| `science_banks.py run` | Zephyr outer map, one native lifecycle per row, bounded worker count |
| `science_banks.py one` | One native lifecycle; explicit `--resume-held` after diagnosis |
| `run_taskforge.py` | Native bucketed launcher for proposals or existing TaskSpecs without extra source-workspace hydration |
| `python -m taskforge.driver report` | Native evidence/usage reporting; run near storage for large event logs |

See the [native runtime reference](../../lib/taskforge/README.md) for policy,
TaskSpec repair and replay semantics. Do not substitute `run_taskforge.py` for a
prepared source packet: that launcher does not install its author-only attachments.
