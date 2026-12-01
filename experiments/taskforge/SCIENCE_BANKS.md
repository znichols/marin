# Frozen science banks on current Taskforge

For new notebooks, repositories or papers, start with [README.md](README.md).
This page documents the historical private archive format, not a new-user prerequisite.

`science_banks.py` converts the private 8k and 32k stopping-experiment handoffs
(42 and 237 proposals) to the current proposal schema. The 75 structural
rejections remain in their original manifests; conversion does not repair them
or regenerate candidates. These are 279 proposal inputs, not independently
distinct programs, verified answers or cleared training tasks.

The earlier Zephyr integration remains on `taskforge/zephyr-campaign-components`
(commit `31ca2c67f`). Its single outer `map_shard`, one full lifecycle per row,
is retained here, but its old Taskforge runtime and policy are not imported.
This implementation targets main `a17f64ebf`; current Taskforge's event-driven
author, solver, controls, adversary, review and checkpoint/replay remain the
actual lifecycle. Both generation banks use Taskforge arm **S**; that setting
is separate from their original generation stopping strategies.

## Integrity and isolation

- Supply each whole-bank archive's published SHA-256 before extracting it.
  Verify every original build-input hash and the original source identity.
- Convert the legacy `solver_machine` field explicitly to current container
  proposals, using Taskforge's pinned Python image rather than a new image.
- Bind the complete author workspace into the new proposal source hash. A
  different workspace changes the input and cannot resume the original log.
- Hydrate only answer-stripped `candidate.json`, original source, provenance
  and an operator binding record. Generator `expected_json` is refused; other
  possible answer leakage in task text/resources still needs review.
- Retain the public slide resource-hash exclusions. Never clear rights,
  privacy, study-family, numerical reference or scientific gates implicitly.
- All model-authored code runs through native Taskforge sandbox environments,
  not the credential-bearing Zephyr worker. The native container factory uses
  `CONTAINER_PROFILE_SANDBOX` without `secret_env`; cluster/object-store/model
  credentials and parent secrets are not delivered to those actor containers.
- A nonzero lifecycle subprocess produces an explicit failure row and does not
  discard unrelated shard rows. Inspect native status/event evidence: a zero
  process exit is not proof of acceptance, and acceptance is not science clearance.

## Prepare and run

Prepare locally without model calls. Archives and outputs stay private:

```bash
uv sync --frozen --package marin-taskforge --package marin-zephyr
uv run --frozen --no-sync --package marin-taskforge python -m \
  experiments.taskforge.science_banks prepare \
  --bank 8k /private/8k.tar.gz <published-sha256> \
  --bank 32k /private/32k.tar.gz <published-sha256> \
  --exclusions /private/excluded_packets.json \
  --destination /private/current-inputs \
  --published-root s3://<private-prefix>/inputs
```

Upload the converted inputs without overwriting existing artifacts. A run's
rows are JSON objects with `input` (an entry from `inputs.json`), `output`
(the private Taskforge root), and `policy` (a frozen native policy overlay).
Start with one proposal per bank. Use the same policy for both: all three roles
on `glm-5.3`, high pool, container proposals enabled, and an adversary roster.
For these locally grounded inputs, set `tools.web_enabled` to `false`; the bank
requires no external research and should not expose web tools backed by an absent
optional credential. Keep a new immutable policy URI when changing this setting
for a recovery; retain the first attempt and report which policy each attempt used.
Do not transfer the old campaign helper's 4k authoring limits into current
Taskforge: its native runtime manages context and output itself.

Submit a CPU Iris root on the same CoreWeave cluster as the resolved GLM relay,
with extra child resources enabled, model/storage secrets delivered by Iris,
and both `marin-taskforge` and `marin-zephyr` packages synchronized. Its entrypoint:

```bash
python -m experiments.taskforge.science_banks run \
  --rows s3://<private-prefix>/smoke-rows.json \
  --output s3://<private-prefix>/smoke-summary \
  --name science-bank-smoke --workers 2
```

The shard runner must accept `(items, ShardInfo)` on current Zephyr. Its local
regression test uses a nonempty source filtered within the shard, so the real
mapper executes without launching a lifecycle. An empty source alone is
optimized away and would not test this boundary.

The workers run real native Taskforge lifecycles in subprocesses. Check the
published native `status.json`, `workpiece.json`, and event streams before
expanding to the full bank. Keep the driver alive while its child jobs run.
Native event replay records recovery; do not launch overlapping owners for the
same output identities or resume held workpieces without inspecting the cause.
For a diagnosed held item, `one --row '<frozen-row-json>' --resume-held` explicitly
uses native event replay for that identity. The bank map does not automatically
resume held entries. Retain the first attempt and record the recovery job; a
new output root is not a substitute for accounting for previous paid calls.
