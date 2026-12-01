# Build science tasks from notebooks, repositories and papers

Use this guide to prepare one source-grounded task and run it through current
Taskforge on Iris using Zephyr. From your checkout, start with the credential-free
example in `experiments/taskforge/README.md`.

The workflow is:

**select source → freeze a curated packet → write/select a proposal → package →
cluster smoke → author/validate/review → inspect → independent clearance**.

Source acquisition and proposal writing are operator steps in this branch.
`prepare-source` packages files; it does not read a URL and invent tasks.
Taskforge supplies the author, controls, solver, adversary and review lifecycle.
An accepted task can contain rewritten instructions or data. Keep the original
packet and measure fidelity separately.

## Select and freeze the source

Use a small, fresh directory containing only files approved for the author.
Retain the untouched original privately, including its version, retrieval URL,
license and hashes. Record any omissions or redactions in `provenance.json`
inside the curated directory. That record is also author-visible: omit answers.

| Source | Pin and attach | Choose a task around | Common reason to stop |
|---|---|---|---|
| Notebook | Repository commit or deposited notebook hash; selected input/schema/method cells; small raw input tables; dependency notes | A specified analysis on original rows, with an independently computable result | Missing data, cached answers, participant-level sensitive information, or a workflow requiring unavailable infrastructure |
| Repository | Exact commit; selected source/config/schema files; a small data fixture; licenses; setup requirements | Reproduce or implement one measurable behavior against independent tests | Live services, secrets, incompatible dependencies, missing constituent rights, or no executable correctness criterion |
| Paper | DOI/version, licensed methods excerpt, data deposit/version and selected raw tables with units and column definitions | Recompute an analysis or test a method on pinned data | PDF conclusions alone, inaccessible underlying data, ambiguous units/statistics, or data use restrictions |

Do not use a URL or a paper abstract as a substitute for executable inputs. The
current proposal schema has `source.kind` values `repo` and `capability`; use
`repo` for a pinned repository and `capability` with a stable notebook/deposit/DOI
reference for other sources. Packaging retains that reference and the original
hash declaration in `workspace/source-binding.json`, then binds the native
source hash to the complete packaged workspace.

Before attaching a notebook, inspect cells as data. Remove executed outputs,
cached result tables, benchmark solutions and answer-producing cells from the
author packet. Retain the original and the removal record privately. For repos,
copy selected files into the packet; do not point at an entire checkout. Hidden
paths and symlinks are refused, but the packager cannot detect every secret or
answer in ordinary text. Review contents yourself. Do not attach private labels,
reference answers or manuscript conclusions as ground truth.

Do not run downloaded notebooks or repository code on your credential-bearing
machine. During authoring, model-authored code runs in isolated native sandbox
actors. Only files explicitly included in the final TaskSpec reach the solver or
grader. Curating an author packet does not clear it for solver exposure.

## Write one proposal

Copy `experiments/taskforge/examples/notebook.proposal.json` and replace its content. A human or a model can draft it, using only the approved
packet. Preserve the prompt, decoding settings, raw response, corrections and
rejected alternatives if a model is used. Budget those calls separately; this
branch has no generic source-to-proposal generation command.

Use these six Markdown headings, once each, in order:

1. `## Task`: self-contained scientific question, input scope and exact response contract.
2. `## Realism and workflow`: what the solver actually does and which claims the data support.
3. `## Research plan`: required outside facts/artifacts, or why none are needed.
4. `## Build plan`: how to produce TaskSpec resources and compute the reference in isolation.
5. `## Grader design and controls`: strict required fields, units, rounding/tolerance,
   correct controls and plausible wrong/empty/shortcut controls.
6. `## Risks and null conditions`: leakage, unsupported interpretations and explicit reasons to stop.

For the source-packet path use a non-null `environment: "container"` proposal.
Start with `verification: "code"`, `composite: []` and `grounding: "unverified"`.
Keep `research_need: "not_needed"` only when all required inputs are attached.
List source files as `source/<relative-path>` in `header.resources`; they appear
at `workspace/source/<relative-path>` in the author workspace. All regular files
in the curated directory are attached, including provenance and dependency notes.
A listed resource missing from the directory fails preparation.

Code verification should compute its reference from raw inputs, check every
required field and reject wrong units, missing fields, non-finite values and
materially incorrect results. Specify whether rounding is required or merely a
presentation choice, so the grader's tolerance agrees with the task. A published
number or a generator's answer hypothesis is not an independent reference.

The pinned Python image limits dependencies. Source-repair tasks can use their
own already-built pinned images; see [native environments](https://github.com/marin-community/marin/blob/main/lib/taskforge/README.md#environments).
Tasks requiring unsupported services or image builds need separate preparation.

## Run one cluster smoke

### Access and setup

Run commands from this checkout's repository root. Follow the
[Iris documentation](https://github.com/marin-community/marin/blob/main/lib/iris/README.md) to obtain your own authenticated
Marin access and permission to federate a root job to CoreWeave. An internal
`local_admin` controller URL cannot submit a federated root. This guide uses
`cw-us-east-02a`, matching the demonstrated bank run. Confirm the target cluster,
model relay and storage are co-located before launching.

```bash
uv sync --frozen --package marin-taskforge --package marin-zephyr --group test
# Supply values privately in your shell; never commit or print them.
# Required: CW_KEY_ID, CW_KEY_SECRET, GLM_API_KEY, GLM_BASE_URL.
# GLM_BASE_URL is a currently resolved, in-cluster reachable relay URL ending in /v1.
```

Ask the model-service owner for the relay and token; do not reuse another
operator's credential files or copy a historical pod IP from a run report. The
checked-in policy selects GLM-5.3 high for all three roles, enables container/code
proposals and an adversary, and disables author web tools. It requires no
`PARALLEL_API_KEY`. For research-dependent tasks, explicitly enable web tools
and supply valid web credentials; absence otherwise becomes a late HTTP401 hold.

### Prepare and upload

Choose a new private prefix and job name. Never use the published campaign's
input/result roots or another tester's root. The following prepares the demo;
substitute your curated directory and proposal after it works.

```bash
LOCAL=$(mktemp -d)
RUN=tf-notebook-$(date -u +%Y%m%dT%H%M%SZ)
ROOT="s3://marin-us-east-02a/<your-private-prefix>/$RUN"

uv run --frozen --no-sync --package marin-taskforge python -m \
  experiments.taskforge.science_banks prepare-source \
  --proposal experiments/taskforge/examples/notebook.proposal.json \
  --source-directory experiments/taskforge/examples/source_packet \
  --label notebook-demo --destination "$LOCAL/inputs" \
  --published-root "$ROOT/inputs" --output "$ROOT/results" \
  --policy "$ROOT/policy.json"

# Check ROOT is new before copying. -n prevents replacement but skips existing files;
# it cannot prove an existing prefix is the packet you intended.
uv run --frozen --no-sync --package marin-taskforge fsutil cp -r -n \
  "$LOCAL/inputs/*" "$ROOT/inputs/"
uv run --frozen --no-sync --package marin-taskforge fsutil cp -n \
  experiments/taskforge/examples/local-policy.json "$ROOT/policy.json"
```

Preparation writes native proposals, workspace payloads, original proposals,
`inputs.json` and `rows.json`. A change to the proposal or any attachment creates
a different candidate/output identity; existing local files are never replaced.
This protects replay from silently changing author inputs. Use a fresh local
directory and storage prefix for changed inputs. For sensitive sources, review
who can read the destination before uploading. Avoid cross-region transfers;
anything over 10 GB needs explicit size-specific approval.

### Submit the Zephyr root

This launches paid model calls. Start with one worker and inspect its native
outcome before scaling. Iris delivers secrets by name; values stay off argv.

```bash
uv run --frozen --no-sync --package marin-taskforge iris --cluster=marin job run \
  --target-cluster cw-us-east-02a --no-wait --enable-extra-resources \
  --cpu 2 --memory 8GB --disk 32GB --timeout 10800 --max-retries 0 \
  --job-name "$RUN" --sync-package marin-taskforge --sync-package marin-zephyr \
  --include 'experiments/taskforge/science_banks.py' \
  --secret CW_KEY_ID env:CW_KEY_ID --secret CW_KEY_SECRET env:CW_KEY_SECRET \
  --secret GLM_API_KEY env:GLM_API_KEY -e GLM_BASE_URL "$GLM_BASE_URL" \
  -- python -m experiments.taskforge.science_banks run \
  --rows "$ROOT/inputs/rows.json" --output "$ROOT/summary" --name "$RUN" --workers 1
```

Keep the root alive while children execute. Parent/workers handle credentials;
the native sandbox factory launches the untrusted code actors without those
secrets. Do not replace it with local execution on the worker.

## Inspect, recover and scale

Use the actual `/<user>/<job>` ID returned by Iris:

```bash
uv run --frozen --no-sync --package marin-taskforge iris --cluster=marin \
  job describe /<user>/<job>
uv run --frozen --no-sync --package marin-taskforge iris --cluster=marin \
  job logs /<user>/<job> --max-lines 100
```

The root's logs can be quiet while workers run. Inspect its coordinator/worker
child jobs too. Use `fsutil ls "$ROOT/results/"` to find the label/candidate
prefixes and `fsutil cat` for their small `status.json` files. Inspect the native
`workpiece.json`, decisions, controls, solver/adversary evidence and event logs.
A process exit of zero does not imply acceptance. Native acceptance does not
certify scientific correctness or novelty.

| Signal | Next step |
|---|---|
| `accepted` | Record the band, final submission, any baseline reversion and review limitations; proceed to independent review |
| `abandoned` | Preserve the scientific/grading findings; do not rerun with weaker tolerances to raise acceptance |
| `held` | Diagnose infrastructure/provider/credential cause; archive original snapshots; ensure the old owner has stopped before explicit replay |
| `terminal: null` | Check the owning process and checkpoint timestamp; do not start a second owner |
| Nonzero shard `process_exit`, no native status | Inspect the worker traceback; hydration may have failed before native calls; account for the input explicitly |

For a held source packet, take the exact row from `rows.json` and submit
`python -m experiments.taskforge.science_banks one --row '<row-json>' --resume-held`
as a **new Iris job**, with the same package/secret delivery as above. Do not run
`one` on a laptop. Preserve the original status, workpiece and event snapshots
before recovery. Use a new policy URI for a diagnosed configuration change and
record the change; do not overwrite the frozen overlay. Replay can make new model
calls when command outputs or configuration differ. A new result root also does
not erase the cost or disposition of the prior attempt.

Before calling a campaign complete, reconcile the summary JSONLs against every
frozen row, including nonzero exits, and require a native terminal outcome for
every identity. Record root/recovery job IDs and artifact hashes. Do not restart
the shared cluster to fix a workload.

To scale, prepare each source/proposal in a separate local directory under a
unique label, combine its row entries into a frozen JSON list, check uniqueness
of `(input.bank, input.candidate_id)`, and publish it at a new rows URI. Increase
`--workers` only after the smoke's actual validation/review succeeds. Both S
separate-session mode and native limits are inherited by the adapter; generation
stopping-strategy names are unrelated to Taskforge mode S.

For usage, timing and reason counts, use the
[native report command](https://github.com/marin-community/marin/blob/main/lib/taskforge/README.md#outputs). It reads event
artifacts: run it near storage for large campaigns, not across regions from a
personal machine. Counts of accepted derivatives alone do not establish a
source-generation recipe's independently verified yield or dollar cost.

## Before training or release

Retain separate dispositions for raw proposals, format rejection, independently
verified references, native acceptance, scientific review and training approval.
Review the final accepted task's data and scope against the original packet;
hardening can change either. Recompute references independently, audit numerical
contracts and shortcuts, check semantic duplicates/study families/eval overlap,
and clear constituent rights and privacy. Keep demo/public examples excluded.
No command in this guide registers tasks in TaskTrove or Atlas or grants those
clearances.

The historical bank-specific conversion and evidence are documented in
`experiments/taskforge/SCIENCE_BANKS.md`. They require
private archives and should not be the first-checkout smoke test.
