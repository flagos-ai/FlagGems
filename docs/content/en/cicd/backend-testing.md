---
title: Shared Backend Testing
weight: 15
---

<!-- Copyright 2026 FlagOS Contributors; SPDX-License-Identifier: Apache-2.0 -->

# Shared backend testing

The backend tests in `daily.yaml`, `unittest.yaml` and `command.yaml` share
one scheduling and execution path:

```text
daily.yaml ─────┐
unittest.yaml ──┼─> backend-test-matrix.yaml ─> backend-test.yaml
command.yaml ──┘        resolve + matrix         one backend/shard
```

The entrypoints select test scope and retain their event-specific behavior.
The dispatcher resolves hardware configuration from `.github/backends.json`
and expands shards. The executor contains a single job, with a container
object for containerized targets or an empty string for native runners.
Consequently, an Ascend shard does not create skipped jobs for other vendors.
Only an empty request may skip the dispatcher's matrix job.

## Requests and execution modes

`targets` is a JSON array. Each object specifies exactly one `backend` ID or
command `alias`, and may specify an integer `total_shards` (1–256). For example:

```yaml
uses: ./.github/workflows/backend-test-matrix.yaml
with:
  targets: '[{"backend":"ascend-cann900","total_shards":8}]'
  test_mode: full
  run_tag: daily-20261218
  quick_tests: true
  coverage: true
```

Alternatively, `labels` accepts a JSON array of PR labels. Only enabled
backend profiles with matching labels are selected. Explicit backend and
alias requests may select disabled profiles, allowing manual testing before
a backend is enabled for automatic PR CI. Duplicate targets are removed;
unknown profiles and invalid shard counts fail before scheduling hardware.
The combined matrix cannot exceed 256 jobs.

| Mode | Entry point | Test behavior |
|---|---|---|
| `changed` | `unittest.yaml` | Pass `changed_files` to `tools/test-op.sh` |
| `full` | `daily.yaml` | Set `CHANGED_FILES=__ALL__` and pass shard settings |
| `experimental` | `unittest.yaml` alpha job | Run `tools/test-op-experimental.sh` |
| `ondemand` | `command.yaml` | Test one `ops` identifier and compare against `baseline_ref` if it already exists |

`run_tag` identifies the request rather than necessarily a PR; shard tags
include the backend and shard number. Concurrency groups distinguish the
entrypoint, test mode, backend, runner, request and shard, allowing modes to
run independently while superseding repeated requests for the same target.
`quick_tests` controls reduced full-run case selection. `coverage` controls
upload of full-run HTML reports and summaries; the full-run test script itself
collects coverage. Artifact names remain compatible with `coverage.yaml`.

`checkout_ref` selects the tested revision when provided. For `/test`, the
command handler records the PR head and base SHAs, including fork PRs. The
executor preserves its helper scripts before changing revisions, checks for
the operator's pytest marker in the base revision, and reinstalls baseline
code without dependencies after switching commits. The common reporting
action uploads results and posts the comparison comment. The command
entrypoint retains authorization checks and PR write permission; reusable
workflows inherit caller permissions without increasing them.

## Backend configuration and maintenance

Runner labels, command aliases, compiler selection, GPU checks, container
images, device options and volumes belong in `.github/backends.json`.
`command_runners` can override the runner for specific aliases, such as
`a100` and `h100`; other aliases use the profile's canonical runner.
Container targets use the repository-specific `runs_on_default` or
`runs_on_vllm` runner.

Dependency versions remain in `src/flag_gems/backends.yaml`. Native runners
use the shared `setup-project` action. Vendor images use
`.github/scripts/backend-setup.sh`, preserving their compiler helpers and
reconciling installed dependencies against the pinned configuration.
Kunlunxin workspace cleanup, XPU reset/event settings, and the Hygon
flash-attention-backward test path are retained. A new container vendor also
needs an installation case in that script.

CPU-only routing checks can be run with:

```bash
node --test .github/scripts/resolve_backend_tests.test.cjs
for script in .github/scripts/backend-*.sh; do bash -n "$script" || exit 1; done
```

These validate scheduling and shell syntax. Device setup, accuracy tests,
performance tests, coverage uploads and PR comments require a GitHub Actions
run on the corresponding hardware.
