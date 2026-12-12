---
title: Pull Request Checks
weight: 10
---

<!--
 Copyright 2026 FlagOS Contributors

 Licensed under the Apache License, Version 2.0 (the "License");
 you may not use this file except in compliance with the License.
 You may obtain a copy of the License at

     http://www.apache.org/licenses/LICENSE-2.0

 Unless required by applicable law or agreed to in writing, software
 distributed under the License is distributed on an "AS IS" BASIS,
 WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 See the License for the specific language governing permissions and
 limitations under the License.
 -->

# Pull Request Checks

All workflows below live under `.github/workflows/`. Unless noted otherwise,
they target pull requests against the `master` branch.

## 1. `triage-collect.yaml` + `triage.yaml` — PR labeling

**Trigger:** `triage-collect.yaml` runs on `pull_request` (`opened`,
`synchronize`, `reopened`, `ready_for_review`) with read-only permissions;
`triage.yaml` runs on `workflow_run` when `triage-collect` completes.

This two-workflow pattern replaces `pull_request_target` for security: the
untrusted PR context (which can execute attacker-controlled code from forks)
runs with read-only permissions and only collects PR metadata, then hands off
to a trusted `workflow_run` context that has write permissions to apply labels.

**`triage-collect.yaml`** (`pull_request` context):
- Saves PR number and title as artifacts.
- Runs on untrusted PR code with `contents: read` only.

**`triage.yaml`** (`workflow_run` context, triggered after `triage-collect`):
- Downloads PR metadata from the artifact.
- Applies path-based labels using `actions/labeler` and `.github/labeler.yml`
  (e.g. `vendor/NVIDIA`, `tests`, `ops/cpp`, `documentation`, `examples`,
  `ops/alpha` — the label set that other workflows key off of).
- Applies a size label (`size/XSmall` … `size/XLarge`) based on diff size.
- Adds a `competition` or `KernelGen` label when the PR title matches those
  programs.

`unittest.yaml` waits for `triage-collect.yaml` to finish before reading
labels. Because `triage.yaml` is triggered by `triage-collect`'s completion and
runs immediately after, labels are always in place before label-gated jobs
decide whether to run.

## 2. `rule-check.yaml` — static rule checks

**Trigger:** `pull_request` on `opened`, `reopened`, `synchronize`; also
`push` to `master`.

A single job, `rule-check-required`, runs on `ubuntu-latest` (15-minute
timeout) and executes the steps below in order. It uses a plain
`actions/checkout` with full history, because the changed-operator step diffs
the PR base against its head.

First it runs `pre-commit`, the same hooks contributors run locally via
`pre-commit install`. On a PR only the files the PR changed are linted
(`--from-ref`/`--to-ref`); on a push to `master` the whole tree is linted. A
hook failure fails the job immediately.

On pull requests it then runs lightweight Python scripts from
`tools/ci_checks/`. `derive_changed_operators.py` maps the files changed
between the PR base and head to operator IDs using `conf/operators.yaml` and
`conf/deprecated_operators.yaml`, and the operator-scoped steps only run when
it finds changes:

| Step | Runs when | Enforces |
|---|---|---|
| `check-operators-yaml` | operators changed | New/changed operators are registered correctly in `conf/operators.yaml` |
| `check-init-exports` | every PR | Operators exported in `__init__.py` are registered and vice versa |
| `check-backend-imports` | every PR | Vendor backend code still imports names that exist in shared code (`utils/`, `runtime/`, `ops/`), so a rename can't break a vendor whose own CI never runs |
| `check-kernelgen-tests` | operators changed | Test files don't call `use_gems()` (bypasses reference comparison) |
| `check-operator-markers` | operators changed | Each operator has a test file and a matching `@pytest.mark.<id>` |
| `check-aten-operators` | operators changed | `for:` entries in `operators.yaml` match valid ATen operator names |
| `check-no-torch-fallback` | every PR | Lines added by the PR in operator code don't call PyTorch compute APIs (see below) |
| `check-api-logs` | operators changed | *(warning-only)* operators follow the API logging convention |
| `check-benchmark-coverage` | operators changed | *(warning-only)* changed operators have a benchmark file |

The blocking checks above (all except the last two) run with
`continue-on-error`, so one failure doesn't hide the others. A final
`Verify required checks passed` step then fails the job if any of them failed.
The two warning-only scripts always exit 0 and emit `::warning` annotations
instead.

`check-no-torch-fallback` checks only the lines a PR adds under `ops/`,
`fused/`, `experimental_ops/` and the vendor `ops/`, `fused/`, `fla/`
directories, so existing violations are not reported. It flags calls to
`torch.<op>()`, `torch.nn.functional.*` and `torch.ops.aten.*`. Allocation and
metadata helpers (`torch.empty`, `torch.zeros`, `torch.cuda.*`, ...) are
allowed. Append `# allow-torch-compute` to a line to exempt it; reviewers
should question every use. The same check runs locally as a `pre-commit` hook
that compares the working tree with `HEAD`; in CI that comparison is empty, so
the dedicated step above is what enforces it.

Steps that don't apply to a PR are skipped, not failed, and the job itself
always exists. Branch protection can therefore require
`rule-check / rule-check-required` directly.

`ci-report-feishu.yaml` listens for `rule-check` completion (`workflow_run`)
and posts a summary to a Feishu Bitable, including for PRs from forks (since
`workflow_run` also executes in the base repo context with access to
secrets).

## 3. `unittest.yaml` — operator and backend tests

**Trigger:** `pull_request` on `opened`, `synchronize`, `reopened`,
`labeled`, `unlabeled`; also `push` to `master` and manual
`workflow_dispatch`.

This is the main test entrypoint. A `preprocess` job first waits for
`triage-collect.yaml` to finish (which triggers `triage.yaml` to apply labels),
then computes the PR's changed files, PR number, current labels, and a
per-backend test matrix (from `.github/backends.json`, filtered to backends
whose `vendor/*` label is present on the PR). All other jobs are
**label-gated** — a job only runs if the PR carries the matching label:

| Job | Runs when label is present | What it does |
|---|---|---|
| `build-doc` | `documentation` (and PR merged) | Syncs docs via `sync-docs.yaml` |
| `cpp-op` | `ops/cpp` | Builds and runs the C++ extension test suite (`cpp-op-test.yaml`) |
| `triton-test` | `tests` | Runs `tools/test-op.sh` on changed operators on an NVIDIA A100-40G runner with official upstream Triton (not FlagTree), via the shared `triton-test.yaml` |
| `examples` | `examples` | Runs `tools/test-examples.sh` (end-to-end model tests) on the `nvidia-a100-0` runner, inside the same container image as `triton-test`, after `pip install -e ".[test]"` |
| `backend-tests` | any `vendor/*` label | Runs `backend-test.yaml` once per matched backend/runner |
| `alpha-ops` | `ops/alpha` | Runs the experimental-ops test script on NVIDIA |

#### `triton-test` Execution Environment and Compiler Policy

The `triton-test` job is the gatekeeper for generic operator correctness and baseline compatibility:
- **Hardware Runner**: Runs on the `nvidia-a100-0` self-hosted runner, a Kubernetes pod with one **NVIDIA A100-40G** GPU. The job runs inside the `nvcr.m.daocloud.io/nvidia/pytorch:26.11-py3` container, in the same way as the containerized vendor jobs below. The runner label, image, and `docker run` options come from the `nvidia-a100` entry in `.github/backends.json`. That entry has `"enabled": false`, so it is not a `backend-tests` target and only stores the container configuration.
- **Shared job**: The job is defined once in the reusable workflow `triton-test.yaml`, which `unittest.yaml` (PR CI, with `--kernel-check`) and `daily.yaml` (full range, sharded) both call. A `resolve` job reads the `nvidia-a100` entry, then the test job checks out the code, runs `tools/gpu_check_nvidia.sh`, runs `pip install -e ".[test]"` and calls `tools/test-op.sh`. The image's PyTorch and Triton are used as they are, because the base and `[test]` extras do not pin them.
- **Compiler Stack**: The environment installs and uses the **official upstream Triton compiler rather than the FlagTree compiler**. This guarantees that all generic baseline implementations in `src/flag_gems/ops`, `src/flag_gems/deprecated`, and `src/flag_gems/experimental_ops` adhere strictly to standard community Triton semantics and maintain guaranteed compatibility with NVIDIA Ampere architecture.

`backend-test.yaml` (a reusable `workflow_call` workflow) checks out the PR
with `checkout-retry`, runs the vendor's GPU-availability check, installs
FlagGems (with `flagos-ai/FlagOps`'s `setup-project` action on native runners,
or a vendor-specific install step in the containerized jobs), then runs `tools/test-op.sh` (or an
alternate `test_script` for `alpha-ops`) scoped to the PR's changed files.

Seven vendors (Enflame, Hygon, Iluvatar, Kunlunxin, MetaX, MooreThreads,
T-Head) only have their driver/runtime available inside a vendor container, so
each has its own `test-<vendor>` job that runs inside that container. Those
jobs install FlagGems on top of the image's existing dependencies instead of
running `setup.sh`, which would rebuild a venv and reinstall torch. The container image, `docker run` options, volume mounts, and
runner labels all come from the `container` block of each backend's entry in
`.github/backends.json`: `unittest.yaml` reads them into the test matrix and
passes them through to `backend-test.yaml` as `workflow_call` inputs. This
keeps the container configuration in a single source of truth
(`.github/backends.json`) shared with the on-demand `command.yaml` workflow
below.

Because these jobs are skipped when the corresponding label is absent, a
`unittest-required` gate job aggregates `preprocess`, `cpp-op`, `triton-test`,
`examples`, `backend-tests`, and `alpha-ops` with `if: always()`, so branch
protection can require a single, always-present check instead of the
individual label-gated jobs.

## 4. On-demand and comment-triggered workflows

These respond to `issue_comment` events on a PR, so anyone with write access
can trigger them by commenting:

- **`command.yaml`** (`/test <operator>:<runner>`) — checks out the PR
  (including forks, via `github/command` with `allow_forks: true`), runs the
  named operator's tests on the named runner, and posts the result (and a
  before/after comparison for existing operators) as a PR comment.
- **`fix-sort.yaml`** (`/fix-sort`) — runs `tools/ci_checks/sort_exports.py
  --fix` from the trusted `master` copy against the PR branch, commits and
  pushes the fix if anything changed, and comments the outcome.

`command.yaml` has one generic job plus one job per containerized vendor
(Enflame, Hygon, MetaX, MooreThreads, Iluvatar, Kunlunxin, T-Head). Because the workflow is
triggered by `issue_comment` rather than `pull_request`, the default checkout
doesn't land on the PR branch, so each job checks it out explicitly via the
`gh pr checkout` in the `checkout-pr` action. The per-vendor jobs
resolve their container image, options, and runner labels from the same
`container` block in `.github/backends.json` (looked up in `preprocess`), so
the container configuration is not duplicated between `command.yaml` and
`backend-test.yaml`. Most jobs use the shared actions from
`flagos-ai/FlagOps` (`checkout-retry`, `checkout-pr`, `setup-project`,
`run-ondemand-test`). Only the Enflame job uses this repository's own
composite actions under `.github/actions/`:

| Composite action | Used for |
|---|---|
| `checkout-retry` | Check out the repository with up to 3 attempts, sleeping 30s between failures |
| `checkout-pr` | Install the `gh` CLI if missing (picking the binary matching the runner's CPU arch), then `gh pr checkout` the PR branch |
| `setup-flaggems` | Run `setup.sh` for the backend and the GPU-availability check |
| `ondemand-test` | Run the single-operator accuracy/perf comparison, upload the result artifact, and post the PR comment |

## Setting required status checks

When configuring branch protection or a repository ruleset for `master`,
prefer the aggregate/gate jobs over individual sub-jobs wherever a workflow
has conditional (`if:`) or label-gated jobs:

- `rule-check / rule-check-required`
- `unit-test / unittest-required`

Requiring a job that GitHub Actions may legitimately skip for some PRs
leaves that check in a permanent "Expected" state and blocks auto-merge
indefinitely, since GitHub's required-check logic does not treat "skipped"
as equivalent to "passed" for that purpose.
