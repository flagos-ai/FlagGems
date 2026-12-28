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

`unittest.yaml` computes path labels locally from the base branch's labeler
configuration and combines them with the PR's current labels. It does not wait
for the asynchronous triage workflows.

## 2. `rule-check.yaml` — static rule checks

The workflow runs for PRs to `master` on `opened`, `reopened`,
`synchronize`, and `edited`. It also runs for pushes to `master` and
`merge_group` events for that branch.

The `rule-check-required` job runs on GitHub-hosted `ubuntu-latest` with a
15-minute timeout. Checkout uses `fetch-depth: 0` to retain the commit history
needed for `base...head` diffs. The `blob:none` filter downloads file contents
as checkout and the checks need them.

PRs and pushes run CPU-only tests for CI tooling and rules. On a PR,
`pre-commit` checks the changed files using `--from-ref` and `--to-ref`.
On a push to `master`, it checks the whole tree.

For PRs, `derive_changed_operators.py` maps changed files to IDs from
`conf/operators.yaml` and `conf/deprecated_operators.yaml`. Steps scoped to
operator changes run when the workflow detects changed operators or inventory
metadata.

| Step | Runs when | Enforces |
|---|---|---|
| `check-operators-yaml` | Operator changes | Required metadata, unique IDs, sort order, and stage versions for newly added operators |
| `check-init-exports` | Every PR | Ordering and duplicate checks for `__all__` and `_FULL_CONFIG` |
| `check-exported-symbols` | Every PR | Operator exports are declared in the inventories, and active operator IDs have exact, same-named exports |
| `check-backend-imports` | Every PR | Vendor imports from shared FlagGems code still resolve |
| `check-direct-ops-imports` | Every PR | Tests and benchmarks use the top-level `flag_gems.<name>` API for dispatchable operators |
| `check-kernelgen-tests` | Operator changes | Changed test code follows the restriction on calling `use_gems()` |
| `check-operator-markers` | Operator changes | Each checked operator has a test with its expected pytest marker |
| `check-aten-operators` | Operator changes | ATen names in the `for` field follow the naming rules |
| `check-no-torch-fallback` | Every PR | New lines in operator code follow the restrictions on PyTorch compute calls |
| `check-api-logs` | Operator changes | Changed operator functions identified by their registered IDs log with the expected prefix and operator name |
| `check-benchmark-coverage` | Operator changes | Missing benchmark coverage produces a warning |

The blocking checks in the table run with `continue-on-error` so the job can
report multiple failures. The final `Verify required checks passed` step fails
the job if any blocking check failed. The job also checks the PR description
against the template.

`check-exported-symbols` compares each `id` in `conf/operators.yaml` verbatim
with the `__all__` entries of operator packages under `src/flag_gems`,
including any leading underscore. The `for` field describes ATen schemas.
`conf/operators_without_exports.yaml` tracks existing IDs without an exact
export. The check fails if a missing ID is outside the list or a listed ID
still lacks an export after a change to its metadata or implementation. It
also fails when an active ID loses its last matching export. Remove an entry
from the list when the ID gains a matching export or leaves
`conf/operators.yaml`.

Run `python tools/ci_checks/check_exported_symbols.py` from the repository
root to audit all IDs, including those already on the list.

`check-no-torch-fallback` checks only lines a PR adds under `ops/`,
`fused/`, `experimental_ops/` and the vendor `ops/`, `fused/`, `fla/`
directories. It flags calls to `torch.<op>()`, `torch.nn.functional.*` and
`torch.ops.aten.*`. Allocation and metadata helpers such as `torch.empty`,
`torch.zeros` and `torch.cuda.*` are allowed. The `# allow-torch-compute`
comment exempts an individual line. The local pre-commit hook compares the
working tree with `HEAD`, while the CI step compares the PR revisions.

In the merge queue, the workflow reports the same
`rule-check / rule-check-required` status with the steps skipped. Branch
protection can require that job directly.

`ci-report-feishu.yaml` listens for `rule-check` completion
(`workflow_run`) and posts a summary to a Feishu Bitable, including for PRs
from forks.

## 3. `unittest.yaml` — operator and backend tests

**Trigger:** `pull_request` on `opened`, `synchronize`, `reopened`,
`labeled`, `unlabeled`; also `push` to `master` and manual
`workflow_dispatch`.

This is the main test entrypoint. Its `preprocess` job computes changed files,
a run identifier and labels. Backend selection and matrix expansion happen in
`backend-test-matrix.yaml`, using enabled profiles whose `vendor/*` label is
present. Other jobs retain their own conditions:

| Job | Runs when label is present | What it does |
|---|---|---|
| `build-doc` | `documentation` (and PR merged) | Syncs docs via `sync-docs.yaml` |
| `cpp-op` | `ops/cpp` | Builds and runs the C++ extension test suite (`cpp-op-test.yaml`) |
| `triton-test` | `tests` | Runs `tools/test-op.sh` on changed operators on an NVIDIA A100-40G runner with official upstream Triton (not FlagTree), via the shared `triton-test.yaml` |
| `examples` | `examples` | Runs `tools/test-examples.sh` (end-to-end model tests) on the `nvidia-a100-0` runner, inside the same container image as `triton-test`, after `pip install -e ".[test]"` |
| `backend-tests` | any `vendor/*` label | Calls `backend-test-matrix.yaml`, then one `backend-test.yaml` job per selected backend |
| `alpha-ops` | `ops/alpha` | Runs the experimental-ops test script on NVIDIA |

#### `triton-test` Execution Environment and Compiler Policy

The `triton-test` job is the gatekeeper for generic operator correctness and baseline compatibility:
- **Hardware Runner**: Runs on the `nvidia-a100-0` self-hosted runner, a Kubernetes pod with one **NVIDIA A100-40G** GPU. The job runs inside the `nvcr.m.daocloud.io/nvidia/pytorch:26.03-py3` container, in the same way as the containerized vendor jobs below. The runner label, image, and `docker run` options come from the `nvidia-a100` entry in `.github/backends.json`. That entry has `"enabled": false`, so it is not a `backend-tests` target and only stores the container configuration.
- **Shared job**: The job is defined once in the reusable workflow `triton-test.yaml`, which `unittest.yaml` (PR CI, with `--kernel-check`) and `daily.yaml` (full range, sharded) both call. A `resolve` job reads the `nvidia-a100` entry, then the test job checks out the code, runs `tools/gpu_check_nvidia.sh`, runs `pip install -e ".[test]"` and calls `tools/test-op.sh`. The image's PyTorch and Triton are used as they are, because the base and `[test]` extras do not pin them.
- **Compiler Stack**: The environment installs and uses the **official upstream Triton compiler rather than the FlagTree compiler**. This guarantees that all generic baseline implementations in `src/flag_gems/ops`, `src/flag_gems/deprecated`, and `src/flag_gems/experimental_ops` adhere strictly to standard community Triton semantics and maintain guaranteed compatibility with NVIDIA Ampere architecture.

`backend-test-matrix.yaml` resolves runner labels, compiler selection, GPU
checks and container configuration from `.github/backends.json`.
`backend-test.yaml` executes one resolved backend/shard: checkout with retry,
prepare dependencies, check devices, run tests and upload requested coverage.
Native runners use `setup-project`; vendor images use
`.github/scripts/backend-setup.sh` to preserve image-managed compilers and
reconcile dependency pins. Container volumes and device options are retained.
There are no per-vendor conditional jobs inside each matrix item.

The `alpha-ops` job uses the same path with `test_mode: experimental`.
`backend-tests` uses `test_mode: changed` and passes the changed-file list.
The existing `unittest-required` job continues to aggregate results for branch
protection. See [Shared backend testing](backend-testing.md) for the request
format and execution modes.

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

`command.yaml` retains command authorization (`write` or `admin`, including
PRs from forks), validates the operator and runner alias, and records the PR
head and base commit SHAs. It submits a single-target request to the same
`backend-test-matrix.yaml` workflow with `test_mode: ondemand`.

The shared executor checks out the requested head, runs accuracy/performance
tests, and compares existing operators against the recorded PR base commit.
The operator is considered existing when its pytest marker is found in that
base revision. After switching revisions, the baseline package is reinstalled
without dependencies so non-editable installs also load the baseline code.
The `run-ondemand-test` action from `flagos-ai/FlagOps` uploads results and
posts the PR report. Only this entrypoint supplies PR comment write permission;
normal PR CI and daily runs remain read-only.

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
