---
title: Scheduled and On-Demand Testing
weight: 20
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

# Scheduled and On-Demand Testing

Beyond per-PR checks, FlagGems runs broader test sweeps on a schedule to
catch regressions that only show up across the full operator suite or across
vendors that aren't touched by a given PR.

## `pr-patrol.yaml` — daily PR patrol

**Trigger:** `schedule` (`13 12 * * *`, daily at **20:13 Beijing time / 12:13 UTC**)
and manual `workflow_dispatch`. GitHub scheduling may delay the actual start.

Scans all open PRs, synchronizes status and independent `activity/stale` labels,
updates the existing status card on each PR, and refreshes the
[PR Daily Patrol Dashboard](https://github.com/flagos-ai/FlagGems/issues/12766)
in place. Each scan also checks non-draft PRs for workflow runs on their current
commit that genuinely await approval and approves each waiting run once,
independently of PR category or author association.

Manual runs accept `dry_run`, `comment`, and `dashboard` inputs. Use
`dry_run=true` for a read-only preview. See [PR patrol](pr-patrol.md) for
classification rules, CI approval criteria, inactivity tracking, and input defaults.

## `daily.yaml` — full-suite regression on NVIDIA and Ascend

**Trigger:** `workflow_dispatch`. The current file does not declare a native
`schedule` trigger; any periodic invocation must come from an external scheduler.

Runs the entire operator test suite (not just changed operators):

- `cpp-op` — the full C++ extension test suite.
- `triton-test` — `tools/test-op.sh` with `CHANGED_FILES=__ALL__`, which
  expands to every `tests/test*.py` file. It runs as 8 matrix shards through
  the shared `triton-test.yaml` workflow on the `nvidia-a100-0` runner
  (a pod with one **NVIDIA A100-40G** GPU, running the
  `nvcr.m.daocloud.io/nvidia/pytorch:26.03-py3` image, configured by the
  `nvidia-a100` entry in `.github/backends.json`) with the official upstream
  **Triton** compiler rather than FlagTree, to test baseline compatibility on
  official Triton and the Ampere architecture.
  Each shard collects coverage and uploads it as an
  `op-ut-coverage-shard<N>` artifact.
- `ascend-op` — the same full suite in 8 shards, submitted as
  `[{"backend":"ascend-cann900","total_shards":8}]` to
  `backend-test-matrix.yaml` with `test_mode: full`, `quick_tests: true`
  and `coverage: true`. The dispatcher resolves the `cann9` runner and GPU
  check from `.github/backends.json`. Each shard calls the single-job
  `backend-test.yaml`, so unrelated vendor jobs are not created. Artifacts
  retain the `op-ut-coverage-ascend-cann900-shard<N>` naming convention.
  See [Shared backend testing](backend-testing.md).
- `examples` — `tools/test-examples.sh` against all example/model tests, on
  the `nvidia-a100-0` runner inside the same container image as `triton-test`.

## `coverage.yaml` — publish coverage to the docs site

**Trigger:** `workflow_run` after `daily` completes; also manual
`workflow_dispatch` with a `run_id` input.

Downloads every artifact in the `daily` run whose name is `op-ut-coverage` or
starts with `op-ut-coverage-` (one per NVIDIA or Ascend shard). If there are
none, it publishes nothing. Each artifact holds the HTML report of its own
shard and the raw coverage data is not uploaded, so the reports are not merged.
Each one is published separately: its HTML report goes to
`docs/static/coverage/<COVERAGE_ID>` and its summary markdown to
`docs/content/en/references/test/unit/<COVERAGE_ID>-summary.md`, where
`COVERAGE_ID` comes from a file in the artifact and starts with the date (for
example `20261113-shard0`). The commits are pushed directly to the `gh-pages`
branch. `hugo-site.yaml` rebuilds and republishes the site when `coverage`
completes and on pushes to `gh-pages`.

## `ops-test.yaml` — multi-vendor QA acceptance testing

**Trigger:** `workflow_dispatch` only, with optional `branch`, `vendors`,
`ops`, `upload_log`, and `send_feishu` inputs. GitHub Actions' native
`schedule` trigger isn't used — it was observed to delay or drop runs by
1-5 hours under load, which isn't acceptable for GPU test scheduling.
Instead, `.github/scripts/trigger_workflow.sh` is installed as a crontab job
on an always-on control-plane server; by default it fires `30 21 * * 3,6`
(Beijing time, Wednesday and Saturday) and calls the GitHub API to dispatch
this workflow, so GitHub still allocates the runners and executes it. The
script retries on failure and checks for a duplicate run before retrying, to
avoid double-triggering.

Runs the full (or a filtered) operator suite across every enabled vendor
backend for QA acceptance testing — of a scheduled sweep via the external
dispatcher, or of a specific branch/vendor/operator set via a manual run
before a release. The `prepare` job resolves the checkout ref (defaulting
to `master`) and builds the backend matrix from
`.github/configs/backends/config.yaml` plus one YAML file per backend,
filtered by the `vendors` input (case-insensitive, empty = all enabled
vendors); the `ops` input likewise narrows the run to specific operators
(empty = every stage via `--stages all`).

Every backend runs in the single `test-container` job, inside the backend's
Docker image. Its job timeout is 1440 minutes (24h), the only timeout for the
test run, to accommodate the longest vendor runs (e.g. Ascend 910B).

Each matrix job retries checkout up to three times (with 30s backoff),
installs FlagGems, checks GPU availability, runs `tools/run_tests.py`
scoped by `--ops` or `--stages all`, summarizes results with
`add_labels`/`psum_text`/`psum_html`, packages them into a per-vendor
archive, and — unless disabled via the `upload_log`/`send_feishu` inputs —
uploads the archive to the internal op-monitor service and posts a Feishu
notification with the outcome.

## Manually dispatched utility workflows

The following workflows only have a `workflow_dispatch` trigger. They are run
by hand from the **Actions** tab (**Run workflow**) or with `gh workflow run`.

### `random-test.yaml` — run selected operators on a chosen runner

**Trigger:** `workflow_dispatch` with three required inputs:

| Input | Meaning | Example |
|---|---|---|
| `runner` | Runner label to run on | `a100`, `h100`, `h20`, `ascend`, `cann9`, `metax`, `maca381`, `enflame`, `cambricon` |
| `operators` | Comma-separated operator names | `add,mul,softmax` |
| `gpus` | Comma-separated GPU indices | `0,1` |

```bash
gh workflow run random-test.yaml \
  -f runner=a100 -f operators=add,mul,softmax -f gpus=0,1
```

The `check-permission` job first verifies that the triggering user belongs
to the `FlagGems` team; otherwise the test job is skipped. The `test-operator`
job then maps the runner label to a vendor and backend profile (for example
`a100`/`h100`/`h20` → `nvidia-cuda133`, `ascend`/`cann9` → `ascend-cann900`;
an unknown label is used as both values), checks out the code, runs the
vendor's GPU check script and `setup-project` (from `flagos-ai/FlagOps`), and
executes
`tools/run_tests.py --ops <operators> --gpus <gpus>`. The `results/`
directory is uploaded as the `random-test` artifact.

Do not put spaces in `operators` or `gpus`, since they are passed straight
onto the command line. To reproduce locally, run `tools/run_tests.py`
directly.

### `probe-node.yaml` — inspect a self-hosted runner's environment

**Trigger:** `workflow_dispatch` with one required input, `runner` (runner
label, default `h100`).

Collects environment information from a self-hosted runner so you can choose
the right backend profile for it (for example `nvidia-cuda133` vs
`nvidia-cuda128`). It needs only bash on the runner and does not check out
the repository. It reports:

- OS and Python: `uname -a`, `python3 --version`
- Container / virtualization: `/.dockerenv`, `/proc/1/cgroup`,
  `systemd-detect-virt`, PID 1
- Memory: `free -h` and the cgroup memory limit
- GPU: `nvidia-smi`, plus per-GPU total/used/free memory
- CUDA toolchain: `nvcc --version` and `/usr/local/cuda*`

The output goes to the job log and to the run's **Summary** page
(`$GITHUB_STEP_SUMMARY`). The probe is read-only and has no team-membership
check. The GPU and CUDA probes are NVIDIA-specific; on other vendors they
print "not found" while the remaining sections still apply.

### `review-stats.yaml` — pull request analytics report

**Trigger:** `workflow_dispatch` with two optional inputs:
`report_date_start` and `report_date_end`, both in `dd/MM/YYYY` format.

Runs on `ubuntu-latest` and uses
[`AlexSim93/pull-request-analytics-action`](https://github.com/AlexSim93/pull-request-analytics-action)
to analyze `flagos-ai/FlagGems` pull requests (review turnaround, activity,
and similar metrics) over the given date range. Working hours are configured
as 9:00–23:00 in the `Asia/Shanghai` time zone. The report is created as an
issue in the `flagos-ai/FlagGems` repository, so the job needs
`issues: write` (plus read access to contents, pull requests and statuses).

```bash
gh workflow run review-stats.yaml \
  -f report_date_start=01/09/2026 -f report_date_end=30/09/2026
```

## Comment-triggered PR commands

`command.yaml` (`/test <operator>:<runner>`) and `fix-sort.yaml` (`/fix-sort`)
are started by commenting on a pull request rather than by `workflow_dispatch`
or a schedule, so they are documented in
[Pull request checks](pull-request.md) together with the checks
they complement.

## Feishu and monitoring integrations

- `ci-report-feishu.yaml` reports every `rule-check` completion to a Feishu
  Bitable for tracking pass/fail trends over time. It is triggered by
  `workflow_run` (not `pull_request`), so it executes in the base repository
  and its secrets are available even for fork PRs; the run itself only needs
  `tools/ci_report_feishu.py` (standard library only) plus a token, so it
  runs on the self-hosted `cpu-runner` and checks out with `robust-checkout`
  from `flagos-ai/FlagOps` (5 rounds, SSH then HTTPS). Because the GitHub API can lag behind a finished run, the
  script sleeps 5s and then retries up to 3 times with 10s/20s backoff. Its
  per-PR role is described under `rule-check` in
  [Pull request checks](pull-request.md).
- `ops-test.yaml` sends Feishu chat notifications via
  `.github/scripts/notify_feishu.py`.
- `ops-test.yaml` also uploads results to an internal "op-monitor" HTTP
  service for longer-term dashboards.

These are observability workflows; they do not gate merges.
