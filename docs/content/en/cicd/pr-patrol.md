---
title: PR Patrol
weight: 25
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

# PR Patrol

The `pr-patrol` workflow (`.github/workflows/pr-patrol.yaml`) scans all open
pull requests and summarizes the next action for each PR. It is scheduled for
**20:13 Beijing time (12:13 UTC) every day**; GitHub may delay the actual start.
The implementation is in `.github/scripts/pr_patrol.py`.

## Outputs

Each scan synchronizes one mutually exclusive `status/*` label per PR and creates or
updates its bot status card comment. It also updates the body of the
[PR Daily Patrol Dashboard](https://github.com/flagos-ai/FlagGems/issues/12766)
in place, rather than creating a new issue for each scan. The dashboard and
Actions job summary show category counts, ready-to-merge PRs, and inactive PRs.
A Feishu summary is sent when the required credentials are configured.

## Status categories

The first matching condition in this table determines the status. All checks
refer to the latest PR commit.

| Label | Condition |
|---|---|
| `status/draft` | The PR is a draft. |
| `status/needs-rebase` | GitHub reports merge conflicts. |
| `status/needs-cla` | A `license/cla` check is present and has not passed. |
| `status/changes-requested` | Review feedback still awaits an author response or update. |
| `status/ci-failed` | An applicable check failed, timed out, was cancelled, or requires action. |
| `status/ready-to-merge` | The PR is mergeable and clean, `rule-check-required` passed, required reviews are approved, and no review threads remain unresolved. |
| `status/first-time-contributor` | A first-time author has no substantive CI results or no `rule-check-required` result. |
| `status/no-ci-results` | There are no substantive CI checks; CLA, triage, and collect checks alone do not qualify. |
| `status/needs-rereview` | Required CI and description checks passed; prior review feedback was answered, resolved, or followed by an author commit, or a human review already exists. |
| `status/needs-review` | Required CI and description checks passed; no prior human review is recorded. |
| `status/needs-info` | Required PR description sections are missing or the required check has not passed. |
| `status/stale` | No other actionable problems, and more than 90 days since the last human activity; replaces eligible review/merge statuses after classification. |

The check named **`backend-tests / ascend-cann900 / test`** only contributes
to `status/ci-failed` when the PR has the **`vendor/Ascend`** label. Without
that label, its failure is ignored by patrol. Other failed checks still count.
This changes patrol classification only; it does not change workflow results
or branch protection rules.

Failures of **`backend-tests / enflame-tops1929 / test`** are ignored by patrol
for all PRs, regardless of vendor labels. Other Enflame checks still count.

Description validation respects the PR template rollout date: PRs created
before the template took effect are exempt from its required sections.
Patrol classifications guide triage; maintainers still decide whether to merge.

## Automatic CI approval

On each scan, every non-draft PR is checked for workflow runs on its current
commit that are awaiting approval, regardless of its status category or author
association. Patrol approves matching `pull_request` runs with `action_required`
status and no jobs, after rechecking that the PR is still open, non-draft, and
at the same head commit. Completed test failures are not rerun through this
approval path.

## Inactivity tracking

`status/stale` is a mutually exclusive category for PRs with **more than 90 days
since the last human activity and no other actionable problems**. Patrol first
classifies the PR normally. Only `status/needs-review`, `status/needs-rereview`,
and `status/ready-to-merge` may become `status/stale`; drafts, conflicts, CLA
issues, unanswered review feedback, CI failures, missing CI results, and missing
required information retain their own categories. Exactly 90 days is not stale.

Human comments/edits, reviews, attributed commits, and supported manual metadata
actions count; bot updates do not reset the clock. The dashboard includes a
`status/stale` row and a list of stale PRs with their last human activity time.
Every PR contributes to exactly one status row, so the status counts sum to the
total open PR count. A later human action or a newly detected problem moves the
PR back to the appropriate status on the next scan. Existing `activity/stale`
labels are removed during label synchronization.

## Manual runs

Select **Actions → pr-patrol → Run workflow**. The inputs are:

| Input | Default | Effect |
|---|---|---|
| `dry_run` | `false` | Compute classifications and print a summary without changing GitHub state, approving CI, or sending Feishu notifications. |
| `comment` | `true` | Create or update the bot status card on each PR. |
| `dashboard` | `true` | Create or update the dashboard issue. |

Label synchronization and CI approval are enabled for normal workflow runs.
For a read-only preview using GitHub CLI:

```bash
gh workflow run pr-patrol.yaml -f dry_run=true
```

After merging changes to patrol, start a new workflow run on `master` to use
the updated code. Rerunning an older run uses that run's original revision.
