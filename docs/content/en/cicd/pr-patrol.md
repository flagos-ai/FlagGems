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
| `status/stale` | Inactivity lifecycle warning is active; see the 60-day / 30-day rules below. |

The check named **`backend-tests / ascend-cann900 / test`** only contributes
to `status/ci-failed` when the PR has the **`vendor/Ascend`** label. Without
that label, its failure is ignored by patrol. Other failed checks still count.
This changes patrol classification only; it does not change workflow results
or branch protection rules.

**`unittest-required`** is completely excluded from CI classification, including substantive-check counting.
Failures of **`backend-tests / enflame-tops1929 / test`** are ignored by patrol
for all PRs, regardless of vendor labels. Other Enflame checks still count.

Description validation respects the PR template rollout date: PRs created
before the template took effect are exempt from its required sections.
Patrol classifications guide triage; maintainers still decide whether to merge.

## Initial review, changes, and re-review

- `status/needs-review`: no human review is recorded; awaiting initial review.
- `status/changes-requested`: feedback awaits author action. Every unresolved thread
  needs a reply to its latest human comment or a newer author-attributed head commit.
  Answering only some threads is insufficient.
- `status/needs-rereview`: all blocking feedback has been answered, resolved, or
  followed by an author update; also applies when a human review already exists
  without outstanding author actions. New reviewer follow-up returns it to changes-requested.

Formal `CHANGES_REQUESTED` reviews require a later author response/commit, or all
threads resolved. Bot replies do not count; missing or truncated blocking data
stays conservative. A reply/update is a signal for re-review, not acceptance of
the fix. Patrol does not resolve discussions, dismiss reviews, or replace GitHub
approval gates. CI failures take precedence over awaiting re-review.

## Automatic CI approval

Each scan checks non-draft PRs for matching `pull_request` runs on the current
commit, independently of category or author association. It approves each run
with `action_required` and no jobs once per scan, after rechecking open state,
draft state, and head commit. It does not rerun completed test failures.

## Inactivity reminders, stale status, and closure

All periods below use elapsed UTC days; **one month means 30 days**. Each scan
first computes the ordinary status, then applies this lifecycle:

| Starting category | Reminder and stale transition | Automatic closure |
|---|---|---|
| `status/needs-review`, `status/needs-rereview`, `status/ready-to-merge` | At least 60 days without human activity: mark `status/stale` and post a stale warning. | After 30 more days without human activity from the stale warning. |
| `status/draft`, `status/needs-cla`, `status/needs-rebase`, `status/changes-requested`, `status/ci-failed`, `status/needs-info` | Post an action reminder when first encountered. After 30 days without human activity: mark `status/stale` and post a new stale warning. | After another 30 days without human activity from the stale warning. |
| `status/first-time-contributor`, `status/no-ci-results` | Not automatically aged or closed by this lifecycle; investigate CI execution. | None. |

Human comments/edits, reviews, attributed commits, and supported manual metadata
actions reset the lifecycle; bot updates do not. A changed problem category starts
a new action-reminder period. If problems are resolved before becoming stale,
the PR follows its new category's rules. Once stale, the warning remains active
while there is no new human activity, even if its underlying problem persists.
Every PR still has exactly one status label; stale replaces the ordinary status.
The dashboard table and stale list reflect this mutually exclusive classification.

Reminder times are persisted in dedicated bot comments, separately from the
status card. The clock starts at the actual comment creation time, not the PR
creation time, label age, or an older status card. Existing stale labels without
a lifecycle warning receive a new warning and a full 30-day grace period.
History is paginated and only the GitHub Actions bot's lifecycle comments count.
Immediately before closure patrol refreshes the head, open state, and human
activity; changed PRs are skipped. It closes PRs without deleting branches.
The old `activity/stale` label is removed during synchronization.

## Manual runs

Select **Actions → pr-patrol → Run workflow**:

| Input | Default | Effect |
|---|---|---|
| `dry_run` | `false` | Preview classifications and lifecycle actions; no labels, comments, approvals, closure, or Feishu messages are written. |
| `comment` | `true` | Create/update ordinary status cards. This does not disable dedicated lifecycle reminders or automatic closure. |
| `dashboard` | `true` | Create/update the dashboard issue. |

The workflow enables label synchronization, CI approval, and the inactivity
lifecycle on scheduled and manual runs. For direct script execution, add
`--inactivity` to enable reminders, stale transitions, and closure; `--comment`
only controls status cards. For a read-only workflow preview:

```bash
gh workflow run pr-patrol.yaml -f dry_run=true
```

After merging patrol changes, start a new run on `master` to use the new code.
Rerunning an older run uses its original revision.
