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
| `status/ci-failed` | An applicable check concluded `FAILURE` — a genuine test or build failure. |
| `status/ci-infra` | **An applicable check failed from an infrastructure problem (`CANCELLED`, `STARTUP_FAILURE`), or the author reported a CI infrastructure fault by commenting `@github-actions ci-infra`; routed to the CI maintainers.** |
| **`status/ready-to-merge`** | **The PR is mergeable and clean, `rule-check-required` passed, required reviews are approved, and no review threads remain unresolved.** |
| `status/first-time-contributor` | A first-time author has no substantive CI results or no `rule-check-required` result. |
| `status/no-ci-results` | There are no substantive CI checks; CLA, triage, and collect checks alone do not qualify. |
| `status/approved-unstable` | Review is approved with no unresolved threads. The required rule check and PR body validation passed, but GitHub reports `MERGEABLE` and `UNSTABLE`. See the Checks tab. |
| **`status/needs-rereview`** | **Required CI and description checks passed; prior review feedback was answered, resolved, or followed by an author commit, or a human review already exists.** |
| **`status/needs-review`** | **Required CI and description checks passed; no prior human review is recorded.** |
| `status/needs-info` | Required PR description sections are missing or the required check has not passed. |
| `status/stale` | Inactivity lifecycle warning is active; see the 60-day / 30-day rules below. |

Patrol applies the following check exclusions during classification (these affect
patrol classification only and do not alter workflow results or branch protection
rules):

- **`backend-tests / ascend-cann900 / test`**: failures contribute to
  `status/ci-failed` only when the PR carries the **`vendor/Ascend`** label;
  otherwise they are ignored. Other failed checks still count.
- **`backend-tests / enflame-tops1929 / test`**: failures are ignored for all
  PRs regardless of vendor labels. Other Enflame checks still count.
- **`unittest-required`**: completely excluded from CI classification, including
  substantive-check counting.

CI failures are split into two kinds: checks that concluded `FAILURE` (genuine test
or build breakage) keep `status/ci-failed`, while failure sets consisting only of
infrastructure conclusions (cancellation, startup failure) classify automatically
as `status/ci-infra`. When an author believes a
failure is caused by CI itself rather than their change, they can comment
`@github-actions ci-infra` on the PR: patrol then sets the `status/ci-infra` label
and assigns the CI maintainers (currently @103yiran) as assignee and requested
reviewers. The label stays in place while CI keeps failing; once a new commit
restores CI, ordinary classification resumes. Rows for statuses that need
repository-side handling (review, re-review, merge, CI-infra triage) are **bold**
in the table above.

Description validation respects the PR template rollout date: PRs created
before the template took effect are exempt from its required sections.
Patrol classifications guide triage; maintainers still decide whether to merge.

## Initial review, changes, and re-review

- `status/needs-review`: no human review is recorded; awaiting initial review.
- `status/changes-requested`: feedback awaits author action. Every unresolved
  thread needs a reply to its latest human comment or a newer author-attributed
  head commit; answering only some threads is insufficient.
- `status/needs-rereview`: all blocking feedback has been answered, resolved, or
  followed by an author update; also applies when no earlier status matches and a human review exists
  with no outstanding author actions. New reviewer follow-up returns the PR to
  `status/changes-requested`.

Formal `CHANGES_REQUESTED` reviews require a later author response or commit,
or all review threads to be resolved. Bot replies do not count, and when review
or thread data is missing or truncated, patrol conservatively keeps
`status/changes-requested`. An author reply or update signals readiness for
re-review rather than acceptance of the fix. Patrol does not resolve
discussions, dismiss reviews, or replace GitHub approval gates. CI failures
take precedence over awaiting re-review.

## Automatic CI approval

Each scan checks non-draft PRs for matching `pull_request` workflow runs on the
current head commit, independently of status category or author association.
Once per scan, patrol approves each waiting run whose conclusion is
`action_required` and that has no jobs yet, after rechecking that the PR is
still open, non-draft, and at the same head commit. Completed test failures are
not rerun through this path.

## Inactivity reminders, stale status, and closure

All periods below are measured in elapsed UTC days (**one month means 30 days**).
Each scan first computes the PR's ordinary status, then applies this lifecycle:

| Starting category | Reminder and stale transition | Automatic closure |
|---|---|---|
| `status/needs-review`, `status/needs-rereview`, `status/approved-unstable`, `status/ready-to-merge` | After at least 60 days without human activity: mark `status/stale` and post a stale warning. | After 30 more days without human activity following the stale warning. |
| `status/draft`, `status/needs-cla`, `status/needs-rebase`, `status/changes-requested`, `status/ci-failed`, `status/ci-infra`, `status/needs-info` | Post an action reminder when first encountered. After 30 days without human activity: mark `status/stale` and post a stale warning. For `status/ci-infra` the reminder mentions the CI maintainers. | After 30 more days without human activity following the stale warning. |
| `status/first-time-contributor`, `status/no-ci-results` | Not automatically aged or closed by this lifecycle; investigate CI execution instead. | None. |

Lifecycle behavior and safeguards:

- **Activity resets**: Human comments, comment/PR edits, reviews,
  author-attributed commits, and supported manual metadata events reset the
  inactivity clock; bot updates do not.
- **Category transitions**: Moving to a different problem category starts a new
  action-reminder period. If problems are resolved before the PR becomes stale,
  it follows its new category's rules. Once marked `status/stale`, the stale
  countdown continues while there is no new human activity, even if the
  underlying problem persists.
- **Single label**: Every PR keeps exactly one `status/*` label; `status/stale`
  replaces the ordinary status in both the dashboard table and the stale list.
- **Dedicated reminder comments**: Lifecycle timestamps are persisted in
  separate bot comments rather than the status card. The clock starts at the
  comment's creation time—not the PR creation time, label age, or an older
  status card. PRs that already carry `status/stale` without a lifecycle
  warning receive a new warning and a full 30-day grace period.
- **Safety checks before closure**: Comment history is paginated, and only
  lifecycle comments from the GitHub Actions bot count. Immediately before
  closing a PR, patrol refreshes its head commit, open state, and human
  activity, skipping closure if anything changed. Closing a PR does not delete
  its branch. The legacy `activity/stale` label is removed during label
  synchronization.

## Manual runs

Select **Actions → pr-patrol → Run workflow**:

| Input | Default | Effect |
|---|---|---|
| `dry_run` | `false` | Preview classifications and lifecycle actions without writing labels, comments, CI approvals, PR closures, or Feishu messages. |
| `comment` | `true` | Create or update ordinary status cards; does not disable dedicated lifecycle reminders or automatic closure. |
| `dashboard` | `true` | Create or update the dashboard issue. |

The workflow enables label synchronization, CI approval, and the inactivity
lifecycle on both scheduled and manual runs. When running the script directly,
pass `--inactivity` to enable reminders, stale transitions, and closure
(`--comment` only controls ordinary status cards). For a read-only workflow
preview:

```bash
gh workflow run pr-patrol.yaml -f dry_run=true
```

After merging patrol changes, start a new run on `master` to use the new code;
rerunning an older run uses its original revision.
