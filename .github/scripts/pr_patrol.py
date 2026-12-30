#!/usr/bin/env python3

# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Automated PR patrol bot for FlagGems.

Classifies open PRs into mutually exclusive status/* labels, updates an
idempotent status card comment per PR, and optionally sends a daily summary
to Feishu.
"""

import argparse
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from check_pr_body import check_pr_body  # noqa: E402

BOT_MARKER = "<!-- flaggems-pr-bot:status-card -->"
DASHBOARD_MARKER = "<!-- flaggems-pr-bot:dashboard -->"
DASHBOARD_LABEL = "pr-patrol"
DASHBOARD_ISSUE_TITLE = "PR Daily Patrol Dashboard"
STALE_DAYS = 60
NOTICE_DAYS = 30
LIFECYCLE_MARKER = "<!-- flaggems-pr-bot:lifecycle-v1 "
PROBLEM_STATUSES = {
    "status/draft",
    "status/needs-cla",
    "status/needs-rebase",
    "status/changes-requested",
    "status/ci-failed",
    "status/ci-infra",
    "status/needs-info",
}
REVIEW_STATUSES = {
    "status/needs-review",
    "status/needs-rereview",
    "status/approved-unstable",
    "status/ready-to-merge",
}
PR_PAGE_SIZE = 10
GITHUB_MAX_ATTEMPTS = 3
GITHUB_RETRY_HTTP_CODES = {500, 502, 503, 504}

# CI-failure triage: "test failures" (the change itself) vs "CI infrastructure
# problems" (runners, workflow plumbing, approval gating). Authors may escalate
# a misclassified failure by commenting the command below on the PR.
CI_INFRA_LABEL = "status/ci-infra"
CI_INFRA_COMMAND = "@github-actions ci-infra"
CI_INFRA_COMMAND_RE = re.compile(r"@github-actions\s+ci-infra\b", re.IGNORECASE)
CI_INFRA_CONCLUSIONS = {"CANCELLED", "STARTUP_FAILURE"}
CI_MAINTAINERS = ["103yiran"]

STATUS_LABELS = {
    "status/stale": (
        "d4c5f9",
        "Inactive after a reminder; closes after 30 further days without human activity",
    ),
    "status/draft": ("ededed", "Draft PR; author has not requested review"),
    "status/needs-cla": (
        "fbca04",
        "CLA check has not passed; contributor action required",
    ),
    "status/approved-unstable": (
        "fbca04",
        "Review approved. GitHub reports an unstable merge state. See the Checks tab.",
    ),
    "status/ready-to-merge": (
        "0e8a16",
        "Passes current checks and review gates; ready for maintainer merge",
    ),
    "status/needs-rebase": (
        "d93f0b",
        "Has merge conflicts with target branch; rebase/merge required",
    ),
    "status/needs-rereview": (
        "1d76d6",
        "Author responded or updated the PR; awaiting reviewer follow-up",
    ),
    "status/changes-requested": (
        "b60205",
        "Review feedback awaits author response or changes",
    ),
    "status/ci-failed": ("e99695", "Latest commit has failed or cancelled checks"),
    "status/ci-infra": (
        "5319e7",
        "CI infrastructure failure reported by the author; routed to CI maintainers",
    ),
    "status/first-time-contributor": (
        "fbca04",
        "First-time contributor; approve pending CI execution",
    ),
    "status/no-ci-results": (
        "fbca04",
        "No substantive CI results on the latest commit; investigate CI triggering",
    ),
    "status/needs-review": (
        "1d76d6",
        "CI and PR template checks passed; awaiting initial human review",
    ),
    "status/needs-info": (
        "c2e0c6",
        "Missing required PR template sections or pending required checks",
    ),
}

RETIRED_STATUS_LABELS = {"status/needs-ci-approval", "activity/stale"}

ACTIVITY_TIMELINE_ARGS = """itemTypes: [ISSUE_COMMENT, PULL_REQUEST_REVIEW,
PULL_REQUEST_COMMIT, HEAD_REF_FORCE_PUSHED_EVENT, REOPENED_EVENT,
READY_FOR_REVIEW_EVENT, CONVERT_TO_DRAFT_EVENT, RENAMED_TITLE_EVENT,
LABELED_EVENT, UNLABELED_EVENT, ASSIGNED_EVENT, UNASSIGNED_EVENT,
REVIEW_REQUESTED_EVENT, REVIEW_REQUEST_REMOVED_EVENT]"""
ACTIVITY_TIMELINE_FIELDS = """
pageInfo { hasPreviousPage startCursor }
nodes {
  __typename
  ... on IssueComment {
    createdAt lastEditedAt author { login __typename } editor { login __typename }
  }
  ... on PullRequestReview { submittedAt author { login __typename } }
  ... on PullRequestCommit {
    commit {
      committedDate
      author { user { login __typename } }
      committer { user { login __typename } }
    }
  }
  ... on HeadRefForcePushedEvent { createdAt actor { login __typename } }
  ... on ReopenedEvent { createdAt actor { login __typename } }
  ... on ReadyForReviewEvent { createdAt actor { login __typename } }
  ... on ConvertToDraftEvent { createdAt actor { login __typename } }
  ... on RenamedTitleEvent { createdAt actor { login __typename } }
  ... on LabeledEvent { createdAt actor { login __typename } }
  ... on UnlabeledEvent { createdAt actor { login __typename } }
  ... on AssignedEvent { createdAt actor { login __typename } }
  ... on UnassignedEvent { createdAt actor { login __typename } }
  ... on ReviewRequestedEvent { createdAt actor { login __typename } }
  ... on ReviewRequestRemovedEvent { createdAt actor { login __typename } }
}
"""
ACTIVITY_HISTORY_QUERY = (
    "query($owner: String!, $repo: String!, $number: Int!, $before: String!) {"
    "repository(owner:$owner, name:$repo) { pullRequest(number:$number) {"
    "timelineItems(last:100, before:$before, "
    + ACTIVITY_TIMELINE_ARGS
    + ") {"
    + ACTIVITY_TIMELINE_FIELDS
    + "}}}}"
)

OPEN_PRS_QUERY = """
query($owner: String!,$repo: String!, $cursor: String, $pageSize: Int!, $includeComments: Boolean!) {
  repository(owner:$owner, name: $repo) {
    pullRequests(first: $pageSize, states: OPEN, after:$cursor, orderBy: {field: UPDATED_AT, direction: DESC}) {
      pageInfo {
        hasNextPage
        endCursor
      }
      nodes {
        number
        title
        url
        isDraft
        author {
          login
        }
        authorAssociation
        body
        createdAt
        lastEditedAt
        editor { login __typename }
        activity: timelineItems(last:20, ACTIVITY_ARGS) { ACTIVITY_FIELDS }
        updatedAt
        mergeable
        mergeStateStatus
        reviewDecision
        headRefOid
        headRefName
        headRepository { nameWithOwner }
        comments(last: 10) @include(if: $includeComments) {
          pageInfo {
            hasPreviousPage
          }
          nodes {
            databaseId
            createdAt
            body
            author { login __typename }
          }
        }
        labels(first: 50) {
          nodes {
            name
          }
        }
        latestReviews(first: 100) {
          pageInfo { hasNextPage }
          nodes { state submittedAt author { login __typename } }
        }
        reviewThreads(first: 100) {
          pageInfo { hasNextPage }
          nodes {
            isResolved
            comments(last: 10) {
              nodes { createdAt author { login __typename } }
            }
          }
        }
        commits(last: 1) {
          nodes {
            commit {
              committedDate
              author { user { login __typename } }
              statusCheckRollup {
                contexts(first: 100) {
                  nodes {
                    __typename
                    ... on CheckRun {
                      name
                      status
                      conclusion
                    }
                    ... on StatusContext {
                      context
                      state
                    }
                  }
                }
              }
            }
          }
        }
      }
    }
  }
}
"""

OPEN_PRS_QUERY = OPEN_PRS_QUERY.replace(
    "ACTIVITY_ARGS", ACTIVITY_TIMELINE_ARGS
).replace("ACTIVITY_FIELDS", ACTIVITY_TIMELINE_FIELDS)


def github_request(
    method: str, url: str, token: str, payload: Optional[Dict[str, Any]] = None
) -> Any:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "User-Agent": "flaggems-pr-patrol-bot",
        "X-GitHub-Api-Version": "2026-03-10",
    }
    if data is not None:
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=30) as resp:
        raw = resp.read().decode("utf-8")
        return json.loads(raw) if raw else None


def retry_safe_request(
    method: str, url: str, token: str, payload: Optional[Dict[str, Any]] = None
) -> Any:
    """Retry only operations whose callers guarantee safe replay."""
    for attempt in range(1, GITHUB_MAX_ATTEMPTS + 1):
        try:
            if payload is None:
                return github_request(method, url, token)
            return github_request(method, url, token, payload)
        except urllib.error.HTTPError as exc:
            if exc.code not in GITHUB_RETRY_HTTP_CODES:
                raise
            error = f"HTTP {exc.code}"
            exc.close()
            if attempt == GITHUB_MAX_ATTEMPTS:
                raise
        except (urllib.error.URLError, TimeoutError) as exc:
            error = type(exc).__name__
            if attempt == GITHUB_MAX_ATTEMPTS:
                raise
        delay = 2**attempt
        print(
            f"::warning::GitHub {method} request failed ({error}); "
            f"retrying in {delay}s (attempt {attempt + 1}/{GITHUB_MAX_ATTEMPTS}).",
            file=sys.stderr,
        )
        time.sleep(delay)


def graphql_query(
    token: str, owner: str, repo: str, query: str, variables: Dict[str, Any]
) -> Dict[str, Any]:
    res = retry_safe_request(
        "POST",
        "https://api.github.com/graphql",
        token,
        {"query": query, "variables": variables},
    )
    if "errors" in res:
        raise RuntimeError(f"GraphQL errors: {res['errors']}")
    return res["data"]


def parse_iso_dt(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def _summarize_checks_by_failure_type(
    pr: Dict[str, Any],
) -> Tuple[str, str, List[str], List[str]]:
    """Return CI state, required state, non-infra failures, and infra failures."""
    commits = (pr.get("commits") or {}).get("nodes") or []
    if not commits:
        return "none", "MISSING", [], []
    rollup = ((commits[0].get("commit") or {}).get("statusCheckRollup") or {}).get(
        "contexts"
    ) or {}
    nodes = rollup.get("nodes") or []
    if not nodes:
        return "none", "MISSING", [], []

    req_state = "MISSING"
    test_failed: List[str] = []
    infra_failed: List[str] = []
    substantive_count = 0

    labels = {n["name"] for n in (pr.get("labels") or {}).get("nodes") or []}
    # Ascend backend failures only gate PRs explicitly targeting Ascend.
    ignored_failures = {"backend-tests / enflame-tops1929 / test"}
    if "vendor/Ascend" not in labels:
        ignored_failures.add("backend-tests / ascend-cann900 / test")
    for ctx in nodes:
        typename = ctx.get("__typename")
        if (ctx.get("name") or ctx.get("context")) == "unittest-required":
            continue
        if typename == "CheckRun":
            name = ctx.get("name") or ""
            status = (ctx.get("status") or "").upper()
            conclusion = (ctx.get("conclusion") or "").upper()
            if name == "rule-check-required":
                if conclusion == "SUCCESS":
                    req_state = "SUCCESS"
                elif conclusion in ("FAILURE", "CANCELLED", "TIMED_OUT"):
                    req_state = "FAILURE"
                elif status != "COMPLETED":
                    req_state = "IN_PROGRESS"
            if name not in ("license/cla", "triage", "collect"):
                substantive_count += 1
            if name not in ignored_failures:
                if conclusion in CI_INFRA_CONCLUSIONS:
                    infra_failed.append(f"{name} ({conclusion})")
                elif conclusion in ("FAILURE", "TIMED_OUT", "ACTION_REQUIRED"):
                    test_failed.append(f"{name} ({conclusion})")
        elif typename == "StatusContext":
            name = ctx.get("context") or ""
            state = (ctx.get("state") or "").upper()
            if name not in ("license/cla", "triage", "collect"):
                substantive_count += 1
            if state in ("FAILURE", "ERROR") and name not in ignored_failures:
                test_failed.append(f"{name} ({state})")

    if test_failed or infra_failed:
        return "failed", req_state, test_failed, infra_failed
    if substantive_count == 0:
        return "none", req_state, [], []
    return "ok", req_state, [], []


def summarize_checks(pr: Dict[str, Any]) -> Tuple[str, str, List[str]]:
    """Return the backward-compatible combined CI failure summary."""
    state, required, non_infra_failed, infra_failed = _summarize_checks_by_failure_type(
        pr
    )
    return state, required, non_infra_failed + infra_failed


def awaiting_review_followup(pr: Dict[str, Any]) -> bool:
    """Require a response to every visible blocker; incomplete data stays conservative."""
    author = (pr.get("author") or {}).get("login")
    threads = pr.get("reviewThreads") or {}
    reviews = pr.get("latestReviews") or {}
    if any(c.get("pageInfo", {}).get("hasNextPage") for c in (threads, reviews)):
        return False
    commits = (pr.get("commits") or {}).get("nodes") or []
    commit = (commits[-1].get("commit") or {}) if commits else {}
    commit_author = ((commit.get("author") or {}).get("user") or {}).get("login")
    updated = (
        commit.get("committedDate") if author and commit_author == author else None
    )
    responses = [updated] if updated else []
    nodes = threads.get("nodes") or []
    for thread in nodes:
        comments = [
            c
            for c in (thread.get("comments") or {}).get("nodes") or []
            if (c.get("author") or {}).get("__typename") == "User"
        ]
        responses.extend(
            c["createdAt"]
            for c in comments
            if author and c["author"].get("login") == author and c.get("createdAt")
        )
        if thread.get("isResolved"):
            continue
        if not comments or not author:
            return False
        latest = max(comments, key=lambda c: c.get("createdAt") or "")
        if latest["author"].get("login") != author and not (
            updated and latest.get("createdAt") and updated > latest["createdAt"]
        ):
            return False
    blockers = [
        r for r in reviews.get("nodes") or [] if r.get("state") == "CHANGES_REQUESTED"
    ]
    if pr.get("reviewDecision") == "CHANGES_REQUESTED":
        if nodes and all(t.get("isResolved") for t in nodes):
            return True
        if not blockers:
            return bool(nodes) and all(t.get("isResolved") for t in nodes)
        for review in blockers:
            if not review.get("submittedAt") or not any(
                t > review["submittedAt"] for t in responses
            ):
                return False
    return True


def has_human_review(pr: Dict[str, Any]) -> bool:
    return any(
        (r.get("author") or {}).get("__typename") == "User"
        and r.get("state") not in ("PENDING", "DISMISSED")
        for r in (pr.get("latestReviews") or {}).get("nodes") or []
    ) or bool((pr.get("reviewThreads") or {}).get("nodes"))


def classify_pr(pr: Dict[str, Any], now: datetime) -> Tuple[str, str, List[str]]:
    """Classify a PR into one mutually exclusive status/* label."""
    is_draft = bool(pr.get("isDraft"))
    mergeable = (pr.get("mergeable") or "UNKNOWN").upper()
    merge_state = (pr.get("mergeStateStatus") or "UNKNOWN").upper()
    review_decision = (pr.get("reviewDecision") or "NONE").upper()
    author_assoc = (pr.get("authorAssociation") or "").upper()
    review_threads = pr.get("reviewThreads") or {}
    threads = review_threads.get("nodes") or []
    unresolved_count = sum(1 for t in threads if not t.get("isResolved"))

    ci_state, req_state, test_failed_checks, infra_failed_checks = (
        _summarize_checks_by_failure_type(pr)
    )
    body_ok, missing_body = check_pr_body(pr.get("body") or "", pr.get("createdAt"))

    reasons: List[str] = []

    if is_draft:
        return "status/draft", "Draft PR; mark ready for review when complete", []

    if mergeable == "CONFLICTING" or merge_state == "DIRTY":
        return (
            "status/needs-rebase",
            "Merge conflicts detected; please rebase/merge the latest `master`",
            [],
        )

    commits = (pr.get("commits") or {}).get("nodes") or []
    if commits:
        rollup = (commits[0].get("commit") or {}).get("statusCheckRollup") or {}
        for ctx in (rollup.get("contexts") or {}).get("nodes") or []:
            name = ctx.get("name") or ctx.get("context") or ""
            if name.lower() != "license/cla":
                continue
            passed = (
                ctx.get("conclusion") == "SUCCESS"
                if ctx.get("__typename") == "CheckRun"
                else ctx.get("state") == "SUCCESS"
            )
            if not passed:
                return (
                    "status/needs-cla",
                    "The license/cla check has not passed; complete CLA signing and verification",
                    [],
                )

    if review_decision == "CHANGES_REQUESTED" or unresolved_count > 0:
        detail = (
            f"Review decision is `CHANGES_REQUESTED` with {unresolved_count} unresolved thread(s)"
            if review_decision == "CHANGES_REQUESTED"
            else f"{unresolved_count} unresolved review thread(s)"
        )
        if not awaiting_review_followup(pr):
            return "status/changes-requested", detail, []

    if ci_state == "failed" or req_state == "FAILURE":
        current_labels = {
            n["name"] for n in (pr.get("labels") or {}).get("nodes") or []
        }
        # Automatically classify as ci-infra when only infrastructure conclusions
        # are present (CANCELLED or STARTUP_FAILURE). Keep the label sticky once
        # set, until a new commit clears CI entirely.
        if infra_failed_checks and not test_failed_checks and req_state != "FAILURE":
            return (
                CI_INFRA_LABEL,
                f"CI infrastructure failure(s): {', '.join(infra_failed_checks[:5])}",
                infra_failed_checks,
            )
        if CI_INFRA_LABEL in current_labels:
            # Author already reported a CI infra issue on this commit; keep the
            # label while CI is still failing so the maintainer can triage.
            all_failing = test_failed_checks + infra_failed_checks
            return (
                CI_INFRA_LABEL,
                f"CI failures under CI-maintainer triage: {', '.join(all_failing[:5])}",
                all_failing,
            )
        all_failing = test_failed_checks + infra_failed_checks
        return (
            "status/ci-failed",
            f"Failed or cancelled check(s): {', '.join(all_failing[:5])}",
            all_failing,
        )

    if (
        mergeable == "MERGEABLE"
        and merge_state == "CLEAN"
        and req_state == "SUCCESS"
        and review_decision == "APPROVED"
        and unresolved_count == 0
    ):
        return (
            "status/ready-to-merge",
            "All identifiable gates passed; awaiting maintainer review and merge",
            [],
        )

    if author_assoc in ("FIRST_TIMER", "FIRST_TIME_CONTRIBUTOR") and (
        ci_state == "none" or req_state == "MISSING"
    ):
        return (
            "status/first-time-contributor",
            "First-time contributor; patrol checks for CI execution awaiting approval",
            [],
        )

    if ci_state == "none":
        return (
            "status/no-ci-results",
            "No substantive CI results on the latest commit; investigate workflow triggers or CI configuration",
            [],
        )

    if req_state == "SUCCESS" and body_ok:
        if (
            review_decision == "APPROVED"
            and unresolved_count == 0
            and not (review_threads.get("pageInfo") or {}).get("hasNextPage")
            and mergeable == "MERGEABLE"
            and merge_state == "UNSTABLE"
        ):
            label = "status/approved-unstable"
            return label, STATUS_LABELS[label][1], []
        if has_human_review(pr) or review_decision == "CHANGES_REQUESTED":
            return (
                "status/needs-rereview",
                "Author response or updated commit awaits reviewer follow-up; existing review gates still apply",
                [],
            )
        return (
            "status/needs-review",
            "CI and required PR template sections passed; awaiting Code Owner review",
            [],
        )

    if not body_ok:
        reasons.extend(missing_body)
    if req_state != "SUCCESS":
        reasons.append(f"Required check status is `{req_state}`")
    return (
        "status/needs-info",
        "; ".join(reasons) or "Additional verification or description needed",
        reasons,
    )


def ensure_labels(owner: str, repo: str, token: str, dry_run: bool) -> None:
    if dry_run:
        return
    for name, (color, desc) in STATUS_LABELS.items():
        url = f"https://api.github.com/repos/{owner}/{repo}/labels"
        try:
            github_request(
                "POST", url, token, {"name": name, "color": color, "description": desc}
            )
        except urllib.error.HTTPError as exc:
            if exc.code != 422:  # 422 = label already exists
                raise


def sync_pr_labels(
    owner: str,
    repo: str,
    pr: Dict[str, Any],
    target_label: Optional[str],
    token: str,
    dry_run: bool,
    managed_labels: Optional[set] = None,
) -> bool:
    current = {n["name"] for n in ((pr.get("labels") or {}).get("nodes") or [])}
    if managed_labels is None:
        managed_labels = set(STATUS_LABELS) | RETIRED_STATUS_LABELS
    to_remove = [
        lbl for lbl in current if lbl in managed_labels and lbl != target_label
    ]
    changed = False
    if target_label is not None and target_label not in current:
        changed = True
        if not dry_run:
            url = f"https://api.github.com/repos/{owner}/{repo}/issues/{pr['number']}/labels"
            retry_safe_request("POST", url, token, {"labels": [target_label]})
    for lbl in to_remove:
        changed = True
        if not dry_run:
            encoded = urllib.parse.quote(lbl, safe="")
            url = f"https://api.github.com/repos/{owner}/{repo}/issues/{pr['number']}/labels/{encoded}"
            try:
                retry_safe_request("DELETE", url, token)
            except urllib.error.HTTPError as exc:
                if exc.code != 404:
                    raise
                # A successful DELETE can be followed by a lost response/5xx.
                # Verify absence instead of masking missing PRs or lost access.
                page = 1
                while True:
                    labels_url = (
                        f"https://api.github.com/repos/{owner}/{repo}/issues/{pr['number']}"
                        f"/labels?per_page=100&page={page}"
                    )
                    labels = retry_safe_request("GET", labels_url, token)
                    if any(item["name"] == lbl for item in labels):
                        raise
                    if len(labels) < 100:
                        break
                    page += 1
                exc.close()
    return changed


def upsert_status_comment(
    owner: str,
    repo: str,
    pr_number: int,
    body: str,
    token: str,
    dry_run: bool,
    comments: Dict[str, Any],
) -> bool:
    """Return whether a card needs writing, ignoring timestamp-only changes."""
    existing = next(
        (
            c
            for c in comments["nodes"]
            if BOT_MARKER in (c.get("body") or "")
            and (c.get("author") or {}).get("__typename") == "Bot"
            and (c.get("author") or {}).get("login")
            in ("github-actions", "github-actions[bot]")
        ),
        None,
    )
    if existing is None and comments["pageInfo"]["hasPreviousPage"]:
        # Unusual busy PR: search all older pages before creating another card.
        page = 1
        while True:
            url = (
                f"https://api.github.com/repos/{owner}/{repo}/issues/{pr_number}"
                f"/comments?per_page=100&page={page}"
            )
            older = retry_safe_request("GET", url, token) or []
            existing = next(
                (
                    {"databaseId": c["id"], "body": c["body"]}
                    for c in older
                    if BOT_MARKER in (c.get("body") or "")
                    and (c.get("user") or {}).get("login") == "github-actions[bot]"
                ),
                None,
            )
            if existing is not None or len(older) < 100:
                break
            page += 1

    def content(card: str) -> str:
        return "\n".join(
            line
            for line in card.splitlines()
            if not line.startswith(
                (
                    "- **Checked at**:",
                    "- **Status updated at**:",
                    "> To update this status,",
                )
            )
        ).strip()

    if existing and content(existing["body"]) == content(body):
        return False
    if dry_run:
        return True
    if existing:
        patch_url = f"https://api.github.com/repos/{owner}/{repo}/issues/comments/{existing['databaseId']}"
        retry_safe_request("PATCH", patch_url, token, {"body": body})
    else:
        post_url = (
            f"https://api.github.com/repos/{owner}/{repo}/issues/{pr_number}/comments"
        )
        github_request("POST", post_url, token, {"body": body})
    return True


def build_comment(label: str, reason: str, updated_str: str) -> str:
    base = (
        f"{BOT_MARKER}\n"
        f"### FlagGems PR Patrol Status\n\n"
        f"- **Status label**: `{label}`\n"
        f"- **Reason**: {reason}\n"
        f"- **Status updated at**: {updated_str} (UTC)\n\n"
    )
    if label == "status/approved-unstable":
        return base + "> This card updates when the status or reason changes."
    base += (
        "> To update this status, address the items above or edit the PR description; "
        "this card updates when the status or reason changes."
    )
    if label == "status/ci-failed":
        base += (
            "\n\n"
            "> **CI failure tip:** If the failure above is caused by a CI infrastructure problem "
            "(runner crash, network timeout, build-system error) rather than your change, "
            f"comment `{CI_INFRA_COMMAND}` on this PR to route it to the CI maintainers "
            f"({', '.join('@' + m for m in CI_MAINTAINERS)})."
        )
    elif label == CI_INFRA_LABEL:
        base += (
            "\n\n"
            f"> **CI infrastructure issue:** This PR has been routed to the CI maintainers "
            f"({', '.join('@' + m for m in CI_MAINTAINERS)}) for investigation. "
            "No action is required from the author at this time."
        )
    return base


def build_summary_markdown(
    repo: str,
    total: int,
    changed_count: int,
    counts: Counter,
    ready_prs: List[Dict[str, Any]],
    now_str: str,
    dry_run: bool = False,
    inactive_prs: Optional[List[Dict[str, Any]]] = None,
) -> str:
    mode_banner = " (DRY RUN)" if dry_run else ""
    lines = [
        DASHBOARD_MARKER,
        f"## FlagGems PR Daily Patrol{mode_banner}",
        "",
        f"- **Repository**: `{repo}`",
        f"- **Last updated**: {now_str} (UTC)",
        f"- **Total open PRs**: **{total}**",
        f"- **Label changes this run**: {changed_count}",
        "",
        "### Status Breakdown",
        "| Label | Count | Description | Filter |",
        "|---|---:|---|---|",
    ]
    for lbl, (_color, desc) in STATUS_LABELS.items():
        q = urllib.parse.quote(f'is:open is:pr label:"{lbl}"')
        link = f"https://github.com/{repo}/pulls?q={q}"
        lines.append(f"| `{lbl}` | {counts[lbl]} | {desc} | [View]({link}) |")

    activity_query = urllib.parse.quote('is:open is:pr label:"status/stale"')
    lines.extend(
        [
            "",
            "### Stale PRs",
            "- **Stale PRs awaiting activity**: "
            f"**{counts['status/stale']}** "
            f"([View](https://github.com/{repo}/pulls?q={activity_query}))",
            "- Human comments/edits, reviews, attributed commits and PR lifecycle events count; bot activity does not.",
            "- Stale PRs are excluded from every other status category.",
        ]
    )
    if inactive_prs:
        lines.extend(["", "#### Oldest Human Activity (Top 15)", ""])
        for pr in sorted(inactive_prs, key=lambda p: p["last_human_activity"])[:15]:
            lines.append(
                f"- [#{pr['number']} {pr['title']}]({pr['url']}): {pr['last_human_activity']} (UTC)"
            )

    if ready_prs:
        lines.extend(["", "### Ready-to-Merge Review List (Top 15)", ""])
        for p in ready_prs[:15]:
            lines.append(f"- [#{p['number']} {p['title']}]({p['url']})")

    lines.extend(
        [
            "",
            "---",
            "_Updated automatically by `.github/workflows/pr-patrol.yaml`._",
        ]
    )
    return "\n".join(lines) + "\n"


def write_step_summary(markdown: str) -> None:
    summary_path = os.environ.get("GITHUB_STEP_SUMMARY", "").strip()
    if not summary_path:
        return
    with open(summary_path, "a", encoding="utf-8") as f:
        f.write(markdown + "\n")


def upsert_dashboard_issue(
    owner: str, repo: str, markdown: str, token: str, dry_run: bool
) -> None:
    if dry_run:
        print("::notice::Dry run: skipping dashboard issue update.")
        return
    labels_url = f"https://api.github.com/repos/{owner}/{repo}/labels"
    try:
        github_request(
            "POST",
            labels_url,
            token,
            {
                "name": DASHBOARD_LABEL,
                "color": "0366d6",
                "description": "Tracking issue for automated PR daily patrol dashboard",
            },
        )
    except urllib.error.HTTPError as exc:
        if exc.code != 422:
            raise

    issues_url = (
        f"https://api.github.com/repos/{owner}/{repo}/issues"
        f"?state=open&labels={urllib.parse.quote(DASHBOARD_LABEL)}&per_page=100"
    )
    issues = retry_safe_request("GET", issues_url, token) or []
    existing_number = None
    for issue in issues:
        if issue.get("pull_request"):
            continue
        if (
            DASHBOARD_MARKER in (issue.get("body") or "")
            or issue.get("title") == DASHBOARD_ISSUE_TITLE
        ):
            existing_number = issue["number"]
            break

    if existing_number:
        patch_url = (
            f"https://api.github.com/repos/{owner}/{repo}/issues/{existing_number}"
        )
        retry_safe_request("PATCH", patch_url, token, {"body": markdown})
        print(f"Updated dashboard issue #{existing_number}.")
    else:
        post_url = f"https://api.github.com/repos/{owner}/{repo}/issues"
        created = github_request(
            "POST",
            post_url,
            token,
            {
                "title": DASHBOARD_ISSUE_TITLE,
                "body": markdown,
                "labels": [DASHBOARD_LABEL],
            },
        )
        print(f"Created dashboard issue #{created['number']}.")


def send_feishu_summary(
    repo: str, counts: Counter, ready_prs: List[Dict[str, Any]], now_str: str
) -> None:
    app_id = os.environ.get("FEISHU_APP_ID", "").strip()
    app_secret = os.environ.get("FEISHU_APP_SECRET", "").strip()
    chat_id = os.environ.get("FEISHU_CHAT_ID", "").strip()
    if not (app_id and app_secret and chat_id):
        print("::notice::Feishu summary skipped — missing credentials.")
        return

    token_req = urllib.request.Request(
        "https://open.feishu.cn/open-apis/auth/v3/tenant_access_token/internal",
        data=json.dumps({"app_id": app_id, "app_secret": app_secret}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(token_req, timeout=20) as resp:
        token_data = json.loads(resp.read().decode("utf-8"))
    tenant_token = token_data.get("tenant_access_token", "")
    if not tenant_token:
        print(f"::warning::Failed to obtain Feishu tenant_access_token: {token_data}")
        return

    lines = [f"**{lbl}**: {counts[lbl]}" for lbl in STATUS_LABELS]
    ready_lines = [
        f"- [#{p['number']} {p['title']}]({p['url']})" for p in ready_prs[:15]
    ]
    if ready_lines:
        lines.append(
            "\n**Ready-to-Merge Review List (Top 15)**:\n" + "\n".join(ready_lines)
        )

    card_content = {
        "config": {"wide_screen_mode": True},
        "header": {
            "title": {
                "tag": "plain_text",
                "content": f"FlagGems PR Daily Patrol — {repo} ({now_str})",
            },
            "template": "blue",
        },
        "elements": [
            {"tag": "div", "text": {"tag": "lark_md", "content": "\n".join(lines)}},
        ],
    }
    body = json.dumps(
        {
            "receive_id": chat_id,
            "msg_type": "interactive",
            "content": json.dumps(card_content),
        }
    ).encode("utf-8")
    msg_req = urllib.request.Request(
        "https://open.feishu.cn/open-apis/im/v1/messages?receive_id_type=chat_id",
        data=body,
        headers={
            "Authorization": f"Bearer {tenant_token}",
            "Content-Type": "application/json",
        },
    )
    with urllib.request.urlopen(msg_req, timeout=20) as resp:
        result = json.loads(resp.read().decode("utf-8"))
    if result.get("code", -1) != 0:
        print(f"::warning::Feishu API returned error: {result}", file=sys.stderr)


def fetch_open_prs(
    token: str, owner: str, repo: str, max_prs: int, include_comments: bool = False
) -> List[Dict[str, Any]]:
    prs: List[Dict[str, Any]] = []
    cursor: Optional[str] = None
    while True:
        data = graphql_query(
            token,
            owner,
            repo,
            OPEN_PRS_QUERY,
            {
                "owner": owner,
                "repo": repo,
                "cursor": cursor,
                "includeComments": include_comments,
                "pageSize": (
                    min(PR_PAGE_SIZE, max_prs - len(prs)) if max_prs else PR_PAGE_SIZE
                ),
            },
        )
        conn = data["repository"]["pullRequests"]
        prs.extend(conn["nodes"])
        print(f"Fetched {len(conn['nodes'])} PRs (total: {len(prs)}).", flush=True)
        if max_prs and len(prs) >= max_prs:
            return prs[:max_prs]
        if not conn["pageInfo"]["hasNextPage"]:
            break
        cursor = conn["pageInfo"]["endCursor"]
    return prs


def last_human_activity(pr: Dict[str, Any], nodes: List[Dict[str, Any]]) -> datetime:
    """Use attributed human events; PR creation is the baseline."""
    dates = [parse_iso_dt(pr["createdAt"])]

    def add(actor, value):
        if actor and actor.get("__typename") == "User" and value:
            dates.append(parse_iso_dt(value))

    add(pr.get("editor"), pr.get("lastEditedAt"))
    for node in nodes:
        if not node:
            continue
        kind = node.get("__typename")
        if kind == "IssueComment":
            add(node.get("author"), node.get("createdAt"))
            add(node.get("editor"), node.get("lastEditedAt"))
        elif kind == "PullRequestReview":
            add(node.get("author"), node.get("submittedAt"))
        elif kind == "PullRequestCommit":
            commit = node["commit"]
            author = (commit.get("author") or {}).get("user")
            committer = (commit.get("committer") or {}).get("user")
            # Exclude attributed bot commits, including those credited to a human.
            if not any(a and a.get("__typename") == "Bot" for a in (author, committer)):
                add(author or committer, commit.get("committedDate"))
        else:
            add(node.get("actor"), node.get("createdAt"))
    return max(dates)


def fetch_last_human_activity(
    token: str, owner: str, repo: str, pr: Dict[str, Any]
) -> datetime:
    connection = pr["activity"]
    nodes = list(connection["nodes"])
    while connection["pageInfo"]["hasPreviousPage"]:
        data = graphql_query(
            token,
            owner,
            repo,
            ACTIVITY_HISTORY_QUERY,
            {
                "owner": owner,
                "repo": repo,
                "number": pr["number"],
                "before": connection["pageInfo"]["startCursor"],
            },
        )
        connection = data["repository"]["pullRequest"]["timelineItems"]
        nodes.extend(connection["nodes"])
    return last_human_activity(pr, nodes)


def api_pages(url: str, token: str, key: Optional[str] = None):
    page = 1
    separator = "&" if "?" in url else "?"
    while True:
        response = retry_safe_request(
            "GET", f"{url}{separator}per_page=100&page={page}", token
        )
        items = response[key] if key else response
        yield from items
        if len(items) < 100:
            return
        page += 1


FRESH_ACTIVITY_QUERY = (
    "query($owner:String!, $repo:String!, $number:Int!) {"
    "repository(owner:$owner, name:$repo) { pullRequest(number:$number) {"
    "number state headRefOid createdAt lastEditedAt editor {login __typename} "
    "activity: timelineItems(last:20, "
    + ACTIVITY_TIMELINE_ARGS
    + ") {"
    + ACTIVITY_TIMELINE_FIELDS
    + "}}}}"
)


def issue_comments(owner, repo, pr, token):
    """Return the PR's comments as {body, created_at, user} dicts."""
    connection = pr.get("comments")
    if connection is not None and not connection["pageInfo"]["hasPreviousPage"]:
        return [
            {"body": c["body"], "created_at": c["createdAt"], "user": c.get("author")}
            for c in connection["nodes"] or []
        ]
    return list(
        api_pages(
            f"https://api.github.com/repos/{owner}/{repo}/issues/{pr['number']}/comments",
            token,
        )
    )


def find_identical_notice(comments, body):
    """Return an existing bot comment whose body is exactly `body`, else None."""
    for comment in comments:
        user = comment.get("user") or {}
        if user.get("login") not in ("github-actions", "github-actions[bot]"):
            continue
        if (comment.get("body") or "") == body:
            return comment
    return None


def author_requested_ci_infra(comments, author_login: Optional[str]) -> bool:
    """True if the PR author asks the bot to route the failure as CI infra."""
    if not author_login:
        return False
    for comment in comments:
        user = comment.get("user") or {}
        if user.get("login") != author_login:
            continue
        if CI_INFRA_COMMAND_RE.search(comment.get("body") or ""):
            return True
    return False


def route_to_ci_maintainers(owner, repo, pr, token, dry_run) -> bool:
    """Hand the PR over to the CI maintainers as assignees and reviewers."""
    print(
        f"PR #{pr['number']}: "
        f"{'would route' if dry_run else 'routing'} to CI maintainers "
        f"({', '.join('@' + m for m in CI_MAINTAINERS)}).",
        flush=True,
    )
    if dry_run:
        return False
    base = f"https://api.github.com/repos/{owner}/{repo}"
    # Both endpoints tolerate replay: re-adding an existing assignee or a
    # already-requested reviewer is a no-op on GitHub's side.
    retry_safe_request(
        "POST",
        f"{base}/issues/{pr['number']}/assignees",
        token,
        {"assignees": CI_MAINTAINERS},
    )
    retry_safe_request(
        "POST",
        f"{base}/pulls/{pr['number']}/requested_reviewers",
        token,
        {"reviewers": CI_MAINTAINERS},
    )
    return True


def lifecycle_notice(
    owner, repo, pr, label, activity, stage, now, token, dry_run, comments
):
    """Persist each phase in a separate bot comment; its server timestamp starts the clock."""
    state = {"stage": stage, "label": label, "activity": activity.isoformat()}
    if stage == "stale":
        message = (
            "This PR is now marked `status/stale`. It will be closed after 30 further days "
            "without human activity. Please reply, review, or update it to keep it active."
        )
    elif label == CI_INFRA_LABEL:
        message = (
            f"This PR needs attention: `{label}`. CI maintainers "
            f"({', '.join('@' + m for m in CI_MAINTAINERS)}) are requested to triage the "
            "CI infrastructure failure. After 30 days without human activity following this "
            "reminder it will be marked `status/stale`, then closed after another 30 days "
            "without human activity."
        )
    else:
        message = (
            f"This PR needs attention: `{label}`. After 30 days without human activity "
            "following this reminder it will be marked `status/stale`, then closed after "
            "another 30 days without human activity. If the CI failure is an infrastructure "
            f"problem rather than a test failure, comment `{CI_INFRA_COMMAND}` to route it "
            "to the CI maintainers."
        )
    body = LIFECYCLE_MARKER + json.dumps(state, sort_keys=True) + " -->\n" + message
    print(
        f"PR #{pr['number']}: {'would send' if dry_run else 'sending'} {stage} reminder.",
        flush=True,
    )
    if dry_run:
        return
    url = f"https://api.github.com/repos/{owner}/{repo}/issues/{pr['number']}/comments"
    # The notice body is deterministic, so an exact-body match proves the comment
    # exists. Re-verify before every (re)send: GitHub may create a comment yet
    # still answer 5xx, and replaying the POST blind would duplicate it.
    for attempt in range(1, GITHUB_MAX_ATTEMPTS + 1):
        if find_identical_notice(comments, body) is not None:
            print(
                f"PR #{pr['number']}: identical {stage} notice already present; not reposting.",
                flush=True,
            )
            return
        try:
            github_request("POST", url, token, {"body": body})
            return
        except urllib.error.HTTPError as exc:
            code = exc.code
            if code not in GITHUB_RETRY_HTTP_CODES or attempt == GITHUB_MAX_ATTEMPTS:
                raise
            exc.close()
        delay = 2**attempt
        print(
            f"::warning::PR #{pr['number']}: failed to post {stage} notice "
            f"(HTTP {code}); rechecking for duplicates and retrying in {delay}s "
            f"(attempt {attempt + 1}/{GITHUB_MAX_ATTEMPTS}).",
            file=sys.stderr,
        )
        time.sleep(delay)
        comments = issue_comments(owner, repo, pr, token)


def apply_inactivity_lifecycle(
    owner, repo, pr, label, reason, activity, now, token, dry_run
):
    """Return (label, reason, closed). Never close without a recorded stale warning."""
    if label not in PROBLEM_STATUSES | REVIEW_STATUSES:
        return label, reason, False
    comments = issue_comments(owner, repo, pr, token)
    notices = []
    for comment in comments:
        if (comment.get("user") or {}).get("login") not in (
            "github-actions",
            "github-actions[bot]",
        ):
            continue
        body = comment.get("body") or ""
        if not body.startswith(LIFECYCLE_MARKER):
            continue
        try:
            state = json.loads(body[len(LIFECYCLE_MARKER) :].split(" -->", 1)[0])
            if not isinstance(state, dict) or not isinstance(
                state.get("activity"), str
            ):
                continue
            started = parse_iso_dt(comment["created_at"])
            if (
                state.get("stage") in ("reminder", "stale")
                and parse_iso_dt(state["activity"]) == activity
                and started >= activity
            ):
                notices.append((started, state))
        except (ValueError, TypeError, KeyError):
            continue
    started, state = max(notices, key=lambda pair: pair[0]) if notices else (None, {})
    stage = state.get("stage")
    if stage == "stale":
        if (now - started).total_seconds() >= NOTICE_DAYS * 86400:
            # Refresh timeline metadata and head before taking the closing action.
            fresh = graphql_query(
                token,
                owner,
                repo,
                FRESH_ACTIVITY_QUERY,
                {"owner": owner, "repo": repo, "number": pr["number"]},
            )
            current = fresh["repository"]["pullRequest"]
            if (
                current["state"] != "OPEN"
                or current["headRefOid"] != pr["headRefOid"]
                or fetch_last_human_activity(token, owner, repo, current) > activity
            ):
                print(
                    f"PR #{pr['number']}: state/head/activity changed; closing skipped.",
                    flush=True,
                )
                return label, reason, False
            print(
                f"PR #{pr['number']}: {'would close' if dry_run else 'closing'} after stale warning.",
                flush=True,
            )
            if not dry_run:
                retry_safe_request(
                    "PATCH",
                    f"https://api.github.com/repos/{owner}/{repo}/pulls/{pr['number']}",
                    token,
                    {"state": "closed"},
                )
            return (
                "status/stale",
                "30 days without human activity after stale warning",
                not dry_run,
            )
        return (
            "status/stale",
            "Awaiting human activity within 30 days of stale warning",
            False,
        )
    if label in PROBLEM_STATUSES:
        if stage == "reminder" and state.get("label") == label:
            if (now - started).total_seconds() < NOTICE_DAYS * 86400:
                return label, reason, False
        else:
            lifecycle_notice(
                owner,
                repo,
                pr,
                label,
                activity,
                "reminder",
                now,
                token,
                dry_run,
                comments,
            )
            return label, reason, False
    elif (now - activity).total_seconds() < STALE_DAYS * 86400:
        return label, reason, False
    lifecycle_notice(
        owner, repo, pr, label, activity, "stale", now, token, dry_run, comments
    )
    return (
        "status/stale",
        "Stale warning issued; 30 days to respond before closure",
        False,
    )


def approve_pending_ci(
    owner: str, repo: str, pr: Dict[str, Any], token: str, dry_run: bool
) -> int:
    """Approve each genuinely waiting run once per scan, regardless of PR category."""
    if pr.get("isDraft"):
        return 0
    sha = pr["headRefOid"]
    number = pr["number"]
    source_repo = (pr.get("headRepository") or {}).get("nameWithOwner")
    if not source_repo:
        return 0
    base = f"https://api.github.com/repos/{owner}/{repo}"
    query = urllib.parse.urlencode(
        {"event": "pull_request", "status": "action_required", "head_sha": sha}
    )
    runs = [
        run
        for run in api_pages(f"{base}/actions/runs?{query}", token, "workflow_runs")
        if run.get("event") == "pull_request"
        and run.get("head_sha") == sha
        and run.get("conclusion") == "action_required"
        and (run.get("head_repository") or {}).get("full_name") == source_repo
        and run.get("head_branch") == pr.get("headRefName")
    ]
    if not runs:
        return 0
    # ACTION_REQUIRED also describes failures after jobs have run. Only fork
    # runs with no jobs are waiting for the initial execution approval.
    waiting = []
    seen = set()
    for run in runs:
        if run["id"] in seen:
            continue
        seen.add(run["id"])
        jobs = retry_safe_request(
            "GET", f"{base}/actions/runs/{run['id']}/jobs?per_page=1", token
        )
        if jobs["total_count"] == 0:
            waiting.append(run)
    if not waiting:
        return 0
    current = retry_safe_request("GET", f"{base}/pulls/{number}", token)
    if (
        current["state"] != "open"
        or current.get("draft")
        or current["head"]["sha"] != sha
        or (current["head"].get("repo") or {}).get("full_name") != source_repo
    ):
        print(
            f"PR #{number}: head/state changed during patrol; approval skipped.",
            flush=True,
        )
        return 0

    for run in waiting:
        print(
            f"PR #{number} ({sha}): {'would approve' if dry_run else 'approving'} CI run {run['id']}.",
            flush=True,
        )
        if not dry_run:
            # Do not blindly retry a POST whose response may have been lost.
            # A later scan rechecks pending runs before attempting recovery.
            github_request("POST", f"{base}/actions/runs/{run['id']}/approve", token)
    return len(waiting)


def main() -> int:
    parser = argparse.ArgumentParser(description="FlagGems automated PR patrol.")
    parser.add_argument("--repo", default=os.environ.get("GITHUB_REPOSITORY", ""))
    parser.add_argument(
        "--dry-run", action="store_true", help="Do not mutate GitHub state."
    )
    parser.add_argument(
        "--comment", action="store_true", help="Upsert status card comments."
    )
    parser.add_argument(
        "--dashboard", action="store_true", help="Upsert tracking dashboard issue."
    )
    parser.add_argument(
        "--max-prs", type=int, default=0, help="Limit number of PRs to process."
    )
    parser.add_argument(
        "--inactivity",
        action="store_true",
        help="Send inactivity reminders, mark stale, and close after the warning period.",
    )
    parser.add_argument(
        "--approve-ci",
        action="store_true",
        help="Approve waiting CI runs during this scan, independently of PR classification.",
    )
    args = parser.parse_args()

    token = os.environ.get("GITHUB_TOKEN", "").strip()
    if not token:
        print("ERROR: GITHUB_TOKEN is required", file=sys.stderr)
        return 1
    if "/" not in args.repo:
        print("ERROR: --repo must be owner/repo", file=sys.stderr)
        return 1

    owner, repo = args.repo.split("/", 1)
    now = datetime.now(timezone.utc)
    now_str = now.strftime("%Y-%m-%d %H:%M")

    ensure_labels(owner, repo, token, args.dry_run)
    started = time.monotonic()
    prs = fetch_open_prs(
        token, owner, repo, args.max_prs, args.comment or args.inactivity
    )
    print(
        f"Fetched all {len(prs)} PRs in {time.monotonic() - started:.1f}s.", flush=True
    )

    counts: Counter = Counter()
    ready_prs: List[Dict[str, Any]] = []
    inactive_prs: List[Dict[str, Any]] = []
    changed_count = 0
    comment_changes = 0
    approved_runs = 0
    closed_count = 0
    processing_started = time.monotonic()

    for index, pr in enumerate(prs, 1):
        activity = fetch_last_human_activity(token, owner, repo, pr)
        label, reason, _ = classify_pr(pr, now)
        # Author command: route a ci-failed PR to the CI maintainers when the
        # author believes the failure is an infrastructure issue, not their change.
        if label == "status/ci-failed" and pr.get("comments") is not None:
            pr_comments = issue_comments(owner, repo, pr, token)
            if author_requested_ci_infra(
                pr_comments, (pr.get("author") or {}).get("login")
            ):
                label = CI_INFRA_LABEL
                reason = "CI infrastructure issue reported by the author; routed to CI maintainers"
                route_to_ci_maintainers(owner, repo, pr, token, args.dry_run)
        if args.inactivity:
            label, reason, closed = apply_inactivity_lifecycle(
                owner, repo, pr, label, reason, activity, now, token, args.dry_run
            )
            if closed:
                closed_count += 1
                continue
        if label == "status/stale":
            inactive_prs.append(
                {**pr, "last_human_activity": activity.strftime("%Y-%m-%d %H:%M:%S")}
            )
        if args.approve_ci:
            approved_runs += approve_pending_ci(owner, repo, pr, token, args.dry_run)
        counts[label] += 1
        if label == "status/ready-to-merge":
            ready_prs.append(pr)
        status_changed = sync_pr_labels(owner, repo, pr, label, token, args.dry_run)
        if status_changed:
            changed_count += 1
        if args.comment:
            comment_body = build_comment(label, reason, now_str)
            comment_changes += upsert_status_comment(
                owner,
                repo,
                pr["number"],
                comment_body,
                token,
                args.dry_run,
                pr["comments"],
            )
        if index % 25 == 0 or index == len(prs):
            print(
                f"Processed {index}/{len(prs)} PRs in "
                f"{time.monotonic() - processing_started:.1f}s "
                f"(label changes: {changed_count}, comment changes: {comment_changes}).",
                flush=True,
            )

    print(
        f"Processed {len(prs)} PRs (label changes: {changed_count}, closed: {closed_count})."
    )
    print(
        f"CI runs approved{' (planned)' if args.dry_run else ''}: {approved_runs}.",
        flush=True,
    )
    for lbl in STATUS_LABELS:
        print(f"  {lbl}: {counts[lbl]}")

    summary_md = build_summary_markdown(
        args.repo,
        len(prs) - closed_count,
        changed_count,
        counts,
        ready_prs,
        now_str,
        dry_run=args.dry_run,
        inactive_prs=inactive_prs,
    )
    write_step_summary(summary_md)

    if args.dashboard:
        upsert_dashboard_issue(owner, repo, summary_md, token, args.dry_run)

    if not args.dry_run:
        try:
            send_feishu_summary(args.repo, counts, ready_prs, now_str)
        except Exception as exc:
            print(
                f"::warning::Feishu summary failed (non-fatal): {exc}", file=sys.stderr
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
