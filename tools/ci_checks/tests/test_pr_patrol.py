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

"""CPU-only regression checks for patrol pagination and bounded retries."""

import importlib.util
import urllib.error
from pathlib import Path
from unittest.mock import Mock, call

import pytest

ROOT = Path(__file__).resolve().parents[3]


@pytest.fixture
def patrol():
    spec = importlib.util.spec_from_file_location(
        "pr_patrol", ROOT / ".github/scripts/pr_patrol.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def page(numbers, cursor=None):
    return {
        "data": {
            "repository": {
                "pullRequests": {
                    "nodes": [{"number": n} for n in numbers],
                    "pageInfo": {
                        "hasNextPage": cursor is not None,
                        "endCursor": cursor,
                    },
                }
            }
        }
    }


def test_pagination_retries_same_page_without_losing_prs(patrol, monkeypatch):
    request = Mock(
        side_effect=[
            page(range(10), "cursor-1"),
            urllib.error.HTTPError("url", 504, "timeout", {}, None),
            page(range(10, 20), "cursor-2"),
            page(range(20, 23)),
        ]
    )
    sleep = Mock()
    monkeypatch.setattr(patrol, "github_request", request)
    monkeypatch.setattr(patrol.time, "sleep", sleep)

    prs = patrol.fetch_open_prs("token", "owner", "repo", 0)

    assert [pr["number"] for pr in prs] == list(range(23))
    variables = [c.args[3]["variables"] for c in request.call_args_list]
    assert [v["cursor"] for v in variables] == [
        None,
        "cursor-1",
        "cursor-1",
        "cursor-2",
    ]
    assert all(v["pageSize"] == 10 for v in variables)
    sleep.assert_called_once_with(2)


@pytest.mark.parametrize(
    "error",
    [
        *[
            urllib.error.HTTPError("url", code, "temporary", {}, None)
            for code in (500, 502, 503, 504)
        ],
        urllib.error.URLError("connection reset"),
        TimeoutError("timed out"),
    ],
)
def test_transient_errors_stop_after_three_attempts(patrol, monkeypatch, error):
    request = Mock(side_effect=error)
    sleep = Mock()
    monkeypatch.setattr(patrol, "github_request", request)
    monkeypatch.setattr(patrol.time, "sleep", sleep)

    with pytest.raises(type(error)):
        patrol.graphql_query("token", "owner", "repo", "query", {})

    assert request.call_count == 3
    assert sleep.call_args_list == [call(2), call(4)]


@pytest.mark.parametrize("code", [400, 401, 403, 404, 422])
def test_permanent_http_errors_are_not_retried(patrol, monkeypatch, code):
    request = Mock(
        side_effect=urllib.error.HTTPError("url", code, "permanent", {}, None)
    )
    sleep = Mock()
    monkeypatch.setattr(patrol, "github_request", request)
    monkeypatch.setattr(patrol.time, "sleep", sleep)

    with pytest.raises(urllib.error.HTTPError):
        patrol.graphql_query("token", "owner", "repo", "query", {})

    assert request.call_count == 1
    sleep.assert_not_called()


def test_graphql_errors_reject_partial_data_without_retry(patrol, monkeypatch):
    response = page([1])
    response["errors"] = [{"message": "invalid query"}]
    request = Mock(return_value=response)
    sleep = Mock()
    monkeypatch.setattr(patrol, "github_request", request)
    monkeypatch.setattr(patrol.time, "sleep", sleep)

    with pytest.raises(RuntimeError, match="invalid query"):
        patrol.fetch_open_prs("token", "owner", "repo", 0)

    request.assert_called_once()
    sleep.assert_not_called()


def test_max_prs_limits_page_size_and_stops_fetching(patrol, monkeypatch):
    request = Mock(side_effect=[page(range(10), "cursor-1"), page([10, 11], "next")])
    monkeypatch.setattr(patrol, "github_request", request)

    prs = patrol.fetch_open_prs("token", "owner", "repo", 12)

    assert [pr["number"] for pr in prs] == list(range(12))
    assert [c.args[3]["variables"]["pageSize"] for c in request.call_args_list] == [
        10,
        2,
    ]


def comment_connection(patrol, body=None, more=False, author="github-actions"):
    return {
        "nodes": (
            []
            if body is None
            else [
                {
                    "databaseId": 123,
                    "body": body,
                    "author": {"login": author, "__typename": "Bot"},
                }
            ]
        ),
        "pageInfo": {"hasPreviousPage": more},
    }


@pytest.mark.parametrize("author", ["github-actions", "github-actions[bot]"])
def test_unchanged_card_skips_all_rest_calls(patrol, monkeypatch, author):
    request = Mock()
    monkeypatch.setattr(patrol, "github_request", request)
    old = patrol.build_comment("status/needs-review", "waiting", "old")
    old = old.replace("Status updated at", "Checked at").replace(
        "this card updates when the status or reason changes.",
        "this card will refresh automatically on the next patrol run.",
    )
    new = patrol.build_comment("status/needs-review", "waiting", "new")
    changed = patrol.upsert_status_comment(
        "owner",
        "repo",
        1,
        new,
        "token",
        False,
        comment_connection(patrol, old, more=True, author=author),
    )
    assert changed is False
    request.assert_not_called()


@pytest.mark.parametrize("dry_run", [False, True])
@pytest.mark.parametrize("existing", [False, True])
def test_comment_changes_write_once_or_only_plan(
    patrol, monkeypatch, dry_run, existing
):
    request = Mock()
    monkeypatch.setattr(patrol, "github_request", request)
    old = patrol.build_comment("status/needs-review", "waiting", "old")
    new = patrol.build_comment("status/ci-failed", "new reason", "new")
    changed = patrol.upsert_status_comment(
        "owner",
        "repo",
        1,
        new,
        "token",
        dry_run,
        comment_connection(patrol, old if existing else None),
    )
    assert changed is True
    if dry_run:
        request.assert_not_called()
    else:
        request.assert_called_once_with(
            "PATCH" if existing else "POST",
            (
                "https://api.github.com/repos/owner/repo/issues/comments/123"
                if existing
                else "https://api.github.com/repos/owner/repo/issues/1/comments"
            ),
            "token",
            {"body": new},
        )


def test_changed_reason_updates_card_with_same_label(patrol, monkeypatch):
    request = Mock()
    monkeypatch.setattr(patrol, "github_request", request)
    old = patrol.build_comment("status/needs-review", "old reason", "old")
    new = patrol.build_comment("status/needs-review", "new reason", "new")
    assert patrol.upsert_status_comment(
        "owner", "repo", 1, new, "token", False, comment_connection(patrol, old)
    )
    assert request.call_args.args[0] == "PATCH"


@pytest.mark.parametrize("dry_run", [False, True])
def test_old_card_beyond_recent_comments_is_found(patrol, monkeypatch, dry_run):
    body = patrol.build_comment("status/needs-review", "waiting", "now")
    # A spoofed marker on the first page must not hide the real bot's card.
    spoof = {"id": 1, "body": body, "user": {"login": "contributor"}}
    bot = {"id": 123, "body": body, "user": {"login": "github-actions[bot]"}}
    request = Mock(side_effect=[[spoof] * 100, [bot]])
    monkeypatch.setattr(patrol, "github_request", request)
    assert not patrol.upsert_status_comment(
        "owner",
        "repo",
        1,
        body,
        "token",
        dry_run,
        comment_connection(patrol, body, more=True, author="contributor"),
    )
    assert [c.args[0] for c in request.call_args_list] == ["GET", "GET"]
    assert request.call_args_list[1].args[1].endswith("page=2")


def test_missing_old_card_is_created_after_complete_search(patrol, monkeypatch):
    body = patrol.build_comment("status/needs-review", "waiting", "now")
    request = Mock(side_effect=[[], {}])
    monkeypatch.setattr(patrol, "github_request", request)
    assert patrol.upsert_status_comment(
        "owner",
        "repo",
        1,
        body,
        "token",
        False,
        comment_connection(patrol, more=True),
    )
    assert [c.args[0] for c in request.call_args_list] == ["GET", "POST"]


def test_comments_only_requested_when_enabled(patrol, monkeypatch):
    request = Mock(return_value=page([1]))
    monkeypatch.setattr(patrol, "github_request", request)
    patrol.fetch_open_prs("token", "owner", "repo", 1)
    assert request.call_args.args[3]["variables"]["includeComments"] is False
    patrol.fetch_open_prs("token", "owner", "repo", 1, include_comments=True)
    assert request.call_args.args[3]["variables"]["includeComments"] is True


def test_main_logs_progress_and_does_not_write_unchanged_cards(
    patrol, monkeypatch, capsys
):
    body = patrol.build_comment("status/needs-review", "waiting", "yesterday")
    prs = [
        {
            "number": n,
            "labels": {"nodes": [{"name": "status/needs-review"}]},
            "comments": comment_connection(patrol, body),
        }
        for n in range(26)
    ]
    monkeypatch.setenv("GITHUB_TOKEN", "token")
    monkeypatch.setattr("sys.argv", ["pr_patrol", "--repo", "owner/repo", "--comment"])
    monkeypatch.setattr(patrol, "ensure_labels", Mock())
    monkeypatch.setattr(patrol, "fetch_open_prs", Mock(return_value=prs))
    from datetime import datetime, timezone

    monkeypatch.setattr(
        patrol,
        "fetch_last_human_activity",
        Mock(return_value=datetime.now(timezone.utc)),
    )
    monkeypatch.setattr(
        patrol, "classify_pr", Mock(return_value=("status/needs-review", "waiting", []))
    )
    monkeypatch.setattr(patrol, "send_feishu_summary", Mock())
    monkeypatch.setattr(patrol, "write_step_summary", Mock())
    request = Mock()
    monkeypatch.setattr(patrol, "github_request", request)
    assert patrol.main() == 0
    request.assert_not_called()
    output = capsys.readouterr().out
    assert "Processed 25/26 PRs" in output
    assert "Processed 26/26 PRs" in output
    assert "comment changes: 0" in output


def classification_pr(contexts=(), **fields):
    return {
        "updatedAt": "2026-01-01T00:00:00Z",
        "isDraft": False,
        "mergeable": "MERGEABLE",
        "mergeStateStatus": "CLEAN",
        "reviewDecision": "REVIEW_REQUIRED",
        "commits": {
            "nodes": [
                {
                    "commit": {
                        "statusCheckRollup": {"contexts": {"nodes": list(contexts)}}
                    }
                }
            ]
        },
        **fields,
    }


@pytest.mark.parametrize(
    "fields,expected",
    [
        (
            {"mergeable": "CONFLICTING", "mergeStateStatus": "DIRTY"},
            "status/needs-rebase",
        ),
        ({"mergeStateStatus": "DIRTY"}, "status/needs-rebase"),
        ({"isDraft": True}, "status/draft"),
        ({"isDraft": True, "mergeable": "CONFLICTING"}, "status/draft"),
        ({"reviewDecision": "CHANGES_REQUESTED"}, "status/changes-requested"),
        (
            {"reviewThreads": {"nodes": [{"isResolved": False}]}},
            "status/changes-requested",
        ),
        ({}, "status/no-ci-results"),
    ],
)
def test_specific_status_precedes_stale(patrol, fields, expected):
    from datetime import datetime, timezone

    assert (
        patrol.classify_pr(
            classification_pr(**fields), datetime(2026, 12, 22, tzinfo=timezone.utc)
        )[0]
        == expected
    )


@pytest.mark.parametrize("typename", ["CheckRun", "StatusContext"])
@pytest.mark.parametrize("state", ["FAILURE", "PENDING", "SUCCESS"])
def test_cla_classification(patrol, typename, state):
    from datetime import datetime, timezone

    cla = (
        {
            "__typename": typename,
            "name": "license/cla",
            "status": "COMPLETED",
            "conclusion": state,
        }
        if typename == "CheckRun"
        else {"__typename": typename, "context": "license/cla", "state": state}
    )
    label = patrol.classify_pr(
        classification_pr([cla]), datetime(2026, 12, 22, tzinfo=timezone.utc)
    )[0]
    assert label == (
        "status/no-ci-results" if state == "SUCCESS" else "status/needs-cla"
    )


def test_failed_ci_and_cla_cannot_be_ready_to_merge(patrol):
    from datetime import datetime, timezone

    now = datetime(2026, 12, 22, tzinfo=timezone.utc)
    checks = [
        {
            "__typename": "CheckRun",
            "name": "rule-check-required",
            "status": "COMPLETED",
            "conclusion": "SUCCESS",
        },
        {
            "__typename": "CheckRun",
            "name": "unit-test",
            "status": "COMPLETED",
            "conclusion": "FAILURE",
        },
    ]
    pr = classification_pr(checks, reviewDecision="APPROVED")
    assert patrol.classify_pr(pr, now)[0] == "status/ci-failed"
    checks.append(
        {"__typename": "StatusContext", "context": "license/cla", "state": "FAILURE"}
    )
    assert (
        patrol.classify_pr(classification_pr(checks, reviewDecision="APPROVED"), now)[0]
        == "status/needs-cla"
    )


def test_existing_dashboard_is_updated_in_place(patrol, monkeypatch):
    request = Mock(
        side_effect=[
            {},
            [
                {
                    "number": 12766,
                    "title": patrol.DASHBOARD_ISSUE_TITLE,
                    "body": patrol.DASHBOARD_MARKER,
                }
            ],
            {},
        ]
    )
    monkeypatch.setattr(patrol, "github_request", request)
    patrol.upsert_dashboard_issue("owner", "repo", "new report", "token", False)
    request.assert_called_with(
        "PATCH",
        "https://api.github.com/repos/owner/repo/issues/12766",
        "token",
        {"body": "new report"},
    )
    assert request.call_count == 3


@pytest.mark.parametrize(
    "created_at,exempt",
    [
        ("2026-12-21T12:31:20Z", True),
        ("2026-12-21T12:31:21Z", False),
        ("2026-12-21T12:31:22Z", False),
        ("2026-12-21T20:31:20+08:00", True),
        (None, False),
    ],
)
def test_template_cutoff_boundary(patrol, created_at, exempt):
    assert patrol.check_pr_body("", created_at)[0] is exempt


@pytest.mark.parametrize("legacy", [True, False])
def test_template_age_only_exempts_body_not_required_ci(patrol, legacy):
    from datetime import datetime, timezone

    now = datetime(2026, 12, 22, tzinfo=timezone.utc)
    required = {
        "__typename": "CheckRun",
        "name": "rule-check-required",
        "status": "COMPLETED",
        "conclusion": "SUCCESS",
    }
    pr = classification_pr(
        [required],
        createdAt="2026-12-21T12:31:20Z" if legacy else "2026-12-21T12:31:21Z",
        updatedAt="2026-12-22T00:00:00Z",
        body="old format description",
    )
    label, reason, _ = patrol.classify_pr(pr, now)
    assert label == ("status/needs-review" if legacy else "status/needs-info")
    required["conclusion"] = "FAILURE"
    assert patrol.classify_pr(pr, now)[0] == "status/ci-failed"
    required["name"] = "other-check"
    required["conclusion"] = "SUCCESS"
    assert patrol.classify_pr(pr, now)[0] == "status/needs-info"


@pytest.mark.parametrize(
    "created_at,exit_code", [("2026-12-21T12:31:20Z", 0), ("2026-12-21T12:31:21Z", 1)]
)
def test_template_cli_uses_event_creation_time(
    patrol, monkeypatch, tmp_path, created_at, exit_code
):
    import json

    import check_pr_body

    event = tmp_path / "event.json"
    event.write_text(
        json.dumps(
            {"pull_request": {"created_at": created_at, "body": "legacy description"}}
        )
    )
    monkeypatch.setattr(
        "sys.argv", ["check_pr_body", "--strict", "--event-path", str(event)]
    )
    assert check_pr_body.main() == exit_code


def label_pr():
    return {
        "number": 4656,
        "labels": {
            "nodes": [
                {"name": "status/stale"},
                {"name": "status/needs-rebase"},
                {"name": "backend/ascend"},
            ]
        },
    }


@pytest.mark.parametrize(
    "error",
    [
        urllib.error.HTTPError("url", 500, "temporary", {}, None),
        urllib.error.HTTPError("url", 502, "temporary", {}, None),
        urllib.error.HTTPError("url", 503, "temporary", {}, None),
        urllib.error.HTTPError("url", 504, "temporary", {}, None),
        urllib.error.URLError("connection reset"),
        TimeoutError("timeout"),
    ],
)
def test_label_delete_retries_then_succeeds(patrol, monkeypatch, error):
    request = Mock(side_effect=[error, {}])
    monkeypatch.setattr(patrol, "github_request", request)
    sleep = Mock()
    monkeypatch.setattr(patrol.time, "sleep", sleep)
    assert patrol.sync_pr_labels(
        "owner", "repo", label_pr(), "status/needs-rebase", "token", False
    )
    assert (
        request.call_args_list
        == [
            call(
                "DELETE",
                "https://api.github.com/repos/owner/repo/issues/4656/labels/status%2Fstale",
                "token",
            )
        ]
        * 2
    )
    sleep.assert_called_once_with(2)


def test_label_delete_exhaustion_is_not_silently_ignored(patrol, monkeypatch):
    request = Mock(
        side_effect=urllib.error.HTTPError("url", 500, "temporary", {}, None)
    )
    monkeypatch.setattr(patrol, "github_request", request)
    monkeypatch.setattr(patrol.time, "sleep", Mock())
    with pytest.raises(urllib.error.HTTPError):
        patrol.sync_pr_labels(
            "owner", "repo", label_pr(), "status/needs-rebase", "token", False
        )
    assert request.call_count == 3


@pytest.mark.parametrize("still_present", [True, False])
def test_delete_404_verified_against_current_labels(patrol, monkeypatch, still_present):
    request = Mock(
        side_effect=[
            urllib.error.HTTPError("url", 500, "response lost", {}, None),
            urllib.error.HTTPError("url", 404, "missing label", {}, None),
            [{"name": "status/stale"}] if still_present else [],
        ]
    )
    monkeypatch.setattr(patrol, "github_request", request)
    monkeypatch.setattr(patrol.time, "sleep", Mock())
    if still_present:
        with pytest.raises(urllib.error.HTTPError):
            patrol.sync_pr_labels(
                "owner", "repo", label_pr(), "status/needs-rebase", "token", False
            )
    else:
        assert patrol.sync_pr_labels(
            "owner", "repo", label_pr(), "status/needs-rebase", "token", False
        )
    assert request.call_args.args == (
        "GET",
        "https://api.github.com/repos/owner/repo/issues/4656/labels?per_page=100&page=1",
        "token",
    )


@pytest.mark.parametrize("code", [401, 403, 422])
def test_permanent_delete_error_is_immediate(patrol, monkeypatch, code):
    request = Mock(
        side_effect=urllib.error.HTTPError("url", code, "permanent", {}, None)
    )
    monkeypatch.setattr(patrol, "github_request", request)
    with pytest.raises(urllib.error.HTTPError):
        patrol.sync_pr_labels(
            "owner", "repo", label_pr(), "status/needs-rebase", "token", False
        )
    request.assert_called_once()


def test_label_add_retries_without_deleting_unrelated_labels(patrol, monkeypatch):
    request = Mock(
        side_effect=[urllib.error.HTTPError("url", 500, "temporary", {}, None), {}, {}]
    )
    monkeypatch.setattr(patrol, "github_request", request)
    monkeypatch.setattr(patrol.time, "sleep", Mock())
    pr = {
        "number": 4656,
        "labels": {"nodes": [{"name": "status/stale"}, {"name": "backend/ascend"}]},
    }
    assert patrol.sync_pr_labels(
        "owner", "repo", pr, "status/needs-rebase", "token", False
    )
    assert [c.args[0] for c in request.call_args_list] == ["POST", "POST", "DELETE"]
    assert request.call_args_list[0] == request.call_args_list[1]
    assert request.call_args_list[2].args[1].endswith("status%2Fstale")


def test_comment_create_is_not_retried_on_ambiguous_failure(patrol, monkeypatch):
    request = Mock(
        side_effect=urllib.error.HTTPError("url", 500, "temporary", {}, None)
    )
    monkeypatch.setattr(patrol, "github_request", request)
    with pytest.raises(urllib.error.HTTPError):
        patrol.upsert_status_comment(
            "owner", "repo", 1, "new card", "token", False, comment_connection(patrol)
        )
    request.assert_called_once()


def test_label_dry_run_never_calls_api(patrol, monkeypatch):
    request = Mock()
    monkeypatch.setattr(patrol, "github_request", request)
    assert patrol.sync_pr_labels(
        "owner", "repo", label_pr(), "status/needs-rebase", "token", True
    )
    request.assert_not_called()


def test_existing_comment_patch_is_safe_to_retry(patrol, monkeypatch):
    request = Mock(
        side_effect=[urllib.error.HTTPError("url", 500, "temporary", {}, None), {}]
    )
    monkeypatch.setattr(patrol, "github_request", request)
    monkeypatch.setattr(patrol.time, "sleep", Mock())
    assert patrol.upsert_status_comment(
        "owner",
        "repo",
        1,
        "changed card",
        "token",
        False,
        comment_connection(patrol, patrol.BOT_MARKER + "old card"),
    )
    assert request.call_args_list[0] == request.call_args_list[1]
    assert request.call_args.args[0] == "PATCH"


def test_delete_404_does_not_mask_lost_access(patrol, monkeypatch):
    request = Mock(
        side_effect=[urllib.error.HTTPError("url", 404, "missing", {}, None)] * 2
    )
    monkeypatch.setattr(patrol, "github_request", request)
    with pytest.raises(urllib.error.HTTPError):
        patrol.sync_pr_labels(
            "owner", "repo", label_pr(), "status/needs-rebase", "token", False
        )
    assert request.call_count == 2


def test_delete_404_checks_all_label_pages(patrol, monkeypatch):
    request = Mock(
        side_effect=[
            urllib.error.HTTPError("url", 404, "missing", {}, None),
            [{"name": "unrelated"}] * 100,
            [{"name": "status/stale"}],
        ]
    )
    monkeypatch.setattr(patrol, "github_request", request)
    with pytest.raises(urllib.error.HTTPError):
        patrol.sync_pr_labels(
            "owner", "repo", label_pr(), "status/needs-rebase", "token", False
        )
    assert request.call_args.args[1].endswith("page=2")


@pytest.mark.parametrize(
    "association,expected",
    [
        ("FIRST_TIMER", "status/first-time-contributor"),
        ("FIRST_TIME_CONTRIBUTOR", "status/first-time-contributor"),
        ("CONTRIBUTOR", "status/no-ci-results"),
        ("MEMBER", "status/no-ci-results"),
        ("NONE", "status/no-ci-results"),
    ],
)
def test_first_time_and_missing_ci_are_separate(patrol, association, expected):
    from datetime import datetime, timezone

    pr = classification_pr(
        authorAssociation=association, updatedAt="2026-12-22T00:00:00Z"
    )
    assert (
        patrol.classify_pr(pr, datetime(2026, 12, 22, tzinfo=timezone.utc))[0]
        == expected
    )


def approval_pr():
    return {
        "number": 12,
        "authorAssociation": "FIRST_TIME_CONTRIBUTOR",
        "headRefOid": "abc",
        "headRefName": "feature",
        "headRepository": {"nameWithOwner": "contributor/fork"},
    }


def waiting_run(**changes):
    return {
        "id": 123,
        "head_sha": "abc",
        "head_branch": "feature",
        "event": "pull_request",
        "status": "completed",
        "conclusion": "action_required",
        "head_repository": {"full_name": "contributor/fork"},
        **changes,
    }


def current_pr(**changes):
    return {
        "state": "open",
        "draft": False,
        "author_association": "FIRST_TIME_CONTRIBUTOR",
        "head": {"sha": "abc", "repo": {"full_name": "contributor/fork"}},
        **changes,
    }


@pytest.mark.parametrize("dry_run", [True, False])
def test_approve_only_once_per_waiting_run_in_scan(patrol, monkeypatch, dry_run):
    request = Mock(
        side_effect=[
            {"workflow_runs": [waiting_run(), waiting_run(), waiting_run(id=456)]},
            {"total_count": 0},
            {"total_count": 0},
            current_pr(),
            {},
            {},
        ]
    )
    monkeypatch.setattr(patrol, "github_request", request)
    assert (
        patrol.approve_pending_ci("owner", "repo", approval_pr(), "token", dry_run) == 2
    )
    writes = [c for c in request.call_args_list if c.args[0] == "POST"]
    assert len(writes) == (0 if dry_run else 2)
    if writes:
        assert [c.args[1] for c in writes] == [
            "https://api.github.com/repos/owner/repo/actions/runs/123/approve",
            "https://api.github.com/repos/owner/repo/actions/runs/456/approve",
        ]


@pytest.mark.parametrize(
    "changes",
    [
        {"head_sha": "old"},
        {"head_branch": "other"},
        {"head_repository": {"full_name": "other/fork"}},
        {"event": "pull_request_target"},
        {"conclusion": "success"},
        {"conclusion": "failure"},
        {"conclusion": None, "status": "in_progress"},
    ],
)
def test_unrelated_or_started_runs_are_never_approved(patrol, monkeypatch, changes):
    request = Mock(return_value={"workflow_runs": [waiting_run(**changes)]})
    monkeypatch.setattr(patrol, "github_request", request)
    assert (
        patrol.approve_pending_ci("owner", "repo", approval_pr(), "token", False) == 0
    )
    request.assert_called_once()


@pytest.mark.parametrize(
    "changes",
    [
        {"state": "closed"},
        {"draft": True},
        {"head": {"sha": "new", "repo": {"full_name": "contributor/fork"}}},
        {"head": {"sha": "abc", "repo": None}},
    ],
)
def test_changed_pr_is_not_approved(patrol, monkeypatch, changes):
    request = Mock(
        side_effect=[
            {"workflow_runs": [waiting_run()]},
            {"total_count": 0},
            current_pr(**changes),
        ]
    )
    monkeypatch.setattr(patrol, "github_request", request)
    assert (
        patrol.approve_pending_ci("owner", "repo", approval_pr(), "token", False) == 0
    )
    assert all(c.args[0] == "GET" for c in request.call_args_list)


def test_action_required_after_jobs_ran_is_not_initial_approval(patrol, monkeypatch):
    request = Mock(side_effect=[{"workflow_runs": [waiting_run()]}, {"total_count": 1}])
    monkeypatch.setattr(patrol, "github_request", request)
    assert (
        patrol.approve_pending_ci("owner", "repo", approval_pr(), "token", False) == 0
    )
    assert request.call_count == 2


@pytest.mark.parametrize(
    "association", ["MEMBER", "CONTRIBUTOR", "NONE", "FIRST_TIME_CONTRIBUTOR"]
)
def test_pending_approval_does_not_depend_on_author_association(
    patrol, monkeypatch, association
):
    request = Mock(
        side_effect=[
            {"workflow_runs": [waiting_run()]},
            {"total_count": 0},
            current_pr(author_association=association),
            {},
        ]
    )
    monkeypatch.setattr(patrol, "github_request", request)
    assert (
        patrol.approve_pending_ci(
            "owner",
            "repo",
            {**approval_pr(), "authorAssociation": association},
            "token",
            False,
        )
        == 1
    )
    assert request.call_args.args[0] == "POST"


def test_draft_skips_approval_lookup(patrol, monkeypatch):
    request = Mock()
    monkeypatch.setattr(patrol, "github_request", request)
    assert (
        patrol.approve_pending_ci(
            "owner", "repo", {**approval_pr(), "isDraft": True}, "token", False
        )
        == 0
    )
    request.assert_not_called()


def test_every_scan_rechecks_pending_runs(patrol, monkeypatch):
    request = Mock(
        side_effect=[
            {"workflow_runs": [waiting_run()]},
            {"total_count": 0},
            current_pr(),
            {},
            {"workflow_runs": []},
            {"workflow_runs": [waiting_run(id=456)]},
            {"total_count": 0},
            current_pr(),
            {},
        ]
    )
    monkeypatch.setattr(patrol, "github_request", request)
    assert (
        patrol.approve_pending_ci("owner", "repo", approval_pr(), "token", False) == 1
    )
    assert (
        patrol.approve_pending_ci("owner", "repo", approval_pr(), "token", False) == 0
    )
    assert (
        patrol.approve_pending_ci("owner", "repo", approval_pr(), "token", False) == 1
    )
    assert sum(c.args[0] == "POST" for c in request.call_args_list) == 2


def test_approval_error_not_replayed(patrol, monkeypatch):
    request = Mock(
        side_effect=[
            {"workflow_runs": [waiting_run()]},
            {"total_count": 0},
            current_pr(),
            urllib.error.HTTPError("url", 500, "ambiguous", {}, None),
        ]
    )
    monkeypatch.setattr(patrol, "github_request", request)
    with pytest.raises(urllib.error.HTTPError):
        patrol.approve_pending_ci("owner", "repo", approval_pr(), "token", False)
    assert sum(c.args[0] == "POST" for c in request.call_args_list) == 1


def test_retired_approval_label_is_replaced(patrol, monkeypatch):
    request = Mock(return_value={})
    monkeypatch.setattr(patrol, "github_request", request)
    pr = {"number": 12, "labels": {"nodes": [{"name": "status/needs-ci-approval"}]}}
    assert patrol.sync_pr_labels(
        "owner", "repo", pr, "status/no-ci-results", "token", False
    )
    assert request.call_args_list[0].args[3] == {"labels": ["status/no-ci-results"]}
    assert request.call_args_list[1].args[1].endswith("status%2Fneeds-ci-approval")


def test_run_query_paginates_and_keeps_filters(patrol, monkeypatch):
    request = Mock(
        side_effect=[
            {"workflow_runs": [waiting_run()] * 100},
            {"workflow_runs": []},
            {"total_count": 0},
            current_pr(),
            {},
        ]
    )
    monkeypatch.setattr(patrol, "github_request", request)
    assert (
        patrol.approve_pending_ci("owner", "repo", approval_pr(), "token", False) == 1
    )
    assert "head_sha=abc" in request.call_args_list[1].args[1]
    assert request.call_args_list[1].args[1].endswith("page=2")


def test_main_auto_approval_is_independent_of_status_category(
    patrol, monkeypatch, capsys
):
    prs = [{"number": 1}, {"number": 2}]
    monkeypatch.setenv("GITHUB_TOKEN", "token")
    monkeypatch.setattr(
        "sys.argv", ["pr_patrol", "--repo", "owner/repo", "--approve-ci", "--dry-run"]
    )
    monkeypatch.setattr(patrol, "ensure_labels", Mock())
    monkeypatch.setattr(patrol, "fetch_open_prs", Mock(return_value=prs))
    from datetime import datetime, timezone

    monkeypatch.setattr(
        patrol,
        "fetch_last_human_activity",
        Mock(return_value=datetime.now(timezone.utc)),
    )
    monkeypatch.setattr(
        patrol,
        "classify_pr",
        Mock(
            side_effect=[
                ("status/first-time-contributor", "first time", []),
                ("status/no-ci-results", "no results", []),
            ]
        ),
    )
    monkeypatch.setattr(patrol, "sync_pr_labels", Mock(return_value=False))
    monkeypatch.setattr(patrol, "write_step_summary", Mock())
    approve = Mock(return_value=2)
    monkeypatch.setattr(patrol, "approve_pending_ci", approve)
    assert patrol.main() == 0
    assert approve.call_args_list == [
        (("owner", "repo", pr, "token", True),) for pr in prs
    ]
    assert "CI runs approved (planned): 4" in capsys.readouterr().out


def test_workflow_enables_first_time_approval_and_action_permission():
    import yaml

    workflow = yaml.safe_load((ROOT / ".github/workflows/pr-patrol.yaml").read_text())
    assert workflow["permissions"]["actions"] == "write"
    step = next(
        s
        for s in workflow["jobs"]["patrol"]["steps"]
        if s.get("name") == "Run PR patrol"
    )
    assert "--approve-ci" in step["run"]


def actor(kind="User"):
    return {
        "__typename": kind,
        "login": "person" if kind == "User" else "github-actions",
    }


def test_bot_activity_never_resets_human_inactivity(patrol):
    pr = {
        "createdAt": "2025-01-01T00:00:00Z",
        "updatedAt": "2026-12-22T00:00:00Z",
        "lastEditedAt": "2026-12-22T00:00:00Z",
        "editor": actor("Bot"),
    }
    nodes = [
        {
            "__typename": "IssueComment",
            "createdAt": "2026-12-22T00:00:00Z",
            "author": actor("Bot"),
            "editor": actor("Bot"),
            "lastEditedAt": "2026-12-22T00:00:00Z",
        },
        {
            "__typename": "PullRequestReview",
            "submittedAt": "2026-12-22T00:00:00Z",
            "author": actor("Bot"),
        },
        {
            "__typename": "RenamedTitleEvent",
            "createdAt": "2026-12-22T00:00:00Z",
            "actor": actor("Bot"),
        },
        {
            "__typename": "IssueComment",
            "createdAt": "2026-01-01T00:00:00Z",
            "author": actor(),
        },
    ]
    assert (
        patrol.last_human_activity(pr, nodes).isoformat() == "2026-01-01T00:00:00+00:00"
    )


@pytest.mark.parametrize(
    "node",
    [
        {
            "__typename": "IssueComment",
            "createdAt": "2026-06-01T00:00:00Z",
            "author": actor(),
        },
        {
            "__typename": "IssueComment",
            "createdAt": "2025-01-01T00:00:00Z",
            "author": actor(),
            "editor": actor(),
            "lastEditedAt": "2026-06-01T00:00:00Z",
        },
        {
            "__typename": "PullRequestReview",
            "submittedAt": "2026-06-01T00:00:00Z",
            "author": actor(),
        },
        {
            "__typename": "HeadRefForcePushedEvent",
            "createdAt": "2026-06-01T00:00:00Z",
            "actor": actor(),
        },
        {
            "__typename": "ReopenedEvent",
            "createdAt": "2026-06-01T00:00:00Z",
            "actor": actor(),
        },
        {
            "__typename": "ReadyForReviewEvent",
            "createdAt": "2026-06-01T00:00:00Z",
            "actor": actor(),
        },
        {
            "__typename": "PullRequestCommit",
            "commit": {
                "committedDate": "2026-06-01T00:00:00Z",
                "author": {"user": actor()},
                "committer": {"user": actor()},
            },
        },
    ],
)
def test_human_events_advance_activity(patrol, node):
    pr = {"createdAt": "2025-01-01T00:00:00Z"}
    assert (
        patrol.last_human_activity(pr, [node]).isoformat()
        == "2026-06-01T00:00:00+00:00"
    )


def test_body_edit_and_bot_commit_attribution(patrol):
    pr = {
        "createdAt": "2025-01-01T00:00:00Z",
        "editor": actor(),
        "lastEditedAt": "2026-02-01T00:00:00Z",
    }
    nodes = [
        {
            "__typename": "PullRequestCommit",
            "commit": {
                "committedDate": "2026-12-01T00:00:00Z",
                "author": {"user": actor()},
                "committer": {"user": actor("Bot")},
            },
        }
    ]
    assert (
        patrol.last_human_activity(pr, nodes).isoformat() == "2026-02-01T00:00:00+00:00"
    )


def test_missing_or_deleted_actor_uses_creation_baseline(patrol):
    pr = {"createdAt": "2025-01-01T00:00:00Z"}
    assert (
        patrol.last_human_activity(
            pr,
            [
                None,
                {
                    "__typename": "IssueComment",
                    "createdAt": "2026-12-01T00:00:00Z",
                    "author": None,
                },
            ],
        ).isoformat()
        == "2025-01-01T00:00:00+00:00"
    )


def activity_page(nodes, cursor=None):
    return {
        "nodes": nodes,
        "pageInfo": {"hasPreviousPage": cursor is not None, "startCursor": cursor},
    }


def test_activity_history_fully_paginates_even_after_finding_human(patrol, monkeypatch):
    pr = {
        "number": 12,
        "createdAt": "2025-01-01T00:00:00Z",
        "activity": activity_page(
            [
                {
                    "__typename": "IssueComment",
                    "createdAt": "2026-12-22T00:00:00Z",
                    "author": actor("Bot"),
                }
            ],
            "cursor-1",
        ),
    }
    request = Mock(
        side_effect=[
            {
                "repository": {
                    "pullRequest": {
                        "timelineItems": activity_page(
                            [
                                {
                                    "__typename": "IssueComment",
                                    "createdAt": "2026-02-01T00:00:00Z",
                                    "author": actor(),
                                }
                            ],
                            "cursor-2",
                        )
                    }
                }
            },
            {
                "repository": {
                    "pullRequest": {
                        "timelineItems": activity_page(
                            [
                                {
                                    "__typename": "IssueComment",
                                    "createdAt": "2025-02-01T00:00:00Z",
                                    "author": actor(),
                                    "editor": actor(),
                                    "lastEditedAt": "2026-06-01T00:00:00Z",
                                }
                            ]
                        )
                    }
                }
            },
        ]
    )
    monkeypatch.setattr(patrol, "graphql_query", request)
    assert (
        patrol.fetch_last_human_activity("token", "owner", "repo", pr).isoformat()
        == "2026-06-01T00:00:00+00:00"
    )
    assert [c.args[4]["before"] for c in request.call_args_list] == [
        "cursor-1",
        "cursor-2",
    ]


def test_stale_replaces_other_status_and_migrates_old_activity_label(
    patrol, monkeypatch
):
    pr = {
        "number": 12,
        "labels": {
            "nodes": [
                {"name": "status/needs-rebase"},
                {"name": "activity/stale"},
                {"name": "vendor/Ascend"},
            ]
        },
    }
    request = Mock(return_value={})
    monkeypatch.setattr(patrol, "github_request", request)
    assert patrol.sync_pr_labels("owner", "repo", pr, "status/stale", "token", False)
    assert request.call_args_list[0].args[3] == {"labels": ["status/stale"]}
    removed = {
        c.args[1].rsplit("/", 1)[-1]
        for c in request.call_args_list
        if c.args[0] == "DELETE"
    }
    assert removed == {"status%2Fneeds-rebase", "activity%2Fstale"}


@pytest.mark.parametrize(
    "first_label,stale_count",
    [
        ("status/draft", 0),
        ("status/ci-failed", 0),
        ("status/changes-requested", 0),
        ("status/needs-info", 0),
        ("status/needs-cla", 0),
        ("status/no-ci-results", 0),
        ("status/needs-review", 1),
        ("status/needs-rereview", 1),
        ("status/approved-unstable", 1),
        ("status/ready-to-merge", 1),
    ],
)
def test_main_stale_only_after_lifecycle_decision(
    patrol, monkeypatch, capsys, first_label, stale_count
):
    from datetime import datetime, timedelta, timezone

    now = datetime.now(timezone.utc)
    prs = [
        {"number": 1, "title": "draft", "url": "url/1"},
        {"number": 2, "title": "conflict", "url": "url/2"},
        {"number": 3, "title": "active", "url": "url/3"},
    ]
    monkeypatch.setenv("GITHUB_TOKEN", "token")
    monkeypatch.setattr("sys.argv", ["pr_patrol", "--repo", "owner/repo", "--dry-run"])
    monkeypatch.setattr(patrol, "ensure_labels", Mock())
    monkeypatch.setattr(patrol, "fetch_open_prs", Mock(return_value=prs))
    monkeypatch.setattr(
        patrol,
        "fetch_last_human_activity",
        Mock(
            side_effect=[
                now - timedelta(days=61),
                now - timedelta(days=60),
                now - timedelta(days=59),
            ]
        ),
    )
    monkeypatch.setattr(
        patrol,
        "classify_pr",
        Mock(
            side_effect=[
                (first_label, "first", []),
                ("status/needs-rebase", "conflict", []),
                ("status/needs-review", "review", []),
            ]
        ),
    )
    monkeypatch.setattr(
        patrol,
        "apply_inactivity_lifecycle",
        Mock(
            side_effect=[
                ("status/stale" if stale_count else first_label, "first", False),
                ("status/needs-rebase", "conflict", False),
                ("status/needs-review", "review", False),
            ]
        ),
    )
    monkeypatch.setattr(
        "sys.argv", ["pr_patrol", "--repo", "owner/repo", "--dry-run", "--inactivity"]
    )
    sync = Mock(return_value=False)
    monkeypatch.setattr(patrol, "sync_pr_labels", sync)
    summary = Mock()
    monkeypatch.setattr(patrol, "write_step_summary", summary)
    assert patrol.main() == 0
    assert [c.args[3] for c in sync.call_args_list] == [
        "status/stale" if stale_count else first_label,
        "status/needs-rebase",
        "status/needs-review",
    ]
    assert (
        "**Stale PRs awaiting activity**: "
        f"**{stale_count}**" in summary.call_args.args[0]
    )
    assert f"| `status/stale` | {stale_count} |" in summary.call_args.args[0]
    assert "| `status/needs-rebase` | 1 |" in summary.call_args.args[0]
    assert ("url/1" in summary.call_args.args[0]) == bool(stale_count)
    assert "url/2" not in summary.call_args.args[0]


@pytest.mark.parametrize(
    "kind",
    [
        "LabeledEvent",
        "UnlabeledEvent",
        "AssignedEvent",
        "UnassignedEvent",
        "ReviewRequestedEvent",
        "ReviewRequestRemovedEvent",
    ],
)
def test_manual_metadata_actions_count_but_bot_actions_do_not(patrol, kind):
    pr = {"createdAt": "2025-01-01T00:00:00Z"}
    human = {"__typename": kind, "actor": actor(), "createdAt": "2026-02-01T00:00:00Z"}
    bot = {
        "__typename": kind,
        "actor": actor("Bot"),
        "createdAt": "2026-12-22T00:00:00Z",
    }
    assert (
        patrol.last_human_activity(pr, [human, bot]).isoformat()
        == "2026-02-01T00:00:00+00:00"
    )


@pytest.mark.parametrize("ascend", [True, False])
@pytest.mark.parametrize("kind", ["CheckRun", "StatusContext"])
def test_ascend_failure_depends_on_vendor_label(patrol, ascend, kind):
    name = "backend-tests / ascend-cann900 / test"
    check = {
        "__typename": kind,
        "name": name,
        "context": name,
        "status": "COMPLETED",
        "conclusion": "FAILURE",
        "state": "FAILURE",
    }
    pr = classification_pr(
        [check], labels={"nodes": [{"name": "vendor/Ascend"}] if ascend else []}
    )
    state, _, failures = patrol.summarize_checks(pr)
    assert state == ("failed" if ascend else "ok")
    assert bool(failures) is ascend


@pytest.mark.parametrize(
    "name",
    [
        "rule-check-required",
        "backend-tests / metax / test",
        "backend-tests / ascend-cann900 / setup",
        "backend-tests / ascend-cann900 / test-extra",
    ],
)
def test_ascend_exception_never_hides_other_checks(patrol, name):
    pr = classification_pr(
        [
            {
                "__typename": "CheckRun",
                "name": name,
                "status": "COMPLETED",
                "conclusion": "FAILURE",
            }
        ]
    )
    assert patrol.summarize_checks(pr)[0] == "failed"


def test_ignored_ascend_failure_allows_review_but_preserves_other_failures(patrol):
    from datetime import datetime, timezone

    checks = [
        {
            "__typename": "CheckRun",
            "name": "rule-check-required",
            "status": "COMPLETED",
            "conclusion": "SUCCESS",
        },
        {
            "__typename": "CheckRun",
            "name": "backend-tests / ascend-cann900 / test",
            "status": "COMPLETED",
            "conclusion": "FAILURE",
        },
    ]
    pr = classification_pr(checks, createdAt="2026-01-01T00:00:00Z")
    assert (
        patrol.classify_pr(pr, datetime.now(timezone.utc))[0] == "status/needs-review"
    )
    checks.append(
        {
            "__typename": "CheckRun",
            "name": "other-tests",
            "status": "COMPLETED",
            "conclusion": "FAILURE",
        }
    )
    assert (
        patrol.classify_pr(classification_pr(checks), datetime.now(timezone.utc))[0]
        == "status/ci-failed"
    )


@pytest.mark.parametrize("labels", [[], [{"name": "vendor/Enflame"}]])
@pytest.mark.parametrize(
    "kind,result",
    [
        ("CheckRun", result)
        for result in ("FAILURE", "TIMED_OUT", "CANCELLED", "ACTION_REQUIRED")
    ]
    + [("StatusContext", result) for result in ("FAILURE", "ERROR")],
)
def test_enflame_failure_is_ignored_regardless_of_label(patrol, labels, kind, result):
    check = {
        "__typename": kind,
        "name": "backend-tests / enflame-tops1929 / test",
        "context": "backend-tests / enflame-tops1929 / test",
        "status": "COMPLETED",
        "conclusion": result,
        "state": result,
    }
    pr = classification_pr([check], labels={"nodes": labels})
    assert patrol.summarize_checks(pr) == ("ok", "MISSING", [])
    other = {**check, "name": "other-test", "context": "other-test"}
    pr = classification_pr([check, other], labels={"nodes": labels})
    assert patrol.summarize_checks(pr)[2] == [f"other-test ({result})"]


@pytest.mark.parametrize(
    "name",
    [
        "backend-tests / enflame-tops1929 / setup",
        "backend-tests / enflame-tops1929 / test-extra",
        "backend-tests / enflame-tops1930 / test",
    ],
)
def test_enflame_failure_exception_matches_exact_name(patrol, name):
    check = {"__typename": "CheckRun", "name": name, "conclusion": "FAILURE"}
    assert patrol.summarize_checks(classification_pr([check]))[0] == "failed"


@pytest.mark.parametrize(
    "case,expected",
    [
        ("initial", "status/needs-review"),
        ("commented", "status/needs-rereview"),
        ("unanswered", "status/changes-requested"),
        ("replied", "status/needs-rereview"),
        ("approved-replied", "status/needs-rereview"),
        ("resolved", "status/needs-rereview"),
        ("updated", "status/needs-rereview"),
        ("reviewer-followup", "status/changes-requested"),
        ("bot-reply", "status/changes-requested"),
        ("partial-reply", "status/changes-requested"),
        ("truncated", "status/changes-requested"),
        ("formal-request", "status/changes-requested"),
        ("formal-replied", "status/needs-rereview"),
        ("formal-resolved", "status/needs-rereview"),
        ("formal-updated", "status/needs-rereview"),
    ],
)
def test_review_followup_classification(patrol, case, expected):
    from datetime import datetime, timezone

    def comment(login, day, kind="User"):
        return {
            "author": {"login": login, "__typename": kind},
            "createdAt": f"2026-12-{day:02}T00:00:00Z",
        }

    pr = classification_pr(
        [
            {
                "__typename": "CheckRun",
                "name": "rule-check-required",
                "conclusion": "SUCCESS",
            }
        ],
        createdAt="2026-01-01T00:00:00Z",
        author={"login": "author"},
    )
    review = {
        "state": "COMMENTED",
        "submittedAt": "2026-12-01T00:00:00Z",
        "author": {"login": "reviewer", "__typename": "User"},
    }
    thread = {"isResolved": False, "comments": {"nodes": [comment("reviewer", 1)]}}
    if case != "initial":
        pr["latestReviews"] = {"nodes": [review]}
    if case not in ("initial", "commented", "formal-request", "formal-updated"):
        pr["reviewThreads"] = {"nodes": [thread]}
    if case == "approved-replied":
        pr.update(reviewDecision="APPROVED", mergeStateStatus="UNSTABLE")
        review["state"] = "APPROVED"
        case = "replied"
    if case in ("replied", "reviewer-followup", "partial-reply", "formal-replied"):
        thread["comments"]["nodes"].append(comment("author", 2))
    if case == "reviewer-followup":
        thread["comments"]["nodes"].append(comment("reviewer", 3))
    if case == "bot-reply":
        thread["comments"]["nodes"].append(comment("author", 2, "Bot"))
    if case in ("resolved", "formal-resolved"):
        thread["isResolved"] = True
    if case in ("updated", "formal-updated"):
        pr["commits"]["nodes"][0]["commit"].update(
            {
                "committedDate": "2026-12-02T00:00:00Z",
                "author": {"user": {"login": "author"}},
            }
        )
    if case == "partial-reply":
        pr["reviewThreads"]["nodes"].append(
            {"isResolved": False, "comments": {"nodes": [comment("reviewer", 1)]}}
        )
    if case == "truncated":
        pr["reviewThreads"]["pageInfo"] = {"hasNextPage": True}
        thread["comments"]["nodes"].append(comment("author", 2))
    if case.startswith("formal-"):
        pr["reviewDecision"] = "CHANGES_REQUESTED"
        review["state"] = "CHANGES_REQUESTED"
    assert patrol.classify_pr(pr, datetime.now(timezone.utc))[0] == expected
    if expected == "status/needs-rereview":
        pr["commits"]["nodes"][0]["commit"]["statusCheckRollup"]["contexts"][
            "nodes"
        ].append({"__typename": "CheckRun", "name": "other", "conclusion": "FAILURE"})
        assert (
            patrol.classify_pr(pr, datetime.now(timezone.utc))[0] == "status/ci-failed"
        )


@pytest.mark.parametrize(
    "fields,rule,body_ok,expected",
    [
        ({}, "SUCCESS", True, "status/approved-unstable"),
        ({"mergeStateStatus": "CLEAN"}, "SUCCESS", True, "status/ready-to-merge"),
        ({"mergeStateStatus": "BEHIND"}, "SUCCESS", True, "status/needs-rereview"),
        ({"mergeable": "UNKNOWN"}, "SUCCESS", True, "status/needs-rereview"),
        ({"mergeable": "CONFLICTING"}, "SUCCESS", True, "status/needs-rebase"),
        (
            {"reviewDecision": "REVIEW_REQUIRED"},
            "SUCCESS",
            True,
            "status/needs-rereview",
        ),
        (
            {"reviewThreads": {"nodes": [{"isResolved": False}]}},
            "SUCCESS",
            True,
            "status/changes-requested",
        ),
        (
            {"reviewThreads": {"pageInfo": {"hasNextPage": True}}},
            "SUCCESS",
            True,
            "status/needs-rereview",
        ),
        ({}, "FAILURE", True, "status/ci-failed"),
        ({}, "SUCCESS", False, "status/needs-info"),
    ],
)
def test_approved_unstable_gates(patrol, monkeypatch, fields, rule, body_ok, expected):
    from datetime import datetime, timezone

    monkeypatch.setattr(patrol, "check_pr_body", lambda *_: (body_ok, []))
    review = {
        "state": "APPROVED",
        "author": {"login": "reviewer", "__typename": "User"},
    }
    pr = classification_pr(
        [{"__typename": "CheckRun", "name": "rule-check-required", "conclusion": rule}],
        reviewDecision="APPROVED",
        mergeStateStatus="UNSTABLE",
        latestReviews={"nodes": [review]},
    )
    pr.update(fields)
    label, reason, _ = patrol.classify_pr(
        pr, datetime(2026, 12, 1, tzinfo=timezone.utc)
    )
    assert label == expected
    if label == "status/approved-unstable":
        card = patrol.build_comment(label, reason, "now")
        assert "Review approved" in card
        assert "Checks tab" in card
        assert "reviewer follow-up" not in card
        assert "Author response" not in card
        assert "edit the PR description" not in card


def test_approved_unstable_replaces_rereview(patrol, monkeypatch):
    request = Mock(return_value={})
    monkeypatch.setattr(patrol, "github_request", request)
    pr = {"number": 12, "labels": {"nodes": [{"name": "status/needs-rereview"}]}}
    label = "status/approved-unstable"
    assert patrol.sync_pr_labels("owner", "repo", pr, label, "token", False)
    assert request.call_args_list[0].args[3] == {"labels": [label]}
    assert request.call_args_list[1].args[1].endswith("status%2Fneeds-rereview")


def test_stale_and_rereview_are_visible_in_dashboard_table(patrol):
    from collections import Counter

    summary = patrol.build_summary_markdown(
        "owner/repo",
        4,
        0,
        Counter(
            {
                "status/needs-rereview": 2,
                "status/stale": 1,
                "status/approved-unstable": 1,
            }
        ),
        [],
        "now",
    )
    assert "| `status/needs-rereview` | 2 |" in summary
    assert "| `status/approved-unstable` | 1 |" in summary
    assert "| `status/stale` | 1 |" in summary
    assert "Stale PRs are excluded from every other status category" in summary


@pytest.mark.parametrize(
    "kind,result",
    [
        ("CheckRun", "FAILURE"),
        ("CheckRun", "ACTION_REQUIRED"),
        ("StatusContext", "ERROR"),
    ],
)
def test_unittest_required_is_fully_ignored(patrol, kind, result):
    check = {
        "__typename": kind,
        "name": "unittest-required",
        "context": "unittest-required",
        "conclusion": result,
        "state": result,
    }
    assert patrol.summarize_checks(classification_pr([check])) == (
        "none",
        "MISSING",
        [],
    )
    other = {**check, "name": "other", "context": "other"}
    assert patrol.summarize_checks(classification_pr([check, other]))[2] == [
        f"other ({result})"
    ]


@pytest.mark.parametrize("conclusion", ["CANCELLED", "STARTUP_FAILURE"])
def test_ci_infra_conclusions_are_classified_for_maintainer_triage(patrol, conclusion):
    from datetime import datetime, timezone

    check = {
        "__typename": "CheckRun",
        "name": "backend-tests / nvidia / test",
        "status": "COMPLETED",
        "conclusion": conclusion,
    }
    pr = classification_pr([check])
    label, _, failures = patrol.classify_pr(pr, datetime.now(timezone.utc))
    assert label == "status/ci-infra"
    assert failures == [f"backend-tests / nvidia / test ({conclusion})"]
    assert patrol.summarize_checks(pr) == ("failed", "MISSING", failures)


@pytest.mark.parametrize("conclusion", ["TIMED_OUT", "ACTION_REQUIRED"])
def test_timeout_and_approval_are_not_ci_infra(patrol, conclusion):
    from datetime import datetime, timezone

    check = {
        "__typename": "CheckRun",
        "name": "backend-tests / nvidia / test",
        "status": "COMPLETED",
        "conclusion": conclusion,
    }
    label, _, failures = patrol.classify_pr(
        classification_pr([check]), datetime.now(timezone.utc)
    )
    assert label == "status/ci-failed"
    assert failures == [f"backend-tests / nvidia / test ({conclusion})"]


def test_only_pr_author_can_request_ci_infra(patrol):
    comments = [
        {"user": {"login": "reviewer"}, "body": "@github-actions ci-infra"},
        {"user": {"login": "author"}, "body": "unrelated"},
    ]
    assert not patrol.author_requested_ci_infra(comments, "author")
    comments.append(
        {"user": {"login": "author"}, "body": "@GitHub-Actions   CI-INFRA please"}
    )
    assert patrol.author_requested_ci_infra(comments, "author")


def lifecycle_comment(
    patrol,
    activity,
    started,
    stage="stale",
    label="status/needs-info",
    login="github-actions[bot]",
):
    import json

    return {
        "user": {"login": login},
        "created_at": started.isoformat(),
        "body": patrol.LIFECYCLE_MARKER
        + json.dumps({"activity": activity.isoformat(), "label": label, "stage": stage})
        + " -->",
    }


@pytest.mark.parametrize(
    "label",
    [
        "status/draft",
        "status/needs-cla",
        "status/needs-rebase",
        "status/changes-requested",
        "status/ci-failed",
        "status/needs-info",
        "status/needs-review",
        "status/needs-rereview",
        "status/approved-unstable",
        "status/ready-to-merge",
        "status/no-ci-results",
        "status/first-time-contributor",
    ],
)
@pytest.mark.parametrize("days", [59, 60, 200])
def test_lifecycle_first_notice_never_closes_old_prs(patrol, monkeypatch, label, days):
    from datetime import datetime, timedelta, timezone

    now = datetime(2027, 1, 1, tzinfo=timezone.utc)
    activity = now - timedelta(days=days)
    monkeypatch.setattr(patrol, "api_pages", Mock(return_value=iter([])))
    request = Mock()
    monkeypatch.setattr(patrol, "github_request", request)
    result, _, closed = patrol.apply_inactivity_lifecycle(
        "o", "r", {"number": 1}, label, "reason", activity, now, "token", False
    )
    assert not closed
    assert result == (
        "status/stale" if label in patrol.REVIEW_STATUSES and days >= 60 else label
    )
    expected_notice = (
        label in patrol.PROBLEM_STATUSES
        or label in patrol.REVIEW_STATUSES
        and days >= 60
    )
    assert request.call_count == int(expected_notice)
    if expected_notice:
        assert request.call_args.args[0] == "POST"


@pytest.mark.parametrize("days,stale", [(29, False), (30, True), (90, True)])
@pytest.mark.parametrize(
    "label", ["status/draft", "status/needs-info", "status/ci-failed"]
)
def test_problem_notice_transitions_only_after_30_days(
    patrol, monkeypatch, days, stale, label
):
    from datetime import datetime, timedelta, timezone

    now = datetime(2027, 1, 1, tzinfo=timezone.utc)
    started = now - timedelta(days=days)
    activity = started - timedelta(days=1)
    notice = lifecycle_comment(patrol, activity, started, "reminder", label)
    monkeypatch.setattr(patrol, "api_pages", Mock(return_value=iter([notice])))
    request = Mock()
    monkeypatch.setattr(patrol, "github_request", request)
    result, _, closed = patrol.apply_inactivity_lifecycle(
        "o", "r", {"number": 1}, label, "reason", activity, now, "token", False
    )
    assert not closed
    assert result == ("status/stale" if stale else label)
    assert request.call_count == int(stale)


@pytest.mark.parametrize("change", ["none", "human", "head", "closed"])
@pytest.mark.parametrize("days", [29, 30])
@pytest.mark.parametrize("dry_run", [True, False])
def test_stale_closure_rechecks_activity_and_head(
    patrol, monkeypatch, change, days, dry_run
):
    from datetime import datetime, timedelta, timezone

    now = datetime(2027, 1, 1, tzinfo=timezone.utc)
    started = now - timedelta(days=days)
    activity = started - timedelta(days=60)
    notice = lifecycle_comment(patrol, activity, started)
    monkeypatch.setattr(patrol, "api_pages", Mock(return_value=iter([notice])))
    fresh = {
        "state": "CLOSED" if change == "closed" else "OPEN",
        "headRefOid": "new" if change == "head" else "sha",
    }
    query = Mock(return_value={"repository": {"pullRequest": fresh}})
    monkeypatch.setattr(patrol, "graphql_query", query)
    monkeypatch.setattr(
        patrol,
        "fetch_last_human_activity",
        Mock(return_value=now if change == "human" else activity),
    )
    request = Mock()
    monkeypatch.setattr(patrol, "github_request", request)
    _, _, closed = patrol.apply_inactivity_lifecycle(
        "o",
        "r",
        {"number": 1, "headRefOid": "sha"},
        "status/needs-info",
        "r",
        activity,
        now,
        "t",
        dry_run,
    )
    should_close = days == 30 and change == "none" and not dry_run
    assert closed == should_close
    assert request.call_count == int(should_close)
    if should_close:
        assert request.call_args.args == (
            "PATCH",
            "https://api.github.com/repos/o/r/pulls/1",
            "t",
            {"state": "closed"},
        )


@pytest.mark.parametrize(
    "invalid", ["human-author", "old-activity", "malformed", "changed-category"]
)
def test_invalid_or_outdated_reminders_restart_clock(patrol, monkeypatch, invalid):
    from datetime import datetime, timedelta, timezone

    now = datetime(2027, 1, 1, tzinfo=timezone.utc)
    activity = now - timedelta(days=90)
    notice = lifecycle_comment(patrol, activity, now - timedelta(days=40), "reminder")
    if invalid == "human-author":
        notice["user"]["login"] = "contributor"
    elif invalid == "old-activity":
        activity += timedelta(days=80)
    elif invalid == "changed-category":
        notice = lifecycle_comment(
            patrol, activity, now - timedelta(days=40), "reminder", "status/draft"
        )
    else:
        notice["body"] = patrol.LIFECYCLE_MARKER + "invalid -->"
    monkeypatch.setattr(patrol, "api_pages", Mock(return_value=iter([notice])))
    request = Mock()
    monkeypatch.setattr(patrol, "github_request", request)
    result, _, closed = patrol.apply_inactivity_lifecycle(
        "o", "r", {"number": 1}, "status/needs-info", "r", activity, now, "t", False
    )
    assert result == "status/needs-info" and not closed
    assert request.call_args.args[0] == "POST"


def test_recent_human_activity_cancels_stale_warning(patrol, monkeypatch):
    from datetime import datetime, timedelta, timezone

    now = datetime(2027, 1, 1, tzinfo=timezone.utc)
    activity = now - timedelta(days=1)
    notice = lifecycle_comment(
        patrol, activity - timedelta(days=90), now - timedelta(days=40)
    )
    monkeypatch.setattr(patrol, "api_pages", Mock(return_value=iter([notice])))
    request = Mock()
    monkeypatch.setattr(patrol, "github_request", request)
    result = patrol.apply_inactivity_lifecycle(
        "o", "r", {"number": 1}, "status/needs-review", "r", activity, now, "t", False
    )
    assert result == ("status/needs-review", "r", False)
    request.assert_not_called()


def test_complete_comment_connection_avoids_extra_rest_calls(patrol, monkeypatch):
    from datetime import datetime, timedelta, timezone

    now = datetime(2027, 1, 1, tzinfo=timezone.utc)
    activity = now - timedelta(days=90)
    notice = lifecycle_comment(patrol, activity, now - timedelta(days=10))
    pr = {
        "number": 1,
        "comments": {
            "pageInfo": {"hasPreviousPage": False},
            "nodes": [
                {
                    "body": notice["body"],
                    "createdAt": notice["created_at"],
                    "author": {"login": "github-actions"},
                }
            ],
        },
    }
    pages = Mock()
    monkeypatch.setattr(patrol, "api_pages", pages)
    request = Mock()
    monkeypatch.setattr(patrol, "github_request", request)
    result = patrol.apply_inactivity_lifecycle(
        "o", "r", pr, "status/needs-info", "r", activity, now, "t", False
    )
    assert result[0] == "status/stale" and not result[2]
    pages.assert_not_called()
    request.assert_not_called()


def test_main_excludes_closed_prs_from_dashboard_and_skips_other_writes(
    patrol, monkeypatch
):
    from datetime import datetime, timezone

    monkeypatch.setenv("GITHUB_TOKEN", "token")
    monkeypatch.setattr(
        "sys.argv",
        ["patrol", "--repo", "o/r", "--inactivity", "--comment", "--approve-ci"],
    )
    monkeypatch.setattr(patrol, "ensure_labels", Mock())
    monkeypatch.setattr(patrol, "fetch_open_prs", Mock(return_value=[{"number": 1}]))
    monkeypatch.setattr(
        patrol,
        "fetch_last_human_activity",
        Mock(return_value=datetime.now(timezone.utc)),
    )
    monkeypatch.setattr(
        patrol, "classify_pr", Mock(return_value=("status/needs-review", "r", []))
    )
    monkeypatch.setattr(
        patrol,
        "apply_inactivity_lifecycle",
        Mock(return_value=("status/stale", "closed", True)),
    )
    writes = [Mock() for _ in range(3)]
    for name, mock in zip(
        ("sync_pr_labels", "upsert_status_comment", "approve_pending_ci"), writes
    ):
        monkeypatch.setattr(patrol, name, mock)
    summary = Mock()
    monkeypatch.setattr(patrol, "write_step_summary", summary)
    monkeypatch.setattr(patrol, "send_feishu_summary", Mock())
    assert patrol.main() == 0
    assert "**Total open PRs**: **0**" in summary.call_args.args[0]
    for mock in writes:
        mock.assert_not_called()


def test_workflow_enables_inactivity_with_dry_run_support():
    workflow = (ROOT / ".github/workflows/pr-patrol.yaml").read_text()
    assert "--inactivity" in workflow
    assert "--dry-run" in workflow
