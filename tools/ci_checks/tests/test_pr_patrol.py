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
        ({}, "status/stale"),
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
    assert label == ("status/stale" if state == "SUCCESS" else "status/needs-cla")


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
