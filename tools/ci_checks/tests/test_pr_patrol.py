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
