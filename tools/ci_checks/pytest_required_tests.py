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

"""Fail CI when any changed operator has no selected accuracy tests.

Loaded explicitly by tools/test-op.sh; ordinary pytest runs are unaffected.
"""

import pytest


def pytest_addoption(parser):
    parser.addoption("--require-op-marker", action="append", default=[])


def pytest_collection_finish(session):
    if session.testsfailed:
        # Preserve collection errors instead of masking them as missing tests.
        return
    required = session.config.getoption("--require-op-marker")
    counts = {
        marker: sum(
            item.get_closest_marker(marker) is not None for item in session.items
        )
        for marker in required
    }
    reporter = session.config.pluginmanager.get_plugin("terminalreporter")
    if reporter:
        for marker, count in counts.items():
            reporter.write_line(f"Required operator {marker}: {count} selected tests")
    missing = [marker for marker, count in counts.items() if count == 0]
    if missing:
        raise pytest.UsageError(
            "Changed operators have zero selected accuracy tests: " + ", ".join(missing)
        )
