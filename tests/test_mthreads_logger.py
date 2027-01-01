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

import inspect

import pytest

import flag_gems
from flag_gems.logging_utils import setup_flaggems_logging, teardown_flaggems_logging

pytestmark = pytest.mark.skipif(
    getattr(flag_gems, "vendor_name", None) != "mthreads",
    reason="MUSA backend logger hierarchy",
)


@pytest.mark.parametrize("op_name", ["linear", "mm", "max", "zeros", "zero_", "copy_"])
def test_mthreads_specialized_logger_is_under_flag_gems(op_name):
    """MUSA backend modules are imported under ``_mthreads.ops.*`` short names.

    Their loggers must still be children of ``flag_gems``; otherwise
    ``setup_flaggems_logging`` cannot capture runtime evidence in
    ``FLAGGEMS_ENABLE_OPLIST_PATH``.
    """
    fn = getattr(flag_gems, op_name)
    logger = inspect.unwrap(fn).__globals__.get("logger")
    assert logger is not None
    assert logger.name.startswith("flag_gems.runtime.backend._mthreads.ops.")


def test_mthreads_evidence_loggers_write_to_oplist_file(tmp_path):
    """The oplist file handler must capture records from the repaired loggers."""
    log_path = tmp_path / "oplist.txt"
    op_names = ["linear", "mm", "max", "zeros", "zero_", "copy_"]

    setup_flaggems_logging(path=log_path, record=True)
    try:
        for op_name in op_names:
            logger = inspect.unwrap(getattr(flag_gems, op_name)).__globals__["logger"]
            logger.debug("GEMS_MTHREADS TEST_%s", op_name.upper())
    finally:
        teardown_flaggems_logging()

    text = log_path.read_text(encoding="utf-8")
    for op_name in op_names:
        logger = inspect.unwrap(getattr(flag_gems, op_name)).__globals__["logger"]
        assert logger.name in text
        assert f"GEMS_MTHREADS TEST_{op_name.upper()}" in text
