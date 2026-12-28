# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""GCU400 public in-place foreach copy through the shared checked executor."""

import logging

logger = logging.getLogger(__name__)


def _foreach_copy_(self, src, non_blocking=False):
    logger.debug("GEMS_ENFLAME_GCU400 _FOREACH_COPY_")
    from flag_gems.ops._foreach_binary import foreach_copy_

    return foreach_copy_(self, src, non_blocking=non_blocking)
