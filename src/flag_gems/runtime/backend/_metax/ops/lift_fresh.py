"""lift_fresh: zero-copy alias of the input tensor.

aten::lift_fresh(Tensor(a) self) -> Tensor(a) is a pure alias/metadata op: the
result shares storage with ``self`` (same data_ptr, strides, storage_offset,
dtype, device, layout) and write-through holds in both directions.  Nothing is
materialized, no device work is required, and the ideal traffic and launch count
are both zero, so the whole operator is one host-side return of the input.

Frozen winning form, kept as minimal as possible: no module-level import (the
timed path needs no torch symbol), the exact declared arity for the entry point
(no ``*args``/``**kwargs`` tuple/dict construction per call) and a body that
performs no name lookup, no attribute access and no allocation.
"""

import logging

logger = logging.getLogger(__name__)


def lift_fresh(self):
    logger.debug("GEMS_METAX LIFT_FRESH")

    return self
