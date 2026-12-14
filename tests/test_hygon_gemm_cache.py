import pytest
import torch
from triton.runtime import errors

import flag_gems


@pytest.mark.skipif(flag_gems.vendor_name != "hygon", reason="Hygon GEMM dispatch")
@pytest.mark.parametrize(
    "exception,winner_survives",
    [
        (torch.OutOfMemoryError("transient allocation failure"), True),
        (errors.OutOfResources(65536, 32768, "shared memory"), False),
    ],
)
def test_cached_gemm_launch_handles_candidate_failure(exception, winner_survives):
    from flag_gems.runtime.backend._hygon.ops.gemm_utils import (
        GemmChoice,
        GemmChoiceCache,
    )

    cache = GemmChoiceCache()
    key = ("gemm",)
    choice = GemmChoice(index=1)
    cache.remember(key, choice)

    def unavailable():
        raise exception

    assert not cache.launch_candidate(key, choice, unavailable)
    if winner_survives:
        assert cache.get(key) is choice
        assert cache.launch_candidate(key, choice, lambda: None)
    else:
        assert cache.get(key).index == 0
