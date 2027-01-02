import logging

import torch
import triton
import triton.language as tl
from triton.language.random import philox_impl

from flag_gems.utils import libentry
from flag_gems.utils.random_utils import (
    philox_backend_seed_offset,
    uint_to_uniform_float,
)

from .cumsum import normed_cumsum

logger = logging.getLogger(__name__)


@libentry()
@triton.jit(
    do_not_specialize=["K", "N", "seed_low", "seed_high", "offset_low", "offset_high"]
)
def multinomial_with_replacement(
    cdf_ptr,
    out_ptr,
    K,
    N,
    seed_low: tl.uint32,
    seed_high: tl.uint32,
    offset_low: tl.uint32,
    offset_high: tl.uint32,
    SEARCH_STEPS: tl.constexpr,
    NBLOCK: tl.constexpr = 128,
):
    # The computation is arranged in a 2d grid of blocks, each producing
    # a batch of samples for a particular distribution.
    #            <------------------- grid.x --------------------->
    #           |   dist0.batch0 | dist0.batch1 | dist0.batch2 ...
    #   grid.y  |   dist1.batch0 | dist1.batch1 | dist1.batch2 ...
    #           |   dist2.batch0 | dist2.batch1 | dist2.batch2 ...
    y_off = tl.program_id(1) * N
    n = tl.program_id(0) * NBLOCK + tl.arange(0, NBLOCK)
    seed_low, seed_high = seed_low.to(tl.uint32), seed_high.to(tl.uint32)
    offset_low, offset_high = offset_low.to(tl.uint32), offset_high.to(tl.uint32)
    # Pass full seed/offset words explicitly: the SDK narrows scalar i64
    # device parameters. Keep the original uniform helper's modulo counter
    # arithmetic, including its absence of carry into the high offset word.
    counter = tl.add(offset_low, (y_off + n).to(tl.uint32), sanitize_overflow=False)
    zero = counter * 0
    bits, _, _, _ = philox_impl(counter, offset_high, zero, zero, seed_low, seed_high)
    rv = uint_to_uniform_float(bits)

    # Do a binary search for each random number on the cumulative probabilities.
    # Each random number always selects the leftmost index of the data greater
    # than or equal to itself. However, this is likely to give a wrong result
    # in case the first probability is zero which is not expected to selected.
    # This error happens when the tossed random number is also zero. To avoid
    # this mistake, we simply perturb random variable with a small number.
    rv += 0.0001
    rv = tl.where(rv > 0.9999, 0.9999, rv)

    cdf_ptr += tl.program_id(1) * K
    start = tl.zeros((NBLOCK,), dtype=tl.int32)
    end = tl.zeros((NBLOCK,), dtype=tl.int32) + K - 1
    # Exact integer loop bound avoids an unsupported scalar SDK log2.
    for _ in range(SEARCH_STEPS):
        mid = start + (end - start) // 2
        x = tl.load(cdf_ptr + mid, mask=n < N)
        start = tl.where(x < rv, mid + 1, start)
        end = tl.where(x < rv, end, mid)

    # Returns the last index in case of an overflow
    start = tl.where(start >= K, K - 1, start)

    tl.store(out_ptr + y_off + n, start, mask=n < N)


def multinomial(prob, n_samples, with_replacement=False, *, gen=None):
    logger.debug("GEMS_EVAS MULTINOMIAL")
    assert prob.dtype in (torch.float16, torch.float32, torch.bfloat16, torch.float64)
    assert 0 < prob.dim() <= 2, "prob_dist must be 1 or 2 dim"
    n_categories = prob.size(-1)
    assert n_categories <= (1 << 24), "number of categories cannot exceed 2^24"
    assert (
        with_replacement or n_samples <= n_categories
    ), "cannot sample n_samples > prob.size(-1) samples without replacement."

    # Sampling without replacement
    if (not with_replacement) or n_samples == 1:
        # In case of with_replacement, sampling is approximated by selecing
        # the top k indices over sorted probabilities with an exponential pertubation
        # s = argmax( p / q ) where q ~ Exp(1)
        q = torch.empty_like(prob).exponential_(1.0)
        s = torch.div(prob, q, out=q)  # allow-torch-compute: dispatched via FlagGems
        if n_samples == 1:
            idx = torch.argmax(  # allow-torch-compute: dispatched via FlagGems
                s, dim=-1, keepdim=True
            )
            return idx.to(torch.int64)
        else:
            vals, indices = torch.topk(  # allow-torch-compute: dispatched via FlagGems
                s, n_samples, dim=-1
            )
            return indices.to(torch.int64)

    cum_prob = normed_cumsum(prob, dim=-1)

    if cum_prob.dim() == 1:
        n_dist = 1
        out = torch.empty((n_samples,), device=prob.device, dtype=torch.int32)
    else:
        n_dist = cum_prob.size(0)
        out = torch.empty((n_dist, n_samples), device=prob.device, dtype=torch.int32)
    # The CTA level parallelism is framed in a 2d grid of blocks with grid.y
    # indexing into distributions and grid.x output sample batches
    increment = n_dist * n_samples
    philox_seed, philox_offset = philox_backend_seed_offset(increment, generator=gen)
    grid = lambda META: (triton.cdiv(n_samples, META["NBLOCK"]), n_dist)
    multinomial_with_replacement[grid](
        cum_prob,
        out,
        n_categories,
        n_samples,
        philox_seed & 0xFFFFFFFF,
        (philox_seed >> 32) & 0xFFFFFFFF,
        philox_offset & 0xFFFFFFFF,
        (philox_offset >> 32) & 0xFFFFFFFF,
        SEARCH_STEPS=n_categories.bit_length(),
        num_warps=1,
        num_stages=1,
    )
    return out.to(torch.int64)
