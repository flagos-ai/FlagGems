"""Experimental direct-FP32 H128 inverse, production selection unchanged."""

import triton
import triton.language as tl


@triton.jit
def _reduce_inverse_fp32(
    PO,
    PM,
    PL,
    O,
    CU_Q,
    SIGN,
    s_o0,
    s_o1,
    S: tl.constexpr,
    inv_sqrt_d: tl.constexpr,
    SP: tl.constexpr,
    HEADS: tl.constexpr = 4,
):
    seq = tl.program_id(0)
    head = tl.program_id(1) * HEADS + tl.arange(0, HEADS)
    row = tl.load(CU_Q + seq)
    if tl.load(CU_Q + seq + 1) - row != 1:
        return
    si = tl.arange(0, SP)
    d = tl.arange(0, 128)
    base = seq * S * 16
    m = tl.load(
        PM + base + si[:, None] * 16 + head[None, :],
        mask=(si < S)[:, None],
        other=float("-inf"),
    )
    l = tl.load(  # noqa: E741
        PL + base + si[:, None] * 16 + head[None, :], mask=(si < S)[:, None], other=0.0
    )
    mx = tl.max(m, 0)
    mx = tl.where(mx > float("-inf"), mx, 0.0)
    denom = tl.sum(tl.exp2(m - mx[None, :]) * l, 0)
    denom = tl.where(denom > 0.0, denom, 1.0)
    acc = tl.zeros((HEADS, 128), tl.float32)
    for s in range(S):
        weight = tl.exp2(tl.load(PM + base + s * 16 + head) - mx)
        acc += (
            tl.load(PO + (base + s * 16 + head)[:, None] * 128 + d[None, :])
            * weight[:, None]
        )
    x = acc / denom[:, None]
    # FP32 butterfly no longer needs the BF16 hi/residual approximation used by MMA.
    for stage in tl.static_range(7):
        bit = 1 << stage
        idx = tl.broadcast_to((d ^ bit)[None, :], (HEADS, 128))
        partner = tl.gather(x, idx, axis=1)
        x = tl.where((d[None, :] & bit) == 0, x + partner, partner - x)
    y = x * inv_sqrt_d * tl.load(SIGN + d)[None, :]
    tl.store(
        O + row.to(tl.int64) * s_o0 + head[:, None] * s_o1 + d[None, :],
        y.to(O.dtype.element_ty),
    )
