"""Triton implementation of aten::replication_pad2d.out.

Pure index-remap copy: out[n,c,oh,ow] = in[n,c, clamp(oh-pad_t), clamp(ow-pad_l)].
No arithmetic, so the whole operator is a bit-exact load/store stream.

Timed workloads are measured per call (dispatch included), so the launch path is
kept as small as possible: every geometry scalar is a ``tl.constexpr`` and the
cached launch plan is called with the two tensors plus that constant tuple, which
leaves no per-call tiling arithmetic, no kwargs dict and no runtime scalars.

Two device kernels cover the contiguous case:
  * ``_rp2d_flat_kernel`` blocks the flat contiguous output, so no lane is idle
    (a power-of-two row tile wastes up to half its lanes for odd row widths);
  * ``_rp2d_rows_kernel`` keeps a fully affine row/column tile for un-padded
    widths, where both sides stay vectorisable.
A generic strided kernel handles non-contiguous tensors and >2^31 elements.
"""

import logging

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)


@triton.jit
def _rp2d_flat_kernel(
    in_ptr,
    out_ptr,
    NC: tl.constexpr,
    H: tl.constexpr,
    W: tl.constexpr,
    pad_l: tl.constexpr,
    pad_t: tl.constexpr,
    H_out: tl.constexpr,
    W_out: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    off = pid * BLOCK + tl.arange(0, BLOCK)
    mask = off < NC * (H_out * W_out)

    # One divide per axis; the remainders come from multiply-subtract, which
    # saves the extra multiply-high of a second '%' on the same value.
    q = off // W_out
    ow = off - q * W_out
    nc = q // H_out
    oh = q - nc * H_out

    ih = tl.minimum(tl.maximum(oh - pad_t, 0), H - 1)
    iw = ow - pad_l
    iw = tl.minimum(tl.maximum(iw, 0), W - 1)

    src = (nc * H + ih) * W + iw
    val = tl.load(in_ptr + src, mask=mask)
    tl.store(out_ptr + off, val, mask=mask)


@triton.jit
def _rp2d_rows_kernel(
    in_ptr,
    out_ptr,
    H: tl.constexpr,
    W: tl.constexpr,
    H_out: tl.constexpr,
    W_out: tl.constexpr,
    pad_l: tl.constexpr,
    pad_t: tl.constexpr,
    in_nc_stride: tl.constexpr,
    out_nc_stride: tl.constexpr,
    total_rows: tl.constexpr,
    N_CB: tl.constexpr,
    ROWS: tl.constexpr,
    BW: tl.constexpr,
):
    pid = tl.program_id(0)
    row_blk = pid // N_CB
    cb = pid - row_blk * N_CB

    rows = row_blk * ROWS + tl.arange(0, ROWS)
    rmask = rows < total_rows

    nc = rows // H_out
    oh = rows - nc * H_out
    ih = oh - pad_t
    ih = tl.minimum(tl.maximum(ih, 0), H - 1)

    in_base = nc * in_nc_stride + ih * W
    out_base = nc * out_nc_stride + oh * W_out

    ow = cb * BW + tl.arange(0, BW)
    cmask = ow < W_out
    iw = ow - pad_l
    interior = (iw >= 0) & (iw < W)

    mask = rmask[:, None] & cmask[None, :]
    imask = mask & interior[None, :]

    val = tl.load(in_ptr + in_base[:, None] + iw[None, :], mask=imask, other=0)
    first = tl.load(in_ptr + in_base, mask=rmask, other=0)
    last = tl.load(in_ptr + in_base + (W - 1), mask=rmask, other=0)
    edge = tl.where(iw[None, :] < 0, first[:, None], last[:, None])
    val = tl.where(interior[None, :], val, edge)

    tl.store(out_ptr + out_base[:, None] + ow[None, :], val, mask=mask)


@triton.jit
def _rp2d_generic_kernel(
    in_ptr,
    out_ptr,
    C,
    H,
    W,
    H_out,
    W_out,
    pad_l,
    pad_t,
    in_sn,
    in_sc,
    in_sh,
    in_sw,
    out_sn,
    out_sc,
    out_sh,
    out_sw,
    total,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    o = pid * BLOCK + tl.arange(0, BLOCK)
    o64 = o.to(tl.int64)
    mask = o64 < total

    ow = o64 % W_out
    t = o64 // W_out
    oh = t % H_out
    nc = t // H_out
    n = nc // C
    c = nc - n * C

    ih = oh - pad_t
    ih = tl.minimum(tl.maximum(ih, 0), H - 1)
    iw = ow - pad_l
    iw = tl.minimum(tl.maximum(iw, 0), W - 1)

    src = n * in_sn + c * in_sc + ih * in_sh + iw * in_sw
    dst = n * out_sn + c * out_sc + oh * out_sh + ow * out_sw
    val = tl.load(in_ptr + src, mask=mask)
    tl.store(out_ptr + dst, val, mask=mask)


def _normalize_padding(padding):
    if isinstance(padding, torch.Tensor):
        padding = padding.tolist()
    vals = [int(p) for p in padding]
    if len(vals) != 4:
        raise ValueError(
            "padding must be a sequence of 4 integers: "
            "(pad_left, pad_right, pad_top, pad_bottom)"
        )
    return vals


def _pick_tile(W_out, H_out):
    bw = 16
    while bw < W_out and bw < 256:
        bw *= 2
    rows = 1
    while rows < 16 and rows * bw < 1024 and rows < H_out:
        rows *= 2
    return bw, rows


def _pick_block(total):
    block = 256
    while block < 4096 and block * 240 < total:
        block *= 2
    return block


# geometry -> (kernel, grid, constant arg tuple, num_warps)
_PLAN = {}


def _build_plan(H, W, H_out, W_out, nimg, pad_l, pad_r, pad_t):
    total = nimg * H_out * W_out
    if pad_l or pad_r:
        block = _pick_block(total)
        grid = ((total + block - 1) // block,)
        consts = (nimg, H, W, pad_l, pad_t, H_out, W_out, block)
        return (_rp2d_flat_kernel, grid, consts, max(1, min(8, block // 256)))
    bw, rows = _pick_tile(W_out, H_out)
    n_cb = (W_out + bw - 1) // bw
    rows_total = nimg * H_out
    grid = (((rows_total + rows - 1) // rows) * n_cb,)
    consts = (
        H,
        W,
        H_out,
        W_out,
        pad_l,
        pad_t,
        H * W,
        H_out * W_out,
        rows_total,
        n_cb,
        rows,
        bw,
    )
    return (_rp2d_rows_kernel, grid, consts, max(1, min(8, (rows * bw) // 256)))


def replication_pad2d_out(self, padding, out=None, **kwargs):
    logger.debug("GEMS_MTHREADS REPLICATION_PAD2D_OUT")
    if out is None:
        out = kwargs.get("out", None)
    inp = self
    pad_l, pad_r, pad_t, pad_b = _normalize_padding(padding)

    shape = inp.shape
    ndim = len(shape)
    if ndim == 4:
        nimg = shape[0] * shape[1]
        H = shape[2]
        W = shape[3]
    elif ndim == 3:
        nimg = shape[0]
        H = shape[1]
        W = shape[2]
    else:
        raise ValueError(
            "replication_pad2d expects a 3D (C, H, W) or 4D (N, C, H, W) input"
        )

    H_out = H + pad_t + pad_b
    W_out = W + pad_l + pad_r
    if H_out <= 0 or W_out <= 0:
        raise ValueError("replication_pad2d output size must be positive")

    expected = (*shape[:-2], H_out, W_out)
    if out is None:
        out = torch.empty(expected, dtype=inp.dtype, device=inp.device)
    else:
        if out.dtype != inp.dtype:
            raise RuntimeError(
                "Expected out tensor to have dtype %s, but got %s instead"
                % (inp.dtype, out.dtype)
            )
        if out.device != inp.device:
            raise RuntimeError(
                "Expected out tensor to be on device %s, but got %s instead"
                % (inp.device, out.device)
            )
        if tuple(out.shape) != expected:
            # ATen's structured kernels resize a mismatched out buffer in place
            # (resize_output) and keep the caller's tensor object.
            out.resize_(expected)

    if out.numel() == 0:
        return out

    if inp.is_contiguous() and out.is_contiguous() and out.numel() < 2**31:
        key = (shape, pad_l, pad_r, pad_t, pad_b)
        plan = _PLAN.get(key)
        if plan is None:
            plan = _build_plan(H, W, H_out, W_out, nimg, pad_l, pad_r, pad_t)
            _PLAN[key] = plan
        kernel, grid, consts, warps = plan
        kernel[grid](inp, out, *consts, num_warps=warps)
        return out

    return _run_generic(inp, out, ndim, H, W, H_out, W_out, pad_l, pad_t)


def _run_generic(inp, out, ndim, H, W, H_out, W_out, pad_l, pad_t):
    if ndim == 4:
        C = inp.shape[1]
        in_sn, in_sc, in_sh, in_sw = inp.stride()
        out_sn, out_sc, out_sh, out_sw = out.stride()
    else:
        C = inp.shape[0]
        in_sc, in_sh, in_sw = inp.stride()
        out_sc, out_sh, out_sw = out.stride()
        in_sn = out_sn = 0
    total = out.numel()
    grid = ((total + 1023) // 1024,)
    _rp2d_generic_kernel[grid](
        inp,
        out,
        C,
        H,
        W,
        H_out,
        W_out,
        pad_l,
        pad_t,
        in_sn,
        in_sc,
        in_sh,
        in_sw,
        out_sn,
        out_sc,
        out_sh,
        out_sw,
        total,
        BLOCK=1024,
        num_warps=4,
    )
    return out
