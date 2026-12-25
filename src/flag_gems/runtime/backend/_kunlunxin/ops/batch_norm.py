import logging

import torch
import triton
import triton.language as tl
from torch import Tensor
from triton.runtime import driver

from flag_gems import runtime
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry, tl_extra_shim

from ._batch_norm_no_update import _batch_norm_no_update

logger = logging.getLogger(__name__)
rsqrt = tl_extra_shim.rsqrt

# ---------------------------------------------------------------------------
# tle.raw hand-written XTDK (xpu3) batch_norm_backward payload.
#
# A single-launch cluster kernel (grid = min(feat, 12)) that folds the whole BN
# backward (term1/term2 reduction + weight_grad/bias_grad + input_grad) into one
# device launch, removing the 2-3 serial Triton launches the fused/3-stage paths
# pay on tiny training shapes (feat<=16, small count) where those paths are
# launch/wave bound.  Optional import: any failure leaves _HAS_BN_RAW False and
# the existing Triton kernels run unchanged.
_HAS_BN_RAW = False
_BN_RAW_KERNELS = {}
try:
    import os as _os

    import triton.experimental.tle as _tle

    # Precompiled device object: stub names must equal the entry symbols in the .o
    # and the signatures must match the C++ ABI.
    _BN_RAW_DIR = _os.path.dirname(_os.path.abspath(__file__))
    _BN_RAW_OBJ = _os.path.join(
        _os.path.dirname(_BN_RAW_DIR), "payload", "obj", "batch_norm_backward_raw.o"
    )

    @_tle.raw.dialect("xpu3", object=_BN_RAW_OBJ, arch=3)
    def bn_bwd_f32(
        grad,
        inp,
        mean_f32,
        invstd_f32,
        weight,
        dx,
        dw,
        db,
        batch,
        feat,
        spatial,
        count,
        has_weight,
        need_ig,
        need_wg,
        need_bg,
    ): ...

    @_tle.raw.dialect("xpu3", object=_BN_RAW_OBJ, arch=3)
    def bn_bwd_f16(
        grad,
        inp,
        mean_f32,
        invstd_f32,
        weight,
        dx,
        dw,
        db,
        batch,
        feat,
        spatial,
        count,
        has_weight,
        need_ig,
        need_wg,
        need_bg,
    ): ...

    @_tle.raw.dialect("xpu3", object=_BN_RAW_OBJ, arch=3)
    def bn_bwd_bf16(
        grad,
        inp,
        mean_f32,
        invstd_f32,
        weight,
        dx,
        dw,
        db,
        batch,
        feat,
        spatial,
        count,
        has_weight,
        need_ig,
        need_wg,
        need_bg,
    ): ...

    _BN_RAW_DNS = [
        "batch",
        "feat",
        "spatial",
        "count",
        "has_weight",
        "need_ig",
        "need_wg",
        "need_bg",
    ]
    # Flat replay binds one CompiledKernel and replays it on freshly-allocated
    # pointers whose alignment class varies call to call. Without this the bound
    # kernel would emit aligned loads for pointers it was never compiled for
    # (misfire) or force a recompile per alignment class -- either defeats the
    # flat fast path. Nothing in the payload reads pointer alignment.
    _BN_RAW_DNA = ["Grad", "Inp", "Mean", "Invstd", "Weight", "Dx", "Dw", "Db"]

    @triton.jit(
        do_not_specialize=_BN_RAW_DNS, do_not_specialize_on_alignment=_BN_RAW_DNA
    )
    def _bn_bwd_raw_kernel_f32(
        Grad,
        Inp,
        Mean,
        Invstd,
        Weight,
        Dx,
        Dw,
        Db,
        batch,
        feat,
        spatial,
        count,
        has_weight,
        need_ig,
        need_wg,
        need_bg,
    ):
        _tle.raw.call(
            bn_bwd_f32,
            (
                Grad,
                Inp,
                Mean,
                Invstd,
                Weight,
                Dx,
                Dw,
                Db,
                batch,
                feat,
                spatial,
                count,
                has_weight,
                need_ig,
                need_wg,
                need_bg,
            ),
        )

    @triton.jit(
        do_not_specialize=_BN_RAW_DNS, do_not_specialize_on_alignment=_BN_RAW_DNA
    )
    def _bn_bwd_raw_kernel_f16(
        Grad,
        Inp,
        Mean,
        Invstd,
        Weight,
        Dx,
        Dw,
        Db,
        batch,
        feat,
        spatial,
        count,
        has_weight,
        need_ig,
        need_wg,
        need_bg,
    ):
        _tle.raw.call(
            bn_bwd_f16,
            (
                Grad,
                Inp,
                Mean,
                Invstd,
                Weight,
                Dx,
                Dw,
                Db,
                batch,
                feat,
                spatial,
                count,
                has_weight,
                need_ig,
                need_wg,
                need_bg,
            ),
        )

    @triton.jit(
        do_not_specialize=_BN_RAW_DNS, do_not_specialize_on_alignment=_BN_RAW_DNA
    )
    def _bn_bwd_raw_kernel_bf16(
        Grad,
        Inp,
        Mean,
        Invstd,
        Weight,
        Dx,
        Dw,
        Db,
        batch,
        feat,
        spatial,
        count,
        has_weight,
        need_ig,
        need_wg,
        need_bg,
    ):
        _tle.raw.call(
            bn_bwd_bf16,
            (
                Grad,
                Inp,
                Mean,
                Invstd,
                Weight,
                Dx,
                Dw,
                Db,
                batch,
                feat,
                spatial,
                count,
                has_weight,
                need_ig,
                need_wg,
                need_bg,
            ),
        )

    _BN_RAW_KERNELS = {
        torch.float32: _bn_bwd_raw_kernel_f32,
        torch.float16: _bn_bwd_raw_kernel_f16,
        torch.bfloat16: _bn_bwd_raw_kernel_bf16,
    }
    _HAS_BN_RAW = True
except Exception:  # pragma: no cover - environment without tle.raw
    _HAS_BN_RAW = False
    _BN_RAW_KERNELS = {}


# Resolved once. `driver.active` is a lazy proxy, so the attribute walk is not
# free at ~12us a launch.
_BN_FLAT_MISS = object()
_BN_FLAT = _BN_FLAT_MISS


def _flat_launchers():
    """`driver.active.flat_launchers`, resolved once (may be None on older triton)."""
    global _BN_FLAT
    if _BN_FLAT is _BN_FLAT_MISS:
        _BN_FLAT = getattr(driver.active, "flat_launchers", None)
    return _BN_FLAT


def make_3d_for_bn(input: Tensor) -> Tensor:
    if input.ndim == 2:
        input = input.unsqueeze(-1)
    elif input.ndim >= 4:
        input = input.flatten(2, -1)
    return input


@libentry()
@triton.jit
def batch_norm_stats_kernel(
    input_pointer,
    sum_pointer,
    sqsum_pointer,
    spatial_dim,
    slice_offset,
    TILE_S: tl.constexpr,
    NEED_MASK: tl.constexpr,
):
    pid = slice_offset + tl.program_id(axis=0)
    base = pid * spatial_dim
    s = tl.zeros([TILE_S], dtype=tl.float32)
    sq = tl.zeros([TILE_S], dtype=tl.float32)
    for off in range(0, spatial_dim, TILE_S):
        idx = off + tl.arange(0, TILE_S)
        if NEED_MASK:
            mask = idx < spatial_dim
            x = tl.load(input_pointer + base + idx, mask=mask, other=0.0).to(tl.float32)
            s += x
            sq += tl.where(mask, x * x, 0.0)
        else:
            x = tl.load(input_pointer + base + idx).to(tl.float32)
            s += x
            sq += x * x
    tl.store(sum_pointer + pid, tl.sum(s))
    tl.store(sqsum_pointer + pid, tl.sum(sq))


@libentry()
@triton.jit
def batch_norm_reduce_partials_kernel(
    part_sum_pointer,
    part_sqsum_pointer,
    reduced_sum_pointer,
    reduced_sqsum_pointer,
    batch_dim,
    feat_dim,
    TILE_N: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    channel = pid % feat_dim
    chunk = pid // feat_dim
    batch_offsets = chunk * TILE_N + tl.arange(0, TILE_N)
    mask = batch_offsets < batch_dim
    offsets = batch_offsets * feat_dim + channel
    part_sum = tl.load(part_sum_pointer + offsets, mask=mask, other=0.0)
    part_sqsum = tl.load(part_sqsum_pointer + offsets, mask=mask, other=0.0)
    part_sum = tl.where(mask, part_sum, 0.0)
    part_sqsum = tl.where(mask, part_sqsum, 0.0)
    tl.store(reduced_sum_pointer + pid, tl.sum(part_sum))
    tl.store(reduced_sqsum_pointer + pid, tl.sum(part_sqsum))


@libentry()
@triton.jit
def batch_norm_combine_kernel(
    part_sum_pointer,
    part_sqsum_pointer,
    mean_pointer,
    inv_std_pointer,
    running_mean_pointer,
    running_var_pointer,
    batch_dim,
    feat_dim,
    count,
    momentum,
    eps,
    var_correction,
    HAS_RM: tl.constexpr,
    HAS_RV: tl.constexpr,
    TILE_N: tl.constexpr,
):
    c = tl.program_id(axis=0)
    idx = tl.arange(0, TILE_N)
    mask = idx < batch_dim
    part_sum = tl.load(part_sum_pointer + c + idx * feat_dim, mask=mask, other=0.0)
    part_sqsum = tl.load(part_sqsum_pointer + c + idx * feat_dim, mask=mask, other=0.0)
    part_sum = tl.where(mask, part_sum, 0.0)
    part_sqsum = tl.where(mask, part_sqsum, 0.0)
    ssum = tl.sum(part_sum)
    sqsum = tl.sum(part_sqsum)
    mean = ssum / count
    var = sqsum / count - mean * mean
    inv_std = rsqrt(var + eps)
    tl.store(mean_pointer + c, mean)
    tl.store(inv_std_pointer + c, inv_std)
    if HAS_RM:
        running_mean = tl.load(running_mean_pointer + c).to(tl.float32)
        tl.store(
            running_mean_pointer + c,
            ((1 - momentum) * running_mean + momentum * mean).to(
                running_mean_pointer.dtype.element_ty
            ),
        )
    if HAS_RV:
        running_var = tl.load(running_var_pointer + c).to(tl.float32)
        tl.store(
            running_var_pointer + c,
            ((1 - momentum) * running_var + momentum * var * var_correction).to(
                running_var_pointer.dtype.element_ty
            ),
        )


@libentry()
@triton.jit
def batch_norm_normalize_kernel(
    input_pointer,
    output_pointer,
    mean_pointer,
    inv_std_pointer,
    weight_pointer,
    bias_pointer,
    feat_dim,
    spatial_dim,
    slice_offset,
    HAS_WEIGHT: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    TILE_S: tl.constexpr,
    NEED_MASK: tl.constexpr,
):
    pid = slice_offset + tl.program_id(axis=0)
    c = pid % feat_dim
    base = pid * spatial_dim

    mean = tl.load(mean_pointer + c)
    inv_std = tl.load(inv_std_pointer + c)
    if HAS_WEIGHT:
        weight = tl.load(weight_pointer + c).to(tl.float32)
    else:
        weight = 1.0
    if HAS_BIAS:
        bias = tl.load(bias_pointer + c).to(tl.float32)
    else:
        bias = 0.0

    for off in range(0, spatial_dim, TILE_S):
        idx = off + tl.arange(0, TILE_S)
        if NEED_MASK:
            mask = idx < spatial_dim
            x = tl.load(input_pointer + base + idx, mask=mask).to(tl.float32)
            y = weight * (x - mean) * inv_std + bias
            tl.store(
                output_pointer + base + idx,
                y.to(output_pointer.dtype.element_ty),
                mask=mask,
            )
        else:
            x = tl.load(input_pointer + base + idx).to(tl.float32)
            y = weight * (x - mean) * inv_std + bias
            tl.store(output_pointer + base + idx, y.to(output_pointer.dtype.element_ty))


@libentry()
@triton.jit
def batch_norm_fused_stats_kernel(
    input_pointer,
    mean_pointer,
    inv_std_pointer,
    mean_d_pointer,
    inv_std_d_pointer,
    running_mean_pointer,
    running_var_pointer,
    batch_dim,
    feat_dim,
    spatial_dim,
    momentum,
    eps,
    var_correction,
    HAS_RM: tl.constexpr,
    HAS_RV: tl.constexpr,
    TILE_S: tl.constexpr,
    NEED_MASK: tl.constexpr,
):
    c = tl.program_id(axis=0)
    count = batch_dim * spatial_dim
    s = tl.zeros([TILE_S], dtype=tl.float32)
    sq = tl.zeros([TILE_S], dtype=tl.float32)
    for n in range(0, batch_dim):
        base = (n * feat_dim + c) * spatial_dim
        for off in range(0, spatial_dim, TILE_S):
            idx = off + tl.arange(0, TILE_S)
            if NEED_MASK:
                mask = idx < spatial_dim
                x = tl.load(input_pointer + base + idx, mask=mask, other=0.0).to(
                    tl.float32
                )
                s += x
                sq += tl.where(mask, x * x, 0.0)
            else:
                x = tl.load(input_pointer + base + idx).to(tl.float32)
                s += x
                sq += x * x
    mean = tl.sum(s) / count
    var = tl.sum(sq) / count - mean * mean
    inv_std = rsqrt(var + eps)
    tl.store(mean_pointer + c, mean)
    tl.store(inv_std_pointer + c, inv_std)
    tl.store(mean_d_pointer + c, mean.to(mean_d_pointer.dtype.element_ty))
    tl.store(inv_std_d_pointer + c, inv_std.to(inv_std_d_pointer.dtype.element_ty))
    if HAS_RM:
        running_mean = tl.load(running_mean_pointer + c).to(tl.float32)
        tl.store(
            running_mean_pointer + c,
            ((1 - momentum) * running_mean + momentum * mean).to(
                running_mean_pointer.dtype.element_ty
            ),
        )
    if HAS_RV:
        running_var = tl.load(running_var_pointer + c).to(tl.float32)
        tl.store(
            running_var_pointer + c,
            ((1 - momentum) * running_var + momentum * var * var_correction).to(
                running_var_pointer.dtype.element_ty
            ),
        )


@libentry()
@triton.jit
def batch_norm_fused_normalize_kernel(
    input_pointer,
    output_pointer,
    mean_pointer,
    inv_std_pointer,
    weight_pointer,
    bias_pointer,
    batch_dim,
    feat_dim,
    spatial_dim,
    HAS_WEIGHT: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    TILE_S: tl.constexpr,
    NEED_MASK: tl.constexpr,
):
    c = tl.program_id(axis=0)
    mean = tl.load(mean_pointer + c).to(tl.float32)
    inv_std = tl.load(inv_std_pointer + c).to(tl.float32)
    if HAS_WEIGHT:
        weight = tl.load(weight_pointer + c).to(tl.float32)
    else:
        weight = 1.0
    if HAS_BIAS:
        bias = tl.load(bias_pointer + c).to(tl.float32)
    else:
        bias = 0.0
    for n in range(0, batch_dim):
        base = (n * feat_dim + c) * spatial_dim
        for off in range(0, spatial_dim, TILE_S):
            idx = off + tl.arange(0, TILE_S)
            if NEED_MASK:
                mask = idx < spatial_dim
                x = tl.load(input_pointer + base + idx, mask=mask).to(tl.float32)
                y = weight * (x - mean) * inv_std + bias
                tl.store(
                    output_pointer + base + idx,
                    y.to(output_pointer.dtype.element_ty),
                    mask=mask,
                )
            else:
                x = tl.load(input_pointer + base + idx).to(tl.float32)
                y = weight * (x - mean) * inv_std + bias
                tl.store(
                    output_pointer + base + idx, y.to(output_pointer.dtype.element_ty)
                )


@libentry()
@triton.heuristics(runtime.get_heuristic_config("batch_norm"))
@triton.jit
def batch_norm_forward_kernel(
    input_pointer,
    weight_pointer,
    bias_pointer,
    mean_pointer,
    inv_std_pointer,
    output_pointer,
    running_mean_pointer,
    running_var_pointer,
    batch_dim,
    spatial_dim,
    input_batch_stride,
    input_feat_stride,
    input_spatial_stride,
    output_batch_stride,
    output_feat_stride,
    output_spatial_stride,
    momentum,
    eps,
    is_train: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    feat_pid = tl.program_id(axis=0)

    if is_train:
        total_sum = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

        m_num_steps = tl.cdiv(batch_dim, BLOCK_M)
        n_num_steps = tl.cdiv(spatial_dim, BLOCK_N)

        for m_step in range(0, m_num_steps):
            for n_step in range(0, n_num_steps):
                spatial_offset = n_step * BLOCK_N + tl.arange(0, BLOCK_N)
                spatial_mask = spatial_offset < spatial_dim

                batch_offset = m_step * BLOCK_M + tl.arange(0, BLOCK_M)
                batch_mask = batch_offset < batch_dim

                curr_input_pointer = (
                    input_pointer
                    + input_feat_stride * feat_pid
                    + input_batch_stride * batch_offset[:, None]
                    + input_spatial_stride * spatial_offset[None, :]
                )

                mask = batch_mask[:, None] & spatial_mask[None, :]
                curr_input = tl.load(curr_input_pointer, mask=mask, other=0.0).to(
                    tl.float32
                )
                total_sum += curr_input

        n_elements = batch_dim * spatial_dim
        mean = tl.sum(total_sum) / n_elements

        var_sum = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

        for m_step in range(0, m_num_steps):
            for n_step in range(0, n_num_steps):
                spatial_offset = n_step * BLOCK_N + tl.arange(0, BLOCK_N)
                spatial_mask = spatial_offset < spatial_dim

                batch_offset = m_step * BLOCK_M + tl.arange(0, BLOCK_M)
                batch_mask = batch_offset < batch_dim

                curr_input_pointer = (
                    input_pointer
                    + input_feat_stride * feat_pid
                    + input_batch_stride * batch_offset[:, None]
                    + input_spatial_stride * spatial_offset[None, :]
                )

                mask = batch_mask[:, None] & spatial_mask[None, :]
                curr_input = tl.load(curr_input_pointer, mask=mask, other=0.0).to(
                    tl.float32
                )
                diff = tl.where(mask, curr_input - mean, 0.0)
                var_sum += diff * diff

        var = tl.sum(var_sum) / n_elements
        inv_std = rsqrt(var + eps)

        tl.store(feat_pid + mean_pointer, mean)
        tl.store(feat_pid + inv_std_pointer, inv_std)

        running_mean_pointer += feat_pid
        running_var_pointer += feat_pid

        running_mean = tl.load(running_mean_pointer)
        running_var = tl.load(running_var_pointer)

        tl.store(running_mean_pointer, (1 - momentum) * running_mean + momentum * mean)
        tl.store(
            running_var_pointer,
            (1 - momentum) * running_var + momentum * var,
        )

    else:
        mean = tl.load(feat_pid + running_mean_pointer)
        inv_std = rsqrt(tl.load(feat_pid + running_var_pointer) + eps)

    if weight_pointer:
        weight = tl.load(feat_pid + weight_pointer).to(tl.float32)
    else:
        weight = 1.0
    if bias_pointer:
        bias = tl.load(feat_pid + bias_pointer).to(tl.float32)
    else:
        bias = 0.0

    for m_step in range(0, tl.cdiv(batch_dim, BLOCK_M)):
        for n_step in range(0, tl.cdiv(spatial_dim, BLOCK_N)):
            batch_offset = m_step * BLOCK_M + tl.arange(0, BLOCK_M)
            batch_mask = batch_offset < batch_dim

            spatial_offset = n_step * BLOCK_N + tl.arange(0, BLOCK_N)
            spatial_mask = spatial_offset < spatial_dim

            curr_input_pointer = (
                input_pointer
                + input_feat_stride * feat_pid
                + input_batch_stride * batch_offset[:, None]
                + input_spatial_stride * spatial_offset[None, :]
            )
            curr_output_pointer = (
                output_pointer
                + output_feat_stride * feat_pid
                + output_batch_stride * batch_offset[:, None]
                + output_spatial_stride * spatial_offset[None, :]
            )

            curr_input = tl.load(
                curr_input_pointer, mask=batch_mask[:, None] & spatial_mask[None, :]
            ).to(tl.float32)
            output = weight * (curr_input - mean) * inv_std + bias

            tl.store(
                curr_output_pointer,
                output,
                mask=batch_mask[:, None] & spatial_mask[None, :],
            )


@libentry()
@triton.jit
def batch_norm_backward_fused_kernel(
    grad_pointer,
    input_pointer,
    mean_pointer,
    inv_std_pointer,
    weight_pointer,
    input_grad_pointer,
    weight_grad_pointer,
    bias_grad_pointer,
    batch_dim,
    feat_dim,
    spatial_dim,
    HAS_WEIGHT: tl.constexpr,
    IG_MASK: tl.constexpr,
    WG_MASK: tl.constexpr,
    BG_MASK: tl.constexpr,
    TILE_S: tl.constexpr,
    NEED_MASK: tl.constexpr,
):
    c = tl.program_id(axis=0)
    mean = tl.load(mean_pointer + c).to(tl.float32)
    inv_std = tl.load(inv_std_pointer + c).to(tl.float32)
    count = batch_dim * spatial_dim

    t1 = tl.zeros([TILE_S], dtype=tl.float32)
    t2 = tl.zeros([TILE_S], dtype=tl.float32)
    for n in range(0, batch_dim):
        base = (n * feat_dim + c) * spatial_dim
        for off in range(0, spatial_dim, TILE_S):
            idx = off + tl.arange(0, TILE_S)
            if NEED_MASK:
                mask = idx < spatial_dim
                x = tl.load(input_pointer + base + idx, mask=mask, other=0.0).to(
                    tl.float32
                )
                dy = tl.load(grad_pointer + base + idx, mask=mask, other=0.0).to(
                    tl.float32
                )
                pre_lin = (x - mean) * inv_std
                t1 += tl.where(mask, pre_lin * dy, 0.0)
                t2 += tl.where(mask, dy, 0.0)
            else:
                x = tl.load(input_pointer + base + idx).to(tl.float32)
                dy = tl.load(grad_pointer + base + idx).to(tl.float32)
                pre_lin = (x - mean) * inv_std
                t1 += pre_lin * dy
                t2 += dy
    term1 = tl.sum(t1)
    term2 = tl.sum(t2)
    if WG_MASK:
        tl.store(weight_grad_pointer + c, term1)
    if BG_MASK:
        tl.store(bias_grad_pointer + c, term2)

    if not IG_MASK:
        return

    if HAS_WEIGHT:
        weight = tl.load(weight_pointer + c).to(tl.float32)
    else:
        weight = 1.0
    scale = inv_std * weight
    rcp = 1.0 / count
    for n in range(0, batch_dim):
        base = (n * feat_dim + c) * spatial_dim
        for off in range(0, spatial_dim, TILE_S):
            idx = off + tl.arange(0, TILE_S)
            if NEED_MASK:
                mask = idx < spatial_dim
                x = tl.load(input_pointer + base + idx, mask=mask).to(tl.float32)
                dy = tl.load(grad_pointer + base + idx, mask=mask).to(tl.float32)
                pre_lin = (x - mean) * inv_std
                g = scale * (dy - (term1 * pre_lin + term2) * rcp)
                tl.store(
                    input_grad_pointer + base + idx,
                    g.to(input_grad_pointer.dtype.element_ty),
                    mask=mask,
                )
            else:
                x = tl.load(input_pointer + base + idx).to(tl.float32)
                dy = tl.load(grad_pointer + base + idx).to(tl.float32)
                pre_lin = (x - mean) * inv_std
                g = scale * (dy - (term1 * pre_lin + term2) * rcp)
                tl.store(
                    input_grad_pointer + base + idx,
                    g.to(input_grad_pointer.dtype.element_ty),
                )


@libentry()
@triton.jit
def batch_norm_backward_stats_kernel(
    grad_pointer,
    input_pointer,
    mean_pointer,
    inv_std_pointer,
    part_t1_pointer,
    part_t2_pointer,
    feat_dim,
    spatial_dim,
    TILE_S: tl.constexpr,
    NEED_MASK: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    c = pid % feat_dim
    base = pid * spatial_dim
    mean = tl.load(mean_pointer + c).to(tl.float32)
    inv_std = tl.load(inv_std_pointer + c).to(tl.float32)

    t1 = tl.zeros([TILE_S], dtype=tl.float32)
    t2 = tl.zeros([TILE_S], dtype=tl.float32)
    for off in range(0, spatial_dim, TILE_S):
        idx = off + tl.arange(0, TILE_S)
        if NEED_MASK:
            mask = idx < spatial_dim
            x = tl.load(input_pointer + base + idx, mask=mask, other=0.0).to(tl.float32)
            dy = tl.load(grad_pointer + base + idx, mask=mask, other=0.0).to(tl.float32)
            pre_lin = (x - mean) * inv_std
            t1 += tl.where(mask, pre_lin * dy, 0.0)
            t2 += tl.where(mask, dy, 0.0)
        else:
            x = tl.load(input_pointer + base + idx).to(tl.float32)
            dy = tl.load(grad_pointer + base + idx).to(tl.float32)
            pre_lin = (x - mean) * inv_std
            t1 += pre_lin * dy
            t2 += dy
    tl.store(part_t1_pointer + pid, tl.sum(t1))
    tl.store(part_t2_pointer + pid, tl.sum(t2))


@libentry()
@triton.jit
def batch_norm_backward_combine_kernel(
    part_t1_pointer,
    part_t2_pointer,
    term1_pointer,
    term2_pointer,
    weight_grad_pointer,
    bias_grad_pointer,
    batch_dim,
    feat_dim,
    WG_MASK: tl.constexpr,
    BG_MASK: tl.constexpr,
    TILE_N: tl.constexpr,
):
    c = tl.program_id(axis=0)
    idx = tl.arange(0, TILE_N)
    mask = idx < batch_dim
    offs = idx * feat_dim + c
    t1 = tl.load(part_t1_pointer + offs, mask=mask, other=0.0)
    t2 = tl.load(part_t2_pointer + offs, mask=mask, other=0.0)
    s1 = tl.sum(t1)
    s2 = tl.sum(t2)
    tl.store(term1_pointer + c, s1)
    tl.store(term2_pointer + c, s2)
    if WG_MASK:
        tl.store(weight_grad_pointer + c, s1.to(weight_grad_pointer.dtype.element_ty))
    if BG_MASK:
        tl.store(bias_grad_pointer + c, s2.to(bias_grad_pointer.dtype.element_ty))


@libentry()
@triton.jit
def batch_norm_backward_grad_kernel(
    grad_pointer,
    input_pointer,
    mean_pointer,
    inv_std_pointer,
    term1_pointer,
    term2_pointer,
    weight_pointer,
    input_grad_pointer,
    feat_dim,
    spatial_dim,
    count,
    HAS_WEIGHT: tl.constexpr,
    TILE_S: tl.constexpr,
    NEED_MASK: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    c = pid % feat_dim
    base = pid * spatial_dim
    mean = tl.load(mean_pointer + c).to(tl.float32)
    inv_std = tl.load(inv_std_pointer + c).to(tl.float32)
    term1 = tl.load(term1_pointer + c)
    term2 = tl.load(term2_pointer + c)
    if HAS_WEIGHT:
        weight = tl.load(weight_pointer + c).to(tl.float32)
    else:
        weight = 1.0
    scale = inv_std * weight
    rcp = 1.0 / count
    for off in range(0, spatial_dim, TILE_S):
        idx = off + tl.arange(0, TILE_S)
        if NEED_MASK:
            mask = idx < spatial_dim
            x = tl.load(input_pointer + base + idx, mask=mask).to(tl.float32)
            dy = tl.load(grad_pointer + base + idx, mask=mask).to(tl.float32)
            pre_lin = (x - mean) * inv_std
            g = scale * (dy - (term1 * pre_lin + term2) * rcp)
            tl.store(
                input_grad_pointer + base + idx,
                g.to(input_grad_pointer.dtype.element_ty),
                mask=mask,
            )
        else:
            x = tl.load(input_pointer + base + idx).to(tl.float32)
            dy = tl.load(grad_pointer + base + idx).to(tl.float32)
            pre_lin = (x - mean) * inv_std
            g = scale * (dy - (term1 * pre_lin + term2) * rcp)
            tl.store(
                input_grad_pointer + base + idx,
                g.to(input_grad_pointer.dtype.element_ty),
            )


BN_FUSED_MAX_ELEMS = 2048

BN_FUSED_TRAIN_MAX_ELEMS = 2048


def _batch_norm_fused_infer(input, weight, bias, running_mean, running_var, eps):
    input_3d_i = make_3d_for_bn(input)
    m, n, k = input_3d_i.shape
    input_3d_f = input_3d_i.permute(0, 2, 1).reshape(-1, n)
    input_3d = make_3d_for_bn(input_3d_f)

    batch_dim, feat_dim, spatial_dim = input_3d.shape
    output = torch.empty_like(input_3d)

    mean = torch.empty(feat_dim, device=input.device, dtype=input.dtype)
    inv_std = torch.empty(feat_dim, device=input.device, dtype=input.dtype)

    with torch_device_fn.device(input.device):
        batch_norm_forward_kernel[(feat_dim,)](
            input_3d,
            weight,
            bias,
            mean,
            inv_std,
            output,
            running_mean,
            running_var,
            batch_dim,
            spatial_dim,
            *input_3d.stride(),
            *output.stride(),
            0.1,
            eps,
            is_train=False,
            buffer_size_limit=2048,
        )

    output_reshaped = output.reshape(m, k, n).permute(0, 2, 1)
    return output_reshaped.view_as(input), mean, inv_std


def _bn_train_tile_s(spatial_dim):
    """XPU tile policy for the training-path stats/normalize kernels.

    Measured on P800 (2026-08-17 probe): the per-program cost of the per-(n, c) slice
    kernels is dominated by fixed overhead (~0.2-0.7us/program plus ~20us launch), and
    a 64/128-lane tile costs nearly the same as a 2048-lane tile. Using the old
    ``min(next_pow2(S), 4096)`` tile made the small-S benchmark shapes (S=64/128/384)
    pay 170-220us in normalize alone; a fixed 2048-lane tile (masked tail) brings them
    all to the same ~90us floor as S=1024. For S > 2048 keep the pow2-4096 tile
    (measured: 4096-tile loops beat 2048-tile loops there).
    """
    if spatial_dim <= 0:
        return 1, False
    if spatial_dim <= 2048:
        return 2048, (spatial_dim % 2048) != 0
    tile = min(triton.next_power_of_2(spatial_dim), 4096)
    return tile, (spatial_dim % tile) != 0


def _bn_fused_tile_s(spatial_dim):
    """XPU tile policy for the training fused (grid=C) stats kernel.

    The loop-carried ``tl.zeros([TILE_S])`` accumulators only lower at
    ``TILE_S <= 128``, and a 128-wide mostly-false masked tile fails to lower in
    ``TritonXPUUnrollControl`` (e.g. S = 1 -> ``out of resource: uni_sram``), so use
    a 64-lane tile below 128 (mirrors ``native_batch_norm._nbn_fused_tile_s``).
    """
    if spatial_dim < 128:
        return 64, (spatial_dim % 64) != 0
    return 128, (spatial_dim % 128) != 0


# ---------------------------------------------------------------------------
# Training fast path: ONE launch covering both stats and normalize, a single
# program with a [C, NB*W] block (column j -> (j // W) * NROW + (j % W)) so a
# block row is one channel and tl.sum(acc, axis=1) is the per-channel
# reduction (mirrors native_batch_norm.native_batch_norm_fused_kernel, which
# reached 0.95-2.45x on the official shapes).  Measured on this device:
# ~8 us fixed + ~8 us per 128 KiB of traffic; the per-slice 1D [TILE] kernels
# below cost 3-10x more and are kept only as the fallback.
#
# TAIL handling (S % W != 0): 2D masked loads/stores are miscompiled on this
# backend, so the dead lanes clamp their address to S-1 (in-bounds, unmasked
# load) and the stats multiply the loaded values by a 0/1 column mask while
# the normalize stores the (redundantly computed) value of the last element a
# second time -- an idempotent write, so no corruption.  TAIL is a constexpr
# so the clamp/mask path is only compiled for the last tile.
# ---------------------------------------------------------------------------

_BNF_MAX_LANES = 1 << 17
_BNF_MAX_NIT = 8
_BNF_MAX_W = 2048  # W=4096 + bfloat16 wedges the card (noc idle timeout)
_BNF_MIN_LANES = 64


def _is_pow2(value):
    return value > 0 and (value & (value - 1)) == 0


def _bn_fused_plan(
    batch_dim, feat_dim, spatial_dim, w_cap=_BNF_MAX_W, max_nit=_BNF_MAX_NIT
):
    """Pick (W, NB, IN, R, NIT) for the single-launch fused training kernel.

    W is a power-of-two divisor of spatial_dim (exact fit, no masks), NB
    divides batch_dim, 64 <= W <= w_cap, 64 <= C*NB*W <= 2^17 lanes.  The
    static unroll NIT = (batch_dim // NB) * (spatial_dim // W) is capped at
    max_nit: bfloat16 silently miscompiles / raises illegal memory access at
    NIT in {11, 12, 16, 24} (measured), while fp32/fp16 tolerate 11.  Ties are
    broken by the smallest NIT then the widest W.  Returns None if ineligible.
    """
    if not _is_pow2(feat_dim):
        return None
    best_key = None
    best = None
    w = 1
    while w <= min(w_cap, max(spatial_dim, 1)):
        if w >= _BNF_MIN_LANES or w == spatial_dim:
            if spatial_dim % w == 0:
                r = spatial_dim // w
                nb = 1
                while nb <= batch_dim:
                    lanes = feat_dim * nb * w
                    if (
                        batch_dim % nb == 0
                        and _BNF_MIN_LANES <= lanes <= _BNF_MAX_LANES
                    ):
                        nit = (batch_dim // nb) * r
                        if nit <= max_nit:
                            key = (nit, -w)
                            if best_key is None or key < best_key:
                                best_key = key
                                best = (w, nb, batch_dim // nb, r, nit)
                    nb *= 2
        w *= 2
    return best


def _bn_max_nit(dtype):
    """Static-unroll budget per dtype (see _bn_fused_plan)."""
    return _BNF_MAX_NIT if dtype == torch.bfloat16 else 11


@libentry()
@triton.jit(do_not_specialize=["momentum", "eps", "var_correction"])
def batch_norm_fused_train_kernel(
    input_pointer,  # [N, C, S] contiguous, flattened
    output_pointer,
    mean_pointer,  # [C] f32 out
    inv_std_pointer,  # [C] f32 out
    save_mean_pointer,  # [C] input-dtype out
    save_inv_std_pointer,  # [C] input-dtype out
    running_mean_pointer,  # [C] in/out, or unused alias
    running_var_pointer,  # [C] in/out, or unused alias
    weight_pointer,  # [C], or unused alias
    bias_pointer,  # [C], or unused alias
    count,  # batch_dim * spatial_dim
    momentum,
    eps,
    var_correction,  # count / (count - 1), 1.0 when count <= 1
    HAS_RM: tl.constexpr,
    HAS_RV: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    C: tl.constexpr,
    S: tl.constexpr,
    NROW: tl.constexpr,  # C * S
    W: tl.constexpr,
    NB: tl.constexpr,
    NBW: tl.constexpr,  # NB * W
    IN: tl.constexpr,  # N // NB
    R: tl.constexpr,  # ceil(S / W)
    TAIL: tl.constexpr,
):
    row = tl.arange(0, C)[:, None] * S
    j = tl.arange(0, NBW)
    col = ((j // W) * NROW + (j % W))[None, :]
    acc = tl.zeros([C, NBW], dtype=tl.float32)
    acc_sq = tl.zeros([C, NBW], dtype=tl.float32)
    for g in tl.static_range(IN):
        for t in tl.static_range(R):
            if TAIL and t * W + W > S:
                # clamped in-bounds load; dead lanes read element S-1 and are
                # zeroed by the column multiply, so the sums stay exact
                mi = (t * W + (j % W) < S).to(tl.float32)
                x = tl.load(
                    input_pointer
                    + (g * NB * NROW + t * W)
                    + row
                    + (j // W) * NROW
                    + tl.minimum(j % W, S - 1 - t * W)
                ).to(tl.float32)
                x = x * mi[None, :]
                acc += x
                acc_sq += x * x
            else:
                x = tl.load(input_pointer + (g * NB * NROW + t * W) + row + col).to(
                    tl.float32
                )
                acc += x
                acc_sq += x * x

    idx = tl.arange(0, C)
    keep = idx < C
    mean = tl.sum(acc, axis=1) / count
    var = tl.sum(acc_sq, axis=1) / count - mean * mean
    inv_std = rsqrt(var + eps)
    if HAS_WEIGHT:
        weight = tl.load(weight_pointer + idx, mask=keep, other=0.0).to(tl.float32)
    else:
        weight = tl.full([C], 1.0, tl.float32)
    if HAS_BIAS:
        bias = tl.load(bias_pointer + idx, mask=keep, other=0.0).to(tl.float32)
    else:
        bias = tl.zeros([C], dtype=tl.float32)
    gain = weight * inv_std
    scale = gain[:, None]
    shift = (bias - mean * gain)[:, None]

    for g in tl.static_range(IN):
        for t in tl.static_range(R):
            if TAIL and t * W + W > S:
                # idempotent store: dead lanes re-write the value of element
                # S-1 at its own address (same channel, same scalar math)
                x = tl.load(
                    input_pointer
                    + (g * NB * NROW + t * W)
                    + row
                    + (j // W) * NROW
                    + tl.minimum(j % W, S - 1 - t * W)
                ).to(tl.float32)
                tl.store(
                    output_pointer
                    + (g * NB * NROW + t * W)
                    + row
                    + (j // W) * NROW
                    + tl.minimum(j % W, S - 1 - t * W),
                    (x * scale + shift).to(output_pointer.dtype.element_ty),
                )
            else:
                # inline at the load and at the store: binding the address to a
                # Python local makes TritonXPUUnrollControl report
                # `operand #1 does not dominate this use` for f16/bf16
                x = tl.load(input_pointer + (g * NB * NROW + t * W) + row + col).to(
                    tl.float32
                )
                tl.store(
                    output_pointer + (g * NB * NROW + t * W) + row + col,
                    (x * scale + shift).to(output_pointer.dtype.element_ty),
                )

    # Epilogue AFTER every wide store: a `mask=` on an earlier load can leak
    # its predicate into a later wide store in the same program, so all wide
    # traffic above is maskless and all narrow traffic is here.
    tl.store(
        save_mean_pointer + idx, mean.to(save_mean_pointer.dtype.element_ty), mask=keep
    )
    tl.store(
        save_inv_std_pointer + idx,
        inv_std.to(save_inv_std_pointer.dtype.element_ty),
        mask=keep,
    )
    if HAS_RM:
        running_mean = tl.load(running_mean_pointer + idx, mask=keep, other=0.0).to(
            tl.float32
        )
        tl.store(
            running_mean_pointer + idx,
            ((1.0 - momentum) * running_mean + momentum * mean).to(
                running_mean_pointer.dtype.element_ty
            ),
            mask=keep,
        )
    if HAS_RV:
        running_var = tl.load(running_var_pointer + idx, mask=keep, other=0.0).to(
            tl.float32
        )
        tl.store(
            running_var_pointer + idx,
            ((1.0 - momentum) * running_var + momentum * var * var_correction).to(
                running_var_pointer.dtype.element_ty
            ),
            mask=keep,
        )


def _stage_running_stat(stat):
    """Return a unit-stride tensor holding ``stat``'s values.

    The training and inference kernels index running_mean/running_var with
    unit-stride pointer arithmetic (``ptr + c``), which is wrong for a strided
    view such as ``buffer[::2]``: reads would pick the wrong slots and updates
    would clobber unrelated storage. Only non-contiguous stats pay for a copy.
    """
    if stat is None or stat.is_contiguous():
        return stat
    return stat.contiguous()


def _write_back_running_stats(running_mean, staged_mean, running_var, staged_var):
    """Copy staged running-stat updates back into the caller's views."""
    device = None
    if staged_mean is not running_mean:
        device = running_mean.device
    elif staged_var is not running_var:
        device = running_var.device
    if device is None:
        return
    with torch_device_fn.device(device):
        if staged_mean is not running_mean:
            running_mean.copy_(staged_mean)
        if staged_var is not running_var:
            running_var.copy_(staged_var)


def batch_norm(
    input: Tensor,
    weight=None,
    bias=None,
    running_mean=None,
    running_var=None,
    training=False,
    momentum=0.1,
    eps=1e-05,
    update_running_all_dtypes=False,
    unbiased_running_var=False,
):
    logger.debug("GEMS_KUNLUNXIN BATCH_NORM")

    running_mean_work = _stage_running_stat(running_mean)
    running_var_work = _stage_running_stat(running_var)

    if not training:
        input_3d = make_3d_for_bn(input)
        if not input_3d.is_contiguous():
            input_3d = input_3d.contiguous()
        batch_dim, feat_dim, spatial_dim = input_3d.shape
        n_slices = batch_dim * feat_dim
        if n_slices > 0:
            output, _, _, _ = _batch_norm_no_update(
                input,
                weight,
                bias,
                running_mean_work,
                running_var_work,
                momentum,
                eps,
            )
            mean = torch.empty(feat_dim, device=input.device, dtype=input.dtype)
            inv_std = torch.empty_like(mean)
            return output.view_as(input), mean, inv_std
        mean = torch.empty(feat_dim, device=input.device, dtype=input.dtype)
        inv_std = torch.empty_like(mean)
        return input, mean, inv_std

    input_3d = make_3d_for_bn(input)
    if not input_3d.is_contiguous():
        input_3d = input_3d.contiguous()
    batch_dim, feat_dim, spatial_dim = input_3d.shape
    n_slices = batch_dim * feat_dim
    count = batch_dim * spatial_dim

    if count == 0:
        output = torch.empty_like(input_3d)
        mean = torch.empty(feat_dim, device=input.device, dtype=input.dtype)
        inv_std = torch.empty_like(mean)
        return output.view_as(input), mean, inv_std

    output = torch.empty_like(input_3d)
    input_flat = input_3d.reshape(-1)
    output_flat = output.reshape(-1)
    has_rm = running_mean_work is not None and (
        update_running_all_dtypes or input.dtype == torch.float32
    )
    has_rv = running_var_work is not None and (
        update_running_all_dtypes or input.dtype == torch.float32
    )
    has_weight = weight is not None
    has_bias = bias is not None
    var_correction = (
        (count / (count - 1)) if (unbiased_running_var and count > 1) else 1.0
    )

    # Single-launch fused plan (stats + normalize in one launch): exact-fit
    # power-of-two tiles, one program, static unroll bounded per dtype.
    plan = _bn_fused_plan(
        batch_dim,
        feat_dim,
        spatial_dim,
        w_cap=_BNF_MAX_W,
        max_nit=_bn_max_nit(input.dtype),
    )
    if plan is not None:
        w_plan, nb, inn, r_plan, _ = plan
        mean_d = torch.empty(feat_dim, device=input.device, dtype=input.dtype)
        inv_std_d = torch.empty_like(mean_d)
        with torch_device_fn.device(input.device):
            batch_norm_fused_train_kernel[(1,)](
                input_flat,
                output_flat,
                mean_d,
                inv_std_d,
                mean_d,
                inv_std_d,
                running_mean_work if has_rm else mean_d,
                running_var_work if has_rv else inv_std_d,
                weight if has_weight else mean_d,
                bias if has_bias else inv_std_d,
                count,
                momentum,
                eps,
                var_correction,
                HAS_RM=has_rm,
                HAS_RV=has_rv,
                HAS_WEIGHT=has_weight,
                HAS_BIAS=has_bias,
                C=feat_dim,
                S=spatial_dim,
                NROW=feat_dim * spatial_dim,
                W=w_plan,
                NB=nb,
                NBW=nb * w_plan,
                IN=inn,
                R=r_plan,
                TAIL=(r_plan * w_plan) != spatial_dim,
                num_warps=4,
                isCloseVectorization=False,
                buffer_size_limit=8192,
            )
        _write_back_running_stats(
            running_mean, running_mean_work, running_var, running_var_work
        )
        return output.view_as(input), mean_d, inv_std_d

    # Fallback: the 3-stage per-slice path (kept from the original vendor
    # implementation), used when the exact-fit plan does not apply (non-pow2
    # channels, prime spatial sizes, huge tensors, bf16 NIT limits).
    if count <= BN_FUSED_TRAIN_MAX_ELEMS:
        fused_tile_s, fused_need_m = _bn_fused_tile_s(spatial_dim)
        mean_f = torch.empty(feat_dim, device=input.device, dtype=torch.float32)
        inv_std_f = torch.empty(feat_dim, device=input.device, dtype=torch.float32)
        mean_d = torch.empty(feat_dim, device=input.device, dtype=input.dtype)
        inv_std_d = torch.empty_like(mean_d)
        with torch_device_fn.device(input.device):
            batch_norm_fused_stats_kernel[(feat_dim,)](
                input_flat,
                mean_f,
                inv_std_f,
                mean_d,
                inv_std_d,
                running_mean_work if has_rm else mean_f,
                running_var_work if has_rv else mean_f,
                batch_dim,
                feat_dim,
                spatial_dim,
                momentum,
                eps,
                var_correction,
                HAS_RM=has_rm,
                HAS_RV=has_rv,
                TILE_S=fused_tile_s,
                NEED_MASK=fused_need_m,
                num_warps=4,
                buffer_size_limit=2048,
                isCloseVectorization=True,
            )
            batch_norm_fused_normalize_kernel[(feat_dim,)](
                input_flat,
                output_flat,
                mean_f,
                inv_std_f,
                weight if has_weight else input_flat,
                bias if has_bias else input_flat,
                batch_dim,
                feat_dim,
                spatial_dim,
                HAS_WEIGHT=has_weight,
                HAS_BIAS=has_bias,
                TILE_S=fused_tile_s,
                NEED_MASK=fused_need_m,
                num_warps=4,
                buffer_size_limit=2048,
                isCloseVectorization=True,
            )
        _write_back_running_stats(
            running_mean, running_mean_work, running_var, running_var_work
        )
        return output.view_as(input), mean_d, inv_std_d

    tile_s, need_mask = _bn_train_tile_s(spatial_dim)

    mean_f = torch.empty(feat_dim, device=input.device, dtype=torch.float32)
    inv_std_f = torch.empty(feat_dim, device=input.device, dtype=torch.float32)

    partial_batch_dim = triton.cdiv(batch_dim, 32) * 32 if batch_dim > 32 else batch_dim
    if batch_dim > 32:
        part_sum = torch.zeros(
            partial_batch_dim * feat_dim, device=input.device, dtype=torch.float32
        )
        part_sqsum = torch.zeros_like(part_sum)
    else:
        part_sum = torch.empty(
            partial_batch_dim * feat_dim, device=input.device, dtype=torch.float32
        )
        part_sqsum = torch.empty_like(part_sum)
    with torch_device_fn.device(input.device):
        max_programs = 4096
        for slice_offset in range(0, n_slices, max_programs):
            slice_count = min(max_programs, n_slices - slice_offset)
            batch_norm_stats_kernel[(slice_count,)](
                input_flat[slice_offset * spatial_dim :],
                part_sum[slice_offset:],
                part_sqsum[slice_offset:],
                spatial_dim,
                0,
                TILE_S=tile_s,
                NEED_MASK=need_mask,
            )
        combine_sum = part_sum
        combine_sqsum = part_sqsum
        combine_batch_dim = partial_batch_dim
        while combine_batch_dim > 32:
            reduced_batch_dim = triton.cdiv(combine_batch_dim, 32)
            if reduced_batch_dim > 32:
                storage_batch_dim = triton.cdiv(reduced_batch_dim, 32) * 32
            else:
                storage_batch_dim = triton.next_power_of_2(reduced_batch_dim)
            reduced_sum = torch.zeros(
                storage_batch_dim * feat_dim,
                device=input.device,
                dtype=torch.float32,
            )
            reduced_sqsum = torch.zeros_like(reduced_sum)
            batch_norm_reduce_partials_kernel[(reduced_batch_dim * feat_dim,)](
                combine_sum,
                combine_sqsum,
                reduced_sum,
                reduced_sqsum,
                combine_batch_dim,
                feat_dim,
                TILE_N=32,
                num_warps=4,
                buffer_size_limit=2048,
                isCloseVectorization=True,
            )
            combine_sum = reduced_sum
            combine_sqsum = reduced_sqsum
            combine_batch_dim = storage_batch_dim
        batch_norm_combine_kernel[(feat_dim,)](
            combine_sum,
            combine_sqsum,
            mean_f,
            inv_std_f,
            running_mean_work if has_rm else part_sum,
            running_var_work if has_rv else part_sum,
            combine_batch_dim,
            feat_dim,
            count,
            momentum,
            eps,
            var_correction,
            HAS_RM=has_rm,
            HAS_RV=has_rv,
            TILE_N=triton.next_power_of_2(combine_batch_dim),
            num_warps=4,
            buffer_size_limit=2048,
            isCloseVectorization=True,
        )

    mean = mean_f.to(input.dtype)
    inv_std = inv_std_f.to(input.dtype)

    has_weight = weight is not None
    has_bias = bias is not None
    with torch_device_fn.device(input.device):
        max_programs = 4096
        for slice_offset in range(0, n_slices, max_programs):
            slice_count = min(max_programs, n_slices - slice_offset)
            batch_norm_normalize_kernel[(slice_count,)](
                input_flat[slice_offset * spatial_dim :],
                output_flat[slice_offset * spatial_dim :],
                mean_f,
                inv_std_f,
                weight if has_weight else input_flat,
                bias if has_bias else input_flat,
                feat_dim,
                spatial_dim,
                0,
                HAS_WEIGHT=has_weight,
                HAS_BIAS=has_bias,
                TILE_S=tile_s,
                NEED_MASK=need_mask,
            )

    _write_back_running_stats(
        running_mean, running_mean_work, running_var, running_var_work
    )
    return output.view_as(input), mean, inv_std


BNB_FUSED_MAX_ELEMS = 2048


def batch_norm_backward(
    grad_out,
    input,
    weight=None,
    running_mean=None,
    running_var=None,
    save_mean=None,
    save_invstd=None,
    train=False,
    eps=1e-05,
    output_mask=None,
):
    logger.debug("GEMS_KUNLUNXIN BATCH_NORM_BACKWARD")
    input_3d = make_3d_for_bn(input)
    grad_3d = make_3d_for_bn(grad_out)
    if not input_3d.is_contiguous():
        input_3d = input_3d.contiguous()
    if not grad_3d.is_contiguous():
        grad_3d = grad_3d.contiguous()

    batch_dim, feat_dim, spatial_dim = input_3d.shape
    n_slices = batch_dim * feat_dim
    count = batch_dim * spatial_dim

    if output_mask[0]:
        input_grad = torch.empty_like(input_3d)
    else:
        input_grad = None
    if output_mask[1]:
        weight_grad = torch.empty((feat_dim,), dtype=input.dtype, device=input.device)
    else:
        weight_grad = None
    if output_mask[2]:
        bias_grad = torch.empty((feat_dim,), dtype=input.dtype, device=input.device)
    else:
        bias_grad = None

    if n_slices == 0 or count == 0:
        if weight_grad is not None:
            weight_grad.zero_()
        if bias_grad is not None:
            bias_grad.zero_()
        return (
            input_grad.view_as(input) if input_grad is not None else input_grad,
            weight_grad,
            bias_grad,
        )

    input_flat = input_3d.reshape(-1)
    grad_flat = grad_3d.reshape(-1)
    has_weight = weight is not None

    # Restricted fast path: fold the whole BN backward into one hand-written
    # tle.raw cluster launch for the tiny training shapes that are launch/wave
    # bound on the Triton fused/3-stage paths.  Requires input_grad and a small,
    # bounded shape; everything else falls through UNCHANGED (zero regression).
    if (
        _HAS_BN_RAW
        and output_mask[0]
        and input.dtype in _BN_RAW_KERNELS
        and batch_dim <= 32
        and count <= 131072
        and n_slices <= 4096
    ):
        try:
            raw_kernel = _BN_RAW_KERNELS[input.dtype]
            grid = min(feat_dim, 12)
            # dw/db must be a VALID same-dtype pointer even when not requested;
            # use input_flat (tensor dtype) as the dummy -- NOT the fp32 save_mean.
            weight_ptr = weight if has_weight else input_flat
            dw_ptr = weight_grad if output_mask[1] else input_flat
            db_ptr = bias_grad if output_mask[2] else input_flat
            input_grad_flat = input_grad.reshape(-1)

            # `fn[grid]` JITFunction.run costs ~8-16us of pure python per call on
            # these tiny host-bound shapes. Bind the CompiledKernel once and replay
            # it through the flat launcher ABI afterwards. The key carries grid,
            # which participates in compilation on XPU; dtype is already
            # distinguished because each dtype uses a different `raw_kernel` object,
            # and `acquire` keys on the kfn too. Pointers are deliberately absent,
            # which is only sound because the kernels drop alignment specialization
            # (do_not_specialize_on_alignment above).
            key = (grid,)

            def _run_direct():
                # Direct `fn[grid]` -- runs the launch correctly AND returns the
                # CompiledKernel that flat replay binds. Also the fallback path.
                return raw_kernel[(grid,)](
                    grad_flat,
                    input_flat,
                    save_mean,
                    save_invstd,
                    weight_ptr,
                    input_grad_flat,
                    dw_ptr,
                    db_ptr,
                    batch_dim,
                    feat_dim,
                    spatial_dim,
                    count,
                    1 if has_weight else 0,
                    1,
                    1 if output_mask[1] else 0,
                    1 if output_mask[2] else 0,
                )

            launchers = _flat_launchers()
            with torch_device_fn.device(input.device):
                if launchers is None:  # triton without the launcher cache
                    _run_direct()
                else:
                    try:
                        launch, stream = launchers.acquire(raw_kernel, key)
                        if launch is None:
                            kernel = _run_direct()
                            launchers.bind(raw_kernel, key, kernel, (grid,))
                        else:
                            # FLAT ABI: the 16 non-constexpr params in signature
                            # order -- 8 pointers as `.data_ptr()` ints, then 8 ints.
                            launch(
                                stream,
                                grad_flat.data_ptr(),
                                input_flat.data_ptr(),
                                save_mean.data_ptr(),
                                save_invstd.data_ptr(),
                                weight_ptr.data_ptr(),
                                input_grad_flat.data_ptr(),
                                dw_ptr.data_ptr(),
                                db_ptr.data_ptr(),
                                batch_dim,
                                feat_dim,
                                spatial_dim,
                                count,
                                1 if has_weight else 0,
                                1,
                                1 if output_mask[1] else 0,
                                1 if output_mask[2] else 0,
                            )
                    except Exception as flat_e:  # any flat failure -> direct call
                        logger.debug(
                            "flat bn backward replay failed, using direct: %s",
                            flat_e,
                        )
                        _run_direct()
            return (
                input_grad.view_as(input),
                weight_grad,
                bias_grad,
            )
        except Exception as e:  # pragma: no cover - defensive fallback
            logger.debug("raw bn backward path failed, falling back: %s", e)

    if count <= BNB_FUSED_MAX_ELEMS:
        with torch_device_fn.device(input.device):
            batch_norm_backward_fused_kernel[(feat_dim,)](
                grad_flat,
                input_flat,
                save_mean,
                save_invstd,
                weight if has_weight else input_flat,
                input_grad if output_mask[0] else grad_flat,
                weight_grad if output_mask[1] else grad_flat,
                bias_grad if output_mask[2] else grad_flat,
                batch_dim,
                feat_dim,
                spatial_dim,
                HAS_WEIGHT=has_weight,
                IG_MASK=output_mask[0],
                WG_MASK=output_mask[1],
                BG_MASK=output_mask[2],
                TILE_S=128,
                NEED_MASK=(spatial_dim % 128) != 0,
                num_warps=4,
                buffer_size_limit=2048,
                isCloseVectorization=True,
            )
    else:
        tile_s, need_mask = _bn_train_tile_s(spatial_dim)
        partial_batch_dim = (
            triton.cdiv(batch_dim, 32) * 32 if batch_dim > 32 else batch_dim
        )
        if batch_dim > 32:
            part_t1 = torch.zeros(
                partial_batch_dim * feat_dim, device=input.device, dtype=torch.float32
            )
            part_t2 = torch.zeros_like(part_t1)
        else:
            part_t1 = torch.empty(
                partial_batch_dim * feat_dim, device=input.device, dtype=torch.float32
            )
            part_t2 = torch.empty_like(part_t1)
        term1 = torch.empty(feat_dim, device=input.device, dtype=torch.float32)
        term2 = torch.empty(feat_dim, device=input.device, dtype=torch.float32)
        with torch_device_fn.device(input.device):
            max_programs = 4096
            for slice_offset in range(0, n_slices, max_programs):
                slice_count = min(max_programs, n_slices - slice_offset)
                batch_norm_backward_stats_kernel[(slice_count,)](
                    grad_flat[slice_offset * spatial_dim :],
                    input_flat[slice_offset * spatial_dim :],
                    save_mean,
                    save_invstd,
                    part_t1[slice_offset:],
                    part_t2[slice_offset:],
                    feat_dim,
                    spatial_dim,
                    TILE_S=tile_s,
                    NEED_MASK=need_mask,
                    num_warps=4,
                    buffer_size_limit=2048,
                    isCloseVectorization=True,
                )
            combine_t1 = part_t1
            combine_t2 = part_t2
            combine_batch_dim = partial_batch_dim
            while combine_batch_dim > 32:
                reduced_batch_dim = triton.cdiv(combine_batch_dim, 32)
                if reduced_batch_dim > 32:
                    storage_batch_dim = triton.cdiv(reduced_batch_dim, 32) * 32
                else:
                    storage_batch_dim = triton.next_power_of_2(reduced_batch_dim)
                reduced_t1 = torch.zeros(
                    storage_batch_dim * feat_dim,
                    device=input.device,
                    dtype=torch.float32,
                )
                reduced_t2 = torch.zeros_like(reduced_t1)
                batch_norm_reduce_partials_kernel[(reduced_batch_dim * feat_dim,)](
                    combine_t1,
                    combine_t2,
                    reduced_t1,
                    reduced_t2,
                    combine_batch_dim,
                    feat_dim,
                    TILE_N=32,
                    num_warps=4,
                    buffer_size_limit=2048,
                    isCloseVectorization=True,
                )
                combine_t1 = reduced_t1
                combine_t2 = reduced_t2
                combine_batch_dim = storage_batch_dim
            batch_norm_backward_combine_kernel[(feat_dim,)](
                combine_t1,
                combine_t2,
                term1,
                term2,
                weight_grad if output_mask[1] else combine_t1,
                bias_grad if output_mask[2] else combine_t2,
                combine_batch_dim,
                feat_dim,
                WG_MASK=output_mask[1],
                BG_MASK=output_mask[2],
                TILE_N=triton.next_power_of_2(combine_batch_dim),
                num_warps=4,
                buffer_size_limit=2048,
                isCloseVectorization=True,
            )
            if output_mask[0]:
                input_grad_flat = input_grad.reshape(-1)
                for slice_offset in range(0, n_slices, max_programs):
                    slice_count = min(max_programs, n_slices - slice_offset)
                    batch_norm_backward_grad_kernel[(slice_count,)](
                        grad_flat[slice_offset * spatial_dim :],
                        input_flat[slice_offset * spatial_dim :],
                        save_mean,
                        save_invstd,
                        term1,
                        term2,
                        weight if has_weight else input_flat,
                        input_grad_flat[slice_offset * spatial_dim :],
                        feat_dim,
                        spatial_dim,
                        count,
                        HAS_WEIGHT=has_weight,
                        TILE_S=tile_s,
                        NEED_MASK=need_mask,
                        num_warps=4,
                        buffer_size_limit=2048,
                        isCloseVectorization=True,
                    )

    return (
        input_grad.view_as(input) if input_grad is not None else input_grad,
        weight_grad,
        bias_grad,
    )
