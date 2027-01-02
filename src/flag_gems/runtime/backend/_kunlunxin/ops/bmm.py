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

import functools
import logging

import torch
import triton
import triton.language as tl

# from flag_gems import runtime
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry
from flag_gems.utils import triton_lang_extension as ext
from flag_gems.utils.gemm_contract import matrix_contract

logger = logging.getLogger(__name__)


def heur_group_m(args):
    if args["TILE_M"] > args["TILE_N"]:
        return 1
    else:
        return (args["M"] + args["TILE_M"] - 1) // args["TILE_M"]


def heur_divisible_m(args):
    return args["M"] % args["TILE_M"] == 0


def heur_divisible_n(args):
    return args["N"] % args["TILE_N"] == 0


def heur_divisible_k(args):
    return args["K"] % args["TILE_K"] == 0


autotune_decorator = triton.autotune(
    configs=[
        triton.Config({"TILE_M": 256, "TILE_N": 256, "TILE_K": 256}),
        triton.Config({"TILE_M": 256, "TILE_N": 256, "TILE_K": 128}),
        triton.Config({"TILE_M": 128, "TILE_N": 128, "TILE_K": 128}),
        triton.Config({"TILE_M": 16, "TILE_N": 16, "TILE_K": 16}),  # 适配小矩阵
    ],
    key=["M", "N", "K"],
)


@libentry()
@autotune_decorator
@triton.heuristics(
    {
        "GROUP_M": heur_group_m,
        "DIVISIBLE_M": heur_divisible_m,
        "DIVISIBLE_N": heur_divisible_n,
        "DIVISIBLE_K": heur_divisible_k,
    }
)
@triton.jit
def bmm_kernel(
    A,
    B,
    O,
    M,
    N,
    K,
    TILE_M: tl.constexpr,
    TILE_N: tl.constexpr,
    TILE_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    DIVISIBLE_M: tl.constexpr,
    DIVISIBLE_N: tl.constexpr,
    DIVISIBLE_K: tl.constexpr,
):
    # batch offsets
    pid_b = ext.program_id(2)
    A += pid_b * M * K
    B += pid_b * K * N
    O += pid_b * M * N

    pidx = ext.program_id(0)
    pidy = ext.program_id(1)

    if GROUP_M == 1:
        pid_m, pid_n = pidx, pidy
    else:
        # reorder CTAs
        gridx = ext.num_programs(0)
        gridy = ext.num_programs(1)
        pid = pidx + pidy * gridx

        num_CTA_per_group = gridy * GROUP_M

        group_id = pid // num_CTA_per_group
        inner_group_id = pid % num_CTA_per_group
        GROUP_SIZE = tl.where(
            (group_id * GROUP_M + GROUP_M) > gridx, gridx % GROUP_M, GROUP_M
        )
        pid_m = group_id * GROUP_M + inner_group_id % GROUP_SIZE
        pid_n = inner_group_id // GROUP_SIZE

    offs_m = pid_m * TILE_M + tl.arange(0, TILE_M)
    offs_n = pid_n * TILE_N + tl.arange(0, TILE_N)
    offs_k = tl.arange(0, TILE_K)

    if not DIVISIBLE_M:
        mask_m = offs_m < M
    if not DIVISIBLE_N:
        mask_n = offs_n < N

    a_ptrs = A + offs_m[:, None] * K + offs_k[None, :]
    b_ptrs = B + offs_k[:, None] * N + offs_n[None, :]
    o_ptrs = O + offs_m[:, None] * N + offs_n[None, :]

    num_iters = tl.cdiv(K, TILE_K)
    o = tl.zeros((TILE_M, TILE_N), dtype=tl.float32)
    for k in range(0, num_iters):
        if DIVISIBLE_K:
            if DIVISIBLE_M:
                mask_a = tl.full([TILE_M, TILE_K], value=1, dtype=tl.int1)
            else:
                mask_a = mask_m[:, None]
            if DIVISIBLE_N:
                mask_b = tl.full([TILE_K, TILE_N], value=1, dtype=tl.int1)
            else:
                mask_b = mask_n[None, :]
        else:
            mask_k_row = offs_k[None, :] < K - k * TILE_K
            mask_k_col = offs_k[:, None] < K - k * TILE_K
            if DIVISIBLE_M:
                mask_a = mask_k_row
            else:
                mask_a = mask_m[:, None] & mask_k_row
            if DIVISIBLE_N:
                mask_b = mask_k_col
            else:
                mask_b = mask_k_col & mask_n[None, :]

        a = tl.load(a_ptrs, mask_a, other=0.0)
        b = tl.load(b_ptrs, mask_b, other=0.0)

        a_ptrs += TILE_K
        b_ptrs += TILE_K * N

        o += tl.dot(a, b, allow_tf32=False)

    if DIVISIBLE_M and DIVISIBLE_N:
        mask_c = tl.full([TILE_M, TILE_N], value=1, dtype=tl.int1)
    elif DIVISIBLE_M and not DIVISIBLE_N:
        mask_c = mask_n[None, :]
    elif not DIVISIBLE_M and DIVISIBLE_N:
        mask_c = mask_m[:, None]
    else:
        mask_c = mask_m[:, None] & mask_n[None, :]
    tl.store(o_ptrs, o, mask_c)


def _check_bmm_shapes(A, B, out=None):
    if (
        A.shape[0] != B.shape[0]
        or A.shape[2] != B.shape[1]
        or (out is not None and out.shape[0] != A.shape[0])
    ):
        raise RuntimeError("incompatible matrix dimensions")


def _bmm_forward(A, B):
    _check_bmm_shapes(A, B)
    batch, M, K = A.shape
    _, _, N = B.shape
    A = A.contiguous()
    B = B.contiguous()
    out = torch.empty((batch, M, N), dtype=A.dtype, device=A.device)

    if K == 0:
        # The tiled kernel has no K iteration to run here, and the XPU
        # compiler leaves the accumulator undefined, so fill the empty-sum
        # result explicitly.
        if batch > 0 and M > 0 and N > 0:
            stride_cb, stride_cm, stride_cn = out.stride()
            with torch_device_fn.device(A.device):
                _bmm_out_zero_kernel[(M, batch)](
                    out,
                    N,
                    stride_cb,
                    stride_cm,
                    stride_cn,
                    BLOCK_N=256,
                    num_warps=4,
                )
        return out

    grid_fn = lambda meta: (
        triton.cdiv(meta["M"], meta["TILE_M"]),
        triton.cdiv(meta["N"], meta["TILE_N"]),
        batch,
    )
    with torch_device_fn.device(A.device):
        bmm_kernel[grid_fn](A, B, out, M, N, K)
    return out


def _unit_inner_stride(t):
    return t.stride(1) == 1 or t.stride(2) == 1


def _empty_grad(shape, dtype, device):
    return torch.empty(shape, dtype=dtype, device=device)


_FUSED_GRAD_LAUNCHERS = {}


def _fused_matrix_grad(A, B, grad, need_a, need_b):
    import triton as _triton

    from flag_gems.ops.bmm import _bind_matrix_launch, _matrix_gradients_kernel

    ga = None
    gb = None
    want_a = need_a
    want_b = need_b
    if want_a:
        if A.numel() == 0:
            ga = _empty_grad(A.shape, A.dtype, A.device)
            want_a = False
        elif grad.shape[2] == 0:
            ga = torch.zeros(A.shape, dtype=A.dtype, device=A.device)
            want_a = False
    if want_b:
        if B.numel() == 0:
            gb = _empty_grad(B.shape, B.dtype, B.device)
            want_b = False
        elif grad.shape[1] == 0:
            gb = torch.zeros(B.shape, dtype=B.dtype, device=B.device)
            want_b = False
    if not (want_a or want_b):
        return ga, gb

    if not (
        _unit_inner_stride(A) and _unit_inner_stride(B) and _unit_inner_stride(grad)
    ):
        A = A.detach().contiguous()
        B = B.detach().contiguous()
        grad = grad.detach().contiguous()

    batch, m, k = A.shape
    n = B.shape[2]
    flags = (want_a, want_b, False)
    meta = (batch, m, k, n, *A.stride(), *B.stride(), *grad.stride())
    tile = 256 if min(m, k, n) >= 256 else 128
    num_warps = 8 if tile == 256 else 4
    num_stages = 2
    grid = batch * (
        (_triton.cdiv(m, tile) * _triton.cdiv(k, tile) if want_a else 0)
        + (_triton.cdiv(k, tile) * _triton.cdiv(n, tile) if want_b else 0)
    )
    key = (A.dtype, A.device.index, meta, flags, tile, num_warps, num_stages)
    launch = _FUSED_GRAD_LAUNCHERS.get(key)
    if launch is None:
        shape_a = (batch, m, k)
        shape_b = (batch, k, n)
        ga_t = torch.empty(shape_a, dtype=A.dtype, device=A.device)
        gb_t = torch.empty(shape_b, dtype=B.dtype, device=B.device)
        kernel = _matrix_gradients_kernel[(grid,)](
            A,
            B,
            grad,
            ga_t,
            gb_t,
            None,
            meta,
            1.0,
            1.0,
            want_a,
            want_b,
            False,
            tile,
            tile,
            32,
            num_warps=num_warps,
            num_stages=num_stages,
        )
        launch = _bind_matrix_launch(
            kernel,
            grid,
            meta,
            1.0,
            1.0,
            flags,
            tile,
            A.dtype,
            A.device,
            (shape_a, shape_b, None),
            None,
        )
        if len(_FUSED_GRAD_LAUNCHERS) >= 256:
            _FUSED_GRAD_LAUNCHERS.pop(next(iter(_FUSED_GRAD_LAUNCHERS)))
        _FUSED_GRAD_LAUNCHERS[key] = launch
    res_a, res_b, _ = launch(A, B, grad)
    if want_a:
        ga = res_a
    if want_b:
        gb = res_b
    return ga, gb


class BmmFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, A, B):
        ctx.save_for_backward(A, B)
        return _bmm_forward(A, B)

    @staticmethod
    def backward(ctx, grad):
        if torch.is_grad_enabled():
            return BmmFunction._backward_once(ctx, grad)
        return BmmFunction._backward_impl(ctx, grad)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def _backward_once(ctx, grad):
        return BmmFunction._backward_impl(ctx, grad)

    @staticmethod
    def _backward_impl(ctx, grad):
        A, B = ctx.saved_tensors
        need_a, need_b = ctx.needs_input_grad
        return _fused_matrix_grad(A, B, grad, need_a, need_b)


@matrix_contract(3, handle_empty=False)
def bmm(A, B):
    logger.debug("GEMS_KUNLUNXIN BMM")
    if torch.is_grad_enabled() and (A.requires_grad or B.requires_grad):
        return BmmFunction.apply(A, B)
    return _bmm_forward(A, B)


# --- p80 bmm_out candidate (source sha256 5ac9a90de16e6b61fc5491c2f302434542d42a6321044c49c4437469d803a398) ---


@triton.jit
def _bmm_out_kernel(
    A,
    Bm,
    C,
    M,
    N,
    K,
    stride_ab,
    stride_am,
    stride_ak,
    stride_bb,
    stride_bk,
    stride_bn,
    stride_cb,
    stride_cm,
    stride_cn,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    SUPER: tl.constexpr,
    SUPER_M: tl.constexpr,
    SUPER_N: tl.constexpr,
    TRANSPOSED: tl.constexpr,
    NO_MASK: tl.constexpr,
    HINTS: tl.constexpr,
):
    pid = tl.program_id(0)
    pid_b = tl.program_id(1)

    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    if SUPER:
        # 2-D super-block rasterization: consecutive tiles of one core come
        # from a SUPER_M x SUPER_N tile rectangle, so both operands are reused.
        num_super_n = num_pid_n // SUPER_N
        super_id = pid // (SUPER_M * SUPER_N)
        pid_in = pid % (SUPER_M * SUPER_N)
        sid_m = super_id // num_super_n
        sid_n = super_id % num_super_n
        pid_m = sid_m * SUPER_M + pid_in // SUPER_N
        pid_n = sid_n * SUPER_N + pid_in % SUPER_N
    else:
        num_pid_in_group = GROUP_M * num_pid_n
        group_id = pid // num_pid_in_group
        first_pid_m = group_id * GROUP_M
        group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
        pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
        pid_n = (pid % num_pid_in_group) // group_size_m

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    if HINTS:
        # Only truthful for the row-major contiguous tiles used by the
        # unmasked fast path; strided views need plain offsets.
        offs_m = tl.max_contiguous(tl.multiple_of(offs_m, BLOCK_M), BLOCK_M)
        offs_n = tl.max_contiguous(tl.multiple_of(offs_n, BLOCK_N), BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    a_ptrs = (
        A
        + pid_b * stride_ab
        + (offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak)
    )
    b_ptrs = (
        Bm
        + pid_b * stride_bb
        + (offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn)
    )

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    if NO_MASK:
        for k0 in range(0, tl.cdiv(K, BLOCK_K)):
            a = tl.load(a_ptrs)
            b = tl.load(b_ptrs)
            acc = tl.dot(a, b, acc, allow_tf32=False)
            a_ptrs += BLOCK_K * stride_ak
            b_ptrs += BLOCK_K * stride_bk
    else:
        for k0 in range(0, tl.cdiv(K, BLOCK_K)):
            k_rem = K - k0 * BLOCK_K
            a_mask = (offs_m[:, None] < M) & (offs_k[None, :] < k_rem)
            b_mask = (offs_k[:, None] < k_rem) & (offs_n[None, :] < N)
            a = tl.load(a_ptrs, mask=a_mask, other=0.0)
            b = tl.load(b_ptrs, mask=b_mask, other=0.0)
            acc = tl.dot(a, b, acc, allow_tf32=False)
            a_ptrs += BLOCK_K * stride_ak
            b_ptrs += BLOCK_K * stride_bk

    base = C + pid_b * stride_cb
    if TRANSPOSED:
        # innermost out stride is stride_cm, so store the transposed tile
        c_ptrs = base + offs_n[:, None] * stride_cn + offs_m[None, :] * stride_cm
        if NO_MASK:
            tl.store(c_ptrs, tl.trans(acc).to(C.dtype.element_ty))
        else:
            c_mask = (offs_n[:, None] < N) & (offs_m[None, :] < M)
            tl.store(c_ptrs, tl.trans(acc).to(C.dtype.element_ty), mask=c_mask)
    else:
        c_ptrs = base + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
        if NO_MASK:
            tl.store(c_ptrs, acc.to(C.dtype.element_ty))
        else:
            c_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
            tl.store(c_ptrs, acc.to(C.dtype.element_ty), mask=c_mask)


@triton.jit
def _bmm_out_zero_kernel(
    C,
    N,
    stride_cb,
    stride_cm,
    stride_cn,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_b = tl.program_id(1)
    row = C + pid_b * stride_cb + pid_m * stride_cm
    zeros = tl.zeros((BLOCK_N,), dtype=C.dtype.element_ty)
    for n0 in range(0, tl.cdiv(N, BLOCK_N)):
        offs_n = n0 * BLOCK_N + tl.arange(0, BLOCK_N)
        tl.store(row + offs_n * stride_cn, zeros, mask=offs_n < N)


@functools.lru_cache(maxsize=128)
def _bmm_out_config(dtype, M, N, K):
    """Launch tiles for bmm_out; depends only on dtype and static shape."""
    if dtype == torch.float16 and M % 512 == 0 and N % 512 == 0 and K % 256 == 0:
        # 512-wide tiles win on this backend for large fp16 GEMMs.
        BLOCK_M = 512
        BLOCK_N = 512
        BLOCK_K = 256
        num_stages = 1
        use_hints = False
    else:
        if M % 256 == 0 and N % 256 == 0:
            BLOCK_M = 256
            BLOCK_N = 256
        else:
            BLOCK_M = 128
            BLOCK_N = 128

        if dtype == torch.bfloat16 and BLOCK_M == 256 and K % 512 == 0:
            BLOCK_K = 512
            num_stages = 1
        elif K % 256 == 0:
            BLOCK_K = 256
            num_stages = 2
        elif K % 128 == 0:
            BLOCK_K = 128
            num_stages = 2
        else:
            BLOCK_K = 64
            num_stages = 3
        use_hints = True

    num_warps = 8
    no_mask = (M % BLOCK_M == 0) and (N % BLOCK_N == 0) and (K % BLOCK_K == 0)
    num_pid_m = (M + BLOCK_M - 1) // BLOCK_M
    num_pid_n = (N + BLOCK_N - 1) // BLOCK_N
    if use_hints and num_pid_m % 4 == 0 and num_pid_n % 4 == 0:
        SUPER_M = 4
        SUPER_N = 4
        super_mode = True
    else:
        SUPER_M = 1
        SUPER_N = 1
        super_mode = False
    return (
        BLOCK_M,
        BLOCK_N,
        BLOCK_K,
        num_warps,
        num_stages,
        no_mask,
        use_hints,
        super_mode,
        SUPER_M,
        SUPER_N,
        num_pid_m * num_pid_n,
    )


def _bmm_out_launch(A, B, out, batch, M, N, K):
    if K == 0:
        stride_cb, stride_cm, stride_cn = out.stride()
        with torch_device_fn.device(A.device):
            _bmm_out_zero_kernel[(M, batch)](
                out,
                N,
                stride_cb,
                stride_cm,
                stride_cn,
                BLOCK_N=256,
                num_warps=4,
            )
        return

    stride_ab, stride_am, stride_ak = A.stride()
    stride_bb, stride_bk, stride_bn = B.stride()
    stride_cb, stride_cm, stride_cn = out.stride()
    (
        BLOCK_M,
        BLOCK_N,
        BLOCK_K,
        num_warps,
        num_stages,
        no_mask,
        use_hints,
        super_mode,
        SUPER_M,
        SUPER_N,
        num_tiles,
    ) = _bmm_out_config(A.dtype, M, N, K)
    hints = (
        use_hints
        and no_mask
        and A.is_contiguous()
        and B.is_contiguous()
        and out.is_contiguous()
    )
    grid = (num_tiles, batch)
    with torch_device_fn.device(A.device):
        _bmm_out_kernel[grid](
            A,
            B,
            out,
            M,
            N,
            K,
            stride_ab,
            stride_am,
            stride_ak,
            stride_bb,
            stride_bk,
            stride_bn,
            stride_cb,
            stride_cm,
            stride_cn,
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
            BLOCK_K=BLOCK_K,
            GROUP_M=8,
            SUPER=super_mode,
            SUPER_M=SUPER_M,
            SUPER_N=SUPER_N,
            TRANSPOSED=(stride_cn != 1 and stride_cm == 1),
            NO_MASK=no_mask,
            HINTS=hints,
            num_warps=num_warps,
            num_stages=num_stages,
        )


@matrix_contract(3, out=True, contiguous_out=True, handle_empty=False)
def bmm_out(A, B, out):
    logger.debug("GEMS_KUNLUNXIN BMM_OUT")
    _check_bmm_shapes(A, B, out)
    batch, M, K = A.shape
    _, _, N = B.shape
    if batch == 0 or M == 0 or N == 0:
        return out
    _bmm_out_launch(A, B, out, batch, M, N, K)
    return out
