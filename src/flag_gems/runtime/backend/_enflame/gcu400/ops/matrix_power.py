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

import logging

import torch
import triton
import triton.language as tl

from flag_gems.utils import libentry

logger = logging.getLogger(__name__)

# GCU400 cluster DSM budget shared by staged A/B tiles and the fp32 accumulator.
_DSM_LIMIT_BYTES = 512 * 1024
_DSM_HARD_LIMIT_BYTES = 917504
_GRID_CAP = 48
_WS_GRID_CAP = 24

try:
    from torch_gcu._C import _gcu_getCurrentRawStream as _get_raw_stream
except Exception:  # noqa: B902
    _get_raw_stream = None

_LAUNCH_CACHE = {}


def _launch_hooks_clear():
    try:
        runtime_knobs = triton.knobs.runtime
        hooks = (
            runtime_knobs.launch_enter_hook,
            runtime_knobs.launch_exit_hook,
        )
    except Exception:  # noqa: B902
        return False
    for hook in hooks:
        if hook is None:
            continue
        calls = getattr(hook, "calls", None)
        if calls:
            return False
        if calls is None:
            return False
    return True


def _fit_num_stages(block_m, block_n, block_k, elem_bytes, num_stages):
    while num_stages > 1:
        staged = (block_m * block_k + block_k * block_n) * elem_bytes * num_stages
        if staged <= _DSM_LIMIT_BYTES:
            break
        num_stages -= 1
    return num_stages


def _fit_num_stages_with_acc(block_m, block_n, block_k, elem_bytes, num_stages):
    acc_bytes = block_m * block_n * 4
    for stages in range(min(4, num_stages), 0, -1):
        staged = (block_m * block_k + block_k * block_n) * elem_bytes * stages
        if acc_bytes + staged <= _DSM_HARD_LIMIT_BYTES:
            return stages
    return 1


def _masked_safe_tiles(block_m, block_n, block_k, num_warps, M, N, K, elem_bytes):
    # GCU400 miscomputes masked epilogues whose store tile exceeds 128 on M/N
    # or whose BLOCK_K exceeds 128, so cap every masked path at 128.
    block_m = min(block_m, 128)
    block_n = min(block_n, 128)
    block_k = min(block_k, 128)
    num_stages = _fit_num_stages(block_m, block_n, block_k, elem_bytes, 3)
    even = M % block_m == 0 and N % block_n == 0 and K % block_k == 0
    return block_m, block_n, block_k, num_warps, num_stages, even, False, _GRID_CAP


def _select_bmm_config(M, N, K, dtype):
    big = max(M, N, K)
    warp_specialize = False
    if dtype == torch.float32:
        if big >= 2048:
            block_m, block_n, block_k, num_warps, num_stages = 256, 256, 128, 4, 2
            warp_specialize = True
            grid_cap = _WS_GRID_CAP
        elif big >= 1024:
            block_m, block_n, block_k, num_warps, num_stages = 128, 128, 128, 2, 2
            warp_specialize = True
            grid_cap = _GRID_CAP
        elif big >= 512:
            block_m, block_n, block_k, num_warps, num_stages = 256, 128, 128, 2, 3
            grid_cap = _GRID_CAP
        elif big >= 256:
            block_m, block_n, block_k, num_warps, num_stages = 64, 64, 128, 2, 2
            grid_cap = _GRID_CAP
        else:
            block_m, block_n, block_k, num_warps, num_stages = 64, 64, 32, 4, 3
            grid_cap = _GRID_CAP
        elem_bytes = 4
        if big >= 2048:
            num_stages = _fit_num_stages_with_acc(
                block_m, block_n, block_k, elem_bytes, num_stages
            )
    else:
        if big >= 2048:
            block_m, block_n, block_k, num_warps, num_stages = 256, 256, 256, 4, 2
            warp_specialize = True
            grid_cap = _WS_GRID_CAP
            num_stages = _fit_num_stages_with_acc(
                block_m, block_n, block_k, 2, num_stages
            )
        elif big >= 512:
            block_m, block_n, block_k, num_warps, num_stages = 256, 128, 256, 2, 3
            grid_cap = _GRID_CAP
        elif big >= 256:
            block_m, block_n, block_k, num_warps, num_stages = 64, 128, 128, 1, 2
            grid_cap = _GRID_CAP
        else:
            block_m, block_n, block_k, num_warps, num_stages = 64, 64, 32, 4, 3
            grid_cap = _GRID_CAP
        elem_bytes = 2

    block_m = min(block_m, max(64, 1 << (M - 1).bit_length()))
    block_n = min(block_n, max(64, 1 << (N - 1).bit_length()))
    block_k = min(block_k, max(16, 1 << (K - 1).bit_length()))
    even = M % block_m == 0 and N % block_n == 0 and K % block_k == 0
    if not even:
        warp_specialize = False
        return _masked_safe_tiles(
            block_m, block_n, block_k, num_warps, M, N, K, elem_bytes
        )
    return (
        block_m,
        block_n,
        block_k,
        num_warps,
        num_stages,
        even,
        warp_specialize,
        grid_cap,
    )


@libentry()
@triton.jit
def bmm_kernel(
    A,
    B,
    C,
    Batch,
    M,
    N,
    K,
    stride_ab: tl.constexpr,
    stride_am: tl.constexpr,
    stride_ak: tl.constexpr,
    stride_bb: tl.constexpr,
    stride_bk: tl.constexpr,
    stride_bn: tl.constexpr,
    stride_cb: tl.constexpr,
    stride_cm: tl.constexpr,
    stride_cn: tl.constexpr,
    dot_out_dtype: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    EVEN: tl.constexpr,
    WARP_SPECIALIZE: tl.constexpr,
    GRID_2D: tl.constexpr,
):
    if GRID_2D:
        start = 0
        end = 1
        step = 1
    else:
        pid = tl.program_id(0)
        total_tiles = Batch * tl.cdiv(M, BLOCK_M) * tl.cdiv(N, BLOCK_N)
        start = pid
        end = total_tiles
        step = tl.num_programs(0)
    for tile_id in tl.range(start, end, step, warp_specialize=WARP_SPECIALIZE):
        if GRID_2D:
            pid_m = tl.program_id(0)
            pid_n = tl.program_id(1)
            pid_b = tl.program_id(2)
        else:
            grid_m = tl.cdiv(M, BLOCK_M)
            grid_n = tl.cdiv(N, BLOCK_N)
            tiles_per_batch = grid_m * grid_n
            pid_b = tile_id // tiles_per_batch
            pid_mn = tile_id % tiles_per_batch

            width = GROUP_M * grid_n
            group_id = pid_mn // width
            group_size = min(grid_m - group_id * GROUP_M, GROUP_M)
            pid_m = group_id * GROUP_M + (pid_mn % group_size)
            pid_n = (pid_mn % width) // group_size

        a_bp = tl.make_block_ptr(
            base=A + pid_b * stride_ab,
            shape=(M, K),
            strides=(stride_am, stride_ak),
            offsets=(pid_m * BLOCK_M, 0),
            block_shape=(BLOCK_M, BLOCK_K),
            order=(1, 0),
        )
        b_bp = tl.make_block_ptr(
            base=B + pid_b * stride_bb,
            shape=(K, N),
            strides=(stride_bk, stride_bn),
            offsets=(0, pid_n * BLOCK_N),
            block_shape=(BLOCK_K, BLOCK_N),
            order=(1, 0),
        )

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=dot_out_dtype)
        # EVEN is compile-time so only one loop variant is emitted; a runtime
        # branch around tl.dot degrades it to scalar compute.
        if EVEN:
            for _ in range(0, tl.cdiv(K, BLOCK_K)):
                a = tl.load(a_bp)
                b = tl.load(b_bp)
                acc += tl.dot(a, b, out_dtype=dot_out_dtype, allow_tf32=False)
                a_bp = tl.advance(a_bp, (0, BLOCK_K))
                b_bp = tl.advance(b_bp, (BLOCK_K, 0))
        else:
            for _ in range(0, tl.cdiv(K, BLOCK_K)):
                a = tl.load(a_bp, boundary_check=(0, 1), padding_option="zero")
                b = tl.load(b_bp, boundary_check=(0, 1), padding_option="zero")
                acc += tl.dot(a, b, out_dtype=dot_out_dtype, allow_tf32=False)
                a_bp = tl.advance(a_bp, (0, BLOCK_K))
                b_bp = tl.advance(b_bp, (BLOCK_K, 0))

        o_bp = tl.make_block_ptr(
            base=C + pid_b * stride_cb,
            shape=(M, N),
            strides=(stride_cm, stride_cn),
            offsets=(pid_m * BLOCK_M, pid_n * BLOCK_N),
            block_shape=(BLOCK_M, BLOCK_N),
            order=(1, 0),
        )
        o = acc.to(C.dtype.element_ty)
        if EVEN:
            tl.store(o_bp, o)
        else:
            tl.store(o_bp, o, boundary_check=(0, 1))


def _build_launch_cache_entry(
    result,
    grid,
    dot_out_dtype,
    block_m,
    block_n,
    block_k,
    group_m,
    even,
    warp_specialize,
    grid_2d,
):
    if (
        _get_raw_stream is None
        or not isinstance(result, tuple)
        or len(result) != 2
        or not 1 <= len(grid) <= 3
    ):
        return None
    if len(grid) == 1:
        grid = (grid[0], 1, 1)
    elif len(grid) == 2:
        grid = (grid[0], grid[1], 1)
    try:
        kernel = result[0]
        kernel._init_handles()
        function = kernel.function
        if function is None:
            return None
        return (
            kernel,
            kernel.run,
            function,
            kernel.packed_metadata,
            grid[0],
            grid[1],
            grid[2],
            dot_out_dtype,
            block_m,
            block_n,
            block_k,
            group_m,
            even,
            warp_specialize,
            grid_2d,
        )
    except Exception:  # noqa: B902
        return None


def _launch_bmm(A, B, out, Batch, M, N, K):
    device_index = A.device.index
    if device_index is None:
        device_index = 0
    aligned = ((A.data_ptr() | B.data_ptr() | out.data_ptr()) & 15) == 0
    contiguous = A.is_contiguous() and B.is_contiguous() and out.is_contiguous()
    key = (device_index, A.dtype, Batch, M, N, K, aligned, contiguous)
    entry = _LAUNCH_CACHE.get(key) if (contiguous and aligned) else None
    if entry is not None and _launch_hooks_clear():
        stream = _get_raw_stream(device_index)
        (
            _kernel,
            launcher,
            function,
            packed_metadata,
            grid_x,
            grid_y,
            grid_z,
            dot_out_dtype,
            block_m,
            block_n,
            block_k,
            group_m,
            even,
            warp_specialize,
            grid_2d,
        ) = entry
        launcher(
            grid_x,
            grid_y,
            grid_z,
            stream,
            function,
            packed_metadata,
            None,
            None,
            None,
            A,
            B,
            out,
            Batch,
            M,
            N,
            K,
            M * K,
            K,
            1,
            K * N,
            N,
            1,
            M * N,
            N,
            1,
            dot_out_dtype,
            block_m,
            block_n,
            block_k,
            group_m,
            even,
            warp_specialize,
            grid_2d,
        )
        return

    a_strides = A.stride()
    b_strides = B.stride()
    o_strides = out.stride()

    (
        block_m,
        block_n,
        block_k,
        num_warps,
        num_stages,
        even,
        warp_specialize,
        grid_cap,
    ) = _select_bmm_config(M, N, K, A.dtype)
    grid_m = triton.cdiv(M, block_m)
    grid_n = triton.cdiv(N, block_n)
    grid_2d = not warp_specialize and grid_m <= 65535 and grid_n <= 255 and Batch <= 255
    if grid_2d:
        grid = (grid_m, grid_n, Batch)
    else:
        total_tiles = Batch * grid_m * grid_n
        grid = (min(total_tiles, grid_cap),)
    dot_out_dtype = tl.float64 if A.dtype == torch.float64 else tl.float32
    group_m = 2 if warp_specialize and A.dtype != torch.float32 else 4
    args = (
        A,
        B,
        out,
        Batch,
        M,
        N,
        K,
        a_strides[0],
        a_strides[1],
        a_strides[2],
        b_strides[0],
        b_strides[1],
        b_strides[2],
        o_strides[0],
        o_strides[1],
        o_strides[2],
    )
    try:
        result = bmm_kernel[grid](
            *args,
            dot_out_dtype=dot_out_dtype,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            BLOCK_K=block_k,
            GROUP_M=group_m,
            EVEN=even,
            WARP_SPECIALIZE=warp_specialize,
            GRID_2D=grid_2d,
            num_warps=num_warps,
            num_stages=num_stages,
        )
    except triton.runtime.errors.OutOfResources:
        block_m, block_n, block_k, num_warps, num_stages = 64, 64, 64, 4, 2
        even = M % block_m == 0 and N % block_n == 0 and K % block_k == 0
        grid_m = triton.cdiv(M, block_m)
        grid_n = triton.cdiv(N, block_n)
        grid_2d = grid_m <= 65535 and grid_n <= 255 and Batch <= 255
        if grid_2d:
            grid = (grid_m, grid_n, Batch)
        else:
            total_tiles = Batch * grid_m * grid_n
            grid = (min(total_tiles, _GRID_CAP),)
        group_m = 4
        warp_specialize = False
        result = bmm_kernel[grid](
            *args,
            dot_out_dtype=dot_out_dtype,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            BLOCK_K=block_k,
            GROUP_M=group_m,
            EVEN=even,
            WARP_SPECIALIZE=warp_specialize,
            GRID_2D=grid_2d,
            num_warps=num_warps,
            num_stages=num_stages,
        )
    cache_entry = _build_launch_cache_entry(
        result,
        grid,
        dot_out_dtype,
        block_m,
        block_n,
        block_k,
        group_m,
        even,
        warp_specialize,
        grid_2d,
    )
    if cache_entry is not None and contiguous and aligned:
        _LAUNCH_CACHE[key] = cache_entry


def _bmm(A, B, out=None):
    """Batched matrix multiply for contiguous 3D tensors of shape (batch, M, K) x (batch, K, N)."""
    batch, M, K = A.shape
    N = B.shape[2]
    if out is None:
        out = torch.empty((batch, M, N), dtype=A.dtype, device=A.device)
    _launch_bmm(A, B, out, batch, M, N, K)
    return out


def _matrix_power(A, n, dest=None):
    """Compute A ** n for a batched square matrix using the Triton bmm kernel.

    ``A`` is expected to be a contiguous 3D tensor of shape (batch, M, M).
    When ``dest`` is given (contiguous, non-aliasing), the final bmm writes
    its result directly into it, saving one full-matrix copy.
    """
    batch, M, _ = A.shape

    if n == 0:
        eye = torch.eye(M, dtype=A.dtype, device=A.device)
        eye = eye.unsqueeze(0).expand(batch, M, M)
        if dest is not None:
            dest.copy_(eye)
            return dest
        return eye.contiguous()

    if n < 0:
        # A ** (-k) == inv(A) ** k. Matrix inversion has no efficient Triton
        # equivalent here, so obtain the inverse through an LU factorization
        # and a solve against the identity.
        eye = (
            torch.eye(M, dtype=A.dtype, device=A.device)
            .unsqueeze(0)
            .expand(batch, M, M)
            .contiguous()
        )
        lu, pivots = torch.linalg.lu_factor(A)
        A = torch.linalg.lu_solve(lu, pivots, eye).contiguous()
        n = -n

    if n == 1:
        if dest is not None:
            dest.copy_(A)
            return dest
        return A.clone()

    # Binary exponentiation (repeated squaring) via batched matmuls. Count the
    # launches up front so the final bmm can write straight into ``dest``.
    total_bmm = (n.bit_length() - 1) + (bin(n).count("1") - 1)
    launched = 0
    result = None
    base = A
    spare = None
    while n > 0:
        if n & 1:
            if result is None:
                result = base
            else:
                launched += 1
                if launched == total_bmm and dest is not None:
                    target = dest
                else:
                    target = spare
                    spare = None
                    if target is result or target is base or target is A:
                        target = None
                previous = result
                result = _bmm(result, base, out=target)
                if (
                    spare is None
                    and previous is not A
                    and previous is not result
                    and previous is not base
                ):
                    spare = previous
        n >>= 1
        if n > 0:
            launched += 1
            if launched == total_bmm and dest is not None:
                target = dest
            else:
                target = spare
                spare = None
                if target is base or target is A or target is result:
                    target = None
            previous = base
            base = _bmm(base, base, out=target)
            if (
                spare is None
                and previous is not A
                and previous is not base
                and previous is not result
            ):
                spare = previous
    return result


def _validate_matrix_power_args(A):
    assert A.ndim >= 2, "matrix_power expects a tensor of at least 2 dimensions"
    assert A.shape[-1] == A.shape[-2], "matrix_power expects square matrices"
    assert A.dtype in [
        torch.float16,
        torch.bfloat16,
        torch.float32,
        torch.float64,
    ], f"matrix_power only supports float16, bfloat16, float32, float64, got {A.dtype}"


def _dest_writable(out, A):
    # The final bmm reads its operand buffers while writing ``dest``; reject
    # any ``out`` that could overlap the input storage, plus shape/dtype/
    # contiguity mismatches, so the copy-based fallback stays available.
    if out.shape != A.shape or out.dtype != A.dtype or out.device != A.device:
        return False
    if not out.is_contiguous():
        return False
    if out.data_ptr() == A.data_ptr():
        return False
    if out.untyped_storage().data_ptr() == A.untyped_storage().data_ptr():
        return False
    return True


def matrix_power(A, n):
    logger.debug("GEMS_ENFLAME_GCU400 MATRIX_POWER")
    _validate_matrix_power_args(A)

    M = A.shape[-1]
    batch_shape = A.shape[:-2]
    A3 = A.reshape(-1, M, M).contiguous()

    out = _matrix_power(A3, n)
    return out.reshape(*batch_shape, M, M)


def matrix_power_out(A, n, *, out):
    logger.debug("GEMS_ENFLAME_GCU400 MATRIX_POWER_OUT")
    _validate_matrix_power_args(A)

    if _dest_writable(out, A):
        M = A.shape[-1]
        A3 = A.reshape(-1, M, M).contiguous()
        _matrix_power(A3, n, dest=out.reshape(-1, M, M))
        return out

    result = matrix_power(A, n)
    out.copy_(result)
    return out
