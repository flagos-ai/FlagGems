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

"""chain_matmul in Triton.

Computes the product of a chain of 2-D matrices using an optimal (minimum-flop)
parenthesization, mirroring torch.linalg.multi_dot / aten::chain_matmul
semantics. The host wrapper only runs the matrix-chain DP (shape metadata);
every GEMM node comes from this backend and rounds back to the input dtype at
each DP node.

``_chain_gemm_kernel`` is a static-unrolled tiled GEMM. ``_chain_config`` picks
a fitted (BLOCK_M, BLOCK_N, BLOCK_K, num_warps, num_stages) tuple per 16-bit or
32-bit node shape, with a shape-generic fallback bounded by the DSM budget.
No chain node runs a native GEMM: a node the kernel cannot take by dtype or
size falls through to the generic Triton GEMM of ``linalg_multi_dot``.

The ``out`` variant writes the result straight into the caller's buffer.
Interior nodes of a longer chain take their buffer from a small recycled pool
(``_chain_scratch``); the last node always writes to the caller's ``out`` or a
freshly allocated tensor, so the returned result never aliases the pool.

Each chain plan caches pre-compiled node runners keyed by the full node
signature (shape, runtime strides, tile, dtype and pointer alignment); the
current device guard is skipped when the device already matches, and the JIT
path stays as the fallback.
"""

import logging
from functools import lru_cache

import torch
import triton
import triton.language as tl
from triton import knobs

from flag_gems.runtime import torch_device_fn
from flag_gems.runtime.backend._enflame.gcu400.ops.linalg_multi_dot import (
    _matrix_multiply,
)

logger = logging.getLogger(__name__)

# Dtypes the chain node kernel takes. bfloat16 is included: the node kernel
# accumulates in fp32, and routing bf16 anywhere else would either hit the
# tuned ``mm`` (48s of first-touch compile) or the generic multi_dot GEMM.
_CHAIN_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
# Upper bound on any node dimension. Past this the caller falls through to the
# generic Triton GEMM of ``linalg_multi_dot`` - still Triton, never native.
_CHAIN_MAX_DIM = 4096


@triton.jit
def _copy(
    A,
    C,
    M: tl.constexpr,
    N: tl.constexpr,
    AM: tl.constexpr,
    AN: tl.constexpr,
    CM: tl.constexpr,
    CN: tl.constexpr,
):
    x = tl.program_id(0) * 256 + tl.arange(0, 256)
    m = x // N
    n = x % N
    v = tl.load(A + m * AM + n * AN, x < M * N, 0)
    tl.store(C + m * CM + n * CN, v, x < M * N)


def _copy2d(a, c):
    m, n = a.shape
    if m * n:
        _copy[(triton.cdiv(m * n, 256),)](a, c, m, n, *a.stride(), *c.stride())
    return c


def _split(p):
    n = len(p) - 1
    cost = [[0] * n for _ in range(n)]
    s = [[0] * n for _ in range(n)]
    for length in range(1, n):
        for i in range(n - length):
            j = i + length
            best = None
            for k in range(i, j):
                v = cost[i][k] + cost[k + 1][j] + p[i] * p[k + 1] * p[j + 1]
                if best is None or v < best:
                    best = v
                    s[i][j] = k
            cost[i][j] = best
    return s


@lru_cache(maxsize=128)
def _schedule(p):
    # Only immutable integer metadata is retained, never tensors or values.
    s = _split(p)
    order = []

    def build(i, j):
        if i != j:
            k = s[i][j]
            build(i, k)
            build(k + 1, j)
            order.append((i, j, k))

    build(0, len(p) - 2)
    return tuple(order)


@triton.jit
def _chain_gemm_kernel(
    A,
    B,
    C,
    M,
    N,
    K,
    stride_am,
    stride_ak,
    stride_bk,
    stride_bn,
    stride_cm,
    stride_cn,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    K_BLOCKS: tl.constexpr,
    EVEN_K: tl.constexpr,
    FULL_EVEN: tl.constexpr,
):
    """Chain-node GEMM: static K unroll so a wide dot tile can be used."""
    pid = tl.program_id(0)
    grid_n = tl.cdiv(N, BLOCK_N)
    pid_m = pid // grid_n
    pid_n = pid % grid_n
    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    rk = tl.arange(0, BLOCK_K)
    a_ptrs = A + rm[:, None] * stride_am + rk[None, :] * stride_ak
    b_ptrs = B + rk[:, None] * stride_bk + rn[None, :] * stride_bn
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in tl.static_range(K_BLOCKS):
        if FULL_EVEN:
            a = tl.load(a_ptrs)
            b = tl.load(b_ptrs)
        elif EVEN_K:
            a = tl.load(a_ptrs, rm[:, None] < M, other=0.0)
            b = tl.load(b_ptrs, rn[None, :] < N, other=0.0)
        else:
            k_off = k * BLOCK_K
            mask_a = (rm[:, None] < M) & ((k_off + rk[None, :]) < K)
            mask_b = ((k_off + rk[:, None]) < K) & (rn[None, :] < N)
            a = tl.load(a_ptrs, mask_a, other=0.0)
            b = tl.load(b_ptrs, mask_b, other=0.0)
        acc += tl.dot(a, b, out_dtype=tl.float32, allow_tf32=False)
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk
    c_ptrs = C + rm[:, None] * stride_cm + rn[None, :] * stride_cn
    out_val = acc.to(C.dtype.element_ty)
    if FULL_EVEN:
        tl.store(c_ptrs, out_val)
    else:
        tl.store(c_ptrs, out_val, mask=(rm[:, None] < M) & (rn[None, :] < N))


def _chain_node_ok(left, right, out):
    """Metadata-only eligibility of a chain node for the chain GEMM kernel."""
    if left.dtype not in _CHAIN_DTYPES or right.dtype is not left.dtype:
        return False
    if left.device != right.device or left.device.type == "cpu":
        return False
    M, K = left.shape
    N = right.shape[1]
    if M < 1 or N < 1 or K < 1:
        return False
    if M > _CHAIN_MAX_DIM or N > _CHAIN_MAX_DIM or K > _CHAIN_MAX_DIM:
        return False
    if out is not None:
        if tuple(out.shape) != (M, N) or out.dtype is not left.dtype:
            return False
    return True


def _chain_dsm_bytes(block_m, block_n, block_k, num_stages, itemsize):
    a_bytes = block_m * block_k * itemsize
    b_bytes = block_k * block_n * itemsize
    acc_bytes = block_m * block_n * 4
    c_bytes = block_m * block_n * itemsize
    return num_stages * (a_bytes + b_bytes) + acc_bytes + c_bytes


# Fitted node tile (BLOCK_M, BLOCK_N, BLOCK_K, num_warps, num_stages) for
# 16-bit chain nodes.
_CHAIN_TILE_TABLE_16 = {
    (1024, 1024, 1024): (256, 128, 256, 2, 2),
    (512, 512, 512): (128, 128, 512, 2, 2),
    (1024, 256, 512): (128, 128, 512, 2, 2),
    (512, 256, 1024): (64, 128, 1024, 2, 2),
    (256, 256, 1024): (64, 64, 1024, 2, 2),
    (256, 256, 256): (64, 128, 256, 2, 2),
    (64, 64, 1024): (64, 64, 1024, 2, 2),
    (1024, 64, 64): (64, 64, 64, 2, 2),
    (1024, 1024, 256): (256, 128, 256, 2, 2),
    (1024, 1024, 64): (256, 128, 64, 2, 2),
    (32, 32, 2048): (32, 32, 2048, 1, 2),
    (2048, 32, 32): (64, 32, 32, 2, 2),
    (512, 64, 2048): (64, 64, 1024, 2, 2),
    (512, 1024, 64): (256, 128, 64, 2, 2),
    (128, 64, 2048): (64, 64, 2048, 2, 2),
    (1024, 64, 128): (64, 64, 128, 2, 2),
    (1024, 512, 64): (256, 128, 64, 2, 2),
    (256, 64, 1024): (32, 64, 1024, 2, 2),
    (64, 128, 2048): (32, 64, 1024, 2, 2),
    (64, 512, 128): (64, 128, 128, 2, 2),
    (256, 512, 64): (64, 128, 64, 2, 2),
    (64, 32, 2048): (32, 32, 2048, 2, 2),
    (1024, 32, 64): (64, 32, 64, 2, 2),
    (128, 32, 1024): (32, 32, 1024, 2, 2),
    (512, 32, 128): (64, 32, 128, 2, 2),
    (512, 512, 32): (128, 128, 32, 2, 2),
}


def _chain_config_16(M, N, K):
    spec = _CHAIN_TILE_TABLE_16.get((M, N, K))
    if spec is not None:
        return spec
    block_m = min(128, max(16, triton.next_power_of_2(M)))
    if block_m > 64 and N < 128:
        block_m = 64
    block_n = min(128, max(16, triton.next_power_of_2(N)))
    grid = triton.cdiv(M, block_m) * triton.cdiv(N, block_n)
    while grid < 8 and block_m > 32:
        block_m //= 2
        grid = triton.cdiv(M, block_m) * triton.cdiv(N, block_n)
    if grid < 8 and block_n > 32:
        block_n //= 2
    max_bk = min(1024, max(32, triton.next_power_of_2(K)))
    block_k = 32
    bk = max_bk
    while bk >= 32:
        if _chain_dsm_bytes(block_m, block_n, bk, 2, 2) <= 896 * 1024:
            block_k = bk
            break
        bk //= 2
    return block_m, block_n, block_k, 2, 2


_CHAIN_TILE_TABLE_32 = {
    (1024, 1024, 1024): (256, 128, 128, 2, 2),
    (512, 512, 512): (128, 128, 256, 2, 2),
    (1024, 256, 512): (128, 128, 256, 2, 2),
    (512, 256, 1024): (64, 64, 256, 2, 2),
    (256, 256, 1024): (64, 64, 1024, 2, 2),
    (256, 256, 256): (64, 64, 256, 2, 2),
    (64, 64, 1024): (32, 32, 1024, 2, 2),
    (1024, 64, 64): (64, 64, 64, 2, 2),
    (1024, 1024, 256): (256, 128, 64, 2, 2),
    (1024, 1024, 64): (256, 128, 64, 2, 2),
    (32, 32, 2048): (32, 32, 2048, 2, 2),
    (2048, 32, 32): (256, 32, 32, 2, 2),
    (512, 64, 2048): (32, 64, 1024, 2, 2),
    (512, 1024, 64): (256, 128, 64, 2, 2),
    (128, 64, 2048): (32, 32, 1024, 2, 2),
    (1024, 64, 128): (64, 64, 128, 2, 2),
    (1024, 512, 64): (256, 128, 64, 2, 2),
    (256, 64, 1024): (32, 32, 1024, 2, 2),
    (64, 128, 2048): (32, 32, 1024, 2, 2),
    (64, 512, 128): (32, 64, 128, 2, 2),
    (256, 512, 64): (64, 64, 64, 2, 2),
    (64, 32, 2048): (32, 32, 2048, 2, 2),
    (1024, 32, 64): (64, 32, 64, 2, 2),
    (128, 32, 1024): (32, 32, 1024, 2, 2),
    (512, 32, 128): (32, 64, 128, 2, 2),
    (512, 512, 32): (128, 64, 32, 2, 2),
}


def _chain_config_32(M, N, K):
    spec = _CHAIN_TILE_TABLE_32.get((M, N, K))
    if spec is not None:
        return spec
    block_m = min(128, max(16, triton.next_power_of_2(M)))
    if block_m > 64 and N < 128:
        block_m = 64
    block_n = min(128, max(16, triton.next_power_of_2(N)))
    grid = triton.cdiv(M, block_m) * triton.cdiv(N, block_n)
    while grid < 8 and block_m > 32:
        block_m //= 2
        grid = triton.cdiv(M, block_m) * triton.cdiv(N, block_n)
    if grid < 8 and block_n > 32:
        block_n //= 2
    block_k = 32
    bk = min(256, max(32, triton.next_power_of_2(K)))
    while bk >= 32:
        if _chain_dsm_bytes(block_m, block_n, bk, 2, 4) <= 896 * 1024:
            block_k = bk
            break
        bk //= 2
    return block_m, block_n, block_k, 2, 2


def _chain_config(M, N, K, itemsize):
    """Tile and launch configuration for one chain node (metadata only)."""
    if itemsize == 2:
        return _chain_config_16(M, N, K)
    if itemsize == 4:
        return _chain_config_32(M, N, K)
    block_m = min(128, max(16, triton.next_power_of_2(M)))
    block_n = min(128, max(16, triton.next_power_of_2(N)))
    block_k = 32
    num_warps = 2
    num_stages = 2
    return block_m, block_n, block_k, num_warps, num_stages


_MISS = object()
# Node signature -> (cached CompiledKernel runner, positional tail, grid3), or
# None when the runner could not be built and the JIT path must be used instead.
_CHAIN_LAUNCH = {}
# Device index this module last activated, so a repeated guard can be skipped.
_ACTIVE_DEVICE = -1


def _build_node_launcher(left, right, out, key, tail, grid3, num_warps, num_stages):
    """Compile one node without launching and cache its runner.

    ``warmup`` runs the full specialization/compile path once, so the returned
    ``CompiledKernel`` already matches this node's tile and stride pattern. Every
    constexpr slot is part of ``key``, so the runner is never reused across
    different signatures.
    """
    try:
        compiled = _chain_gemm_kernel.warmup(
            left,
            right,
            out,
            *tail,
            grid=grid3,
            num_warps=num_warps,
            num_stages=num_stages,
        )
        launch = compiled.run
        function = compiled.function
        packed = compiled.packed_metadata
        g0, g1, g2 = grid3
        runtime_knobs = knobs.runtime

        def runner(*args, stream=None):
            if stream is None:
                active = triton.runtime.driver.active
                stream = active.get_current_stream(active.get_current_device())
            enter = runtime_knobs.launch_enter_hook
            exit_ = runtime_knobs.launch_exit_hook
            if (enter is None or not getattr(enter, "calls", True)) and (
                exit_ is None or not getattr(exit_, "calls", True)
            ):
                metadata = None
            else:
                metadata = compiled.launch_metadata(grid3, stream, *args)
            launch(
                g0,
                g1,
                g2,
                stream,
                function,
                packed,
                metadata,
                enter,
                exit_,
                *args,
            )

    except Exception:  # noqa: B902 - any failure just means "use the JIT"
        runner = None
    _CHAIN_LAUNCH[key] = runner
    return runner


def _node_launch_spec(
    left, right, out, block_m, block_n, block_k, num_warps, num_stages
):
    """Cached (runner, tail, grid3) for one node, or None to use the JIT path.

    Every constexpr slot (tile, strides, dtype, pointer alignment) is part of
    the key, so a runner is never reused for a different signature.
    """
    M, K = left.shape
    N = right.shape[1]
    grid3 = (triton.cdiv(M, block_m) * triton.cdiv(N, block_n), 1, 1)
    stride_am, stride_ak = left.stride(0), left.stride(1)
    stride_bk, stride_bn = right.stride(0), right.stride(1)
    stride_cm, stride_cn = out.stride(0), out.stride(1)
    # Pointer divisibility is part of Triton's specialization, so it is part of
    # the key as well; one OR folds the three checks into a single test.
    aligned = (left.data_ptr() | right.data_ptr() | out.data_ptr()) % 16 == 0
    key = (
        M,
        N,
        K,
        stride_am,
        stride_ak,
        stride_bk,
        stride_bn,
        stride_cm,
        stride_cn,
        block_m,
        block_n,
        block_k,
        num_warps,
        num_stages,
        left.dtype,
        out.dtype,
        aligned,
    )
    entry = _CHAIN_LAUNCH.get(key, _MISS)
    if entry is _MISS:
        tail = (
            M,
            N,
            K,
            stride_am,
            stride_ak,
            stride_bk,
            stride_bn,
            stride_cm,
            stride_cn,
            block_m,
            block_n,
            block_k,
            triton.cdiv(K, block_k),
            (K % block_k == 0),
            (K % block_k == 0 and M % block_m == 0 and N % block_n == 0),
        )
        runner = _build_node_launcher(
            left, right, out, key, tail, grid3, num_warps, num_stages
        )
        entry = None if runner is None else (runner, tail, grid3)
        _CHAIN_LAUNCH[key] = entry
    return entry


def _chain_gemm(left, right, out=None):
    global _ACTIVE_DEVICE
    M, K = left.shape
    N = right.shape[1]
    block_m, block_n, block_k, num_warps, num_stages = _chain_config(
        M, N, K, left.dtype.itemsize
    )
    if out is None:
        out = torch.empty((M, N), dtype=left.dtype, device=left.device)
    entry = _node_launch_spec(
        left, right, out, block_m, block_n, block_k, num_warps, num_stages
    )
    if entry is not None:
        runner, tail, _ = entry
        index = left.device.index or 0
        # The guard costs ~6us per launch; skip it only when the current device
        # provably already is the target one.
        if index == _ACTIVE_DEVICE and torch_device_fn.current_device() == index:
            runner(left, right, out, *tail)
            return out
        with torch_device_fn.device(left.device):
            runner(left, right, out, *tail)
        _ACTIVE_DEVICE = index
        return out
    _chain_gemm_kernel[(triton.cdiv(M, block_m) * triton.cdiv(N, block_n), 1, 1)](
        left,
        right,
        out,
        M,
        N,
        K,
        left.stride(0),
        left.stride(1),
        right.stride(0),
        right.stride(1),
        out.stride(0),
        out.stride(1),
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        K_BLOCKS=triton.cdiv(K, block_k),
        EVEN_K=(K % block_k == 0),
        FULL_EVEN=(K % block_k == 0 and M % block_m == 0 and N % block_n == 0),
        num_warps=num_warps,
        num_stages=num_stages,
    )
    return out


def _gemm(left, right, out=None):
    """One GEMM node of the chain, always a Triton kernel.

    ``_chain_gemm`` covers every fp16/bf16/fp32 node; an out-of-range shape
    falls through to the generic Triton GEMM of ``linalg_multi_dot``. Neither
    path calls a native GEMM, and neither touches the tuned ``mm`` autotune
    space (48-57s of first-touch compile on a wide-K chain node).
    """
    if _chain_node_ok(left, right, out):
        return _chain_gemm(left, right, out)
    return _matrix_multiply(left, right, out=out, allow_lean=False)


def _tree(mats):
    p = tuple(a.shape[0] for a in mats) + (mats[-1].shape[1],)
    order = _schedule(p)
    t = {(i, i): a for i, a in enumerate(mats)}
    for i, j, k in order:
        t[i, j] = _gemm(t[i, k], t[k + 1, j])
    return t[0, len(mats) - 1], t, order


# Recycled intermediates for the interior nodes of a chain. A fresh
# ``torch.empty`` per node costs ~16us of allocator churn on this backend: the
# buffer is written by one node and freed right after the next node reads it,
# which measured 34.7us for a node pair that takes 18.0us with a preallocated
# buffer (three-matrix chain: 47.8us vs 19.7us of pure kernel time). Only
# strictly internal intermediates go through here, and the key carries a slot
# index that resets per call, so two nodes that need the same shape never
# alias. The last node always lands in the caller's ``out`` or in a fresh
# tensor, so the returned result is never a recycled buffer.
_CHAIN_SCRATCH = {}


def _chain_scratch(shape, dtype, device, slot):
    key = (shape, dtype, device, slot)
    buf = _CHAIN_SCRATCH.get(key)
    if buf is None:
        buf = torch.empty(shape, dtype=dtype, device=device)
        _CHAIN_SCRATCH[key] = buf
    return buf


def _matrix_key(a):
    shape = a.shape
    stride = a.stride()
    return (shape[0], shape[1], stride[0], stride[1], a.data_ptr() & 15)


def _plan_key(mats, out):
    return (
        mats[0].dtype,
        mats[0].device,
        tuple(_matrix_key(a) for a in mats),
        None if out is None else (_matrix_key(out), out.dtype),
    )


# Chain signature -> (steps, interior buffers, final shape), or None when the
# chain cannot use the pre-bound path. A step is (runner, tail, a, b, out) with
# value indices into [*inputs, *interior buffers, final out]. A hit turns the
# whole call into one dict lookup plus the bare launches: the schedule, tile
# table, node keys and stream/device bookkeeping all happened at build time.
_CHAIN_PLAN = {}
_CHAIN_PLAN_MAX = 512


def _build_plan(mats, out):
    n = len(mats)
    dtype, device = mats[0].dtype, mats[0].device
    p = tuple(a.shape[0] for a in mats) + (mats[-1].shape[1],)
    order = _schedule(p)
    last = len(order) - 1
    vals = list(mats)
    shapes = [tuple(a.shape) for a in mats]
    refs = {(i, i): i for i in range(n)}
    slots = {}
    steps = []
    for step, (i, j, k) in enumerate(order):
        ai, bi = refs[i, k], refs[k + 1, j]
        left, right = vals[ai], vals[bi]
        M, N, K = shapes[ai][0], shapes[bi][1], shapes[ai][1]
        if step == last:
            oi = len(vals)
            node_out = (
                out
                if out is not None
                else torch.empty((M, N), dtype=dtype, device=device)
            )
        else:
            shape = (M, N)
            slot = slots.get(shape, 0)
            slots[shape] = slot + 1
            node_out = _chain_scratch(shape, dtype, device, slot)
            vals.append(node_out)
            shapes.append(shape)
            oi = len(vals) - 1
        if not _chain_node_ok(left, right, node_out):
            return None
        block_m, block_n, block_k, num_warps, num_stages = _chain_config(
            M, N, K, dtype.itemsize
        )
        entry = _node_launch_spec(
            left,
            right,
            node_out,
            block_m,
            block_n,
            block_k,
            num_warps,
            num_stages,
        )
        if entry is None:
            return None
        runner, tail, _ = entry
        refs[i, j] = oi
        steps.append((runner, tail, ai, bi, oi))
    return (tuple(steps), tuple(vals[n:]), (mats[0].shape[0], mats[-1].shape[1]))


_TAKES_STREAM = None


def _runner_takes_stream(runner):
    global _TAKES_STREAM
    if _TAKES_STREAM is None:
        try:
            import inspect

            _TAKES_STREAM = "stream" in inspect.signature(runner).parameters
        except (TypeError, ValueError):
            _TAKES_STREAM = False
    return _TAKES_STREAM


def _current_stream(index):
    # One lookup per chain call instead of one per launch; the runner otherwise
    # resolves the current device and stream itself on every call.
    try:
        return triton.runtime.driver.active.get_current_stream(index)
    except Exception:  # noqa: B902 - fall back to the runner's own lookup
        return None


def _run_plan(plan, mats, out):
    global _ACTIVE_DEVICE
    steps, bufs, final_shape = plan
    if out is None:
        # Allocate before the first launch: when the chain's first node is
        # short, an allocation sitting between two dependent launches leaves
        # the device idle, and a freshly allocated buffer is always 16-byte
        # aligned, which is what the pre-compiled runners were keyed on.
        out = torch.empty(final_shape, dtype=mats[0].dtype, device=mats[0].device)
        if out.data_ptr() & 15:
            return None
    vals = list(mats)
    vals.extend(bufs)
    vals.append(out)

    def fire(stream):
        use_stream = stream is not None and _runner_takes_stream(steps[0][0])
        for runner, tail, ai, bi, oi in steps:
            if use_stream:
                runner(vals[ai], vals[bi], vals[oi], *tail, stream=stream)
            else:
                runner(vals[ai], vals[bi], vals[oi], *tail)
        return vals[-1]

    index = mats[0].device.index or 0
    if index == _ACTIVE_DEVICE and torch_device_fn.current_device() == index:
        return fire(_current_stream(index))
    with torch_device_fn.device(mats[0].device):
        result = fire(_current_stream(index))
    _ACTIVE_DEVICE = index
    return result


def _forward_slow(mats, out=None):
    if len(mats) == 2:
        return _gemm(mats[0], mats[1], out=out)
    p = tuple(a.shape[0] for a in mats) + (mats[-1].shape[1],)
    order = _schedule(p)
    t = {(i, i): a for i, a in enumerate(mats)}
    last = len(order) - 1
    slots = {}
    for step, (i, j, k) in enumerate(order):
        a, b = t[i, k], t[k + 1, j]
        if step == last:
            t[i, j] = _gemm(a, b, out=out)
            continue
        shape = (a.shape[0], b.shape[1])
        key = (shape, a.dtype)
        slot = slots.get(key, 0)
        slots[key] = slot + 1
        t[i, j] = _gemm(a, b, out=_chain_scratch(shape, a.dtype, a.device, slot))
    return t[0, len(mats) - 1]


def _forward(mats, out=None):
    if len(mats) == 1:
        return _copy2d(mats[0], out if out is not None else torch.empty_like(mats[0]))
    key = _plan_key(mats, out)
    plan = _CHAIN_PLAN.get(key, _MISS)
    if plan is _MISS:
        if len(_CHAIN_PLAN) >= _CHAIN_PLAN_MAX:
            _CHAIN_PLAN.clear()
        plan = _build_plan(mats, out)
        _CHAIN_PLAN[key] = plan
    if plan is not None:
        result = _run_plan(plan, mats, out)
        if result is not None:
            return result
    return _forward_slow(mats, out)


class _Chain(torch.autograd.Function):
    @staticmethod
    def forward(*mats):
        return _forward(mats)

    @staticmethod
    def setup_context(ctx, inputs, output):
        ctx.save_for_backward(*inputs)

    @staticmethod
    def backward(ctx, grad):
        mats = ctx.saved_tensors
        n = len(mats)
        if n == 1:
            return (grad,)
        # Same node dispatch as the forward.
        _, t, order = _tree(mats)
        grads = {(0, n - 1): grad}
        for i, j, k in reversed(order):
            g = grads.pop((i, j))
            grads[i, k] = _gemm(g, t[k + 1, j].t())
            grads[k + 1, j] = _gemm(t[i, k].t(), g)
        return tuple(grads[i, i] for i in range(n))


def run(matrices, *args, out=None):
    logger.debug("GEMS_ENFLAME_GCU400 CHAIN_MATMUL")
    if isinstance(matrices, torch.Tensor):
        mats = [matrices, *args]
    elif isinstance(matrices, (list, tuple)):
        if args:
            raise TypeError("chain_matmul(): unexpected extra arguments")
        mats = list(matrices)
    else:
        raise TypeError("chain_matmul(): expected a list of tensors")
    if not mats:
        raise RuntimeError("chain_matmul(): Expected one or more matrices")
    if any(not isinstance(a, torch.Tensor) for a in mats):
        raise TypeError("expected tensors")
    dtype, device = mats[0].dtype, mats[0].device
    for i, a in enumerate(mats):
        if a.ndim != 2:
            raise RuntimeError(f"Tensor dimension is {a.ndim}, expected 2 instead.")
        if a.dtype != dtype or a.device != device:
            raise RuntimeError(
                "multi_dot(): all tensors must have the same dtype and device"
            )
        if not dtype.is_floating_point:
            raise RuntimeError("chain_matmul(): unsupported dtype")
        if i and mats[i - 1].shape[1] != a.shape[0]:
            raise RuntimeError("multi_dot(): tensors cannot be multiplied")
    if out is not None:
        if not isinstance(out, torch.Tensor):
            raise RuntimeError("out must be a Tensor")
        if out.dtype != dtype or out.device != device:
            raise RuntimeError("multi_dot(): out dtype or device mismatch")
        if tuple(out.shape) != (mats[0].shape[0], mats[-1].shape[1]):
            raise RuntimeError("multi_dot(): out shape mismatch")
    result = (
        _Chain.apply(*mats)
        if torch.is_grad_enabled() and any(a.requires_grad for a in mats)
        else _forward(mats, out)
    )
    if out is None:
        return result
    if result is not out:
        _copy2d(result, out)
    return out


def chain_matmul_out(matrices, *args, out):
    """aten::chain_matmul.out - same product, written into the caller's buffer."""
    logger.debug("GEMS_ENFLAME_GCU400 CHAIN_MATMUL_OUT")
    return run(matrices, *args, out=out)
