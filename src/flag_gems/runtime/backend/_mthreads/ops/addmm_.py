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

import copy
import hashlib
import logging
import re
from functools import lru_cache
from typing import NamedTuple, Optional

import torch
import triton
import triton.language as tl

from flag_gems.ops.addmm_ import addmm_ as _fallback
from flag_gems.runtime import torch_device_fn

from .mm import (
    TLE_MM_ON,
    TensorDescriptor,
    gemv_mm,
    mm_fp32,
    mm_large_half,
    mm_persistent_tile,
    mm_tme,
    mm_wide_tile,
    mm_wide_tle_kernel,
    tle,
)

logger = logging.getLogger(__name__)
_TritonError = getattr(getattr(triton, "errors", None), "TritonError", RuntimeError)

_SLAB_ROWS = {
    (4096, 4096, 4096): 1024,
    (8192, 6144, 4096): 2048,
    (8192, 14336, 4096): 1024,
    (8192, 4608, 3584): 2048,
    (8192, 18944, 3584): 512,
}


@triton.jit
def _square(
    X,
    A,
    B,
    N: tl.constexpr,
    TRANS: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    cols = tl.program_id(1) * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), tl.float32)
    for i in range(N // BK):
        k = i * BK + tl.arange(0, BK)
        a = tl.load(A + rows[:, None] * N + k[None, :])
        if TRANS:
            b = tl.load(B + k[:, None] + cols[None, :] * N)
        else:
            b = tl.load(B + k[:, None] * N + cols[None, :])
        acc = tl.dot(a, b, acc)
    out = X + rows[:, None] * N + cols[None, :]
    tl.store(out, acc + tl.load(out))


@triton.jit
def _addmv_nt(X, A, B, K: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    cols = tl.program_id(0) * BN + tl.arange(0, BN)
    acc = tl.zeros((BN, BK), tl.float32)
    for i in range(K // BK):
        k = i * BK + tl.arange(0, BK)
        a = tl.load(A + k)
        b = tl.load(B + cols[:, None] * K + k[None, :])
        acc += a[None, :] * b
    tl.store(X + cols, tl.sum(acc, 1) + tl.load(X + cols))


@triton.jit
def _addmv_nn(
    A,
    B,
    Y,
    N: tl.constexpr,
    K: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    S: tl.constexpr,
):
    cols = tl.program_id(0) * BN + tl.arange(0, BN)
    part = tl.program_id(1)
    acc = tl.zeros((BK, BN), tl.float32)
    for i in range(K // (BK * S)):
        k = (i * S + part) * BK + tl.arange(0, BK)
        a = tl.load(A + k)
        b = tl.load(B + k[:, None] * N + cols[None, :])
        acc += a[:, None] * b
    out = tl.sum(acc, 0)
    tl.store(Y + part * N + cols, out)


@triton.jit
def _split_rows(
    A,
    B,
    Out,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    TRANS: tl.constexpr,
    SPLIT: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    BM: tl.constexpr = 16,
):
    cols = tl.program_id(0) * BN + tl.arange(0, BN)
    part = tl.program_id(1)
    rows = tl.program_id(2) * BM + tl.arange(0, BM)
    acc = tl.zeros((BM, BN), tl.float32)
    for i in range(K // (BK * SPLIT)):
        k = (i * SPLIT + part) * BK + tl.arange(0, BK)
        a = tl.load(A + rows[:, None] * K + k[None, :], rows[:, None] < M, 0.0)
        if TRANS:
            b = tl.load(B + k[:, None] + cols[None, :] * K)
        else:
            b = tl.load(B + k[:, None] * N + cols[None, :])
        acc = tl.dot(a, b, acc, input_precision="tf32x3")
    ptr = Out + (part * M + rows[:, None]) * N + cols[None, :]
    mask = rows[:, None] < M
    if SPLIT == 1:
        acc += tl.load(ptr, mask, 0.0)
    tl.store(ptr, acc, mask)


@triton.jit
def _accumulate(
    X,
    Product,
    count,
    SPLIT: tl.constexpr,
    BLOCK: tl.constexpr,
    REVERSE: tl.constexpr = False,
):
    pid = tl.program_id(0)
    if REVERSE:
        pid = tl.num_programs(0) - 1 - pid
    idx = pid * BLOCK + tl.arange(0, BLOCK)
    mask = idx < count
    x = tl.load(X + idx, mask, 0).to(tl.float32)
    if SPLIT == 1:
        y = tl.load(Product + idx, mask, 0)
    else:
        p = tl.arange(0, SPLIT)
        y = tl.sum(
            tl.load(Product + p[:, None] * count + idx[None, :], mask[None, :], 0.0), 0
        )
    tl.store(X + idx, x + y, mask)


class _Plan(NamedTuple):
    digest: str
    producer_unroll: int
    consumer_unroll: int
    tail: int = 64
    policy: int = 0
    prefetch: int = 8
    group: int = 2
    stages: int = 2
    block_k: int = 64
    tail_first: bool = False
    issue_warp: bool = False
    max_ilp: bool = False
    llc_options: Optional[str] = None


# Each row lists FP16 NN/NT, then BF16 NN/NT. Digests pin the verified lane mapping.
_PLANS = {
    (4096, 4096, 4096): (
        _Plan("4cec4293cfef77864ee675d8", 4, 4, 0, 1, 4, tail_first=True),
        _Plan("060a72a5770c0e9f187b074c", 1, 4, 0, 1, 2, issue_warp=True),
        _Plan("411937385c4dbf8bcaf5a1ab", 1, 4, 0, 1, 4, issue_warp=True),
        _Plan("fcb32892a2519b381b136394", 1, 4, 0, 1, 4, issue_warp=True),
    ),
    (8192, 128256, 4096): (
        _Plan("161581dbb3e2a6598f58aac0", 1, 1, 64, 0, 2, group=4),
        _Plan("bc0193697610c710301df2b2", 4, 4, 64, 0, 2, issue_warp=True),
        _Plan("9ce8dda931e4c115ce603103", 1, 1, 64, 0, 2, group=4),
        _Plan("f805f786a6e9b184e791c8af", 4, 4, 64, 1, 2, issue_warp=True),
    ),
    (8192, 14336, 4096): (
        _Plan("f3c856f3bc65df8fc9e374f9", 1, 1, 64, 0, 8),
        _Plan("baeea313421d5d512d4b0953", 1, 1, 64, 0, 8, max_ilp=True),
        _Plan("6864eb792c2586824dd51238", 1, 2, 64, 0, 8, tail_first=True),
        _Plan("a66e03cfef421ebacd4751f6", 4, 4, 64, 7, 8, group=-2),
    ),
    (8192, 4096, 4096): (
        _Plan("611816b94ea61eebfd564d52", 1, 1, 64, 0, 8),
        _Plan("9c2bc832be80b56653ebf901", 1, 1, 64, 0, 2),
        _Plan("307941651f0142120c390b0b", 1, 1, 64, 0, 8, max_ilp=True),
        _Plan("3aeb5f66e1566811ec2b1aa7", 1, 1, 64, 0, 2),
    ),
    (8192, 6144, 4096): (
        _Plan("1f2501b0e64b1a2d11caebfd", 4, 4, 0, 1, 4, issue_warp=True),
        _Plan("a49a4e525f3596ce23503ab4", 4, 4, 0, 0, 4),
        _Plan("9c28ec9a9b53b634400186ac", 4, 4, 0, 1, 4),
        _Plan("c3aa0fa909fd3dce0fc4a12f", 4, 4, 0, 0, 4),
    ),
    (8192, 28672, 4096): (
        _Plan("01e38048d44587a7951b2a94", 4, 4, 64, 7, 2, group=-2),
        _Plan("d19eae8663e7b9e6ea4f28c4", 1, 1, 64, 0, 8, max_ilp=True),
        _Plan("668a051b551b8f7df59db3ba", 1, 2, 64, 0, 8, tail_first=True),
        _Plan(
            "be08ebe73a028ae0c0506af1", 8, 4, 64, 7, 8, tail_first=True, max_ilp=True
        ),
    ),
    (8192, 3584, 3584): (
        _Plan("d1a330f5f2acf5b7fea10ff6", 4, 4, 0, 1, 2, issue_warp=True),
        _Plan("1cb608cb418816f2e7c63877", 1, 1, 0, 0, 4, stages=3, max_ilp=True),
        _Plan("94d08f504bbd47961950e55c", 4, 4, 0, 1, 2, issue_warp=True),
        _Plan("1f88fb84bc168d27af680e28", 4, 4, 0, 0, 4, stages=3),
    ),
    (8192, 18944, 3584): (
        _Plan("d72a7de21c611bfaed41d62a", 8, 4, 64, 1, 2, issue_warp=True),
        _Plan("2082eec865935d513a330fbd", 1, 1, 64, 0, 8, max_ilp=True),
        _Plan("dc75335c9ebbed0580c5b680", 4, 4, 64, 0, 8, issue_warp=True),
        _Plan("396f3a1530f9942829d51b71", 4, 4, 64, 0, 8, issue_warp=True),
    ),
    (8192, 152064, 3584): (
        _Plan("063550ad751eb16ab84eb8a5", 1, 1, 64, 0, 2, group=4),
        _Plan(
            "c7ca0c25e41b0220bfd91519",
            8,
            4,
            64,
            7,
            8,
            group=-2,
            stages=4,
            tail_first=True,
            block_k=32,
            issue_warp=True,
            llc_options="-O3",
        ),
        _Plan("5b4e7ee2852e1fe9a75734a8", 4, 4, 64, 1, 2, issue_warp=True),
        _Plan(
            "b715838f1c617f60498d4e83",
            8,
            8,
            64,
            7,
            8,
            group=-2,
            stages=4,
            block_k=32,
            tail_first=True,
            issue_warp=True,
            llc_options="-O3",
        ),
    ),
    (8192, 37888, 3584): (
        _Plan("d7cda846eb20247e82a76e68", 4, 4, 64, 7, 8, issue_warp=True),
        _Plan("77f33f5c8d6a1c43e762e4c0", 8, 4, 64, 7, 4, issue_warp=True),
        _Plan(
            "c68d76c96bf3a5e2a4480639",
            4,
            8,
            64,
            7,
            4,
            group=-2,
            issue_warp=True,
            max_ilp=True,
        ),
        _Plan(
            "704f975ccc85121950b2adfd",
            4,
            8,
            64,
            7,
            8,
            group=4,
            tail_first=True,
            llc_options="-mtgpu-opt-level=2",
        ),
    ),
    (8192, 4608, 3584): (
        _Plan("ba1c81aacfc0066ac9a682d6", 1, 1, 64, 0, 8, max_ilp=True),
        _Plan("5707bbdcb9e5492e7bd05250", 1, 1, 64, 0, 8),
        _Plan("adbad0179cc91049b9c4b905", 4, 4, 0, 1, 4),
        _Plan("f8983cda5c2b8753c708286c", 1, 1, 64, 0, 8, max_ilp=True),
    ),
}


@triton.jit
def _tile(
    M: tl.constexpr, N: tl.constexpr, R: tl.constexpr, T: tl.constexpr, G: tl.constexpr
):
    if R:
        return mm_persistent_tile(tl.program_id(0), M, N, 288, 256, G)
    else:
        if G < 0:
            # Reverse the column traversal for alternating row groups.
            row, col = mm_wide_tile(M, N, T, -G)
            forward = (row // (-G)) % 2 == 0
            return row, tl.where(forward, col, tl.cdiv(N, 256 + T) - 1 - col)
        else:
            return mm_wide_tile(M, N, T, G)


@triton.jit
def _produce(
    A,
    B,
    D,
    writer,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    BK: tl.constexpr,
    TR: tl.constexpr,
    R: tl.constexpr,
    T: tl.constexpr,
    G: tl.constexpr,
    U: tl.constexpr,
    P: tl.constexpr,
):
    pm, pn = _tile(M, N, R, T, G)
    row = pm * (256 + R)
    col = pn * (256 + T)
    b_outer: tl.constexpr = (
        "once" if P == 8 else ("persist" if P == 2 or P == 7 else "normal")
    )
    for group in range(K // (BK * U)):
        for j in tl.static_range(U):
            i = group * U + j
            slot = writer.acquire(i)
            tle.gpu.copy(
                A,
                slot.a,
                (256, BK),
                (row, i * BK),
                cache_policy=tle.gpu.mthreads.TMECachePolicy(
                    inner="normal", outer="persist" if P == 1 or P >= 7 else "normal"
                ),
            )
            if TR:
                tle.gpu.copy(
                    B,
                    slot.b,
                    (256, BK),
                    (col, i * BK),
                    cache_policy=tle.gpu.mthreads.TMECachePolicy(
                        inner="normal",
                        outer=b_outer,
                    ),
                )
            else:
                tle.gpu.copy(
                    B,
                    slot.b,
                    (BK, 256),
                    (i * BK, col),
                    cache_policy=tle.gpu.mthreads.TMECachePolicy(
                        inner="normal",
                        outer=b_outer,
                    ),
                )
            if R:
                tle.gpu.copy(
                    D,
                    slot.tail,
                    (32, BK),
                    (row + 256, i * BK),
                    cache_policy=tle.gpu.mthreads.TMECachePolicy(
                        inner="normal", outer="persist"
                    ),
                )
            elif T:
                if TR:
                    tle.gpu.copy(
                        D,
                        slot.tail,
                        (T, BK),
                        (col + 256, i * BK),
                        cache_policy=tle.gpu.mthreads.TMECachePolicy(
                            inner="normal",
                            outer=b_outer,
                        ),
                    )
                else:
                    tle.gpu.copy(
                        D,
                        slot.tail,
                        (BK, T),
                        (i * BK, col + 256),
                        cache_policy=tle.gpu.mthreads.TMECachePolicy(
                            inner="normal",
                            outer=b_outer,
                        ),
                    )
            writer.commit(i)


@triton.jit
def _consume(
    C,
    reader,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    BK: tl.constexpr,
    TR: tl.constexpr,
    R: tl.constexpr,
    T: tl.constexpr,
    G: tl.constexpr,
    U: tl.constexpr,
    FIRST: tl.constexpr,
):
    acc = tl.zeros((256, 256), tl.float32)
    if R:
        tail = tl.zeros((32, 256), tl.float32)
    elif T:
        tail = tl.zeros((256, T), tl.float32)
    for group in range(K // (BK * U)):
        for j in tl.static_range(U):
            i = group * U + j
            result = reader.wait(i)
            if not FIRST:
                acc = tle.gpu.wgmma(result.slot.a, result.slot.b, acc, trans_b=TR)
            if R:
                tail = tle.gpu.wgmma(result.slot.tail, result.slot.b, tail, trans_b=TR)
            elif T:
                tail = tle.gpu.wgmma(result.slot.a, result.slot.tail, tail, trans_b=TR)
            if FIRST:
                acc = tle.gpu.wgmma(result.slot.a, result.slot.b, acc, trans_b=TR)
            acc = tle.gpu.wgmma_wait(0, acc)
            if R or T:
                tail = tle.gpu.wgmma_wait(0, tail)
            reader.release(i)
    pm, pn = _tile(M, N, R, T, G)
    rows = pm * (256 + R) + tl.arange(0, 256)
    cols = pn * (256 + T) + tl.arange(0, 256)
    offsets = (
        rows[:, None].to(tl.int64) * N if R or M * N >= 2**30 else rows[:, None] * N
    )
    # Product-only template. Only the verified fused binary may be launched.
    if R or T:
        tl.store(
            C + offsets + cols[None, :], acc, (rows[:, None] < M) & (cols[None, :] < N)
        )
    else:
        tl.store(C + offsets + cols[None, :], acc)
    if R:
        rr = pm * 288 + 256 + tl.arange(0, 32)
        tl.store(
            C + rr[:, None].to(tl.int64) * N + cols[None, :],
            tail,
            (rr[:, None] < M) & (cols[None, :] < N),
        )
    elif T:
        cc = pn * 320 + 256 + tl.arange(0, T)
        tl.store(
            C + offsets + cc[None, :], tail, (rows[:, None] < M) & (cc[None, :] < N)
        )


@triton.jit
def _addmm_template(
    A,
    B,
    D,
    C,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    BK: tl.constexpr,
    TR: tl.constexpr,
    R: tl.constexpr,
    T: tl.constexpr,
    G: tl.constexpr,
    S: tl.constexpr,
    PU: tl.constexpr,
    CU: tl.constexpr,
    P: tl.constexpr,
    FIRST: tl.constexpr,
):
    a = tle.gpu.alloc((S, 256, BK), A.dtype)
    if TR:
        b = tle.gpu.alloc((S, 256, BK), B.dtype)
    else:
        b = tle.gpu.alloc((S, BK, 256), B.dtype)
    if R:
        tail = tle.gpu.alloc((S, 32, BK), D.dtype)
        pipe = tle.pipe(capacity=S, a=a, b=b, tail=tail)
    elif T:
        if TR:
            tail = tle.gpu.alloc((S, T, BK), D.dtype)
        else:
            tail = tle.gpu.alloc((S, BK, T), D.dtype)
        pipe = tle.pipe(capacity=S, a=a, b=b, tail=tail)
    else:
        pipe = tle.pipe(capacity=S, a=a, b=b)
    tle.gpu.warp_specialize(
        (
            (_consume, (C, pipe.reader(), M, N, K, BK, TR, R, T, G, CU, FIRST)),
            (_produce, (A, B, D, pipe.writer(), M, N, K, BK, TR, R, T, G, PU, P)),
        ),
        (4,),
        (BK,),
    )


def _batch(s, n):

    def reorder(m):
        lines = m[0].splitlines(True)
        groups = []
        for line in lines:
            if line.startswith("  %sw") and "_0 = " in line:
                groups.append([])
            groups[-1].append(line)
        out = []
        for i in range(0, len(groups), n):
            front = []
            back = []
            for g in groups[i : i + n]:
                pos = next(k for k, line in enumerate(g) if "load <" in line)
                front.extend(g[pos - 3 : pos + 1])
                back.extend(g[: pos - 3] + g[pos + 1 :])
            out.extend(front + back)
        return "".join(out)

    return re.sub(r"(?:  (?:%sw|store <).*\n)+", reorder, s)


# Four adjacent lanes transpose FP32 fragments before vectorized read-modify-write.
def _fuse(s, groups, bf16, prefetch):
    if (
        "%19 = tail call i32 @llvm.musa.read.ptx.sreg.tid.x()" not in s
        or "and i32 %19, 7" not in s
        or "writeonly %15" not in s
    ):
        raise ValueError("Unexpected MUSA ABI")
    ty = "bfloat" if bf16 else "half"
    name = "@llvm.musa.shfl.xor.sync.i32"
    s = s.replace("writeonly %15", "%15")
    if bf16:
        source = dict(
            re.findall(
                r"(%\d+) = tail call bfloat @llvm.musa.float2bfloat16\(float (%\d+)\)",
                s,
            )
        )
    else:
        source = dict(re.findall(r"(%\d+) = fptrunc float (%\d+) to half", s))
    count = 0

    def replace(m):
        nonlocal count
        pairs = re.findall(rf"store {ty} (%\d+), ptr addrspace\(1\) (%\d+)", m[0])
        if len(pairs) != 4:
            raise ValueError("Invalid fragment")
        count += 1
        lines = []

        def op(x):
            v = f"%sw{count}_{len(lines)}"
            lines.append(f"  {v} = {x}")
            return v

        a = [op(f"bitcast float {source[v]} to i32") for v, p in pairs]
        # Transpose each four-lane fragment into contiguous output vectors.
        for bit in [1, 2]:
            t = op(f"and i32 %19, {bit}")
            b = op(f"icmp ne i32 {t}, 0")
            for i in range(4):
                if i & bit:
                    continue
                j = i + bit
                v = op(f"select i1 {b}, i32 {a[i]}, i32 {a[j]}")
                w = op(
                    f"call i32 {name}(i32 {v}, i32 {bit}, i32 12319, ptr addrspace(5) null)"
                )
                a[i] = op(f"select i1 {b}, i32 {w}, i32 {a[i]}")
                a[j] = op(f"select i1 {b}, i32 {a[j]}, i32 {w}")
        vec = "poison"
        for i, v in enumerate(a):
            vec = op(f"insertelement <4 x i32> {vec}, i32 {v}, i32 {i}")
        lane = op("and i32 %19, 3")
        off = op(f"mul i32 {lane}, 7")
        ptr = op(f"getelementptr {ty}, ptr addrspace(1) {pairs[0][1]}, i32 {off}")
        old = op(f"load <4 x {ty}>, ptr addrspace(1) {ptr}, align 8")
        fp = op(f"fpext <4 x {ty}> {old} to <4 x float>")
        prod = op(f"bitcast <4 x i32> {vec} to <4 x float>")
        total = op(f"fadd <4 x float> {prod}, {fp}")
        out = "poison"
        for k in range(4):
            v = op(f"extractelement <4 x float> {total}, i32 {k}")
            h = (
                op(f"call bfloat @llvm.musa.float2bfloat16(float {v})")
                if bf16
                else op(f"fptrunc float {v} to {ty}")
            )
            out = op(f"insertelement <4 x {ty}> {out}, {ty} {h}, i32 {k}")
        lines.append(f"  store <4 x {ty}> {out}, ptr addrspace(1) {ptr}, align 8")
        return "\n".join(lines) + "\n"

    s = re.sub(
        rf"(?:  store {ty} %\d+, ptr addrspace\(1\) %\d+, align 2, !dbg !\d+\n){{4}}",
        replace,
        s,
    )
    if (
        count != groups
        or s.count("store " + ty + " ")
        or s.count("store <4 x " + ty + ">") != groups
    ):
        raise ValueError("Unexpected SQMMA stores")
    return (
        _batch(s, prefetch)
        + f"\ndeclare i32 {name}(i32, i32, i32, ptr addrspace(5)) convergent\n"
    )


@lru_cache(maxsize=64)
def _lower(template, device, groups, bf16, plan):
    from triton.compiler.compiler import make_backend

    meta = template.metadata
    if (
        meta.target.arch != 31
        or meta.target.warp_size != 32
        or template.module is not None
    ):
        return None
    backend = make_backend(meta.target)
    source = template.asm["llir"]
    body = re.sub(r"![0-9]+", "!", source.split("\n!")[0])
    if hashlib.sha256(body.encode()).hexdigest()[:24] != plan.digest:
        logger.debug("Skipping unverified addmm_ layout")
        return None
    ir = _fuse(source, groups, bf16, plan.prefetch)
    fused = copy.copy(template)
    options = dict(meta._asdict(), num_warps=16)
    if plan.llc_options:
        options["llc_options"] = plan.llc_options
    fused.kernel = backend.make_mubin(
        ir,
        meta._asdict(),
        backend.parse_options(options),
        31,
    )
    fused.asm = dict(template.asm, llir=ir, mubin=fused.kernel)
    fused._init_handles()
    return fused


def _overlaps_inputs(out, a, b):
    return torch._C._overlaps(out, a) or torch._C._overlaps(out, b)


def _launch(x, a, b, m, n, k, tr):
    variants = _PLANS.get((m, n, k))
    if (
        variants is None
        or x.data_ptr() % 16
        or triton.__version__ != "3.6.0"
        or _overlaps_inputs(x, a, b)
    ):
        return False
    bf = x.dtype == torch.bfloat16
    plan = variants[2 * bf + int(tr)]
    r = 32 if m == 4096 else 0
    t, bk = plan.tail, plan.block_k
    try:
        d = TensorDescriptor.from_tensor
        rhs = b.T if tr else b
        args = (
            d(a, [256, bk]),
            d(rhs, [256, bk] if tr else [bk, 256]),
            d(a, [32, 64]) if r else d(rhs, [64, bk] if tr else [bk, 64]),
            x,
            m,
            n,
            k,
            bk,
            tr,
            r,
            t,
            plan.group,
            plan.stages,
            plan.producer_unroll,
            plan.consumer_unroll,
            plan.policy,
            plan.tail_first,
        )
        grid = (triton.cdiv(m, 256 + r) * triton.cdiv(n, 256 + t), 1, 1)
        template = _addmm_template.warmup(
            *args,
            grid=grid,
            num_warps=16,
            num_stages=1,
            enable_backend_opt=True,
            disable_max_ilp_scheduler=not plan.max_ilp,
            tme_issue_warp=plan.issue_warp,
        )
        kernel = _lower(template, x.device, 32 + (r + t) // 8, bf, plan)
    except (
        _TritonError,
        ImportError,
        StopIteration,
        OSError,
        IndexError,
        AssertionError,
        RuntimeError,
        ValueError,
        TypeError,
        AttributeError,
        KeyError,
    ) as exc:
        logger.debug("Skipping addmm_ template: %s", exc)
        return False
    if kernel is None:
        return False
    kernel[grid](*args)
    return True


def _accumulate_product(out, product, split=1):
    count = out.numel()
    block = 1024 if split == 1 else 128
    _accumulate[(triton.cdiv(count, block),)](out, product, count, split, block)
    return out


def _small_fp32(self, mat1, mat2, m, n, k, trans):
    if (
        m == 1
        and trans
        and 512 <= n
        and 3584 <= k <= 4096
        and not _overlaps_inputs(self, mat1, mat2)
    ):
        _addmv_nt[(n // 2,)](self, mat1, mat2, k, 2, 512, num_warps=4, num_stages=1)
        return self
    # Split K to keep small row counts parallel.
    if n <= 1024:
        bn, bk, split = (32, 32, 16) if trans else (32, 16, 32)
    elif k >= 8192:
        bn, bk, split = (32, 16, 8) if trans else (64, 32, 8)
    else:
        bn, bk, split = 32, 32, 4
    product = self.new_empty((split, m, n))
    # A single row needs only a vector reduction, not a padded MMA tile.
    if m == 1 and not trans and 3584 <= n <= 6144 and 3584 <= k <= 4096:
        _addmv_nn[(n // bn, split)](
            mat1, mat2, product, n, k, bn, bk, split, num_warps=4, num_stages=2
        )
    else:
        _split_rows[(n // bn, split)](
            mat1,
            mat2,
            product,
            m,
            n,
            k,
            trans,
            split,
            bn,
            bk,
            num_warps=2,
            num_stages=2,
        )
    return _accumulate_product(self, product, split)


def _addmm_fp32(self, mat1, mat2, m, n, k, trans):
    if m <= 8 and n % 64 == 0 and n <= 8192 and k % 512 == 0 and k <= 16384:
        return _small_fp32(self, mat1, mat2, m, n, k, trans)
    if (
        not trans
        and 64 < m <= 128
        and n >= 12288
        and n % 256 == 0
        and k == 4096
        and not _overlaps_inputs(self, mat1, mat2)
    ):
        # Each tile owns its output, so accumulate directly into self.
        _split_rows[(n // 256, 1, triton.cdiv(m, 64))](
            mat1,
            mat2,
            self,
            m,
            n,
            k,
            False,
            1,
            256,
            32,
            64,
            num_warps=8,
            num_stages=1,
        )
        return self
    if k <= 32768 or m <= 256 or m * n <= 2**22:
        return _accumulate_product(self, mm_fp32(mat1, mat2))
    return None


def _addmm_slabs(self, mat1, mat2, m, n, k, trans, rows):
    product = self.new_empty((rows, n), dtype=torch.float32)
    direct_grid = (
        trans and self.dtype == torch.bfloat16 and (m, n, k) == (8192, 37888, 3584)
    )
    if direct_grid:
        # Map each 256 x 320 output tile directly to a 2D grid.
        rhs = TensorDescriptor.from_tensor(mat2.T, [256, 64])
        tail = TensorDescriptor.from_tensor(mat2.T, [64, 64])
    for start in range(0, m, rows):
        slab = slice(start, start + rows)
        if direct_grid:
            lhs = TensorDescriptor.from_tensor(mat1[slab], [256, 64])
            mm_wide_tle_kernel[(rows // 256, triton.cdiv(n, 320))](
                lhs,
                rhs,
                tail,
                product,
                rows,
                n,
                k,
                True,
                BLOCK_K=64,
                STAGES=2,
                DTYPE=self.dtype,
                GROUP_M=0,
                num_warps=16,
                num_stages=1,
                enable_backend_opt=True,
            )
        else:
            mm_large_half(mat1[slab], mat2, rows, n, k, trans, product)
        _accumulate[(rows * n // 1024,)](
            self[slab],
            product,
            rows * n,
            1,
            1024,
            REVERSE=(m, n, k) == (8192, 6144, 4096),
        )
    return self


@triton.jit
def _addmm_nt_row(X, A, B, N: tl.constexpr, K: tl.constexpr):
    # One output per program. NT makes the reduction dimension contiguous.
    pid = tl.program_id(0)
    row = pid // N
    col = pid % N
    offsets = tl.arange(0, 4096)
    lhs = tl.load(A + row * K + offsets, offsets < K, 0.0).to(tl.float32)
    rhs = tl.load(B + col * K + offsets, offsets < K, 0.0).to(tl.float32)
    dot = tl.sum(lhs * rhs, axis=0)
    tl.store(X + pid, dot + tl.load(X + pid).to(tl.float32))


def _addmm_half(self, mat1, mat2, m, n, k, trans):
    if (
        trans
        and self.dtype == torch.bfloat16
        and (m, n, k) 
        in ((1, 1024, 4096), (1, 512, 3584), (2, 512, 3584), (3, 512, 3584))
        and not _overlaps_inputs(self, mat1, mat2)
    ):
        _addmm_nt_row[(m * n,)](self, mat1, mat2, n, k, num_warps=4)
        return self
    if m == n == k and n <= 1024 and not _overlaps_inputs(self, mat1, mat2):
        # Smaller tiles expose more parallelism on small squares.
        tile = 32 if n <= 384 else 64
        block_k, stages = (128, 1) if n == 1024 else (64, 2)
        _square[(m // tile, n // tile)](
            self,
            mat1,
            mat2,
            n,
            trans,
            tile,
            tile,
            block_k,
            num_warps=4,
            num_stages=stages,
        )
        return self
    if _launch(self, mat1, mat2, m, n, k, trans):
        return self
    # Reuse an FP32 row slab on shapes that benefit from a smaller workspace.
    rows = _SLAB_ROWS.get((m, n, k))
    if (
        m >= 4096
        and m % 1024 == 0
        and n >= 24576
        and n % 256 == 0
        and 3072 <= k <= 4096
    ):
        rows = 512 if n <= 32768 and not trans else 1024
    if rows and not _overlaps_inputs(self, mat1, mat2):
        return _addmm_slabs(self, mat1, mat2, m, n, k, trans, rows)
    product = self.new_empty((m, n), dtype=torch.float32)
    if m <= 1024:
        mm_tme(mat1, mat2, product)
    else:
        mm_large_half(mat1, mat2, m, n, k, trans, product)
    return _accumulate_product(self, product)


def _finish_write(out):
    # ATen's ADInplaceOrView wrapper already owns the bump on redispatch.
    if not torch._C._dispatch_tls_is_dispatch_key_excluded(
        torch._C.DispatchKey.ADInplaceOrView
    ):
        torch.autograd.graph.increment_version(out)
    return out


def addmm_(self, mat1, mat2, *, beta=1, alpha=1):
    logger.debug("GEMS_MTHREADS ADDMM_")
    # Triton sees physical storage, including for contiguous negative views.
    if mat1.is_neg():
        mat1 = mat1.resolve_neg()
    if mat2.is_neg():
        mat2 = mat2.resolve_neg()
    if self.is_neg():
        logical = self.resolve_neg()
        _fallback(logical, mat1, mat2, beta=beta, alpha=alpha)
        return self.copy_(logical)
    if torch.is_grad_enabled() and (
        self.requires_grad or mat1.requires_grad or mat2.requires_grad
    ):
        return _fallback(self, mat1, mat2, beta=beta, alpha=alpha)
    if not (self.ndim == mat1.ndim == mat2.ndim == 2):
        return _fallback(self, mat1, mat2, beta=beta, alpha=alpha)
    m, k = mat1.shape
    n = mat2.shape[1]
    if not (
        alpha == beta == 1
        and mat2.shape[0] == k
        and self.shape == (m, n)
        and self.dtype == mat1.dtype == mat2.dtype
        and self.device == mat1.device == mat2.device
        and self.layout == mat1.layout == mat2.layout == torch.strided
        and self.is_contiguous()
        and mat1.is_contiguous()
        and (mat2.is_contiguous() or mat2.stride() == (1, k))
        and 0 < m * n < 2**31
        and k > 0
        and max(m * k, k * n) < 2**31
    ):
        return _fallback(self, mat1, mat2, beta=beta, alpha=alpha)
    with torch_device_fn.device(self.device):
        trans = mat2.stride(0) == 1
        if (
            n == 1
            and k >= 65536
            and self.dtype in (torch.float16, torch.bfloat16, torch.float32)
        ):
            product = gemv_mm(
                mat1, mat2, self.new_empty((m, n), dtype=torch.float32), m, k
            )
            return _finish_write(_accumulate_product(self, product))
        if self.dtype == torch.float32:
            out = _addmm_fp32(self, mat1, mat2, m, n, k, trans)
            if out is not None:
                return _finish_write(out)
        if (
            TLE_MM_ON
            and self.dtype in (torch.float16, torch.bfloat16)
            and n >= 256
            and n % 64 == 0
            and k % 128 == 0
            and mat1.data_ptr() % 16 == mat2.data_ptr() % 16 == 0
            and ((m <= 256 and 512 <= k <= 32768) or m > 1024 or m == n == k)
        ):
            return _finish_write(_addmm_half(self, mat1, mat2, m, n, k, trans))
        return _fallback(self, mat1, mat2, beta=beta, alpha=alpha)
