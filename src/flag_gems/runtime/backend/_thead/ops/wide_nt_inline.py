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

"""Explicit AIU double buffering for dense ultra-wide GEMM on PPU0010."""

import triton
import triton.language as tl

from flag_gems.utils import libentry

from .gemm_utils import tle

_BLOCK_N = 128
_NUM_WARPS = 8


@triton.jit
def _issue_pair(shared, A, B, k, M: tl.constexpr, K: tl.constexpr, dependency):
    # Four producer warps each write one 32-row cube per operand. All eight
    # warps commit the group and participate in the subsequent CTA barrier.
    return tl.inline_asm_elementwise(
        "{ .reg .u32 tid,warp,row,bytes,a,b; .reg .pred producer;"
        "ppu.mov.u32 tid,%tid.x; ppu.shr.u32 warp,tid,5;"
        "ppu.setp.lt.u32 producer,warp,4;"
        "ppu.shl.b32 row,warp,5; ppu.shl.b32 bytes,warp,12;"
        "ppu.add.u32 a,$1,bytes; ppu.add.u32 b,$2,bytes;"
        "@producer ppu.cp.async.aiu.bulk.tensor.shared.global.padz.swzl.zfill.2d.b16 "
        "[b],[$4],{1,128,$6,0,row,$7},{1,32,64,1};"
        "@producer ppu.cp.async.aiu.bulk.tensor.shared.global.padz.swzl.zfill.2d.b16 "
        "[a],[$3],{1,$5,$6,0,row,$7},{1,32,64,1};"
        "ppu.cp.async.commit_group; ppu.mov.u32 $0,0; }",
        "=r,r,r,l,l,r,r,r,r,~{memory}",
        [shared, shared + 128 * 64 * 2, A, B, M, K, k, dependency],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )


@triton.jit
def _wait_pair(dependency):
    return tl.inline_asm_elementwise(
        "ppu.cp.async.wait_group 0; bar.sync 0; ppu.mov.u32 $0,0;",
        "=r,r,~{memory}",
        [dependency],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )


@triton.jit
def _read_fragment(shared, row, K0: tl.constexpr, dependency):
    # Each swizzled cube covers 32 physical rows of 64 half words.
    return tl.inline_asm_elementwise(
        "ppu.ldmatrix.sync.aligned.m8n8.x4.swzl.shared.b16 "
        "{$0,$1,$2,$3},[$4],{0,$5,1,32,1,$6};",
        "=r,=r,=r,=r,r,r,r,r",
        [shared + row // 32 * 4096, row % 32, 2 * K0, dependency],
        dtype=(tl.int32, tl.int32, tl.int32, tl.int32),
        is_pure=False,
        pack=1,
    )


@triton.jit
def _mma(a, b, c, BF16: tl.constexpr):
    kind: tl.constexpr = "bf16" if BF16 else "f16"
    return tl.inline_asm_elementwise(
        "ppu.mma.sync.aligned.m16n16k16.row.col.f32." + kind + "." + kind + ".f32 "
        "{$0,$1,$2,$3,$4,$5,$6,$7},{$16,$17,$18,$19},{$20,$21,$22,$23},"
        "{$8,$9,$10,$11,$12,$13,$14,$15};",
        "=f,=f,=f,=f,=f,=f,=f,=f,0,1,2,3,4,5,6,7,r,r,r,r,r,r,r,r",
        c + a + b,
        dtype=(tl.float32,) * 8,
        is_pure=False,
        pack=1,
    )


@triton.jit
def _accumulate(shared, row, col, acc, ready, BF16: tl.constexpr):
    for k in tl.static_range(0, 64, 16):
        a0 = _read_fragment(shared, row, k, ready)
        a1 = _read_fragment(shared, row + 64, k, ready)
        next_acc = ()
        for ni in tl.static_range(4):
            b = _read_fragment(shared + 128 * 64 * 2, col + ni * 32, k, ready)
            next_acc += (
                _mma(a0, b, acc[2 * ni], BF16),
                _mma(a1, b, acc[2 * ni + 1], BF16),
            )
        acc = next_acc
    return acc


@triton.jit
def _shuffle_xor(value, distance: tl.constexpr):
    return tl.inline_asm_elementwise(
        "shfl.sync.bfly.b32 $0,$1,$2,31,-1;",
        "=r,r,r",
        [value, distance],
        dtype=tl.int32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _pack(low, high, BF16: tl.constexpr):
    conv: tl.constexpr = "bf16x2" if BF16 else "f16x2"
    return tl.inline_asm_elementwise(
        "ppu.cvt.rn." + conv + ".f32 $0,$2,$1;",
        "=r,f,f",
        [low, high],
        dtype=tl.int32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _store_fragment(
    C, acc, row, col, lane, M: tl.constexpr, N: tl.constexpr, BF16: tl.constexpr
):
    # MMA provides columns lane%4 + {0, 4, 8, 12}. Exchange lanes so each
    # store writes four consecutive elements in the output row.
    for ri in tl.static_range(2):
        left = _pack(acc[4 * ri], acc[4 * ri + 1], BF16)
        right = _pack(acc[4 * ri + 2], acc[4 * ri + 3], BF16)
        perm = tl.where(lane % 2 == 0, 0x5410, 0x3276)
        lo = tl.inline_asm_elementwise(
            "prmt.b32 $0,$1,$2,$3;",
            "=r,r,r,r",
            [left, _shuffle_xor(left, 1), perm],
            dtype=tl.int32,
            is_pure=True,
            pack=1,
        )
        hi = tl.inline_asm_elementwise(
            "prmt.b32 $0,$1,$2,$3;",
            "=r,r,r,r",
            [right, _shuffle_xor(right, 1), perm],
            dtype=tl.int32,
            is_pure=True,
            pack=1,
        )
        first = (lane & 2) == 0
        exchanged = _shuffle_xor(tl.where(first, hi, lo), 2)
        ptr = C + (row + 8 * ri) * N + col
        tl.inline_asm_elementwise(
            "@$4 ppu.st.global.v2.b32 [$1],{$2,$3}; ppu.mov.u32 $0,0;",
            "=r,l,r,r,b,~{memory}",
            [
                ptr,
                tl.where(first, lo, exchanged),
                tl.where(first, exchanged, hi),
                row + 8 * ri < M,
            ],
            dtype=tl.int32,
            is_pure=False,
            pack=1,
        )


@libentry(cache_binding=True)
@triton.jit
def _wide_nt_inline(A, B, C, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr):
    tl.static_assert(N % 128 == 0 and K % 64 == 0 and K >= 128 and M <= 128)
    SLOT_BYTES: tl.constexpr = 2 * 128 * 64 * 2
    GROUP_SIZE: tl.constexpr = 16
    groups: tl.constexpr = (N // 128) // GROUP_SIZE

    pid = tl.program_id(0)
    # Spread consecutive CTAs across B; leave a partial group in natural order.
    tile = tl.where(
        pid < groups * GROUP_SIZE, (pid % GROUP_SIZE) * groups + pid // GROUP_SIZE, pid
    )
    col0 = tile * 128
    b = B + col0.to(tl.int64) * K

    buffer = tle.gpu.alloc(
        [2 * SLOT_BYTES],
        tl.int8,
        layout=None,
        scope=tle.gpu.smem,
        nv_mma_shared_layout=False,
    )
    base = tle.gpu.local_ptr(buffer, (0,)).to(tl.int64).to(tl.int32)
    thread = tl.inline_asm_elementwise(
        "ppu.mov.u32 $0,%tid.x;",
        "=r,r",
        [tl.arange(0, 256)],
        dtype=tl.int32,
        is_pure=True,
        pack=1,
    )
    lane = thread % 32
    warp = thread // 32
    row = warp // 2 * 16
    col = warp % 2 * 16
    BF16: tl.constexpr = A.dtype.element_ty == tl.bfloat16

    zero = tl.full((256,), 0, tl.float32)
    acc = ((zero,) * 8,) * 8
    dependency = _issue_pair(base, A, b, 0, M, K, tl.full((), 0, tl.int32))
    for k_tile in range(K // 64 - 1):
        ready = _wait_pair(dependency)
        current = k_tile % 2
        # The wait barrier also retires readers of the slot to be reused.
        # Write the other slot before this tile's TSM loads and MMA.
        dependency = _issue_pair(
            base + (1 - current) * SLOT_BYTES, A, b, (k_tile + 1) * 64, M, K, ready
        )
        acc = _accumulate(base + current * SLOT_BYTES, row, col, acc, ready, BF16)

    ready = _wait_pair(dependency)
    acc = _accumulate(
        base + ((K // 64 - 1) % 2) * SLOT_BYTES, row, col, acc, ready, BF16
    )
    for ni in tl.static_range(4):
        for mi in tl.static_range(2):
            _store_fragment(
                C,
                acc[2 * ni + mi],
                row + mi * 64 + lane // 4,
                col0 + col + ni * 32 + lane % 4 * 4,
                lane,
                M,
                N,
                BF16,
            )


def run_inline_wide_mm(a, b, out):
    m, k = a.shape
    n = b.shape[1]
    _wide_nt_inline[(n // _BLOCK_N,)](
        a, b, out, m, n, k, num_warps=_NUM_WARPS, num_stages=1
    )
    return out
