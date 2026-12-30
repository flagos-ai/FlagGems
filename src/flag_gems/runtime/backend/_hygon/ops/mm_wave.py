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

"""gfx936 register pipeline for aligned row-major products."""

from functools import lru_cache

import torch
import triton
import triton.language as tl

try:
    import triton.experimental.tle as tle_api
    import triton.experimental.tle.language as tle
except ImportError:
    tle_api = None
    tle = None

_SUPPORTS_WAVE_TLE = hasattr(tle_api, "is_tle_supported") and tle_api.is_tle_supported(
    ("gpu.alloc", "gpu.local_ptr")
)


@lru_cache(None)
def _pipeline(rows, waves, dtype):
    """Generate the unrolled four-slot loop for 16*rows by 64 output tiles.

    The first 16*rows VGPRs hold FP32 accumulators. Each subsequent slot
    holds one 16-byte packet per lane per A row group and four B packets.
    s32:39 are the two buffer descriptors, s40:42 and s46:47 advance A
    and B independently, and s50 counts the remaining 32-wide steps.
    """
    accum = rows * 16
    stride = 4 * (rows + 4)
    outputs = accum // waves
    lines = []
    emit = lines.append
    inputs = ["s"] * 6 + ["v", "v", "s", "s", "s", "v", "v", "v", "v", "s", "s"]
    args = [f"${outputs + i}" for i in range(len(inputs))]
    am, bn, lda, steps, da, write, read, perm, shared, ldb, db = args[6:]
    for reg, arg in zip((32, 33, 34, 36, 37, 38), args[:6]):
        emit(f"s_mov_b32 s{reg}, {arg}")
    emit("s_mov_b32 s35, 0x20000")
    emit("s_mov_b32 s39, 0x20000")
    for i in range(accum):
        emit(f"v_mov_b32 v{i}, 0")
    for i in range(rows):
        emit(f"s_mul_i32 s{40 + i}, {lda}, {i}")
    emit("s_mov_b32 s46, 0")
    emit(f"s_mov_b32 s47, {ldb}")
    emit(f"s_mov_b32 s50, {steps}")

    def load(slot):
        start = accum + slot * stride
        for i in range(rows):
            reg = start + 4 * i
            emit(
                f"buffer_load_dwordx4 v[{reg}:{reg + 3}], {am}, s[32:35], s{40 + i} offen"
            )
        for j in range(4):
            reg = start + 4 * (rows + j)
            emit(
                f"buffer_load_dwordx4 v[{reg}:{reg + 3}], {bn}, s[36:39], "
                f"s{46 + j % 2} offen offset:{j // 2 * 64}"
            )
        for i in range(rows):
            emit(f"s_add_u32 s{40 + i}, s{40 + i}, {da}")
        for reg in (46, 47):
            emit(f"s_add_u32 s{reg}, s{reg}, {db}")

    def transpose(slot, pending):
        # B is transposed by the LDS matrix read. A only needs a lane
        # permutation. Each wave owns a separate 4 KiB scratch region.
        start = accum + slot * stride
        emit(f"s_waitcnt vmcnt({min(15, pending * (rows + 4))})")
        for j in range(4):
            reg = start + 4 * (rows + j)
            emit(f"ds_write_b128 {shared}, v[{reg}:{reg + 3}] offset:{j * 1024}")
        for reg in range(start, start + rows * 4):
            emit(f"ds_bpermute_b32 v{reg}, {perm}, v{reg}")
        emit(f"s_waitcnt lgkmcnt({rows * 4})")
        for j in range(4):
            reg = start + 4 * (rows + j)
            emit(f"ds_read_m32x16_b16 v[{reg}:{reg + 3}], {shared} offset:{j * 1024}")

    def dot(slot):
        start = accum + slot * stride
        for half in range(2):
            for i in range(rows):
                a = start + 4 * i + 2 * half
                for j in range(4):
                    b = start + 4 * (rows + 2 * (j // 2) + half) + 2 * (j % 2)
                    c = 4 * (4 * i + j)
                    emit(
                        f"v_mmac_f32_16x16x16_{dtype} v[{c}:{c + 3}], "
                        f"v[{b}:{b + 1}], v[{a}:{a + 1}], v[{c}:{c + 3}]"
                    )

    for i in range(4):
        load(i)
    transpose(0, 3)
    emit("s_sub_u32 s50, s50, 4")
    emit("s_cmp_eq_u32 s50, 0")
    emit("s_cbranch_scc1 .Ldrain")
    emit(".Ltiles:")
    for i in range(4):
        # The next transpose's LDS wait also retires the current fragment.
        transpose((i + 1) % 4, 2)
        dot(i)
        load(i)
    emit("s_sub_u32 s50, s50, 4")
    emit("s_cmp_gt_u32 s50, 0")
    emit("s_cbranch_scc1 .Ltiles")
    emit(".Ldrain:")
    for i in range(4):
        if i < 3:
            transpose(i + 1, 2 - i)
        else:
            emit("s_waitcnt lgkmcnt(0)")
        dot(i)

    if waves > 1:
        # Reuse LDS for partial sums. Each wave reads every K partition
        # of its own output fragments and forwards only the reduced values.
        emit("s_barrier")
        for i in range(0, accum, 4):
            emit(f"ds_write_b128 {write}, v[{i}:{i + 3}] offset:{i * 256 * waves}")
        emit("s_waitcnt lgkmcnt(0)")
        emit("s_barrier")
        for i in range(0, accum, 4):
            emit(f"ds_read_b128 v[{i}:{i + 3}], {read} offset:{i * 256}")
        emit("s_waitcnt lgkmcnt(0)")
        for i in range(0, outputs, 4):
            for j in range(4):
                reg = i * waves + j
                for part in range(1, waves):
                    emit(f"v_add_f32 v{reg}, v{reg}, v{reg + 4 * part}")
                if i:
                    emit(f"v_mov_b32 v{i + j}, v{reg}")

    constraints = [f"=&{{v{i}}}" for i in range(outputs)] + inputs
    constraints.extend(f"~{{s{i}}}" for i in range(32, 51))
    constraints.extend(f"~{{v{i}}}" for i in range(outputs, accum + 4 * stride))
    constraints.extend(("~{scc}", "~{memory}"))
    return "\n".join(lines), ",".join(constraints), (tl.float32,) * outputs


@triton.jit
def _wave_mm(
    A,
    B,
    C,
    M,
    N,
    K,
    ROWS: tl.constexpr,
    W: tl.constexpr,
    ASM: tl.constexpr,
    CON: tl.constexpr,
    TYPES: tl.constexpr,
):
    t = tl.arange(0, W * 64)
    lane = t % 64
    wave = t // 64
    m0 = tl.program_id(0) * ROWS * 16
    n0 = tl.program_id(1) * 64
    r = lane // 4
    # Each lane fetches eight adjacent elements. The two MMACs see
    # consecutive groups of four in A, so B rows use the same K ordering.
    ak = wave * 32 + (lane % 4) * 8
    bk = wave * 32 + r // 4 * 8 + r % 4
    addr_a = A.to(tl.uint64)
    addr_b = B.to(tl.uint64)
    count: tl.constexpr = ROWS * 4 // W
    lds = tle.gpu.alloc(
        (tl.constexpr(triton.next_power_of_2(ROWS * 4 * W * 256)),),
        tl.float32,
        nv_mma_shared_layout=False,
    )
    base = tle.gpu.local_ptr(lds, (0,)).to(tl.uint64).to(tl.uint32)
    acc = tl.inline_asm_elementwise(
        ASM,
        CON,
        [
            addr_a.to(tl.uint32),
            (addr_a >> 32).to(tl.uint32),
            M * K * 2,
            addr_b.to(tl.uint32),
            (addr_b >> 32).to(tl.uint32),
            N * K * 2,
            ((m0 + r) * K + ak) * 2,
            (n0 + (lane % 4) * 8 + bk * N) * 2,
            32 * K,
            K // (32 * W),
            tl.full((), 64 * W, tl.int32),
            base + t * 16,
            base + lane * 16 + wave * count * 1024 * W,
            (lane % 16 * 4 + lane // 16) * 4,
            base + wave * 4096 + (r * 4 + ((lane % 4) ^ (r % 4))) * 16,
            8 * N,
            64 * W * N,
        ],
        dtype=TYPES,
        is_pure=False,
        pack=1,
    )
    for i in tl.static_range(count):
        fragment = wave * count + i
        for j in tl.static_range(4):
            m = m0 + fragment // 4 * 16 + lane // 16 + j * 4
            n = n0 + fragment % 4 * 16 + lane % 16
            tl.store(C + m * N + n, acc[i * 4 + j])


def launch_wave(a, b, c):
    m, k = a.shape
    n = b.shape[1]
    # Full tiles only. Large grids distribute work over output tiles.
    # Smaller grids instead partition the reduction over four waves.
    waves = 1 if m * n >= 256 * 1024 else 4
    if (
        not _SUPPORTS_WAVE_TLE
        or not b.is_contiguous()
        or n % 64
        or k % (128 * waves)
        or m * n < 64 * 1024
        or (m % 48 and m % 32)
        or any(t.data_ptr() % 16 for t in (a, b, c))
    ):
        return False
    rows = 3 if m % 48 == 0 else 2
    dtype = "bf16" if a.dtype == torch.bfloat16 else "f16"
    _wave_mm[(m // (rows * 16), n // 64)](
        a,
        b,
        c,
        m,
        n,
        k,
        rows,
        waves,
        *_pipeline(rows, waves, dtype),
        num_warps=waves,
        num_stages=1,
    )
    return True
