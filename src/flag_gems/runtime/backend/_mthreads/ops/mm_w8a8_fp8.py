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

import inspect
from collections import OrderedDict
from copy import deepcopy
from pathlib import Path
from threading import Lock

import torch
import triton
import triton.language as tl
from triton.tools.tensor_descriptor import TensorDescriptor

from flag_gems import runtime
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry, libtuner
from flag_gems.utils.triton_version_utils import HAS_TLE

_HAS_WS = False
_HAS_TME_CACHE_POLICY = False
_HAS_WS_SCHEDULER_CONTROL = False
if HAS_TLE:
    import triton.experimental.tle.language as tle

    # Released FlagTree builds may provide TLE without the SQMMA/WS API.
    _HAS_WS = (
        "pipe" in vars(tle)
        and {"alloc", "smem", "copy", "warp_specialize", "wgmma", "wgmma_wait"}
        <= vars(tle.gpu).keys()
    )
    mthreads_tle = vars(tle.gpu).get("mthreads")
    _HAS_TME_CACHE_POLICY = (
        _HAS_WS
        and hasattr(mthreads_tle, "TMECachePolicy")
        and "cache_policy" in inspect.signature(tle.gpu.copy).parameters
    )
    _HAS_WS_SCHEDULER_CONTROL = (
        mthreads_tle is not None
        and vars(mthreads_tle).get("MTHREADS_TLE_DISABLE_MAX_ILP_SCHEDULER_VERSION", 0)
        >= 1
    )


_CONFIG_YAML = str(Path(__file__).resolve().parent.parent / "tune_configs.yaml")
_TUNE_KEY = [
    "M",
    "N",
    "K",
    "AM",
    "AK",
    "BK_STRIDE",
    "BN_STRIDE",
    "DESCRIPTOR",
    "SPLIT_K",
]
if _HAS_WS:
    # Multi-consumer SQMMA requires the MUSA compiler fixes in FlagTree #1267.

    def _set_blocks(args):
        args["A"].block_shape = [args["BM"], args["BK"]]
        args["B"].block_shape = [args["BN"], args["BK"]]

    def _prune_ws_configs(configs, named_args, **kwargs):
        args = {**named_args, **kwargs}
        m, n, k = args["M"], args["N"], args["K"]
        result = []
        for config in configs:
            p = config.kwargs
            bm, bn, bk = p["BM"], p["BN"], p["BK"]
            if bm > m or bn * p["NC"] > n:
                continue
            # This fine grid triggers transaction-barrier faults on repeated
            # S5000 launches; larger-K tiles retain coverage of these shapes.
            if bm == bn == 64 and bk == 128 and p["STAGES"] == 3:
                continue
            # Avoid fine-grained long-K grids after MP31 repeated-launch failures.
            if k >= 2048 and bm * bn < 16384 and not (bm >= 128 and bk >= 512):
                continue
            if k >= 2048 and m >= 128 and bm < 128:
                continue
            # Large-M multi-consumer tiles hit read/write barrier errors at long K.
            if k >= 4096 and bm >= 512 and p["NC"] > 1:
                continue
            if p["NC"] > 1 and bm * bn > 64 * p["CW"] * 32:
                continue
            if p["NC"] > 1 and n % (bn * p["NC"]):
                continue
            steps = triton.cdiv(k, bk)
            if p["STAGES"] > steps + 1:
                continue
            # Avoid single-slot producer/consumer reuse when K spans multiple tiles.
            if steps > 1 and p["STAGES"] == 1:
                continue
            result.append(deepcopy(config))
        return result

    @triton.jit
    def _tile_index(
        tile,
        M: tl.constexpr,
        N: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        GM: tl.constexpr,
    ):
        grid_m = tl.cdiv(M, BM)
        grid_n = tl.cdiv(N, BN)
        if GM == 1:
            return tile // grid_n, tile % grid_n
        group = tile // (GM * grid_n)
        # Full groups need no runtime division by the size of the last group.
        if M % (BM * GM) == 0:
            return group * GM + tile % GM, tile // GM % grid_n
        group_m = tl.minimum(GM, grid_m - group * GM)
        pm = group * GM + tile % group_m
        pn = tile % (GM * grid_n) // group_m
        return pm, pn

    # Older MThreads compilers provide WS but use the original copy signature.
    if _HAS_TME_CACHE_POLICY:

        @triton.jit
        def _copy_fp8_tile(
            src, dst, shape: tl.constexpr, offsets, persist: tl.constexpr
        ):
            policy: tl.constexpr = (
                tle.gpu.mthreads.TMECachePolicy(inner="normal", outer="persist")
                if persist
                else None
            )
            tle.gpu.copy(src, dst, shape, offsets, cache_policy=policy)

    else:

        @triton.jit
        def _copy_fp8_tile(
            src, dst, shape: tl.constexpr, offsets, persist: tl.constexpr
        ):
            tle.gpu.copy(src, dst, shape, offsets)

    @triton.jit
    def _produce(
        writer,
        finish,
        A,
        B,
        M: tl.constexpr,
        N: tl.constexpr,
        K: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        BK: tl.constexpr,
        NC: tl.constexpr,
        GM: tl.constexpr,
        STAGES: tl.constexpr,
        TRANSPOSED: tl.constexpr = False,
    ):
        # Moderate-row GEMMs repeatedly stream the weight tile. Preserve it in
        # the outer cache across CTAs; this does not retain input tensors.
        persist: tl.constexpr = M <= 2048 or TRANSPOSED
        pm, pn = _tile_index(tl.program_id(0), M, N, BM, BN * NC, GM)
        for block in tl.range(0, tl.cdiv(K, BK), num_stages=1):
            slot = writer.acquire(block)
            _copy_fp8_tile(A, slot.a, (BM, BK), (pm * BM, block * BK), persist)
            _copy_fp8_tile(B, slot.b0, (BN, BK), (pn * BN * NC, block * BK), persist)
            if NC >= 2:
                _copy_fp8_tile(
                    B,
                    slot.b1,
                    (BN, BK),
                    (pn * BN * NC + BN, block * BK),
                    persist,
                )
            if NC >= 3:
                _copy_fp8_tile(
                    B,
                    slot.b2,
                    (BN, BK),
                    (pn * BN * NC + 2 * BN, block * BK),
                    persist,
                )
            if NC >= 4:
                _copy_fp8_tile(
                    B,
                    slot.b3,
                    (BN, BK),
                    (pn * BN * NC + 3 * BN, block * BK),
                    persist,
                )
            writer.commit(block)
        # Keep producer-owned pipeline resources live through the final release.
        writer.acquire(tl.cdiv(K, BK) + STAGES - 1)
        # Every warp partition joins before CTA resources can be reclaimed.
        tle.gpu.barrier_arrive(finish, phaseIdx=0)
        tle.gpu.barrier_wait(finish, phaseIdx=0)

    @triton.jit
    def _consume(
        reader,
        reader_sync,
        finish,
        C,
        SA,
        SB,
        M: tl.constexpr,
        N: tl.constexpr,
        K: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        BK: tl.constexpr,
        NC: tl.constexpr,
        GM: tl.constexpr,
        ROLE: tl.constexpr,
        FRAGMENTED: tl.constexpr,
        TRANSPOSED: tl.constexpr = False,
    ):
        TN: tl.constexpr = BN + BN // 4 if FRAGMENTED else BN * NC
        CN: tl.constexpr = BN // 4 if FRAGMENTED and ROLE == 1 else BN
        pm, pn = _tile_index(tl.program_id(0), M, N, BM, TN, GM)
        acc = tl.zeros((BM, CN), tl.float32)
        for block in tl.range(0, tl.cdiv(K, BK), num_stages=1):
            ready = reader.wait(block)
            if ROLE == 0:
                bb = ready.slot.b0
            elif ROLE == 1:
                bb = ready.slot.b1
            elif ROLE == 2:
                bb = ready.slot.b2
            else:
                bb = ready.slot.b3
            acc = tle.gpu.wgmma(ready.slot.a, bb, acc, trans_b=True)
            acc = tle.gpu.wgmma_wait(0, acc)
            # All consumer warps finish reading this slot before its release.
            tle.gpu.barrier_arrive(reader_sync, phaseIdx=block & 1)
            tle.gpu.barrier_wait(reader_sync, phaseIdx=block & 1)
            reader.release(block)
        rm = pm * BM + tl.arange(0, BM)
        rn = pn * TN + ROLE * BN + tl.arange(0, CN)
        acc *= tl.load(SA)
        acc *= tl.load(SB)
        # The small-row path computes B.T @ A.T and stores the transposed tile.
        if TRANSPOSED:
            offset = rn[None, :].to(tl.int64) * M + rm[:, None]
        else:
            offset = rm[:, None].to(tl.int64) * N + rn[None, :]
        tl.store(
            C + offset,
            acc,
            (rm[:, None] < M) & (rn[None, :] < N),
        )
        # Every warp partition joins before CTA resources can be reclaimed.
        tle.gpu.barrier_arrive(finish, phaseIdx=0)
        tle.gpu.barrier_wait(finish, phaseIdx=0)

    @libentry()
    @libtuner(
        configs=runtime.ops_get_configs(
            "mm_w8a8_fp8_musa_ws_default", yaml_path=_CONFIG_YAML, pre_hook=_set_blocks
        ),
        key=["M", "N", "K"],
        strategy=["default"] * 3,
        warmup=5,
        rep=10,
        prune_configs_by={"early_config_prune": _prune_ws_configs},
        flagtune_op_name="mm_w8a8_fp8",
        flagtune_expand_op_name="mm_w8a8_fp8_musa_ws",
        flagtune_yaml_path=_CONFIG_YAML,
        flagtune_pre_hook=_set_blocks,
    )
    @triton.jit
    def ws_multi_kernel(
        A,
        B,
        C,
        SA,
        SB,
        M: tl.constexpr,
        N: tl.constexpr,
        K: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        BK: tl.constexpr,
        NC: tl.constexpr,
        CW: tl.constexpr,
        PW: tl.constexpr,
        STAGES: tl.constexpr,
        GM: tl.constexpr,
        TRANSPOSED: tl.constexpr = False,
    ):
        aa = tle.gpu.alloc(
            (STAGES, BM, BK), A.dtype, scope=tle.gpu.smem, nv_mma_shared_layout=True
        )
        b0 = tle.gpu.alloc(
            (STAGES, BN, BK), B.dtype, scope=tle.gpu.smem, nv_mma_shared_layout=True
        )
        if NC >= 2:
            b1 = tle.gpu.alloc(
                (STAGES, BN, BK), B.dtype, scope=tle.gpu.smem, nv_mma_shared_layout=True
            )
        if NC >= 3:
            b2 = tle.gpu.alloc(
                (STAGES, BN, BK), B.dtype, scope=tle.gpu.smem, nv_mma_shared_layout=True
            )
        if NC >= 4:
            b3 = tle.gpu.alloc(
                (STAGES, BN, BK), B.dtype, scope=tle.gpu.smem, nv_mma_shared_layout=True
            )
        if NC == 1:
            pipe = tle.pipe(
                capacity=STAGES, scope="cta", name="ab", readers=("r0",), a=aa, b0=b0
            )
        elif NC == 2:
            pipe = tle.pipe(
                capacity=STAGES,
                scope="cta",
                name="ab",
                readers=("r0", "r1"),
                a=aa,
                b0=b0,
                b1=b1,
            )
        elif NC == 3:
            pipe = tle.pipe(
                capacity=STAGES,
                scope="cta",
                name="ab",
                readers=("r0", "r1", "r2"),
                a=aa,
                b0=b0,
                b1=b1,
                b2=b2,
            )
        else:
            pipe = tle.pipe(
                capacity=STAGES,
                scope="cta",
                name="ab",
                readers=("r0", "r1", "r2", "r3"),
                a=aa,
                b0=b0,
                b1=b1,
                b2=b2,
                b3=b3,
            )
        finish = tle.gpu.alloc_barriers(
            1, arrive_count=NC * CW + PW, init=tle.gpu.PENDING
        )
        reader_sync = tle.gpu.alloc_barriers(NC, arrive_count=CW, init=tle.gpu.PENDING)
        if NC == 1:
            tle.gpu.warp_specialize(
                [
                    (
                        _consume,
                        (
                            pipe.reader("r0", fields=("a", "b0")),
                            reader_sync[0],
                            finish[0],
                            C,
                            SA,
                            SB,
                            M,
                            N,
                            K,
                            BM,
                            BN,
                            BK,
                            NC,
                            GM,
                            0,
                            False,
                            TRANSPOSED,
                        ),
                    ),
                    (
                        _produce,
                        (
                            pipe.writer(),
                            finish[0],
                            A,
                            B,
                            M,
                            N,
                            K,
                            BM,
                            BN,
                            BK,
                            NC,
                            GM,
                            STAGES,
                            TRANSPOSED,
                        ),
                    ),
                ],
                worker_num_warps=[PW],
                worker_num_regs=[24],
            )
        elif NC == 2:
            tle.gpu.warp_specialize(
                [
                    (
                        _consume,
                        (
                            pipe.reader("r0", fields=("a", "b0")),
                            reader_sync[0],
                            finish[0],
                            C,
                            SA,
                            SB,
                            M,
                            N,
                            K,
                            BM,
                            BN,
                            BK,
                            NC,
                            GM,
                            0,
                            False,
                            TRANSPOSED,
                        ),
                    ),
                    (
                        _consume,
                        (
                            pipe.reader("r1", fields=("a", "b1")),
                            reader_sync[1],
                            finish[0],
                            C,
                            SA,
                            SB,
                            M,
                            N,
                            K,
                            BM,
                            BN,
                            BK,
                            NC,
                            GM,
                            1,
                            False,
                            TRANSPOSED,
                        ),
                    ),
                    (
                        _produce,
                        (
                            pipe.writer(),
                            finish[0],
                            A,
                            B,
                            M,
                            N,
                            K,
                            BM,
                            BN,
                            BK,
                            NC,
                            GM,
                            STAGES,
                            TRANSPOSED,
                        ),
                    ),
                ],
                worker_num_warps=[CW, PW],
                worker_num_regs=[128, 24],
            )
        elif NC == 3:
            tle.gpu.warp_specialize(
                [
                    (
                        _consume,
                        (
                            pipe.reader("r0", fields=("a", "b0")),
                            reader_sync[0],
                            finish[0],
                            C,
                            SA,
                            SB,
                            M,
                            N,
                            K,
                            BM,
                            BN,
                            BK,
                            NC,
                            GM,
                            0,
                            False,
                            TRANSPOSED,
                        ),
                    ),
                    (
                        _consume,
                        (
                            pipe.reader("r1", fields=("a", "b1")),
                            reader_sync[1],
                            finish[0],
                            C,
                            SA,
                            SB,
                            M,
                            N,
                            K,
                            BM,
                            BN,
                            BK,
                            NC,
                            GM,
                            1,
                            False,
                            TRANSPOSED,
                        ),
                    ),
                    (
                        _consume,
                        (
                            pipe.reader("r2", fields=("a", "b2")),
                            reader_sync[2],
                            finish[0],
                            C,
                            SA,
                            SB,
                            M,
                            N,
                            K,
                            BM,
                            BN,
                            BK,
                            NC,
                            GM,
                            2,
                            False,
                            TRANSPOSED,
                        ),
                    ),
                    (
                        _produce,
                        (
                            pipe.writer(),
                            finish[0],
                            A,
                            B,
                            M,
                            N,
                            K,
                            BM,
                            BN,
                            BK,
                            NC,
                            GM,
                            STAGES,
                            TRANSPOSED,
                        ),
                    ),
                ],
                worker_num_warps=[CW, CW, PW],
                worker_num_regs=[128, 128, 24],
            )
        else:
            tle.gpu.warp_specialize(
                [
                    (
                        _consume,
                        (
                            pipe.reader("r0", fields=("a", "b0")),
                            reader_sync[0],
                            finish[0],
                            C,
                            SA,
                            SB,
                            M,
                            N,
                            K,
                            BM,
                            BN,
                            BK,
                            NC,
                            GM,
                            0,
                            False,
                            TRANSPOSED,
                        ),
                    ),
                    (
                        _consume,
                        (
                            pipe.reader("r1", fields=("a", "b1")),
                            reader_sync[1],
                            finish[0],
                            C,
                            SA,
                            SB,
                            M,
                            N,
                            K,
                            BM,
                            BN,
                            BK,
                            NC,
                            GM,
                            1,
                            False,
                            TRANSPOSED,
                        ),
                    ),
                    (
                        _consume,
                        (
                            pipe.reader("r2", fields=("a", "b2")),
                            reader_sync[2],
                            finish[0],
                            C,
                            SA,
                            SB,
                            M,
                            N,
                            K,
                            BM,
                            BN,
                            BK,
                            NC,
                            GM,
                            2,
                            False,
                            TRANSPOSED,
                        ),
                    ),
                    (
                        _consume,
                        (
                            pipe.reader("r3", fields=("a", "b3")),
                            reader_sync[3],
                            finish[0],
                            C,
                            SA,
                            SB,
                            M,
                            N,
                            K,
                            BM,
                            BN,
                            BK,
                            NC,
                            GM,
                            3,
                            False,
                            TRANSPOSED,
                        ),
                    ),
                    (
                        _produce,
                        (
                            pipe.writer(),
                            finish[0],
                            A,
                            B,
                            M,
                            N,
                            K,
                            BM,
                            BN,
                            BK,
                            NC,
                            GM,
                            STAGES,
                            TRANSPOSED,
                        ),
                    ),
                ],
                worker_num_warps=[CW, CW, CW, PW],
                worker_num_regs=[128, 128, 128, 24],
            )

    @triton.jit
    def produce_persistent_fp8(
        writer,
        finish,
        A,
        B,
        M: tl.constexpr,
        N: tl.constexpr,
        K: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        BK: tl.constexpr,
        GM: tl.constexpr,
        SMS: tl.constexpr,
        UNROLL: tl.constexpr,
        STAGES: tl.constexpr,
    ):
        tile_count = tl.cdiv(M, BM) * tl.cdiv(N, BN)
        steps: tl.constexpr = tl.cdiv(K, BK)
        count = tl.cdiv(tile_count - tl.program_id(0), SMS)
        for batch in tl.range(0, count, num_stages=1):
            tile = tl.program_id(0) + batch * SMS
            pm, pn = _tile_index(tile, M, N, BM, BN, GM)
            for block in tl.range(0, steps, num_stages=1, loop_unroll_factor=UNROLL):
                iteration = batch * steps + block
                slot = writer.acquire(iteration)
                _copy_fp8_tile(A, slot.a, (BM, BK), (pm * BM, block * BK), True)
                # Large grids reuse A across columns. Let B use the normal
                # cache policy instead of pinning both operands in the outer cache.
                _copy_fp8_tile(
                    B, slot.b0, (BN, BK), (pn * BN, block * BK), M < 4096 or K < 1024
                )
                writer.commit(iteration)
        # Keep producer-owned pipeline resources live through the final release.
        writer.acquire(count * steps + STAGES - 1)
        # Every warp partition joins before CTA resources can be reclaimed.
        tle.gpu.barrier_arrive(finish, phaseIdx=0)
        tle.gpu.barrier_wait(finish, phaseIdx=0)

    @triton.jit
    def consume_persistent_fp8(
        reader,
        reader_sync,
        finish,
        C,
        SA,
        SB,
        M: tl.constexpr,
        N: tl.constexpr,
        K: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        BK: tl.constexpr,
        GM: tl.constexpr,
        SMS: tl.constexpr,
        UNROLL: tl.constexpr,
    ):
        tile_count = tl.cdiv(M, BM) * tl.cdiv(N, BN)
        steps: tl.constexpr = tl.cdiv(K, BK)
        count = tl.cdiv(tile_count - tl.program_id(0), SMS)
        scale_a = tl.load(SA)
        scale_b = tl.load(SB)
        for batch in tl.range(0, count, num_stages=1):
            tile = tl.program_id(0) + batch * SMS
            pm, pn = _tile_index(tile, M, N, BM, BN, GM)
            acc = tl.zeros((BM, BN), tl.float32)
            for block in tl.range(0, steps, num_stages=1, loop_unroll_factor=UNROLL):
                iteration = batch * steps + block
                ready = reader.wait(iteration)
                acc = tle.gpu.wgmma(ready.slot.a, ready.slot.b0, acc, trans_b=True)
                acc = tle.gpu.wgmma_wait(0, acc)
                # All consumer warps finish reading this slot before its release.
                tle.gpu.barrier_arrive(reader_sync, phaseIdx=iteration & 1)
                tle.gpu.barrier_wait(reader_sync, phaseIdx=iteration & 1)
                reader.release(iteration)
            rm = pm * BM + tl.arange(0, BM)
            rn = pn * BN + tl.arange(0, BN)
            value = acc * scale_a * scale_b
            if tl.cdiv(M, BM) * BM * N < 2147483648:
                row = rm * N
            else:
                row = rm.to(tl.int64) * N
            dst = C + row[:, None] + rn[None, :]
            if M % BM == 0 and N % BN == 0:
                tl.store(dst, value)
            else:
                tl.store(dst, value, (rm[:, None] < M) & (rn[None, :] < N))
        # Every warp partition joins before CTA resources can be reclaimed.
        tle.gpu.barrier_arrive(finish, phaseIdx=0)
        tle.gpu.barrier_wait(finish, phaseIdx=0)

    @libentry()
    @triton.jit
    def persistent_fp8_kernel(
        A,
        B,
        C,
        SA,
        SB,
        M: tl.constexpr,
        N: tl.constexpr,
        K: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        BK: tl.constexpr,
        NC: tl.constexpr,
        CW: tl.constexpr,
        PW: tl.constexpr,
        STAGES: tl.constexpr,
        GM: tl.constexpr,
        SMS: tl.constexpr,
        UNROLL: tl.constexpr,
    ):
        aa = tle.gpu.alloc(
            (STAGES, BM, BK), A.dtype, scope=tle.gpu.smem, nv_mma_shared_layout=True
        )
        bb = tle.gpu.alloc(
            (STAGES, BN, BK), B.dtype, scope=tle.gpu.smem, nv_mma_shared_layout=True
        )
        pipe = tle.pipe(
            capacity=STAGES, scope="cta", name="ab", readers=("r0",), a=aa, b0=bb
        )
        finish = tle.gpu.alloc_barriers(1, arrive_count=CW + PW, init=tle.gpu.PENDING)
        reader_sync = tle.gpu.alloc_barriers(1, arrive_count=CW, init=tle.gpu.PENDING)
        tle.gpu.warp_specialize(
            [
                (
                    consume_persistent_fp8,
                    (
                        pipe.reader("r0", fields=("a", "b0")),
                        reader_sync[0],
                        finish[0],
                        C,
                        SA,
                        SB,
                        M,
                        N,
                        K,
                        BM,
                        BN,
                        BK,
                        GM,
                        SMS,
                        UNROLL,
                    ),
                ),
                (
                    produce_persistent_fp8,
                    (
                        pipe.writer(),
                        finish[0],
                        A,
                        B,
                        M,
                        N,
                        K,
                        BM,
                        BN,
                        BK,
                        GM,
                        SMS,
                        UNROLL,
                        STAGES,
                    ),
                ),
            ],
            worker_num_warps=[PW],
            worker_num_regs=[24],
        )

    short_ws_kernel = libentry()(ws_multi_kernel.fn.fn)


_WS_LAUNCH_CACHE = OrderedDict()
_WS_LAUNCH_LOCK = Lock()


def _launch_ws_tuned(kernel, grid, args, *, fixed_config=None):
    """Cache compiled launch metadata, while keeping tuning and tensor data live."""
    a, b = args[0], args[1]
    out, sa, sb, m, n, k = args[2:8]
    options = {"enable_backend_opt": True}
    if _HAS_WS_SCHEDULER_CONTROL:
        # Keep WS SQMMA scheduling free of max-ILP expansion for repeated launches.
        # Older wheels retain their supported compiler options unchanged.
        options["disable_max_ilp_scheduler"] = True
    if fixed_config is None:
        tuner = kernel.fn
        if tuner._run_mode.value != "normal":
            with _WS_LAUNCH_LOCK:
                _WS_LAUNCH_CACHE.clear()
            return kernel[grid](*args, **options)
        kernel._apply_flagtune()
        configuration = (
            tuner._flagtune_selection_token,
            id(tuner.configs),
            tuner.configs_hash,
            tuner._benchmark_protocol,
        )
    else:
        # Fixed short-grid launches have no tuner. Reuse the same bounded
        # metadata cache without rebinding all kernel arguments on every call.
        options.update(fixed_config)
        configuration = tuple(args[8:])
    # Both callers validate aligned E4M3 descriptors, scalar FP32 scales and a
    # contiguous BF16 output. Runtime pointers remain live on cache hits.
    key = (
        kernel,
        configuration,
        tuple(options.items()),
        a.base.device,
        m,
        n,
        k,
        tuple(a.strides),
        tuple(b.strides),
        out.data_ptr() % 16,
        sa.data_ptr() % 16,
        sb.data_ptr() % 16,
    )
    with _WS_LAUNCH_LOCK:
        cached = _WS_LAUNCH_CACHE.get(key)
        if cached is not None:
            _WS_LAUNCH_CACHE.move_to_end(key)
    if cached is None:
        compiled, meta = kernel[grid](*args, **options)
        tail = tuple(
            meta[name] for name in tuple(kernel.signature.parameters)[len(args) :]
        )
        launch_grid = (tuple(grid(meta) if callable(grid) else grid) + (1, 1))[:3]
        cached = (meta, tail, compiled[launch_grid])
        with _WS_LAUNCH_LOCK:
            _WS_LAUNCH_CACHE[key] = cached
            if len(_WS_LAUNCH_CACHE) > 128:
                _WS_LAUNCH_CACHE.popitem(last=False)
    else:
        meta, tail, launch = cached
        if fixed_config is None:
            args[0].block_shape = [meta["BM"], meta["BK"]]
            args[1].block_shape = [meta["BN"], meta["BK"]]
        launch(*args, *tail)


def _set_descriptor_blocks(args):
    if args["DESCRIPTOR"]:
        args["A"].block_shape = [args["BLOCK_M"], args["BLOCK_K"]]
        args["B"].block_shape = [args["BLOCK_N"], args["BLOCK_K"]]


_PREPARED_LAUNCH_CACHE = OrderedDict()
_PREPARED_LAUNCH_LOCK = Lock()


def _launch_prepared(
    kernel, grid, args, options, *, tensors=7, tuned=False, descriptor=False
):
    """Reuse bounded launch metadata without retaining runtime tensor pointers."""
    configuration = None
    if tuned:
        tuner = kernel.fn
        if tuner._run_mode.value != "normal":
            with _PREPARED_LAUNCH_LOCK:
                _PREPARED_LAUNCH_CACHE.clear()
            return kernel[grid](*args, **options)
        kernel._apply_flagtune(args=args, kwargs=options)
        configuration = (
            tuner._flagtune_selection_token,
            id(tuner.configs),
            tuner.configs_hash,
            tuner._benchmark_protocol,
        )
    if not kernel.kernel_cache[torch_device_fn.current_device()]:
        with _PREPARED_LAUNCH_LOCK:
            _PREPARED_LAUNCH_CACHE.clear()
    identities = []
    for value in args[:tensors]:
        if value is None:
            identities.append(None)
        elif isinstance(value, TensorDescriptor):
            identities.append(
                (
                    value.base.device,
                    value.base.dtype,
                    value.base.data_ptr() % 16,
                    tuple(value.shape),
                    tuple(value.strides),
                )
            )
        else:
            identities.append((value.device, value.dtype, value.data_ptr() % 16))
    key = (
        kernel,
        configuration,
        tuple(identities),
        args[tensors:],
        tuple(options.items()),
    )
    with _PREPARED_LAUNCH_LOCK:
        cached = _PREPARED_LAUNCH_CACHE.get(key)
        if cached is not None:
            _PREPARED_LAUNCH_CACHE.move_to_end(key)
    if cached is None:
        compiled, meta = kernel[grid](*args, **options)
        constants = {**meta, **options}
        tail = tuple(
            constants[name] for name in tuple(kernel.signature.parameters)[len(args) :]
        )
        launch_grid = (tuple(grid(meta) if callable(grid) else grid) + (1, 1))[:3]
        blocks = (
            (meta["BLOCK_M"], meta["BLOCK_N"], meta["BLOCK_K"]) if descriptor else None
        )
        with _PREPARED_LAUNCH_LOCK:
            _PREPARED_LAUNCH_CACHE[key] = (tail, compiled[launch_grid], blocks)
            if len(_PREPARED_LAUNCH_CACHE) > 128:
                _PREPARED_LAUNCH_CACHE.popitem(last=False)
    else:
        tail, launch, blocks = cached
        if descriptor:
            bm, bn, bk = blocks
            args[0].block_shape = [bm, bk]
            args[1].block_shape = [bn, bk]
        launch(*args, *tail)


def _prune_configs(configs, named_args, **kwargs):
    args = {**named_args, **kwargs}
    m, n, k = args["M"], args["N"], args["K"]
    candidates = []
    for config in configs:
        meta = config.kwargs
        bm, bn, bk = (meta[x] for x in ("BLOCK_M", "BLOCK_N", "BLOCK_K"))
        # MP31 descriptor loops corrupt shared tiles with automatic pipelining.
        if args["DESCRIPTOR"] and args["SPLIT_K"] == 1 and config.num_stages != 1:
            continue
        if bm > max(16, triton.next_power_of_2(m)) or bn > max(
            64, triton.next_power_of_2(n)
        ):
            continue
        if bk > max(32, triton.next_power_of_2(k)):
            continue
        if min(m, n) >= 128 and k >= 256 and bm < 32:
            continue
        if not args["DESCRIPTOR"]:
            # Large TME tiles do not help the masked-load path. Keep its
            # established geometry and tune K blocking and pipeline depth.
            load_m = min(64, max(16, triton.next_power_of_2(m)))
            load_n = min(128, max(64, triton.next_power_of_2(n)))
            if k <= 128 or m <= 32 or n < 64:
                load_n = 64
            if k >= 2048 and m <= 128 and n <= 512:
                load_m, load_n = (16 if m <= 64 else 32), 64
            if (bm, bn, config.num_warps) != (load_m, load_n, 4):
                continue
            # Deep pipelines on unaligned K pitches cause pathological
            # compilation in this backend; retain its bounded two-stage path.
            if k % 16 and (
                bk != max(32, min(256, triton.next_power_of_2(k)))
                or config.num_stages > 2
            ):
                continue
        if k <= 128 and (
            config.num_stages != 1 or bk != max(32, triton.next_power_of_2(k))
        ):
            continue
        if config.num_stages > triton.cdiv(k, bk * args["SPLIT_K"]) + 1:
            continue
        if meta["PERSISTENT"] and (
            not args["DESCRIPTOR"]
            or args["SPLIT_K"] != 1
            or bm * bn < 65536
            or triton.cdiv(m, bm) * triton.cdiv(n, bn) < 2 * args["NUM_SMS"]
        ):
            continue
        # FlagTree's automatic block adjustment mutates candidate Configs.
        # Keep the YAML space intact for subsequent, differently sized inputs.
        candidates.append(deepcopy(config))
    return candidates


_DEFAULT_CONFIGS = runtime.ops_get_configs(
    "mm_w8a8_fp8_musa_default", yaml_path=_CONFIG_YAML, pre_hook=_set_descriptor_blocks
)


@libentry()
@libtuner(
    configs=_DEFAULT_CONFIGS,
    key=_TUNE_KEY,
    strategy=["default"] * len(_TUNE_KEY),
    warmup=5,
    rep=10,
    prune_configs_by={"early_config_prune": _prune_configs},
    flagtune_op_name="mm_w8a8_fp8",
    flagtune_expand_op_name="mm_w8a8_fp8_musa",
    flagtune_yaml_path=_CONFIG_YAML,
    flagtune_pre_hook=_set_descriptor_blocks,
)
@triton.jit
def mm_w8a8_fp8_kernel(
    A,
    B,
    C,
    SA,
    SB,
    Bias,
    SR,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    AM: tl.constexpr,
    AK: tl.constexpr,
    BK_STRIDE: tl.constexpr,
    BN_STRIDE: tl.constexpr,
    CM: tl.constexpr,
    CN: tl.constexpr,
    NUM_SMS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    SPLIT_K: tl.constexpr,
    DESCRIPTOR: tl.constexpr,
    SA_STRIDE: tl.constexpr,
    SB_STRIDE: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    BIAS_STRIDE: tl.constexpr,
    HAS_SR: tl.constexpr,
    SR_STRIDE: tl.constexpr,
    GROUP_M: tl.constexpr,
    PERSISTENT: tl.constexpr,
    PRECISE_FP32: tl.constexpr,
):
    # Keep physical FP8 instruction tiles when FlagTree shrinks logical blocks.
    # This also lets masked loads cover sub-tile M/N and short K natively.
    BM: tl.constexpr = BLOCK_M if DESCRIPTOR else max(16, BLOCK_M)
    BN: tl.constexpr = BLOCK_N if DESCRIPTOR else max(64, BLOCK_N)
    BK: tl.constexpr = BLOCK_K if DESCRIPTOR else max(32, BLOCK_K)
    grid_m = tl.cdiv(M, BM)
    grid_n = tl.cdiv(N, BN)
    first = tl.program_id(0)
    count = tl.cdiv(grid_m * grid_n - first, NUM_SMS) if PERSISTENT else 1
    for tile in range(count):
        pid = first + tile * NUM_SMS
        group = pid // (GROUP_M * grid_n)
        group_m = tl.minimum(GROUP_M, grid_m - group * GROUP_M)
        pm = group * GROUP_M + pid % group_m
        pn = pid % (GROUP_M * grid_n) // group_m
        rm = pm * BM + tl.arange(0, BM)
        rn = pn * BN + tl.arange(0, BN)
        rk = tl.arange(0, BK)
        split = tl.program_id(1) if SPLIT_K > 1 else 0
        acc = tl.zeros((BM, BN), tl.float32)
        for block in tl.range(split, tl.cdiv(K, BK), SPLIT_K):
            if DESCRIPTOR:
                a = tl.load_tensor_descriptor(A, [pm * BM, block * BK])
                bt = tl.load_tensor_descriptor(B, [pn * BN, block * BK])
            else:
                k = block * BK + rk
                a = tl.load(
                    A + rm[:, None].to(tl.int64) * AM + k[None, :].to(tl.int64) * AK,
                    (rm[:, None] < M) & (k[None, :] < K),
                    0.0,
                )
                bt = tl.load(
                    B
                    + rn[:, None].to(tl.int64) * BN_STRIDE
                    + k[None, :].to(tl.int64) * BK_STRIDE,
                    (rn[:, None] < N) & (k[None, :] < K),
                    0.0,
                )
            if PRECISE_FP32:
                # Widen the FP8 operands exactly before the long FP32 reduction.
                acc = tl.dot(a.to(tl.float16), tl.trans(bt.to(tl.float16)), acc)
            else:
                acc = tl.dot(a, tl.trans(bt), acc)
        if SA_STRIDE == 0:
            acc *= tl.load(SA)
        else:
            acc *= tl.load(SA + rm * SA_STRIDE, rm < M, 0.0)[:, None]
        if SB_STRIDE == 0:
            acc *= tl.load(SB)
        else:
            acc *= tl.load(SB + rn * SB_STRIDE, rn < N, 0.0)[None, :]
        if SPLIT_K > 1:
            ptr = C + split * M * N + rm[:, None] * N + rn[None, :]
            tl.store(ptr, acc, (rm[:, None] < M) & (rn[None, :] < N))
        else:
            if HAS_BIAS:
                acc += tl.load(Bias + rn * BIAS_STRIDE, rn < N, 0.0)[None, :].to(
                    tl.float32
                )
            if HAS_SR:
                if SR_STRIDE == 0:
                    acc /= tl.load(SR)
                else:
                    acc /= tl.load(SR + rm * SR_STRIDE, rm < M, 1.0)[:, None]
            if CM >= 0 and CN >= 0 and (M - 1) * CM + (N - 1) * CN < 2147483648:
                ptr = C + rm[:, None] * CM + rn[None, :] * CN
            else:
                ptr = C + rm[:, None].to(tl.int64) * CM + rn[None, :].to(tl.int64) * CN
            tl.store(ptr, acc, (rm[:, None] < M) & (rn[None, :] < N))


@libentry()
@triton.jit
def _gemv_fp8(
    A,
    B,
    C,
    SA,
    SB,
    Bias,
    SR,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    AM: tl.constexpr,
    BN: tl.constexpr,
    CM: tl.constexpr,
    CN: tl.constexpr,
    SA_STRIDE: tl.constexpr,
    SB_STRIDE: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    BIAS_STRIDE: tl.constexpr,
    HAS_SR: tl.constexpr,
    SR_STRIDE: tl.constexpr,
    TRANSPOSE: tl.constexpr,
    NATIVE_DOT: tl.constexpr,
    DOT_M: tl.constexpr,
    BLOCK_V: tl.constexpr,
    BLOCK_K: tl.constexpr,
    SPLIT_K: tl.constexpr,
):
    pid_v = tl.program_id(0)
    pid_outer = tl.program_id(1)
    if NATIVE_DOT and not TRANSPOSE and M == 100 and N == 248320 and K == 2048:
        tiles_m: tl.constexpr = tl.cdiv(M, DOT_M)
        tiles_n: tl.constexpr = tl.cdiv(N, BLOCK_V)
        group_width: tl.constexpr = min(4, tiles_m)
        linear = pid_v + tiles_n * pid_outer
        group_id = linear // (group_width * tiles_n)
        active_m = tl.minimum(group_width, tiles_m - group_id * group_width)
        pid_outer = group_id * group_width + linear % active_m
        pid_v = (linear % (group_width * tiles_n)) // active_m
    v = pid_v * BLOCK_V + tl.arange(0, BLOCK_V)
    outer = pid_outer
    split = tl.program_id(2) if SPLIT_K > 1 else 0
    rk = tl.arange(0, BLOCK_K)
    if NATIVE_DOT:
        # Keep narrow outputs from consuming a full generic GEMM tile.
        rows = outer * DOT_M + tl.arange(0, DOT_M)
        acc = tl.zeros((BLOCK_V, DOT_M), tl.float32)
        for block in range(tl.cdiv(K, BLOCK_K * SPLIT_K)):
            kk = (block * SPLIT_K + split) * BLOCK_K + rk
            if TRANSPOSE:
                aa = tl.load(
                    A + v[:, None].to(tl.int64) * AM + kk[None, :],
                    (v[:, None] < M) & (kk[None, :] < K),
                    0.0,
                )
                bb = tl.load(
                    B + rows[:, None].to(tl.int64) * BN + kk[None, :],
                    (rows[:, None] < N) & (kk[None, :] < K),
                    0.0,
                )
                acc = tl.dot(aa, tl.trans(bb), acc)
            else:
                aa = tl.load(
                    A + rows[:, None].to(tl.int64) * AM + kk[None, :],
                    (rows[:, None] < M) & (kk[None, :] < K),
                    0.0,
                )
                bb = tl.load(
                    B + v[:, None].to(tl.int64) * BN + kk[None, :],
                    (v[:, None] < N) & (kk[None, :] < K),
                    0.0,
                )
                acc = tl.dot(bb, tl.trans(aa), acc)
        value = acc
        if TRANSPOSE:
            rm, rn = v[:, None], rows[None, :]
        else:
            rm, rn = rows[None, :], v[:, None]
    else:
        acc = tl.zeros((BLOCK_V, BLOCK_K), tl.float32)
        for block in range(tl.cdiv(K, BLOCK_K * SPLIT_K)):
            kk = (block * SPLIT_K + split) * BLOCK_K + rk
            if TRANSPOSE:
                aa = tl.load(
                    A + v[:, None].to(tl.int64) * AM + kk[None, :],
                    (v[:, None] < M) & (kk[None, :] < K),
                    0.0,
                ).to(tl.float32)
                bb = tl.load(B + outer.to(tl.int64) * BN + kk, kk < K, 0.0).to(
                    tl.float32
                )
                acc += aa * bb[None, :]
            else:
                aa = tl.load(A + outer.to(tl.int64) * AM + kk, kk < K, 0.0).to(
                    tl.float32
                )
                bb = tl.load(
                    B + v[:, None].to(tl.int64) * BN + kk[None, :],
                    (v[:, None] < N) & (kk[None, :] < K),
                    0.0,
                ).to(tl.float32)
                acc += aa[None, :] * bb
        value = tl.sum(acc, axis=1)
        rm = v if TRANSPOSE else outer
        rn = outer if TRANSPOSE else v
    mask = (rm < M) & (rn < N)
    if SA_STRIDE == 0:
        value *= tl.load(SA)
    else:
        value *= tl.load(SA + rm * SA_STRIDE, rm < M, 0.0)
    if SB_STRIDE == 0:
        value *= tl.load(SB)
    else:
        value *= tl.load(SB + rn * SB_STRIDE, rn < N, 0.0)
    if SPLIT_K > 1:
        ptr = C + split * M * N + rm.to(tl.int64) * N + rn
    else:
        if HAS_BIAS:
            value += tl.load(Bias + rn * BIAS_STRIDE, rn < N, 0.0).to(tl.float32)
        if HAS_SR:
            if SR_STRIDE == 0:
                value /= tl.load(SR)
            else:
                value /= tl.load(SR + rm * SR_STRIDE, rm < M, 1.0)
        ptr = C + rm.to(tl.int64) * CM + rn.to(tl.int64) * CN
    tl.store(ptr, value, mask)


@libentry()
@triton.jit
def _reduce_split_k(
    P,
    C,
    Bias,
    SR,
    M: tl.constexpr,
    N: tl.constexpr,
    CM: tl.constexpr,
    CN: tl.constexpr,
    SPLIT_K: tl.constexpr,
    BLOCK: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    BIAS_STRIDE: tl.constexpr,
    HAS_SR: tl.constexpr,
    SR_STRIDE: tl.constexpr,
):
    x = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    acc = tl.full((BLOCK,), 0, tl.float32)
    for s in range(SPLIT_K):
        acc += tl.load(P + s * M * N + x, x < M * N, 0.0)
    if HAS_BIAS:
        acc += tl.load(Bias + (x % N) * BIAS_STRIDE, x < M * N, 0.0).to(tl.float32)
    if HAS_SR:
        if SR_STRIDE == 0:
            acc /= tl.load(SR)
        else:
            acc /= tl.load(SR + (x // N) * SR_STRIDE, x < M * N, 1.0)
    tl.store(C + (x // N).to(tl.int64) * CM + (x % N).to(tl.int64) * CN, acc, x < M * N)


def _select_split_k(m, n, k, descriptor):
    if descriptor and 64 <= m < 128 and k == 4096:
        return 1
    if descriptor and m in (496, 512) and n == 256 and k == 2048:
        # Two descriptor partitions beat the WS setup even with FP32 reduction.
        return 2
    if descriptor and m == 120 and n == 256 and k == 4096:
        return 1
    if descriptor and 32 <= m < 128 and 512 < n <= 2048 and 4096 <= k < 8192:
        # Two K partitions shorten long TME loops without large reductions.
        return 2
    if k >= 2048 and m <= 128 and n <= 512:
        # Increase CTA count only for skinny grids. Partial sums stay in FP32.
        bm = 16 if m <= 64 else 32
        tiles = triton.cdiv(m, bm) * triton.cdiv(n, 64)
        return min(
            32,
            triton.next_power_of_2(triton.cdiv(120, tiles)),
            triton.next_power_of_2(triton.cdiv(k, 256)),
        )
    if descriptor and k >= 8192 and m <= 512 and m * n <= 512 * 1024:
        # Bound workspace/reduction traffic while filling underoccupied TME
        # grids. Wider M tiles amortize loads when a full tile is available.
        bm = min(64 if n <= 512 else 128, max(32, triton.next_power_of_2(m)))
        bn = 64 if m <= 64 else 128
        tiles = triton.cdiv(m, bm) * triton.cdiv(n, bn)
        target_ctas = 128 if m <= 64 else 64
        return min(16, triton.next_power_of_2(triton.cdiv(target_ctas, tiles)))
    if not descriptor and m < 16 and k >= 2048 and n <= 8192:
        tiles = triton.cdiv(n, 64)
        return min(
            8,
            triton.next_power_of_2(triton.cdiv(128, tiles)),
            max(1, k // 256),
        )
    return 1


# Native dot, block V, block K, warps, physical dot M, split K.
_SKINNY_CONFIGS = {
    (1, 64, 4096): (False, 1, 4096, 16, 16, 1),
    (1, 512, 4096): (False, 2, 4096, 8, 16, 1),
    (1, 4096, 1024): (True, 64, 256, 8, 32, 1),
    (1, 8192, 1024): (True, 64, 256, 4, 32, 1),
    (2, 64, 4096): (False, 1, 4096, 16, 16, 1),
    (2, 512, 4096): (False, 2, 4096, 4, 16, 1),
    (2, 4096, 1024): (True, 64, 256, 8, 32, 1),
    (2, 1536, 4096): (True, 64, 512, 8, 32, 2),
    (4, 16160, 7168): (True, 64, 256, 4, 16, 1),
    (4, 248320, 2048): (True, 128, 256, 8, 16, 1),
    (8, 16160, 7168): (True, 64, 256, 4, 16, 1),
    (8, 248320, 2048): (True, 128, 256, 8, 16, 1),
}


def _supports_tme_layout(a, b):
    return (
        a.dtype == b.dtype == torch.float8_e4m3fn
        and a.stride(1) == b.stride(0) == 1
        and a.stride(0) > 0
        and b.stride(1) > 0
        and a.stride(0) % 16 == b.stride(1) % 16 == 0
        and a.data_ptr() % 16 == b.data_ptr() % 16 == 0
    )


def _finish_split_k(partial, out, bias, sr, split, epilogue):
    if split > 1:
        m, n = out.shape
        _launch_prepared(
            _reduce_split_k,
            (triton.cdiv(m * n, 512),),
            (partial, out, bias, sr, m, n, out.stride(0), out.stride(1)),
            dict(SPLIT_K=split, BLOCK=512, **epilogue, num_warps=4),
            tensors=4,
        )
    return out


_wide_tme_kernel = libentry()(mm_w8a8_fp8_kernel.fn.fn)


@libentry()
@triton.jit
def _pack_fp8_k(
    A,
    BT,
    PACKED,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    KP: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # Keep N in the launch cache key since it determines the number of rows.
    tl.static_assert(M > 0 and N > 0)
    pid = tl.program_id(0)
    row = pid // tl.cdiv(KP, BLOCK)
    col = (pid % tl.cdiv(KP, BLOCK)) * BLOCK + tl.arange(0, BLOCK)
    if row < M:
        data = tl.load(A + row * K + col, col < K, 0.0)
    else:
        data = tl.load(BT + (row - M) * K + col, col < K, 0.0)
    tl.store(PACKED + row * KP + col, data, col < KP)


def _launch(a, b, out, sa, sb, sa_stride, sb_stride, bias, sr, sr_stride):
    m, k = a.shape
    n = b.shape[1]
    # Unaligned pitches around the split-K threshold serialize masked loads.
    # Bound the copy to small dense grids and at most one extra K tile.
    if (
        k % 16
        and 1792 < k < 2304
        and 32 <= m <= 128
        and 64 <= n <= 512
        and a.dtype == b.dtype == torch.float8_e4m3fn
        and a.stride() == (k, 1)
        and b.stride() == (1, k)
        and sa_stride == sb_stride == 0
        and bias is None
        and sr is None
        and out.dtype == torch.bfloat16
        and out.is_contiguous()
    ):
        kp = triton.cdiv(k, 256) * 256
        packed = torch.empty((m + n, kp), dtype=a.dtype, device=a.device)
        block = 1024
        _launch_prepared(
            _pack_fp8_k,
            ((m + n) * triton.cdiv(kp, block),),
            (a, b, packed, m, n, k, kp, block),
            dict(num_warps=4),
            tensors=3,
        )
        a, b, k = packed[:m], packed[m:].T, kp

    # Avoid observed repeated-Graph faults in these short-WS families only.
    avoid_short_ws = (
        (
            (1 <= m <= 128 and n >= 32768 and k == 2048)
            or (1 <= m < 128 and n >= 8192 and k == 7168)
            or (m == 112 and n == 7168 and k == 2304)
            or (m == 64 and n == 9216 and k == 2048)
            or (m == 64 and n in (16160, 31040) and k == 4096)
        )
        and _HAS_WS
        and _supports_tme_layout(a, b)
        and sa_stride == sb_stride == 0
        and bias is None
        and sr is None
        and out.dtype == torch.bfloat16
        and out.is_contiguous()
    )
    # Keep a single M tile for wide projections. Only aligned full N tiles
    # use the persistent pipe, never the short-lived WS kernel.
    wide_tme = avoid_short_ws and m >= 96 and k in (2048, 7168) and n >= 8192
    persistent_wide = wide_tme and n % 256 == 0 and 96 <= m <= 128
    prefer_masked_dot = avoid_short_ws and not wide_tme
    is_transposed_ws = (
        (m <= 8 and n >= 1024 and k >= 1024 and not (n == 1024 and k == 2048))
        or (m <= 32 and n >= 32768 and k == 2048)
        or (m < 64 and n >= 8192 and k >= 4096)
    )
    is_narrow_ws = (m >= 1 and n == 16 and k in (2048, 4096)) or (
        64 <= n <= 512
        and (
            (128 <= m <= 1024 and k in (2048, 4096)) or (16 <= m <= 1024 and k == 7168)
        )
    )
    is_short_ws = (16 <= m < 128 and n >= 64 and 2048 <= k <= 4096) or (
        m <= 2 and n == 1536 and k == 4096
    )
    is_short_k_dot = (m <= 2048 and n >= 1024 and k == 128) or (
        m <= 128 and n >= 1024 and k == 256
    )
    is_shallow_ws = n >= 1024 and (
        (16 <= m <= 128 and 256 < k <= 1024) or (16 <= m < 64 and 1024 < k < 2048)
    )
    is_tiny_grid_ws = 2 <= m < 16 and 64 <= n <= 1536 and k in (2048, 4096, 7168)
    is_single_k_ws = 1 <= m <= 8 and n == 1024 and k == 2048
    is_wide_ws = (64 <= m < 128 and n >= 4096 and 2048 <= k <= 4096) or (
        32 < m < 64 and n >= 32768 and k == 2048
    )
    is_long_k_ws = 16 <= m <= 128 and n >= 1024 and k >= 6144
    is_medium_grid_ws = 128 <= m <= 1024 and n == 1024 and k == 2048
    is_tall_narrow_ws = m >= 1024 and 64 <= n <= 128 and k in (2048, 4096)
    is_small_long_ws = 16 <= m <= 256 and 64 <= n <= 512 and k in (2048, 4096, 7168)
    is_mid_k_ws = 64 <= m <= 256 and 1024 <= n <= 4096 and k == 1536
    # For aligned grids with a short final wave, halving M doubles the
    # tile count and fits four K stages in shared memory. On 60 SMs the
    # 4096 square then fills 32 slots in the last wave instead of 16.
    narrow_m_tile = m == n == k == 4096 or (
        m >= 8192 and n == k == 1536 and m % 256 == 0
    )
    is_persistent_ws = (
        narrow_m_tile
        or (m >= 4096 and n >= 512 and 256 <= k <= 1024)
        or (m >= 8192 and n >= 1024 and k == 1536)
        or (128 < m <= 256 and n == 8192 and k == 1536)
        or (m >= 8192 and n == 2048 and k == 128)
        or (m, n, k)
        in (
            (16384, 1024, 2048),
            (3080, 7168, 256),
            (3076, 7168, 256),
            (3076, 4096, 256),
        )
    )
    family_config = None
    if m == n == k == 512:
        # Avoid a persistent grid of just four tiles for small square products.
        family_config = (32, 64, 256, 4, 2, 1, False)
    elif (m, n, k) == (512, 256, 2048):
        # Use four 256-deep stages instead of two 512-deep stages.
        family_config = (64, 64, 256, 4, 4, 1, False)
    elif (m, n, k) == (64, 384, 7168):
        family_config = (32, 32, 1024, 4, 2, 1, True)
    elif 128 < m <= 160 and n == 4096 and k == 1024:
        family_config = (64, 64, 128, 4, 2, 1, False)
    elif (m, n, k) == (64, 7168, 1024):
        # A wider N tile uses the available parallelism of this shallow-K row.
        family_config = (64, 128, 256, 8, 3, 2, False)
    elif (m, n, k) == (16, 4096, 1024):
        family_config = (32, 128, 256, 4, 3, 1, False)
    elif k == 1024 and n == 4096 and m == 100:
        family_config = (64, 128, 256, 8, 2, 2, False)
    elif k == 1024 and n == 8192 and m == 100:
        family_config = (128, 256, 128, 8, 3, 1, False)
    elif k == 1024 and n == 7168 and 128 < m <= 256:
        family_config = (128, 256, 128, 8, 3, 2, False)
    elif k == 1024 and n == 7168 and 256 < m <= 512:
        family_config = (256, 256, 128, 16, 3, 1, False)
    elif k == 1024 and n == 4096 and m == 56:
        family_config = (64, 64, 256, 4, 3, 1, False)
    elif (m, n, k) == (92, 4096, 1024):
        family_config = (32, 64, 256, 4, 3, 1, False)
    elif k == 1024 and n == 4096 and m == 352:
        family_config = (128, 256, 128, 8, 3, 2, False)
    elif k == 1024 and n == 4096 and 128 < m <= 256:
        family_config = (128, 256, 128, 8, 3, 2, False)
    elif k == 1024 and n == 4096 and 256 < m <= 512:
        if m <= 384:
            family_config = (128, 256, 128, 8, 3, 2, False)
        else:
            family_config = (256, 256, 64, 16, 3, 1, False)
    elif (m, n, k) == (4, 256, 2048):
        # Transpose the tiny M output to expose more TME CTAs on this grid.
        family_config = (32, 32, 512, 4, 3, 1, True)
    elif k == 2048 and n == 256 and m in (2, 24):
        family_config = (32, 32, 512, 4, 3, 1, False)
    elif k == 2048 and n == 256 and m == 40:
        family_config = (32, 64, 512, 4, 3, 1, False)
    elif k == 2048 and n == 256 and m == 96:
        family_config = (64, 32, 512, 4, 3, 1, False)
    elif k == 7168 and n == 512 and m == 8:
        family_config = (32, 32, 512, 4, 3, 1, False)
    elif k == 128 and n == 2048 and m == 40:
        family_config = (32, 64, 128, 4, 2, 1, False)
    elif k == 2048 and n == 16 and m == 368:
        family_config = (32, 32, 512, 4, 3, 1, False)
    elif k == 2304 and n == 7168 and m == 4:
        family_config = (32, 128, 256, 4, 2, 1, False)
    elif k == 4096 and n == 256 and m == 120:
        family_config = (32, 64, 512, 4, 3, 1, False)
    elif (m, n, k) == (4, 2048, 4096):
        # A compact transposed tile fills the short-M output wave.
        family_config = (32, 32, 512, 4, 3, 1, True)
    elif (m, n, k) == (8, 512, 4096):
        family_config = (32, 64, 512, 4, 3, 1, False)
    elif k == 4096 and n == 512 and m <= 16:
        family_config = (32, 32, 512, 4, 3, 1, False)
    elif k == 4096 and n == 512 and m == 120:
        family_config = (32, 32, 512, 4, 3, 2, True)
    elif k == 4096 and n == 512 and m == 240:
        family_config = (64, 16, 256, 4, 3, 1, True)
    elif k == 4096 and n == 256 and m == 208:
        family_config = (64, 32, 512, 4, 3, 1, True)
    elif (m, n, k) == (272, 2048, 1024):
        # The 128x128 tile removes the launch overhead that dominates this grid.
        family_config = (128, 128, 128, 8, 3, 2, False)
    elif (m, n, k) == (168, 7168, 2048):
        # A 128x256 output tile cuts the wide-N descriptor launch overhead.
        family_config = (128, 256, 128, 8, 3, 2, False)
    elif k == 2048 and n == 1024 and m == 432:
        family_config = (64, 128, 128, 4, 2, 1, False)
    elif k == 7168 and m == 64 and n >= 8192:
        family_config = (128, 64, 128, 4, 4, 1, True)
    elif k == 7168 and 64 < m <= 128 and n >= 8192:
        family_config = (128, 128, 128, 8, 3, 4, False)
    elif k == 2048 and n == 1024 and 416 <= m <= 512:
        if m in (416, 432, 448, 512):
            family_config = (128, 128, 128, 4, 2, 2, False)
        else:
            family_config = (64, 256, 128, 8, 3, 2, False)
    elif k == 4096 and n == 2560 and 128 < m <= 256:
        # A wider M tile improves occupancy and cuts the long-K loop on this grid.
        family_config = (128, 128, 256, 8, 3, 2, False)
    elif k == 2048 and n == 2560 and m == 184:
        # A 256-K reduction tile avoids the short tile loop overhead.
        family_config = (64, 128, 256, 8, 3, 2, False)
    elif k == 2048 and n == 2560 and 128 < m <= 256:
        if m <= 192:
            family_config = (128, 128, 128, 4, 2, 2, False)
        else:
            family_config = (64, 256, 256, 8, 2, 2, False)
    elif k == 2048 and n == 16 and m >= 1024:
        family_config = (32, 128, 256, 8, 3, 2, True)
    elif k == 7168 and n == 128 and m > 2048:
        family_config = (64, 128, 256, 8, 3, 2, True)
    elif (m, n, k) == (24, 3072, 1536):
        family_config = (64, 64, 256, 4, 3, 1, False)
    elif k == 1536 and n == 3072 and m == 224:
        # Two pipeline stages avoid the long-loop barrier stall on this grid.
        family_config = (128, 128, 128, 8, 3, 2, False)
    elif k == 1536 and n == 3072 and m == 256:
        family_config = (128, 128, 128, 8, 3, 2, False)
    elif k == 1536 and n == 8192 and 64 <= m <= 128:
        # A 64x128 output tile improves the long-M wave across decode rows.
        family_config = (64, 128, 256, 8, 3, 2, False)
    elif k == 1536 and n == 1536 and 16 <= m <= 64:
        family_config = (64, 32, 512, 4, 3, 1, False)
    elif 16 <= m <= 64 and 2048 <= n <= 3072 and (k == 4096 or (k == 2048 and m > 32)):
        family_config = (64, 64, 256, 4, 3, 1, True)
    elif k == 2048 and n == 9216 and 32 < m <= 64:
        family_config = (32, 64, 256, 4, 3, 1, True)
    elif k == 2048 and 32 < m <= 64 and 4096 <= n <= 16384:
        # A sparse second wave favors two resident compact CTAs per SM.
        if 7680 < n <= 11520:
            family_config = (64, 64, 256, 4, 3, 1, True)
        else:
            family_config = (64, 128, 256, 8, 3, 2, False)
    elif k == 512 and m <= 32 and n >= 1024:
        family_config = (64, 32, 256, 4, 2, 1, True)
    elif k == 256 and 128 < m <= 2048 and n >= 1024:
        family_config = (
            (128, 64, 256, 8, 1, 2, False)
            if (m, n) == (512, 7168)
            else (64, 128, 256, 8, 1, 2, False)
        )
    elif (m, n, k) == (48, 2048, 512):
        # A 32x64 tile avoids wasting a full 64-row tile on this short-M grid.
        family_config = (32, 64, 256, 4, 2, 1, False)
    elif k == 512 and 32 < m <= 128 and n >= 1024:
        family_config = (64, 64, 256, 4, 2, 1, False)
    elif k == 512 and n == 2048 and m == 464:
        family_config = (256, 128, 128, 16, 3, 4, False)
    elif k == 512 and n == 2048 and m == 496:
        family_config = (128, 256, 128, 8, 3, 4, False)
    elif (m, n, k) == (1036, 2048, 512):
        family_config = (128, 128, 128, 8, 3, 2, False)
    elif k == 512 and 128 < m <= 512 and n >= 1024:
        family_config = (64, 128, 512, 8, 1, 2, False)
    elif (m, n, k) == (214, 8192, 1024):
        # A 256x256 output tile cuts launch work for this moderate-M wide-N case.
        family_config = (256, 256, 64, 16, 4, 4, False)
    elif k == 1024 and 128 < m <= 1024 and n >= 4096:
        # Fill a single SM wave before increasing output reuse per CTA.
        sms = torch_device_fn.get_device_properties(a.device).multi_processor_count
        small_tiles = triton.cdiv(m, 128) * triton.cdiv(n, 256)
        large_tiles = triton.cdiv(m, 256) * triton.cdiv(n, 256)
        if small_tiles <= sms or (large_tiles > sms and small_tiles <= 2 * sms):
            family_config = (128, 256, 128, 8, 3, 2, False)
        else:
            family_config = (256, 256, 64, 16, 4, 4, False)
    elif k == 2304 and 128 < m <= 256 and n >= 4096:
        family_config = (128, 256, 128, 8, 3, 2, False)
    elif (
        (k == 2304 and 256 < m <= 512 and n >= 4096)
        or (k == 1536 and n == 3072 and 256 < m <= 512)
        or (k == 1536 and n == 8192 and 384 < m <= 512)
    ):
        family_config = (256, 128, 256, 16, 2, 2, False)
    elif k == 1536 and 128 < m <= 256 and n == 1536:
        family_config = (64, 128, 256, 8, 3, 2, False)
    elif (m, n, k) == (248, 3072, 2048):
        # Two pipeline stages cut barrier overhead on this medium-M long-K grid.
        family_config = (128, 128, 256, 8, 2, 2, False)
    elif k == 2048 and 128 < m <= 256 and 3072 <= n < 4096:
        family_config = (128, 128, 256, 8, 3, 2, False)
    elif 256 < m <= 512 and (
        (n == 64 and k in (2048, 7168)) or (n == 256 and k in (4096, 7168))
    ):
        family_config = (32, 64, 256, 4, 3, 1, False)
    elif k == 4096 and n == 512 and 1024 <= m <= 2048:
        family_config = (128, 128, 128, 8, 3, 2, False)
    elif k == 4096 and n == 512 and 256 < m <= 512:
        if 448 < m <= 480:
            family_config = (32, 64, 256, 4, 3, 1, False)
        else:
            family_config = (64, 64, 256, 8, 3, 2, True)
    elif k == 2048 and n == 256 and 1024 < m <= 2048:
        family_config = (128, 64, 512, 4, 2, 1, False)
    elif (m, n, k) == (136, 256, 7168):
        # A smaller transposed M tile creates more CTAs for this narrow output.
        family_config = (16, 64, 512, 4, 3, 1, True)
    elif k == 7168 and n == 256 and 64 <= m <= 96:
        # A transposed 32x64 tile gives the short output grid enough reuse.
        family_config = (32, 64, 512, 4, 3, 1, True)
    elif k == 7168 and n == 384 and 256 <= m <= 512:
        # Small M tiles fill the narrow output grid; the two-consumer ordering
        # and pipeline depth are selected by the measured M sub-family.
        if m <= 312:
            family_config = (32, 64, 256, 4, 4, 2, True)
        elif m <= 320:
            family_config = (32, 64, 256, 4, 4, 2, False)
        elif m <= 344:
            family_config = (64, 64, 256, 4, 4, 2, True)
        elif m <= 352:
            family_config = (64, 64, 256, 4, 5, 2, False)
        elif m <= 472:
            family_config = (64, 64, 256, 4, 5, 2, True)
        elif m <= 488:
            family_config = (64, 64, 256, 4, 4, 2, True)
        else:
            family_config = (64, 64, 256, 4, 4, 2, False)
    elif k == 7168 and n == 512 and 200 <= m < 256:
        # The smaller M wave favors one consumer group with a three-stage pipe.
        family_config = (64, 64, 256, 4, 3, 1, True)
    elif k == 7168 and n == 512 and 256 <= m <= 448:
        if 256 < m <= 416:
            # Four stages hide long-K TME latency for the larger mid-M wave.
            family_config = (64, 64, 256, 4, 4, 2, True)
        else:
            family_config = (64, 64, 256, 4, 3, 1, True)
    elif (m, n, k) == (136, 512, 7168):
        # Preserve the compact transposed tile that wins the M=136 long-K narrow-N row.
        family_config = (32, 64, 512, 4, 3, 1, True)
    elif k >= 6144 and 128 < m <= 256 and 1024 <= n <= 4096:
        family_config = (128, 128, 128, 8, 3, 2, False)
    elif 8 < m < 16 and n >= 1024 and k == 1024:
        family_config = (64, 32, 256, 4, 2, 1, True)
    elif 16 <= m < 64 and 1024 <= n <= 8192 and k == 1536:
        family_config = (64, 64, 256, 4, 3, 1, False)
    elif k == 7168 and 16 <= m <= 64 and 1024 <= n < 8192:
        family_config = (
            (64, 64, 256, 4, 3, 1, True)
            if n <= 4096
            else (64, 128, 256, 8, 3, 2, False)
        )
    elif 16 <= m <= 32 and 1024 <= n <= 4096 and k >= 6144:
        family_config = (64, 64, 256, 4, 3, 1, True)
    elif 32 < m < 64 and 1024 <= n <= 4096 and k >= 6144:
        family_config = (64, 64, 256, 4, 4, 1, False)
    elif 256 < m <= 512 and 1024 <= n <= 2048 and k == 1536:
        family_config = (128, 128, 128, 8, 4, 2, False)
    elif (m, n, k) == (136, 256, 2048):
        # A wider transposed row tile reduces the short-grid launch cost.
        family_config = (64, 32, 512, 4, 3, 1, True)
    elif (
        128 < m <= 256
        and 64 <= n <= 256
        and (k in (2048, 4096) or (k == 7168 and m <= 192))
    ):
        family_config = (32, 32, 512, 4, 3, 1, True)
    elif (m, n, k) == (128, 256, 4096):
        family_config = (32, 32, 1024, 4, 3, 1, True)
    elif (m, n, k) == (112, 256, 2048):
        # A compact non-transposed tile avoids the split-K launch penalty at this M.
        family_config = (32, 32, 256, 4, 3, 1, False)
    elif k == 2048 and n == 256 and 64 <= m <= 1024:
        family_config = (32, 64, 512, 4, 3, 1, False)
    elif (m, n, k) == (16384, 64, 7168):
        family_config = (64, 64, 256, 4, 3, 1, False)
    elif k == 7168 and n == 64 and m >= 1024:
        family_config = (32, 64, 512, 4, 3, 1, False)
    elif k == 7168 and n == 128 and 256 < m < 2048:
        family_config = (
            (32, 32, 512, 4, 3, 1, True) if m <= 512 else (64, 64, 256, 4, 3, 1, True)
        )
    elif k == 7168 and n == 128 and m >= 2048:
        family_config = (128, 64, 256, 8, 3, 2, True)
    elif k == 7168 and n == 512 and 384 <= m <= 1024:
        family_config = (128, 64, 256, 8, 3, 2, True)
    elif (m, n, k) == (16384, 256, 7168):
        # Let the general workspace selector schedule this tall long-K grid.
        family_config = None
    elif k == 7168 and n == 256 and 256 <= m < 384:
        family_config = (32, 64, 512, 4, 3, 1, False)
    elif k == 4096 and 16 <= m <= 64 and 1024 <= n <= 2048:
        family_config = (64, 32, 512, 4, 3, 1, False)
    elif k == 4096 and n == 1536 and 64 < m <= 128:
        family_config = (64, 64, 512, 4, 3, 1, False)
    elif k in (2048, 4096) and 64 < m <= 128 and 1024 <= n < 4096:
        family_config = (64, 128, 256, 8, 3, 2, False)
    elif k == 1024 and n == 2048 and m == 320:
        family_config = (128, 128, 128, 8, 3, 2, False)
    elif k == 1024 and n == 2048 and m == 136:
        family_config = (64, 64, 256, 4, 3, 1, True)
    elif k == 1024 and n == 2048 and m == 288:
        family_config = (64, 128, 256, 8, 2, 2, False)
    elif k == 1024 and 64 < m <= 128 and 1024 <= n <= 2048:
        family_config = (64, 128, 256, 8, 3, 2, False)
    elif (m, n, k) == (112, 4096, 1024):
        # More CTAs improve occupancy on this short-M wide-N row.
        family_config = (64, 128, 256, 8, 3, 2, False)
    elif k == 1024 and 64 < m <= 128 and n >= 4096:
        family_config = (128, 128, 256, 8, 3, 2, False)
    elif k == 2304 and 16 <= m <= 128 and n >= 1024:
        family_config = (64, 128, 256, 8, 3, 2, False)
    elif k == 7168 and n == 4608 and 64 <= m <= 128:
        # Transposing the short M dimension coalesces the N=4608 output wave.
        family_config = (128, 128, 128, 8, 3, 1, True)
    elif k >= 6144 and 64 <= m <= 128 and 4096 <= n < 8192:
        family_config = (128, 128, 128, 4, 4, 2, False)
    is_transposed_ws = (
        is_transposed_ws
        or (is_tall_narrow_ws and m > 2048)
        or is_small_long_ws
        or (is_mid_k_ws and m <= 128)
    )
    is_narrow_ws = is_narrow_ws or is_tall_narrow_ws
    if family_config is not None:
        is_transposed_ws = family_config[-1]
    if (
        _HAS_WS
        and (not avoid_short_ws or persistent_wide)
        and (
            is_transposed_ws
            or is_short_ws
            or is_narrow_ws
            or is_shallow_ws
            or is_tiny_grid_ws
            or is_medium_grid_ws
            or is_wide_ws
            or is_single_k_ws
            or is_long_k_ws
            or is_mid_k_ws
            or is_persistent_ws
            or family_config is not None
        )
        and (_supports_tme_layout(a, b) or (m >= 8192 and n == 2048 and k == 128))
        and sa_stride == sb_stride == 0
        and bias is None
        and sr is None
        and out.dtype == torch.bfloat16
        and out.is_contiguous()
    ):
        if is_persistent_ws or persistent_wide:
            # Unroll the producer and consumer equally, retaining per-slot fences.
            unroll = 1
            # Reuse TME buffers across output tiles; four slots avoid the
            # repeated-launch barrier failure seen with three-slot tiles.
            if persistent_wide:
                # The longer reduction needs four slots to hide the weight
                # stream. For shorter K, double N with two slots instead.
                bm, bn, bk = 128, 128 if k == 7168 else 256, 128
                persistent_config = (1, 8, 4, 4 if k == 7168 else 2, 4)
                unroll = 4
            elif (m, n, k) == (16384, 1024, 2048):
                # A 128x256 persistent tile clears the long-M K=2048 row better.
                bm, bn, bk = 128, 256, 64
                persistent_config = (1, 16, 4, 4, 4)
            elif n == 8192 and k == 1536 and m in (144, 216):
                # These two row counts favor fewer, wider persistent output tiles.
                bm, bn, bk = 256, 256, 128
                persistent_config = (1, 16, 4, 3, 2)
            elif n == 8192 and k == 1536 and 128 < m <= 256:
                # Reuse long-K tiles across the wide output; this beats short_ws
                # for the moderate-M family while keeping a full SM wave.
                bm, bn, bk = 128, 128, 128
                persistent_config = (1, 8, 4, 3, 2)
            elif m >= 8192 and n == 2048 and k == 128:
                # Shallow-K tall rows favor wide persistent N tiles.
                bm, bn, bk = 128, 256, 64
                persistent_config = (1, 16, 4, 4, 4)
            elif m >= 8192 and n == 2048 and k == 512:
                bm, bn, bk = 256, 256, 128
                persistent_config = (1, 16, 4, 2, 1)
                unroll = 2
            elif narrow_m_tile:
                bm, bn, bk = 128, 256, 128
                persistent_config = (1, 8, 4, 4, 4)
                unroll = 4
            elif m >= 8192 and n >= 1536 and k in (1024, 1536) and n % 256 == 0:
                # Two deeper K tiles keep the same shared-memory footprint
                # while halving the number of pipeline handoffs.
                bm, bn, bk = 256, 256, 128
                persistent_config = (1, 16, 4, 2, 4)
            elif (m, n, k) == (3080, 7168, 256):
                bm, bn, bk = 256, 128, 128
                persistent_config = (1, 16, 4, 4, 4)
            elif (m, n, k) == (3076, 7168, 256):
                bm, bn, bk = 128, 256, 128
                persistent_config = (1, 16, 4, 4, 4)
            elif (m, n, k) == (3076, 4096, 256):
                bm, bn, bk = 256, 128, 128
                persistent_config = (1, 16, 4, 4, 4)
            else:
                bm, bn, bk = 256, 256, 64
                persistent_config = (1, 16, 4, 4, 4)
            sms = torch_device_fn.get_device_properties(a.device).multi_processor_count
            aa = TensorDescriptor(a, [m, k], list(a.stride()), [bm, bk])
            bb = TensorDescriptor(b, [n, k], [b.stride(1), b.stride(0)], [bn, bk])
            _launch_ws_tuned(
                persistent_fp8_kernel,
                (min(sms, triton.cdiv(m, bm) * triton.cdiv(n, bn)),),
                (
                    aa,
                    bb,
                    out,
                    sa,
                    sb,
                    m,
                    n,
                    k,
                    bm,
                    bn,
                    bk,
                    *persistent_config,
                    sms,
                    unroll,
                ),
                fixed_config={"num_warps": persistent_config[1], "num_stages": 1},
            )
            return out
        # A single pipelined launch avoids split-K's inter-kernel dispatch gap.
        consumer_warps, pipe_stages, group_m = 4, 2, 1
        if is_transposed_ws:
            if n >= 32768 and k == 2048:
                pipe_stages = 3
            if is_small_long_ws:
                bm, bn, bk = 32, 32 if m <= 128 else 64, 512
                pipe_stages = 3
            elif is_mid_k_ws:
                bm, bn, bk = 64, 64, 256
                pipe_stages = 3
            elif m < 64 and n >= 8192 and k >= 4096:
                bm, bn, bk = 128, 64, 128
                pipe_stages = 4
            elif is_tall_narrow_ws:
                bm, bn, bk = 64, 128, 256
                consumer_warps, pipe_stages, group_m = 8, 3, 2
            elif m == 1 and n == 1536 and k == 4096:
                bm, bn, bk = 16, 64, 512
            elif m == 1 and n == 8192 and k == 1024:
                bm, bn, bk = 32, 32, 256
            else:
                bm, bn, bk = 64, 32, 256
            if family_config is not None:
                bm, bn, bk, consumer_warps, pipe_stages, group_m = family_config[:6]
            rows, cols = n, m
            aa = TensorDescriptor(b, [n, k], [b.stride(1), 1], [bm, bk])
            bb = TensorDescriptor(a, [m, k], list(a.stride()), [bn, bk])
        else:
            if is_mid_k_ws:
                bm, bn, bk = 128, 128, 128
                consumer_warps, pipe_stages, group_m = 8, 4, 2
            elif is_single_k_ws:
                # Keep each TME copy within the 64-KiB barrier transaction limit.
                bm, bn, bk = 16, 64, 1024
            elif is_wide_ws:
                if m >= 64 and n >= 8192 and k == 2048:
                    bm, bn, bk = 128, 256, 128
                    consumer_warps, pipe_stages, group_m = 16, 3, 4
                else:
                    bm, bn, bk = 64, 128, 256
                    consumer_warps, pipe_stages, group_m = 8, 3, 2
            elif is_long_k_ws:
                if m >= 64 and 4096 <= n < 8192:
                    bm, bn, bk = 128, 128, 128
                    consumer_warps, pipe_stages, group_m = 8, 4, 2
                elif m >= 64 and 1024 <= n < 4096:
                    bm, bn, bk = 64, 128, 256
                    consumer_warps, pipe_stages, group_m = 8, 3, 2
                elif m >= 64 and n >= 4096:
                    bm, bn, bk = 128, 256, 128
                    consumer_warps, pipe_stages, group_m = 16, 3, 4
                else:
                    bm, bn, bk = 32, 64, 512
            elif is_shallow_ws:
                if k <= 512:
                    bm, bn, bk = 16, 64, 512
                    pipe_stages = 1
                elif k <= 1024:
                    bm, bn, bk = 64, 64, 256
                else:
                    bm, bn, bk = 32, 32, 512
            elif is_tiny_grid_ws:
                bm, bn, bk = (32, 32, 1024) if k >= 4096 else (16, 64, 512)
            elif is_medium_grid_ws:
                bm, bn, bk = (128, 64, 256) if m < 256 else (64, 128, 256)
                consumer_warps, pipe_stages, group_m = 8, 3, 2
            elif is_tall_narrow_ws:
                bm, bn, bk = 32, 64, 512
            elif is_narrow_ws:
                # Small-N grids need more independent tiles than the dense
                # autotune space provides, including the M=128 split-K boundary.
                if n == 16:
                    # A compact tile keeps the narrow grid in a single launch.
                    if m <= 128:
                        bm, bn, bk = 32, 32, 512
                    elif k == 2048:
                        bm, bn, bk = 16, 64, 512
                    else:
                        bm, bn, bk = 32, 32, 1024
                elif k == 4096 and m >= 256 and n >= 256:
                    bm, bn, bk = 64, 64, 512
                    consumer_warps = 8
                elif k == 2048:
                    bm, bn, bk = 64, 64, 512
                elif m >= 512 or (k == 4096 and m >= 256):
                    bm, bn, bk = 128, 64, 512
                elif n < 512 or m >= 256:
                    bm, bn, bk = 64, 64, 512
                else:
                    bm, bn, bk = 32, 64, 256
            elif k == 4096:
                if m >= 96 and n >= 1024:
                    bm, bn, bk = 64, 64, 512
                elif n < 512:
                    bm, bn, bk = 16, 64, 512
                else:
                    bm, bn, bk = 32, 32, 512
            else:
                bm, bn, bk = 32, 64, 256
            if family_config is not None:
                bm, bn, bk, consumer_warps, pipe_stages, group_m = family_config[:6]
            rows, cols = m, n
            aa = TensorDescriptor(a, [m, k], list(a.stride()), [bm, bk])
            bb = TensorDescriptor(b, [n, k], [b.stride(1), b.stride(0)], [bn, bk])
        _launch_ws_tuned(
            short_ws_kernel,
            (triton.cdiv(rows, bm) * triton.cdiv(cols, bn),),
            (
                aa,
                bb,
                out,
                sa,
                sb,
                rows,
                cols,
                k,
                bm,
                bn,
                bk,
                1,
                consumer_warps,
                4,
                pipe_stages,
                group_m,
                is_transposed_ws,
            ),
            fixed_config={"num_warps": consumer_warps, "num_stages": 1},
        )
        return out
    epilogue = dict(
        HAS_BIAS=bias is not None,
        BIAS_STRIDE=bias.stride(0) if bias is not None else 0,
        HAS_SR=sr is not None,
        SR_STRIDE=sr_stride,
    )
    native_dot = (
        prefer_masked_dot
        or is_short_k_dot
        or (n == 1 and ((m >= 1024 and k == 2048) or (m >= 2048 and k == 4096)))
        or (2 <= n <= 4 and m >= 16 and k >= 256)
        or (
            m <= 2
            and 1024 <= n <= 8192
            and 256 <= k <= 2048
            and (m == 2 or (n > 4096 and k > 512))
        )
    )
    config = _SKINNY_CONFIGS.get((m, n, k))
    if prefer_masked_dot:
        # Use one native-FP8 squad, including odd and tail row counts.
        # Preserve FP32 scaling without a TME pipe or split-K workspace.
        config = (True, 128, 256, 4, 16, 1) if m <= 16 else (True, 64, 256, 4, 32, 1)
    if config is not None:
        native_dot = config[0]
    if (
        (
            config is not None
            or native_dot
            or n == 1
            or (m <= 2 and n <= 4)
            or (m == 1 and n <= 4096)
        )
        and (k >= 256 or is_short_k_dot)
        and a.dtype == b.dtype == torch.float8_e4m3fn
        and a.stride(1) == b.stride(0) == 1
    ):
        # Choose native transposed dots or vector reductions for skinny grids.
        # Very small output grids split K to expose independent CTAs.
        split = 1
        warps = 4
        stages = 1
        dot_m = 16 if k <= 512 else 32
        if is_short_k_dot:
            bv, bk = 64, k
            dot_m = min(32 if k == 256 else 64, max(16, triton.next_power_of_2(m)))
        elif native_dot and n == 1:
            # Shorter K steps reduce register pressure on tall GEMV grids.
            bk = 128 if m >= 16384 and k == 4096 else 512
            bv, dot_m = 64, 16
        elif native_dot and n <= 4:
            bv, bk, dot_m = 64, 256, 16
            split = min(8, max(1, triton.cdiv(k, 4096)))
        elif config is not None:
            native_dot, bv, bk, warps, dot_m, split = config
        elif native_dot:
            # A full short-K tile removes the redundant software-pipeline stages.
            bv, bk = (64, 512) if k <= 512 else (32, 256)
        elif m == 1 and 64 <= n <= 512 and 2048 <= k <= 4096:
            # A full-K reduction avoids the partial buffer and second launch.
            bv, bk = (1 if n < 256 else 4), triton.next_power_of_2(k)
            warps = 4 if n < 256 else 8
        elif m == 1 and 64 <= n <= 512 and k == 7168:
            # Register reductions avoid both the split workspace and second launch.
            bv, bk, warps = (1, 4096, 16) if n <= 128 else (2, 4096, 8)
        elif m == 1 and n >= 1024 and k <= 1024:
            bv, bk, warps = 16, min(256, max(128, k // 2)), 8
        elif n == 1 and k <= 4096:
            bv, bk = 1, 1024
            if m >= 2048 and k == 2048:
                bv, bk = (8, 2048) if m <= 8192 else (4, 1024)
            elif m >= 1024 and k == 4096:
                bv, bk, warps = 4, 1024, 8
        elif m * n <= 128:
            bv, bk = 1, 1024 if k >= 8192 else 512
            split = min(16, max(1, triton.cdiv(k, bk)))
        elif n == 1:
            bv, bk = (8, 512) if k <= 2048 else (4, 1024)
        elif k >= 2048 and n <= 512:
            bv, bk = 4, 256
            split = min(16, triton.cdiv(k, 1024))
        elif k >= 2048:
            bv, bk = 2, 1024
        else:
            bv, bk = 8, min(256, triton.next_power_of_2(k))
        partial = (
            torch.empty((split, m, n), device=a.device, dtype=torch.float32)
            if split > 1
            else out
        )
        transpose = n <= 4
        outer = (
            triton.cdiv(n if transpose else m, dot_m)
            if native_dot
            else (n if transpose else m)
        )
        _launch_prepared(
            _gemv_fp8,
            (triton.cdiv(m if transpose else n, bv), outer, split),
            (
                a,
                b,
                partial,
                sa,
                sb,
                bias,
                sr,
                m,
                n,
                k,
                a.stride(0),
                b.stride(1),
                out.stride(0),
                out.stride(1),
                sa_stride,
                sb_stride,
            ),
            dict(
                **epilogue,
                TRANSPOSE=transpose,
                NATIVE_DOT=native_dot,
                DOT_M=dot_m,
                BLOCK_V=bv,
                BLOCK_K=bk,
                SPLIT_K=split,
                num_warps=warps,
                num_stages=stages,
                **({"enable_backend_opt": True} if native_dot else {}),
                **(
                    {"disable_max_ilp_scheduler": True}
                    if native_dot
                    and _HAS_WS_SCHEDULER_CONTROL
                    and (
                        prefer_masked_dot or (m in (4, 8) and n == 248320 and k == 2048)
                    )
                    else {}
                ),
            ),
        )
        return _finish_split_k(partial, out, bias, sr, split, epilogue)
    # E5M2 descriptor loads fail S5000 accuracy checks. Masked FP8 loads also
    # cover unaligned and non-contiguous inputs without BF16 dequantization.
    descriptor = min(m, n) >= 16 and k >= 16 and _supports_tme_layout(a, b)
    split = _select_split_k(m, n, k, descriptor)
    precise_fp32 = (
        out.dtype == torch.float32
        and a.dtype == b.dtype == torch.float8_e4m3fn
        and k >= 8192
    )
    if precise_fp32 and not descriptor:
        # Split long masked reductions without adding more than 8 MiB of partials.
        budget = (8 * 1024 * 1024) // (4 * m * n)
        split = max(split, min(32, triton.cdiv(k, 1024), budget))
    if (
        _HAS_WS
        and descriptor
        and not wide_tme
        and split == 1
        and min(m, n, k) >= 64
        and (k < 2048 or (n >= 256 and (m >= 128 or (m >= 64 and k == 4096))))
        and sa_stride == sb_stride == 0
        and bias is None
        and sr is None
        and out.dtype == torch.bfloat16
        and out.is_contiguous()
    ):
        aa = TensorDescriptor(a, [m, k], list(a.stride()), [64, 64])
        bb = TensorDescriptor(b, [n, k], [b.stride(1), b.stride(0)], [64, 64])

        def ws_grid(meta):
            return (
                triton.cdiv(m, meta["BM"]) * triton.cdiv(n, meta["BN"] * meta["NC"]),
            )

        if (m, n, k) == (8214, 512, 4096):
            # Larger K tiles reduce loop and barrier overhead on this tall row.
            aa.block_shape = [128, 128]
            bb.block_shape = [256, 128]
            fixed_args = (aa, bb, out, sa, sb, m, n, k, 128, 256, 128, 1, 16, 4, 3, 2)
            _launch_ws_tuned(
                short_ws_kernel,
                (130,),
                fixed_args,
                fixed_config={"num_warps": 16, "num_stages": 1},
            )
        elif (m, n, k) == (2048, 2048, 512):
            # A 256x128 tile improves math reuse while keeping enough CTAs.
            aa.block_shape = [256, 128]
            bb.block_shape = [128, 128]
            fixed_args = (aa, bb, out, sa, sb, m, n, k, 256, 128, 128, 1, 16, 4, 3, 4)
            _launch_ws_tuned(
                short_ws_kernel,
                (128,),
                fixed_args,
                fixed_config={"num_warps": 16, "num_stages": 1},
            )
        else:
            # Generic WS cold trials can fault even below K=2048. Reuse the
            # existing fixed four-slot persistent kernel for every legal grid
            # reaching this branch; specialized/fixed routes above stay intact.
            bm, bn, bk = 256, 256, 64
            generic_stages = 4
            if (m, n, k) == (16384, 12288, 2048) or (
                k == 4096 and m >= 4096 and n >= 2048 and m % 256 == n % 256 == 0
            ):
                bk, generic_stages = 128, 2
            aa.block_shape = [bm, bk]
            bb.block_shape = [bn, bk]
            sms = torch_device_fn.get_device_properties(a.device).multi_processor_count
            _launch_ws_tuned(
                persistent_fp8_kernel,
                (min(sms, triton.cdiv(m, bm) * triton.cdiv(n, bn)),),
                (
                    aa,
                    bb,
                    out,
                    sa,
                    sb,
                    m,
                    n,
                    k,
                    bm,
                    bn,
                    bk,
                    1,
                    16,
                    4,
                    generic_stages,
                    4,
                    sms,
                    8 if k == 4096 and bk == 128 else 1,
                ),
                fixed_config={"num_warps": 16, "num_stages": 1},
            )
        return out
    if descriptor:
        # The config pre-hook installs the actual tile before every launch.
        aa = TensorDescriptor(a, [m, k], list(a.stride()), [16, 32])
        bb = TensorDescriptor(b, [n, k], [b.stride(1), b.stride(0)], [64, 32])
    else:
        aa, bb = a, b
    partial = (
        torch.empty((split, m, n), device=a.device, dtype=torch.float32)
        if split > 1
        else out
    )
    # SQMMA instruction scheduling improves dense TME tiles on S5000.
    compiler_options = {"enable_backend_opt": True} if descriptor else {}
    num_sms = torch_device_fn.get_device_properties(a.device).multi_processor_count

    def grid(meta):
        bm = meta["BLOCK_M"] if descriptor else max(16, meta["BLOCK_M"])
        bn = meta["BLOCK_N"] if descriptor else max(64, meta["BLOCK_N"])
        tiles = triton.cdiv(m, bm) * triton.cdiv(n, bn)
        return (min(num_sms, tiles) if meta["PERSISTENT"] else tiles, split)

    kernel = mm_w8a8_fp8_kernel
    if wide_tme:
        # Keep descriptor loops single-stage on MP31, including M/N tails.
        kernel = _wide_tme_kernel
        aa.block_shape = [128, 128]
        bb.block_shape = [128, 128]
        compiler_options.update(
            BLOCK_M=128,
            BLOCK_N=128,
            BLOCK_K=128,
            GROUP_M=1,
            PERSISTENT=False,
            num_warps=4,
            num_stages=1,
        )
    elif k == 0:
        # There is only an epilogue to execute. Bypass the autotuner, whose
        # automatic block adjustment would otherwise shrink BLOCK_K to zero.
        kernel = kernel.fn.fn
        compiler_options.update(_DEFAULT_CONFIGS[0].all_kwargs())

    args = (
        aa,
        bb,
        partial,
        sa,
        sb,
        bias,
        sr,
        m,
        n,
        k,
        a.stride(0),
        a.stride(1),
        b.stride(0),
        b.stride(1),
        out.stride(0),
        out.stride(1),
        num_sms,
    )
    options = dict(
        SPLIT_K=split,
        DESCRIPTOR=descriptor,
        PRECISE_FP32=precise_fp32,
        SA_STRIDE=sa_stride,
        SB_STRIDE=sb_stride,
        **epilogue,
        **compiler_options,
    )
    if wide_tme:
        # Both descriptor block shapes are fixed above, including on cache hits.
        _launch_prepared(kernel, grid(compiler_options), args, options)
    elif k == 0:
        kernel[grid](*args, **options)
    else:
        _launch_prepared(kernel, grid, args, options, tuned=True, descriptor=descriptor)
    return _finish_split_k(partial, out, bias, sr, split, epilogue)


def _scale_stride(scale, x, axis, name):
    if not isinstance(scale, torch.Tensor) or scale.dtype != torch.float32:
        raise TypeError(f"{name} must be a float32 tensor")
    if scale.device != x.device:
        raise ValueError(f"{name} must be on the same device as the inputs")
    if scale.numel() == 1 and scale.ndim <= 2:
        return 0
    size = x.shape[axis]
    shape = (size, 1) if axis == 0 else (1, size)
    if scale.shape == (size,):
        return scale.stride(0)
    if scale.shape == shape:
        return scale.stride(axis)
    raise ValueError(f"{name} must be a scalar, ({size},), or {shape}")


def mm_w8a8_fp8(
    input: torch.Tensor,
    mat2: torch.Tensor,
    scale_a: torch.Tensor,
    scale_b: torch.Tensor,
    bias: torch.Tensor | None = None,
    scale_result: torch.Tensor | None = None,
    out_dtype: torch.dtype | None = None,
    use_fast_accum: bool = False,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """FP8 matmul with the torch._scaled_mm interface on MThreads.

    scale_a is scalar, (M,), or (M, 1); scale_b is scalar, (N,), or (1, N).
    Scales must be float32 tensors on the input device. Following torch_musa,
    scale_result divides the scaled product plus bias, for all output dtypes;
    it can be scalar, (M,), or (M, 1). Output defaults to input.dtype.
    Both use_fast_accum settings use FP32 accumulation, as in torch_musa.
    BF16/FP16 inputs and K-block scales are not supported.
    """
    a, b = input, mat2
    if a.ndim != 2 or b.ndim != 2:
        raise ValueError("mm_w8a8_fp8 expects two-dimensional inputs")
    if out is None:
        dtype = a.dtype if out_dtype is None else out_dtype
        out = torch.empty((a.shape[0], b.shape[1]), device=a.device, dtype=dtype)
    return mm_w8a8_fp8_out(
        a, b, scale_a, scale_b, bias, scale_result, out_dtype, use_fast_accum, out=out
    )


def mm_w8a8_fp8_out(
    input: torch.Tensor,
    mat2: torch.Tensor,
    scale_a: torch.Tensor,
    scale_b: torch.Tensor,
    bias: torch.Tensor | None = None,
    scale_result: torch.Tensor | None = None,
    out_dtype: torch.dtype | None = None,
    use_fast_accum: bool = False,
    *,
    out: torch.Tensor,
) -> torch.Tensor:
    """torch._scaled_mm.out-compatible variant with a reusable output."""
    a, b = input, mat2
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[0]:
        raise ValueError("mm_w8a8_fp8 expects compatible two-dimensional inputs")
    if a.device != b.device or a.device != out.device:
        raise ValueError("inputs and out must be on the same device")
    fp8_dtypes = (torch.float8_e4m3fn, torch.float8_e5m2)
    if a.dtype not in fp8_dtypes or b.dtype not in fp8_dtypes:
        raise TypeError("mm_w8a8_fp8 requires FP8 inputs")
    if out.dtype not in (*fp8_dtypes, torch.float16, torch.bfloat16, torch.float32):
        raise TypeError("unsupported output dtype")
    if out_dtype is not None and out_dtype != out.dtype:
        raise ValueError("out_dtype must match out.dtype")
    if not isinstance(use_fast_accum, bool):
        raise TypeError("use_fast_accum must be a bool")
    sa_stride = _scale_stride(scale_a, a, 0, "scale_a")
    sb_stride = _scale_stride(scale_b, b, 1, "scale_b")
    sr_stride = (
        _scale_stride(scale_result, a, 0, "scale_result")
        if scale_result is not None
        else 0
    )
    if bias is not None:
        bias_dtypes = (
            (torch.float32,)
            if out.dtype == torch.float32
            else (torch.float16, torch.bfloat16)
        )
        if not isinstance(bias, torch.Tensor) or bias.dtype not in bias_dtypes:
            raise TypeError("bias has an unsupported dtype for the output")
        if bias.device != a.device or bias.numel() != b.shape[1]:
            raise ValueError("bias must contain N elements on the input device")
        bias = bias.reshape(-1)
    if tuple(out.shape) != (a.shape[0], b.shape[1]):
        out.resize_(a.shape[0], b.shape[1])
    if out.numel() == 0:
        return out
    with torch_device_fn.device(a.device):
        return _launch(
            a,
            b,
            out,
            scale_a,
            scale_b,
            sa_stride,
            sb_stride,
            bias,
            scale_result,
            sr_stride,
        )
