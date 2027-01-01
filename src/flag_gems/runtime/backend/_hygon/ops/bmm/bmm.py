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


"""Hygon BMM entry points, workload dispatch, and whole-pipeline FlagTune."""

import hashlib
import logging
import threading
from contextlib import nullcontext
from functools import cached_property, lru_cache
from pathlib import Path

import torch
import triton
import triton.language as tl

from flag_gems import runtime
from flag_gems.runtime import torch_device_fn
from flag_gems.runtime.flagtune import _flagtune_state_key
from flag_gems.utils import libentry
from flag_gems.utils import triton_lang_extension as ext
from flag_gems.utils.libentry import (
    LibTuner,
    LibTunerRunMode,
    _supports_flagtune_cost_model,
    _TritonOutOfResources,
)

from . import regular
from .gemm import (
    can_cache_tuned_launch,
    launch_compact_gemm,
    make_compact_gemm_tuner,
    use_tuned_path,
)
from .splitk import launch_small_splitk, launch_splitk, make_small_splitk_tuner

logger = logging.getLogger(__name__)

_SMALL_SPLITK_TUNER = make_small_splitk_tuner("bmm")
_COMPACT_TUNER = make_compact_gemm_tuner("bmm")


def select_kernel(dtype, batch, m, n, k):
    """Choose a Triton GEMM or Split-K from dtype and available tiles."""
    if min(batch, m, n, k) <= 0:
        return "generic", None
    if dtype not in (torch.float16, torch.bfloat16, torch.float32):
        return "generic", None
    es = 4 if dtype == torch.float32 else 2
    # Offsets with their top bit set are reserved for masked resource accesses.
    # Keep tensor and intermediate batch offsets below signed 32-bit range.
    if max(batch * m * k, batch * k * n, batch * m * n) * es >= 2**31:
        return "generic", None
    tiles64 = batch * ((m + 63) // 64) * ((n + 63) // 64)
    tiles128 = batch * ((m + 127) // 128) * ((n + 127) // 128)
    # Parallelize long reductions when output tiling cannot fill the device.
    # This family uses masked tl.load and also supports arbitrary strides.
    if min(m, n) >= 32 and k >= 1024 and tiles64 < 128:
        desired = (128 + tiles64 - 1) // tiles64
        splits = min(16, 1 << (desired - 1).bit_length())
        return "splitk", (splits, 64, 64, 32)

    small = max(m, n) <= 512 and k <= 512
    if dtype == torch.float32:
        if ((m + 127) // 128) * 128 * n * es >= 2**31:
            return "generic", None
        if min(m, n) < 32 or k % 16 or n % 4:
            return "generic", None
        if small and k % 128 == 0:
            return "regular", (2, 64, 64, 128, 2, 2)
        tile = 64 if tiles128 < 64 else 128
        return "regular", (2, tile, tile, 16, 2, 2)

    if small and min(m, n) >= 32 and k % 128 == 0 and n % 8 == 0:
        if dtype == torch.float16:
            return "regular", (0, 64, 64, 128, 2, 2)
        return "regular", (1, 32, 64, 128, 2, 2)
    if min(m, n) >= 32:
        dt = 0 if dtype == torch.float16 else 1
        tile = 64 if min(m, n) < 64 or tiles128 < 64 else 128
        if ((m + tile - 1) // tile) * tile * n * es < 2**31:
            return "regular", (dt, tile, tile, 32, 2, 2)
    return "generic", None


@lru_cache(maxsize=16)
def _supports_native_packing_device(device):
    props = torch.cuda.get_device_properties(device)
    return getattr(props, "gcnArchName", "").split(":", 1)[0] in {"gfx936", "gfx938"}


def supports_isa(a):
    return _supports_native_packing_device(a.device)


def supports_native_layout(a, b, out):
    """Native masked loads need contiguous tensors, not ISA row/pointer alignment."""
    return (
        a.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and a.is_contiguous()
        and b.is_contiguous()
        and out.is_contiguous()
    )


@libentry(cache_binding=True)
@triton.jit
def _bmm_regular_kernel(
    A,
    B,
    O,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    stride_ab: tl.constexpr,
    stride_am: tl.constexpr,
    stride_ak: tl.constexpr,
    stride_bb: tl.constexpr,
    stride_bk: tl.constexpr,
    stride_bn: tl.constexpr,
    stride_ob: tl.constexpr,
    stride_om: tl.constexpr,
    stride_on: tl.constexpr,
    TILE_M: tl.constexpr,
    TILE_N: tl.constexpr,
    TILE_K: tl.constexpr,
    DIVISIBLE_M: tl.constexpr,
    DIVISIBLE_N: tl.constexpr,
    DIVISIBLE_K: tl.constexpr,
    LOOP_STAGES: tl.constexpr = 1,
    A_CONTIGUOUS: tl.constexpr = False,
    B_CONTIGUOUS: tl.constexpr = False,
    B_COLUMN_MAJOR: tl.constexpr = False,
    # B==1 uses a two-dimensional launch and skips the batch pointer update.
    BATCHED: tl.constexpr = True,
    IS_FP64: tl.constexpr = False,
):
    if BATCHED:
        pid_b = ext.program_id(1).to(tl.int64)
        A += pid_b * stride_ab
        B += pid_b * stride_bb
        O += pid_b * stride_ob

    # Flatten tiles with N varying fastest, as in the original device entry.
    # This preserves operand reuse while all strides remain compile-time values.
    pid = ext.program_id(0)
    grid_n = tl.cdiv(N, TILE_N)
    pid_m = pid // grid_n
    pid_n = pid % grid_n

    offs_m = pid_m * TILE_M + tl.arange(0, TILE_M)
    offs_n = pid_n * TILE_N + tl.arange(0, TILE_N)
    offs_k = tl.arange(0, TILE_K)

    if DIVISIBLE_M:
        offs_m_load = tl.max_contiguous(tl.multiple_of(offs_m % M, TILE_M), TILE_M)
    else:
        offs_m_load = offs_m
    if DIVISIBLE_N:
        offs_n_load = tl.max_contiguous(tl.multiple_of(offs_n % N, TILE_N), TILE_N)
    else:
        offs_n_load = offs_n

    if not DIVISIBLE_M:
        mask_m = offs_m < M
    if not DIVISIBLE_N:
        mask_n = offs_n < N

    if A_CONTIGUOUS:
        a_ptrs = A + offs_m_load[:, None].to(tl.int64) * stride_am + offs_k[None, :]
        a_step = TILE_K
    else:
        a_ptrs = (
            A
            + offs_m_load[:, None].to(tl.int64) * stride_am
            + offs_k[None, :].to(tl.int64) * stride_ak
        )
        a_step = TILE_K * stride_ak
    if B_COLUMN_MAJOR:
        # A transposed B has physical [N, K] order.  Load that order so the
        # K dimension is contiguous, then transpose the register tile back to
        # the logical [K, N] layout expected by tl.dot.
        b_ptrs = (
            B
            + offs_n_load[:, None].to(tl.int64) * stride_bn
            + offs_k[None, :].to(tl.int64) * stride_bk
        )
        b_step = TILE_K * stride_bk
    elif B_CONTIGUOUS:
        b_ptrs = (
            B
            + offs_k[:, None].to(tl.int64) * stride_bk
            + offs_n_load[None, :].to(tl.int64)
        )
        b_step = TILE_K * stride_bk
    else:
        b_ptrs = (
            B
            + offs_k[:, None].to(tl.int64) * stride_bk
            + offs_n_load[None, :].to(tl.int64) * stride_bn
        )
        b_step = TILE_K * stride_bk
    o_ptrs = (
        O
        + offs_m[:, None].to(tl.int64) * stride_om
        + offs_n[None, :].to(tl.int64) * stride_on
    )

    if IS_FP64:
        # Hygon's matrix-dot lowering does not support FP64 accumulation.
        # Use native Triton outer products for this correctness fallback.
        o64 = tl.zeros((TILE_M, TILE_N), dtype=tl.float64)
        for kk in range(K):
            av = tl.load(
                A + offs_m.to(tl.int64) * stride_am + kk.to(tl.int64) * stride_ak,
                offs_m < M,
                other=0.0,
            )
            bv = tl.load(
                B + kk.to(tl.int64) * stride_bk + offs_n.to(tl.int64) * stride_bn,
                offs_n < N,
                other=0.0,
            )
            o64 += av[:, None] * bv[None, :]
        tl.store(o_ptrs, o64, (offs_m < M)[:, None] & (offs_n < N)[None, :])
    else:
        o = tl.zeros((TILE_M, TILE_N), dtype=tl.float32)

        if DIVISIBLE_K:
            loop_end = K
        else:
            loop_end = tl.cdiv(K, TILE_K) * TILE_K - TILE_K
        for _ in tl.range(
            0, loop_end, TILE_K, num_stages=LOOP_STAGES, loop_unroll_factor=1
        ):
            if DIVISIBLE_M:
                mask_a = None
            else:
                mask_a = mask_m[:, None]
            if B_COLUMN_MAJOR:
                if DIVISIBLE_N:
                    mask_b = None
                else:
                    mask_b = mask_n[:, None]
            elif DIVISIBLE_N:
                mask_b = None
            else:
                mask_b = mask_n[None, :]
            a = tl.load(a_ptrs, mask_a)
            b = tl.load(b_ptrs, mask_b)
            if B_COLUMN_MAJOR:
                b = tl.trans(b)
            o = tl.dot(a, b, o, input_precision="ieee")
            a_ptrs += a_step
            b_ptrs += b_step

        if not DIVISIBLE_K:
            rk = loop_end + offs_k
            mask_k = rk < K
            if DIVISIBLE_M:
                mask_a = mask_k[None, :]
            else:
                mask_a = mask_m[:, None] & mask_k[None, :]
            if B_COLUMN_MAJOR:
                if DIVISIBLE_N:
                    mask_b = mask_k[None, :]
                else:
                    mask_b = mask_n[:, None] & mask_k[None, :]
            elif DIVISIBLE_N:
                mask_b = mask_k[:, None]
            else:
                mask_b = mask_n[None, :] & mask_k[:, None]
            a = tl.load(a_ptrs, mask_a, other=0.0)
            b = tl.load(b_ptrs, mask_b, other=0.0)
            if B_COLUMN_MAJOR:
                b = tl.trans(b)
            o = tl.dot(a, b, o, input_precision="ieee")

        if DIVISIBLE_M and DIVISIBLE_N:
            mask_c = None
        elif DIVISIBLE_M and not DIVISIBLE_N:
            mask_c = mask_n[None, :]
        elif not DIVISIBLE_M and DIVISIBLE_N:
            mask_c = mask_m[:, None]
        else:
            mask_c = mask_m[:, None] & mask_n[None, :]
        tl.store(o_ptrs, o, mask_c)


def _launch_generic(A, B, out, batch, M, N, K):
    if A.dtype == torch.float64 and K >= 8192 and B.stride() == (0, 0, 0):
        # The DTK 26.04 gfx938 optimizer can crash on the long FP64 loop
        # with a constant B address (FlagTree #1760). Materialize only the
        # reduction axis, not batch * K * N: the loop sees a nonzero K stride
        # and B is still broadcast across the other dimensions.
        from flag_gems.ops.contiguous import contiguous

        B = contiguous(B[:1, :, :1]).expand(batch, K, N)
    tile_m = 16 if M <= 16 else 32 if M <= 32 else 64
    tile_n = 16 if N <= 16 else 32 if N <= 32 else 64
    tile_k = 32
    _bmm_regular_kernel[(triton.cdiv(M, tile_m) * triton.cdiv(N, tile_n), batch)](
        A,
        B,
        out,
        M,
        N,
        K,
        A.stride(0),
        A.stride(1),
        A.stride(2),
        B.stride(0),
        B.stride(1),
        B.stride(2),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        TILE_M=tile_m,
        TILE_N=tile_n,
        TILE_K=tile_k,
        DIVISIBLE_M=M % tile_m == 0,
        DIVISIBLE_N=N % tile_n == 0,
        DIVISIBLE_K=K % tile_k == 0,
        LOOP_STAGES=1,
        A_CONTIGUOUS=A.stride(2) == 1 and A.stride(1) == K,
        B_CONTIGUOUS=B.stride(2) == 1 and B.stride(1) == N,
        B_COLUMN_MAJOR=B.stride(1) == 1 and B.stride(2) == K,
        BATCHED=batch != 1,
        IS_FP64=A.dtype == torch.float64,
        num_warps=4,
        num_stages=1,
        allow_flush_denorm=A.dtype != torch.float64,
        enable_fp_fusion=True,
    )


@libentry(cache_binding=True)
@triton.jit
def _pack_b(
    B,
    P,
    K: tl.constexpr,
    N: tl.constexpr,
    BB: tl.constexpr,
    BK: tl.constexpr,
    BN: tl.constexpr,
    BLOCK: tl.constexpr,
):
    nk = tl.cdiv(K, BLOCK)
    tile = tl.program_id(0)
    batch = tl.program_id(1).to(tl.int64)
    # Read physical [N,K] order for column-major B. The output is [K,N].
    rn = (tile // nk * BLOCK + tl.arange(0, BLOCK)).to(tl.int64)
    rk = (tile % nk * BLOCK + tl.arange(0, BLOCK)).to(tl.int64)
    x = tl.load(
        B + batch * BB + rn[:, None] * BN + rk[None, :] * BK,
        (rn[:, None] < N) & (rk[None, :] < K),
        other=0,
    )
    tl.store(
        P + batch * K * N + rk[None, :] * N + rn[:, None],
        x,
        (rn[:, None] < N) & (rk[None, :] < K),
    )


def pack_b(b, block=64):
    batch, k, n = b.shape
    p = torch.empty((batch, k, n), dtype=b.dtype, device=b.device)
    _pack_b[(triton.cdiv(k, block) * triton.cdiv(n, block), batch)](
        b, p, k, n, *b.stride(), block, num_warps=4, num_stages=1
    )
    return p


def supports_packing(a, b, out):
    return (
        supports_isa(a)
        and a.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and a.is_contiguous()
        and out.is_contiguous()
        and not b.is_contiguous()
        and a.data_ptr() % 16 == 0
        and out.data_ptr() % 16 == 0
    )


def launch_packed_if_supported(a, b, out):
    if not supports_packing(a, b, out):
        return False
    batch, m, k = a.shape
    n = b.shape[2]
    if m < 256:
        return False
    family, config = select_kernel(a.dtype, batch, m, n, k)
    if family != "regular":
        return False
    p = pack_b(b)
    regular.launch_regular(a, p, out, config)
    return True


def launch_splitk_if_supported(a, b, out):
    batch, m, k = a.shape
    n = b.shape[2]
    family, config = select_kernel(a.dtype, batch, m, n, k)
    if family != "splitk":
        return False
    launch_splitk(a, b, out, config)
    return True


def _launch_tle_regular(a, b, out):
    batch, m, k = a.shape
    n = b.shape[2]
    family, config = select_kernel(a.dtype, batch, m, n, k)
    if family != "regular" or not supports_native_layout(a, b, out):
        return False
    regular.launch_regular(a, b, out, config)
    return True


_KEYS = [
    "BATCH",
    "M",
    "N",
    "K",
    "AB",
    "AM",
    "AK",
    "BB",
    "BK",
    "BN",
    "OB",
    "OM",
    "ON",
    "PACKED",
    "DEVICE",
]
_ARGS = ["A", "B", "O"] + _KEYS
_TUNER = None
_LOCK = threading.RLock()
_LAUNCH_CONFIGS = {}
_SHORT_WIDE_LAUNCHES = {}


def _short_wide_bmm(batch, m, n, k, dtype):
    return (
        batch == 1
        and m <= 512
        and 0 < k <= 512
        and n >= 1024
        and dtype in (torch.float16, torch.bfloat16)
    )


def _launch_pipeline_kernel(kernel, grid, prepare, *args, **options):
    specialize = kernel._tensor_spec_fn
    tensors = args[:3]
    if (
        not prepare
        or specialize is None
        or kernel.fn is not kernel.jit_function
        or any(type(t) is not torch.Tensor for t in tensors)
    ):
        kernel[grid](*args, **options)
        return

    signature = tuple((t.device, t.dtype, specialize(t, align=True)) for t in tensors)
    key = (kernel, grid, signature, args[3:], tuple(options.items()))
    plan = _SHORT_WIDE_LAUNCHES.get(key)
    if plan is not None:
        launch, constants = plan
        launch(*args, *constants)
        return
    binary, meta = kernel.run(*args, grid=grid, warmup=False, **options)
    bound = {**meta, **options}
    constants = tuple(bound[name] for name in kernel.arg_names[len(args) :])
    if len(_SHORT_WIDE_LAUNCHES) >= 128:
        _SHORT_WIDE_LAUNCHES.clear()
    _SHORT_WIDE_LAUNCHES[key] = (binary[(grid + (1, 1))[:3]], constants)


def _bmm_pipeline(
    A,
    B,
    O,
    BATCH,
    M,
    N,
    K,
    AB,
    AM,
    AK,
    BB,
    BK,
    BN,
    OB,
    OM,
    ON,
    PACKED,
    DEVICE,
    FAMILY,
    TM,
    TN,
    TK,
    GROUP,
    SPLITS,
    PACK=64,
    num_warps=4,
    num_stages=1,
    **unused,
):
    if FAMILY == -1:
        return _launch_default(A, B, O, BATCH, M, N, K)
    prepare = _short_wide_bmm(BATCH, M, N, K, A.dtype)
    if FAMILY == 4:
        B = pack_b(B, PACK)
        FAMILY = 1
    if FAMILY == 1:
        dt = {torch.float16: 0, torch.bfloat16: 1, torch.float32: 2}[A.dtype]
        kernel = regular.REGULAR_KERNELS[(dt, TM, TN, TK, 2, 2)]
        grid = (((M + TM - 1) // TM) * ((N + TN - 1) // TN), BATCH)
        _launch_pipeline_kernel(
            kernel,
            grid,
            prepare,
            A,
            B,
            O,
            M,
            N,
            K,
            GROUP,
            num_warps=4,
            num_stages=1,
            allow_flush_denorm=True,
            enable_fp_fusion=True,
        )
    elif FAMILY == 3:
        # Both launches and workspace allocation are in the measured callable.
        launch_splitk(A, B, O, (SPLITS, TM, TN, TK))
    else:
        grid = (((M + TM - 1) // TM) * ((N + TN - 1) // TN), BATCH)
        _launch_pipeline_kernel(
            _bmm_regular_kernel,
            grid,
            prepare,
            A,
            B,
            O,
            M,
            N,
            K,
            AB,
            AM,
            AK,
            BB,
            BK,
            BN,
            OB,
            OM,
            ON,
            TILE_M=TM,
            TILE_N=TN,
            TILE_K=TK,
            DIVISIBLE_M=M % TM == 0,
            DIVISIBLE_N=N % TN == 0,
            DIVISIBLE_K=K % TK == 0,
            LOOP_STAGES=num_stages,
            A_CONTIGUOUS=AK == 1 and AM == K,
            B_CONTIGUOUS=BN == 1 and BK == N,
            B_COLUMN_MAJOR=BK == 1 and BN == K,
            BATCHED=BATCH != 1,
            IS_FP64=A.dtype == torch.float64,
            num_warps=num_warps,
            num_stages=num_stages,
            allow_flush_denorm=A.dtype != torch.float64,
            enable_fp_fusion=True,
        )
    return O


class _Pipeline:
    fn = staticmethod(_bmm_pipeline)
    arg_names = _ARGS

    def run(self, *args, **kwargs):
        return _bmm_pipeline(*args, **kwargs)


def _prune(configs, named_args, **kwargs):
    if len(configs) == 1 and configs[0].kwargs["FAMILY"] == -1:
        return configs
    a = {**named_args, **kwargs}
    batch, m, n, k = (a[x] for x in ("BATCH", "M", "N", "K"))
    dtype = a["A"].dtype
    es = a["A"].element_size()
    bounded = max(batch * m * k, batch * k * n, batch * m * n) * es < 2**31
    native = supports_native_layout(a["A"], a["B"], a["O"])
    packed = supports_packing(a["A"], a["B"], a["O"]) and bounded
    dt = {torch.float16: 0, torch.bfloat16: 1, torch.float32: 2}.get(dtype)
    default_m = 16 if m <= 16 else 32 if m <= 32 else 64
    default_n = 16 if n <= 16 else 32 if n <= 32 else 64
    short_wide = _short_wide_bmm(batch, m, n, k, dtype)
    # Wider IEEE tiles amortize the input loads for large, single-batch GEMMs.
    wide_fp32 = (
        dt == 2
        and batch == 1
        and min(m, n) >= 1536
        and bounded
        and a["AK"] == 1
        and a["AM"] == k
        and ((a["BN"], a["BK"]) == (1, n) or (a["BK"], a["BN"]) == (1, k))
    )
    choices = []
    for c in configs:
        p = c.kwargs
        family, tm, tn, tk = (p[x] for x in ("FAMILY", "TM", "TN", "TK"))
        # Packing adds another launch and reads the whole B matrix for a short
        # reduction. Keep the direct strided candidates in this domain.
        if short_wide and family == 4:
            continue
        if family == 0:
            # Bounded nearby candidates; includes the previous generic default.
            if (tm, tn, tk) == (256, 128, 32):
                if not wide_fp32:
                    continue
            else:
                if tm not in (default_m, min(128, 2 * default_m)):
                    continue
                if tn not in (default_n, min(128, 2 * default_n)):
                    continue
            if p["GROUP"] != 1 or (tm * tn >= 16384 and c.num_stages > 1):
                continue
            if dtype == torch.float64 and (tm > 64 or tn > 64):
                continue
        elif family in (1, 4):
            key = (dt, tm, tn, tk, 2, 2)
            if key not in regular.REGULAR_KERNELS:
                continue
            if not (native if family == 1 else packed):
                continue
        elif family == 3:
            tiles = batch * triton.cdiv(m, tm) * triton.cdiv(n, tn)
            if (
                dt is None
                or k < 1024
                or tiles >= 128
                or k < p["SPLITS"] * tk
                or batch * m * n * p["SPLITS"] * 4 >= 2**31
            ):
                continue
        else:
            continue
        choices.append(c)
    if not choices:
        raise RuntimeError("BMM FlagTune search has no legal candidate")
    return choices


class _PipelineTuner(LibTuner.get("flagtune")):
    @cached_property
    def cache_key(self):
        # LibTuner normally derives this from one JIT function. This pipeline
        # spans several kernels, so invalidate caches on ANY implementation edit.
        root = Path(__file__).parent
        files = (
            "bmm.py",
            "splitk.py",
            "regular.py",
            "../../bmm_hygon_expand.yaml",
            "../../tune_configs.yaml",
        )
        return hashlib.sha256(
            b"".join((root / f).read_bytes() for f in files)
        ).hexdigest()


def _get_tuner():
    global _TUNER
    if _TUNER is None:
        _TUNER = _PipelineTuner(
            _Pipeline(),
            _ARGS,
            # One legal LibTuner fallback; expanded search is the only search space.
            [
                triton.Config(
                    {
                        "FAMILY": -1,
                        "TM": 64,
                        "TN": 64,
                        "TK": 32,
                        "GROUP": 1,
                        "SPLITS": 1,
                        "PACK": 64,
                    },
                    num_warps=4,
                    num_stages=1,
                )
            ],
            _KEYS,
            None,
            None,
            strategy="default",
            prune_configs_by={"early_config_prune": _prune},
            warmup=2,
            rep=80,
            use_cuda_graph=True,
            flagtune_op_name="bmm",
            flagtune_op_id="flaggems/bmm",
            flagtune_variant="hygon_pipeline",
            flagtune_expand_op_name="bmm_hygon",
        )
    return _TUNER


@lru_cache(maxsize=8)
def _pipeline_mode(state):
    with _LOCK:
        return runtime.resolve_tuning_mode(
            "bmm", supports_cost_model=_supports_flagtune_cost_model(_get_tuner())
        )


@lru_cache(maxsize=16)
def _device_key(device):
    props = torch.cuda.get_device_properties(device)
    return (
        f"{props.name}:{getattr(props, 'gcnArchName', 'unknown')}:"
        f"{props.major}.{props.minor}:{device.index}:"
        f"{torch.version.hip}:{triton.__version__}"
    )


def _launch_autotuned(a, b, out):
    state = _flagtune_state_key()
    if _pipeline_mode(state) is runtime.TuningMode.DEFAULT:
        return False
    batch, m, k = a.shape
    n = b.shape[2]
    if k == 0:
        return False
    tensors = dict(A=a, B=b, O=out)
    tuner = _TUNER
    # BMM validates that all operands share A's device and dtype.
    probe = (tuner, a.device, a.dtype)
    if not use_tuned_path(tuner, state=state, probe=probe, **tensors):
        return False
    args = (
        a,
        b,
        out,
        batch,
        m,
        n,
        k,
        *a.stride(),
        *b.stride(),
        *out.stride(),
        supports_packing(a, b, out),
        _device_key(a.device),
    )
    key = (state, a.dtype, b.dtype, out.dtype, *args[3:])
    failed_config = None
    while True:
        if can_cache_tuned_launch(tuner, tensors, probe=probe):
            cached_config = _LAUNCH_CONFIGS.get(key)
            if cached_config is not None:
                try:
                    _bmm_pipeline(*args, **cached_config)
                    return True
                except _TritonOutOfResources:
                    failed_config = cached_config

        with _LOCK:
            if can_cache_tuned_launch(tuner, tensors, probe=probe):
                current_config = _LAUNCH_CONFIGS.get(key)
                if current_config is not None:
                    if current_config is not failed_config:
                        # Another caller published a config while we waited.
                        continue
                    del _LAUNCH_CONFIGS[key]

            # Preserve LibTuner's retry across candidate configs on resource errors.
            tuner.apply_flagtune(dict(zip(_ARGS, args)))
            if tuner._flagtune_mode is runtime.TuningMode.DEFAULT:
                return False
            tuner.run(*args)
            config = tuner.best_config
            if config.pre_hook is None and can_cache_tuned_launch(
                tuner, tensors, probe=probe
            ):
                if len(_LAUNCH_CONFIGS) >= 128:
                    _LAUNCH_CONFIGS.clear()
                _LAUNCH_CONFIGS[key] = config.all_kwargs()
            return True


@libentry(cache_binding=True)
@triton.jit
def _small_contiguous_bmm(
    A,
    B,
    Out,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    TN: tl.constexpr,
):
    regular._native_dot(A, B, Out, M, N, K, 1, 32, TN, 64, 2)


@lru_cache(maxsize=16)
def _is_gfx938(device):
    props = torch.cuda.get_device_properties(device)
    return "gfx938" in str(getattr(props, "gcnArchName", ""))


@libentry()
@triton.jit
def _complex64_bmm_fused_kernel(
    A,
    B,
    Out,
    M,
    N,
    K,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    EVEN_MN: tl.constexpr,
    EVEN_K: tl.constexpr,
):
    batch = tl.program_id(2).to(tl.int64)
    m = tl.program_id(0) * BM + tl.arange(0, BM)
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    k0 = tl.arange(0, BK)

    a64 = A.to(tl.pointer_type(tl.uint64)) + batch * M * K
    b64 = B.to(tl.pointer_type(tl.uint64)) + batch * K * N
    o64 = Out.to(tl.pointer_type(tl.uint64)) + batch * M * N

    mask_m = m[:, None] < M
    mask_n = n[None, :] < N

    rr = tl.zeros((BM, BN), dtype=tl.float32)
    ii = tl.zeros((BM, BN), dtype=tl.float32)
    ri = tl.zeros((BM, BN), dtype=tl.float32)
    ir = tl.zeros((BM, BN), dtype=tl.float32)

    for k_start in range(0, K, BK):
        k = k_start + k0
        a_ptrs = a64 + m[:, None] * K + k[None, :]
        b_ptrs = b64 + k[:, None] * N + n[None, :]
        if EVEN_MN and EVEN_K:
            av = tl.load(a_ptrs)
            bv = tl.load(b_ptrs)
        else:
            mask_k = k < K
            av = tl.load(a_ptrs, mask=mask_m & mask_k[None, :], other=0)
            bv = tl.load(b_ptrs, mask=mask_k[:, None] & mask_n, other=0)
        ar = av.to(tl.uint32).to(tl.float32, bitcast=True)
        ai = (av >> 32).to(tl.uint32).to(tl.float32, bitcast=True)
        br = bv.to(tl.uint32).to(tl.float32, bitcast=True)
        bi = (bv >> 32).to(tl.uint32).to(tl.float32, bitcast=True)
        rr = tl.dot(ar, br, rr, input_precision="ieee")
        ii = tl.dot(ai, bi, ii, input_precision="ieee")
        ri = tl.dot(ar, bi, ri, input_precision="ieee")
        ir = tl.dot(ai, br, ir, input_precision="ieee")

    out_re = (rr - ii).to(tl.uint32, bitcast=True).to(tl.uint64)
    out_im = (ri + ir).to(tl.uint32, bitcast=True).to(tl.uint64)
    packed = out_re | (out_im << 32)
    o_ptrs = o64 + m[:, None] * N + n[None, :]
    if EVEN_MN:
        tl.store(o_ptrs, packed)
    else:
        tl.store(o_ptrs, packed, mask=mask_m & mask_n)


@libentry(cache_binding=True)
@triton.jit
def _combine_complex_bmm_kernel(
    RR,
    II,
    RI,
    IR,
    OutReal,
    MN,
    N,
    COUNT,
    D0,
    D1,
    D2,
    D3,
    SIGN_II: tl.constexpr,
    SIGN_RI: tl.constexpr,
    SIGN_IR: tl.constexpr,
    NEG_REAL: tl.constexpr,
    NEG_IMAG: tl.constexpr,
    BLOCK: tl.constexpr,
):
    x = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = x < COUNT
    b = x // MN
    rem = x % MN
    m = rem // N
    n = rem % N
    rr = tl.load(RR + x, mask=mask, other=0)
    ii = tl.load(II + x, mask=mask, other=0)
    ri = tl.load(RI + x, mask=mask, other=0)
    ir = tl.load(IR + x, mask=mask, other=0)
    re = rr + ii * SIGN_II
    im = ri * SIGN_RI + ir * SIGN_IR
    if NEG_REAL:
        re = -re
    if NEG_IMAG:
        im = -im
    base = OutReal + b * D0 + m * D1 + n * D2
    tl.store(base, re, mask=mask)
    tl.store(base + D3, im, mask=mask)


def _dispatch_bmm_complex(A, B, out):
    batch, M, K = A.shape
    N = B.shape[2]
    if batch == 0 or M == 0 or N == 0:
        return out
    if K == 0:
        copy_tensor(out, out, zero=True)
        return out
    if (
        A.dtype == torch.complex64
        and B.dtype == torch.complex64
        and out.dtype == torch.complex64
        and M <= 128
        and N <= 128
        and K <= 256
        and all(
            t.is_contiguous()
            and not t.is_conj()
            and not t.is_neg()
            and t.data_ptr() % 8 == 0
            for t in (A, B, out)
        )
    ):
        with torch_device_fn.device(A.device):
            if _is_gfx938(A.device):
                bm = 16 if M <= 32 else 32
                bn = 16 if N <= 32 else 32
                bk = 16 if K <= 32 else 32
                grid = (triton.cdiv(M, bm), triton.cdiv(N, bn), batch)
                _complex64_bmm_fused_kernel[grid](
                    torch.view_as_real(A),
                    torch.view_as_real(B),
                    torch.view_as_real(out),
                    M,
                    N,
                    K,
                    BM=bm,
                    BN=bn,
                    BK=bk,
                    EVEN_MN=(M % bm == 0 and N % bn == 0),
                    EVEN_K=(K % bk == 0),
                    num_warps=4,
                    num_stages=1,
                )
                return out

    a_conj = A.is_conj()
    b_conj = B.is_conj()
    out_conj = out.is_conj()
    a_neg = A.is_neg()
    b_neg = B.is_neg()
    out_neg = out.is_neg()

    a_ri = torch.view_as_real(A.conj() if a_conj else A)
    b_ri = torch.view_as_real(B.conj() if b_conj else B)
    out_ri = torch.view_as_real(out.conj() if out_conj else out)
    ar, ai = a_ri[..., 0], a_ri[..., 1]
    br, bi = b_ri[..., 0], b_ri[..., 1]
    real_dtype = ar.dtype

    rr = torch.empty((batch, M, N), dtype=real_dtype, device=A.device)
    ii = torch.empty((batch, M, N), dtype=real_dtype, device=A.device)
    ri = torch.empty((batch, M, N), dtype=real_dtype, device=A.device)
    ir = torch.empty((batch, M, N), dtype=real_dtype, device=A.device)
    _dispatch_bmm(ar, br, rr)
    _dispatch_bmm(ai, bi, ii)
    _dispatch_bmm(ar, bi, ri)
    _dispatch_bmm(ai, br, ir)

    sign_ii = -1.0 if (a_conj == b_conj) else 1.0
    sign_ri = -1.0 if b_conj else 1.0
    sign_ir = -1.0 if a_conj else 1.0
    neg_all = (a_neg != b_neg) != out_neg
    neg_real = neg_all
    neg_imag = neg_all != out_conj

    count = batch * M * N
    with torch_device_fn.device(A.device):
        _combine_complex_bmm_kernel[(triton.cdiv(count, 1024),)](
            rr,
            ii,
            ri,
            ir,
            out_ri,
            M * N,
            N,
            count,
            *out_ri.stride(),
            SIGN_II=sign_ii,
            SIGN_RI=sign_ri,
            SIGN_IR=sign_ir,
            NEG_REAL=neg_real,
            NEG_IMAG=neg_imag,
            BLOCK=1024,
        )
    return out


def _dispatch_bmm(A, B, out):
    batch, M, K = A.shape
    N = B.shape[2]
    if batch == 0 or M == 0 or N == 0:
        return out
    if A.is_complex():
        return _dispatch_bmm_complex(A, B, out)
    device = A.device
    guard = (
        nullcontext()
        if torch_device_fn.current_device() == device.index
        else torch_device_fn.device(device)
    )
    with guard:
        if (
            0 < K <= 512
            and M <= 512
            and N <= 512
            and A.dtype in (torch.float16, torch.bfloat16, torch.float32)
            and A.is_contiguous()
            and B.is_contiguous()
            and out.is_contiguous()
            and (_TUNER is None or _TUNER._run_mode == LibTunerRunMode.NORMAL)
        ):
            fp32 = A.dtype == torch.float32
            tn = 32 if fp32 else 64
            _small_contiguous_bmm[(triton.cdiv(M, 32) * triton.cdiv(N, tn), batch)](
                A,
                B,
                out,
                M,
                N,
                K,
                tn,
                num_warps=4 if fp32 else 2,
                num_stages=2,
                matrix_instr_nonkdim=16,
                allow_flush_denorm=True,
                enable_fp_fusion=True,
            )
            return out
        if launch_small_splitk(A, B, out, tuner=_SMALL_SPLITK_TUNER):
            return out
        if (
            _TUNER is None or _TUNER._run_mode == LibTunerRunMode.NORMAL
        ) and launch_compact_gemm(A, B, out, tuner=_COMPACT_TUNER):
            return out
        if _launch_autotuned(A, B, out):
            return out
        return _launch_default(A, B, out, batch, M, N, K)


def _launch_default(A, B, out, batch, M, N, K):
    if _launch_tle_regular(A, B, out):
        return out
    if launch_splitk_if_supported(A, B, out):
        return out
    if launch_packed_if_supported(A, B, out):
        return out
    _launch_generic(A, B, out, batch, M, N, K)
    return out


def _validate_inputs(A, B):
    if A.ndim != 3 or B.ndim != 3:
        raise RuntimeError("bmm expects two 3-dimensional tensors")
    if A.shape[0] != B.shape[0] or A.shape[2] != B.shape[1]:
        raise RuntimeError("incompatible matrix dimensions")
    if A.dtype != B.dtype or A.device != B.device:
        raise RuntimeError("bmm inputs must have the same dtype and device")
    if A.dtype not in (
        torch.float16,
        torch.bfloat16,
        torch.float32,
        torch.float64,
        torch.complex64,
        torch.complex128,
    ):
        raise RuntimeError(f"bmm does not support {A.dtype}")


def _bmm_forward(A, B):
    batch, M, K = A.shape
    N = B.shape[2]
    out = torch.empty((batch, M, N), dtype=A.dtype, device=A.device)
    return _dispatch_bmm(A, B, out)


class BmmFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, A, B):
        ctx.save_for_backward(A, B)
        return _bmm_forward(A, B)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad):
        A, B = ctx.saved_tensors
        # The engine disables grad during backward, so these calls take the
        # kernel path directly instead of re-entering BmmFunction.
        # Complex matmul backward uses conjugate transposes (A^H and B^H).
        B_adj = B.conj().transpose(-1, -2) if B.is_complex() else B.transpose(-1, -2)
        A_adj = A.conj().transpose(-1, -2) if A.is_complex() else A.transpose(-1, -2)
        grad_A = _bmm_forward(grad, B_adj) if ctx.needs_input_grad[0] else None
        grad_B = _bmm_forward(A_adj, grad) if ctx.needs_input_grad[1] else None
        return grad_A, grad_B


def bmm(A, B):
    logger.debug("GEMS_HYGON BMM")
    _validate_inputs(A, B)
    if torch.is_grad_enabled() and (A.requires_grad or B.requires_grad):
        return BmmFunction.apply(A, B)
    return _bmm_forward(A, B)


# The offline worker can benchmark the complete pipeline through the public op.
bmm._flagtune_pipeline_tuner = _get_tuner


@libentry(cache_binding=True)
@triton.jit
def _copy_scale(
    Src,
    Dst,
    M: tl.constexpr,
    N: tl.constexpr,
    COUNT: tl.constexpr,
    S0: tl.constexpr,
    S1: tl.constexpr,
    S2: tl.constexpr,
    D0: tl.constexpr,
    D1: tl.constexpr,
    D2: tl.constexpr,
    scale: tl.constexpr,
    BLOCK: tl.constexpr,
    ZERO: tl.constexpr,
):
    x = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    b, m, n = x // (M * N), x // N % M, x % N
    if ZERO:
        value = tl.full((BLOCK,), 0, tl.int32)
    else:
        acc_type: tl.constexpr = (
            tl.float64 if Src.dtype.element_ty == tl.float64 else tl.float32
        )
        value = tl.load(Src + b * S0 + m * S1 + n * S2, x < COUNT, 0).to(
            acc_type
        ) * tl.full((), scale, acc_type)
    tl.store(Dst + b * D0 + m * D1 + n * D2, value, x < COUNT)


def copy_tensor(src, dst, scale=1.0, *, zero=False):
    """Copy/scale up to three dimensions, including strides and dtype conversion."""
    if src.numel() == 0:
        return dst
    if src.is_complex() or dst.is_complex():
        dst_conj = dst.is_conj()
        dst_ri = torch.view_as_real(dst.conj() if dst_conj else dst)
        if zero:
            copy_tensor(dst_ri[..., 0], dst_ri[..., 0], zero=True)
            copy_tensor(dst_ri[..., 1], dst_ri[..., 1], zero=True)
            return dst
        src_conj = src.is_conj()
        src_ri = torch.view_as_real(src.conj() if src_conj else src)
        neg_scale = -scale if (src.is_neg() != dst.is_neg()) else scale
        imag_scale = -neg_scale if (src_conj != dst_conj) else neg_scale
        copy_tensor(src_ri[..., 0], dst_ri[..., 0], scale=neg_scale)
        copy_tensor(src_ri[..., 1], dst_ri[..., 1], scale=imag_scale)
        return dst
    shape = (1,) * (3 - src.ndim) + tuple(src.shape)
    ss = (0,) * (3 - src.ndim) + src.stride()
    ds = (0,) * (3 - dst.ndim) + dst.stride()
    with torch_device_fn.device(src.device):
        _copy_scale[(triton.cdiv(src.numel(), 1024),)](
            src,
            dst,
            shape[1],
            shape[2],
            src.numel(),
            *ss,
            *ds,
            scale,
            1024,
            zero,
        )
    return dst


def check_out_autograd(op, *tensors):
    if torch.is_grad_enabled() and any(t.requires_grad for t in tensors):
        raise RuntimeError(f"{op}.out does not support automatic differentiation")


def bmm_out(A, B, out):
    logger.debug("GEMS_HYGON BMM_OUT")
    check_out_autograd("bmm", A, B, out)
    _validate_inputs(A, B)
    if out.dtype != A.dtype or out.device != A.device:
        raise RuntimeError("bmm output must have the input dtype and device")
    expected = (A.shape[0], A.shape[1], B.shape[2])
    if any(torch._C._overlaps(out, value) for value in (A, B)):
        temporary = torch.empty(expected, dtype=out.dtype, device=out.device)
        _dispatch_bmm(A, B, temporary)
        if tuple(out.shape) != expected:
            out.resize_(expected)
        return copy_tensor(temporary, out)
    if tuple(out.shape) != expected:
        out.resize_(expected)
    return _dispatch_bmm(A, B, out)
