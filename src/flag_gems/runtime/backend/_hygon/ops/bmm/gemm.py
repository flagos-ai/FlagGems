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

"""Generic and packed GEMM tuning families."""

import time
from functools import cached_property, lru_cache
from pathlib import Path

import torch
import triton
import triton.language as tl

from flag_gems import runtime
from flag_gems.flagtune.inference import cost_model
from flag_gems.runtime.flagtune import _flagtune_state_key
from flag_gems.utils import libentry, libtuner
from flag_gems.utils.libentry import (
    LibTuner,
    LibTunerRunMode,
    _infer_tensor_dtypes,
    _supports_flagtune_cost_model,
)

try:
    import triton.experimental.tle as tle_api
    import triton.experimental.tle.language as tle
except ImportError:
    tle_api = None
    tle = None

SUPPORTS_SHARED_B = tl.constexpr(
    hasattr(tle_api, "is_tle_supported")
    and tle_api.is_tle_supported(("gpu.alloc", "gpu.local_ptr"))
)


class SharedGemmTuner(LibTuner.get("flagtune")):
    """Keep timings and model winners per public op for a shared producer kernel."""

    @cached_property
    def cache_key(self):
        return f"{self._flagtune_op_name}_{self._flagtune_variant}_{super().cache_key}"


# A fixed launch must stay available on machines without a matching model.
# Cache the probe by the same device, operator, variant and dtype as LibTuner.
_model_ready = {}
_retry_after = {}
_tuned_launches = {}


def _benchmarking(tuner):
    return (
        tuner._run_mode is not LibTunerRunMode.NORMAL
        or getattr(tuner, "_benchmark_capture", None) is not None
    )


@lru_cache(maxsize=128)
def _tuning_settings(tuner, state):
    supports_model = _supports_flagtune_cost_model(tuner)
    return (
        runtime.resolve_tuning_mode(
            tuner._flagtune_op_name, supports_cost_model=supports_model
        ),
        runtime.resolve_cost_model_intent(supports_cost_model=supports_model),
    )


def requires_tuned_path(tuner):
    """Keep an explicitly requested or offline tuning run on its bound variant."""
    if _benchmarking(tuner):
        return True
    mode, intent = _tuning_settings(tuner, _flagtune_state_key())
    return (
        mode is runtime.TuningMode.EXPANDED
        or intent is runtime.CostModelIntent.REQUIRED
    )


def _model_probe_key(tuner, tensor_args):
    return tuner, tuple(
        (name, tensor.device, tensor.dtype) for name, tensor in tensor_args.items()
    )


def can_cache_tuned_launch(tuner, tensor_args, *, probe=None):
    if _benchmarking(tuner) or getattr(tuner, "shared_config_pre_hook", None):
        return False
    disabled = cost_model._COST_MODEL_DISABLED_OPS
    # Keep a failed identity on the tuner path so its retry can take effect.
    if not disabled or not _supports_flagtune_cost_model(tuner):
        return True
    if probe is None:
        probe = _model_probe_key(tuner, tensor_args)
    identity = _model_ready.get(probe)
    if identity is None:
        identity = cost_model.failure_key(tuner, tensor_args)
    return identity not in disabled


def use_tuned_path(tuner, *, state=None, probe=None, **tensor_args):
    if _benchmarking(tuner):
        return True
    mode, intent = _tuning_settings(
        tuner, _flagtune_state_key() if state is None else state
    )
    if mode is not runtime.TuningMode.COST_MODEL:
        return mode is runtime.TuningMode.EXPANDED
    if intent is runtime.CostModelIntent.REQUIRED:
        return True
    if probe is None:
        probe = _model_probe_key(tuner, tensor_args)
    identity = _model_ready.get(probe)
    if identity is not None:
        return not cost_model.is_auto_disabled(*identity)
    if time.monotonic() < _retry_after.get(probe, 0) or not cost_model.available()[0]:
        return False
    key = cost_model.identity_cache_key(tuner, tensor_args, runtime.device.vendor_name)
    try:
        with cost_model.cost_model_boundary("preload"):
            loaded = cost_model.load_model(
                tuner, key, tensor_args, _infer_tensor_dtypes
            )
    except cost_model.flagtune_error_types():
        _retry_after[probe] = time.monotonic() + cost_model._AUTO_RETRY_SECONDS
        return False
    if loaded is None:
        return False
    identity = loaded[0]
    _model_ready[probe] = (
        identity.platform_key,
        identity.op_id,
        identity.variant,
        identity.dtype_key,
    )
    _retry_after.pop(probe, None)
    return True


def launch_tuned_gemm(entry, grid, tensors, *scalars, **options):
    args = (*tensors.values(), *scalars)
    tuner = entry.fn
    specialize = entry._tensor_spec_fn
    if (
        specialize is None
        or not can_cache_tuned_launch(tuner, tensors)
        or any(type(tensor) is not torch.Tensor for tensor in tensors.values())
    ):
        entry.run(*args, grid=grid, warmup=False, **options)
        return
    signature = tuple(
        (tensor.device, tensor.dtype, specialize(tensor, align=True))
        for tensor in tensors.values()
    )
    key = (
        entry,
        _flagtune_state_key(),
        signature,
        tuple((type(value), value) for value in scalars),
        tuple(options.items()),
    )
    plan = _tuned_launches.get(key)
    if plan is not None:
        launch, constants = plan
        launch(*args, *constants)
        return
    binary, meta = entry.run(*args, grid=grid, warmup=False, **options)
    if tuner.best_config.pre_hook is None and can_cache_tuned_launch(tuner, tensors):
        names = entry.arg_names
        launch_grid = grid({**dict(zip(names, args)), **options, **meta})
        bound = {**meta, **options}
        constants = tuple(bound[name] for name in names[len(args) :])
        if len(_tuned_launches) >= 256:
            _tuned_launches.clear()
        _tuned_launches[key] = (binary[(launch_grid + (1, 1))[:3]], constants)


@triton.jit
def baddbmm_kernel(
    A,
    B,
    Bias,
    Out,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    AB: tl.constexpr,
    AM: tl.constexpr,
    AK: tl.constexpr,
    BB: tl.constexpr,
    BK: tl.constexpr,
    BN: tl.constexpr,
    CB: tl.constexpr,
    CM: tl.constexpr,
    CN: tl.constexpr,
    OB: tl.constexpr,
    OM: tl.constexpr,
    ON: tl.constexpr,
    ALPHA: tl.constexpr,
    BETA: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    STAGE_SHARED: tl.constexpr = False,
    UNROLL: tl.constexpr = 1,
    BATCH: tl.constexpr = 1,
):
    pid, batch = tl.program_id(0), tl.program_id(1)
    # Widen the batch offset before multiplying by a potentially large stride.
    # Keep the existing 32-bit arithmetic when every batch offset fits.
    if (
        (BATCH - 1) * AB >= 2**31
        or (BATCH - 1) * BB >= 2**31
        or (BATCH - 1) * CB >= 2**31
        or (BATCH - 1) * OB >= 2**31
    ):
        batch = batch.to(tl.int64)
    gm, gn = tl.cdiv(M, BLOCK_M), tl.cdiv(N, BLOCK_N)
    group = pid // (GROUP_M * gn)
    size = tl.minimum(gm - group * GROUP_M, GROUP_M)
    pm = group * GROUP_M + pid % (GROUP_M * gn) % size
    pn = pid % (GROUP_M * gn) // size
    rm = pm * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pn * BLOCK_N + tl.arange(0, BLOCK_N)
    rows = tl.max_contiguous(tl.multiple_of(rm, BLOCK_M), BLOCK_M)
    cols = tl.max_contiguous(tl.multiple_of(rn, BLOCK_N), BLOCK_N)
    rk = tl.arange(0, BLOCK_K)
    ap = A + batch * AB + rows[:, None] * AM + rk[None, :] * AK
    bp = B + batch * BB + rk[:, None] * BK + cols[None, :] * BN
    use_shared_b: tl.constexpr = STAGE_SHARED and SUPPORTS_SHARED_B
    if use_shared_b:
        shared_b = tle.gpu.alloc(
            (BLOCK_K, BLOCK_N), B.dtype.element_ty, scope=tle.gpu.smem
        )
        local_b = tle.gpu.local_ptr(shared_b)
    acc = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
    for ki in tl.range(tl.cdiv(K, BLOCK_K), loop_unroll_factor=UNROLL):
        am = ((M % BLOCK_M == 0) | (rm < M))[:, None]
        bn = ((N % BLOCK_N == 0) | (rn < N))[None, :]
        km = (K % BLOCK_K == 0) | (rk + ki * BLOCK_K < K)
        a = tl.load(ap, am & km[None, :], 0)
        b = tl.load(bp, bn & km[:, None], 0)
        if use_shared_b:
            tl.store(local_b, b)
            b = tl.load(local_b)
        acc = tl.dot(a, b, acc, input_precision="ieee", out_dtype=tl.float32)
        ap += BLOCK_K * AK
        bp += BLOCK_K * BK
    mask = (rm[:, None] < M) & (rn[None, :] < N)
    acc *= ALPHA
    if BETA != 0:
        acc += BETA * tl.load(
            Bias + batch * CB + rm[:, None] * CM + rn[None, :] * CN, mask, 0
        ).to(tl.float32)
    tl.store(Out + batch * OB + rm[:, None] * OM + rn[None, :] * ON, acc, mask)


def gemm_expand_path(op):
    return str(Path(__file__).resolve().parents[2] / f"{op}_hygon_expand.yaml")


def make_compact_gemm_tuner(op):
    tensor_names = ("A", "B", "Out") if op == "bmm" else ("A", "B", "Bias", "Out")
    return libentry()(
        libtuner(
            configs=[
                triton.Config(
                    {"BLOCK_M": 32, "BLOCK_N": 64, "BLOCK_K": 128, "GROUP_M": 1},
                    num_warps=2,
                    num_stages=2,
                )
            ],
            key=["BATCH", "M", "N", "K", "BK", "BN"],
            policy=SharedGemmTuner,
            flagtune_op_name=op,
            flagtune_op_id=f"flaggems/{op}",
            flagtune_variant="hygon_compact",
            flagtune_dtype_resolver=lambda args: tuple(
                args[k].dtype for k in tensor_names
            ),
            flagtune_expand_op_name="compact_gemm_hygon",
            flagtune_yaml_path=gemm_expand_path(op),
            strategy="default",
            warmup=2,
            rep=8,
            use_cuda_graph=True,
            disable_aabs=True,
        )(baddbmm_kernel)
    )


def launch_compact_gemm(a, b, out, bias=None, *, tuner=None):
    # The two-warp configuration is intended for compact FP16/BF16
    # matrices with enough output tiles to occupy the device.
    if a.dtype not in (torch.float16, torch.bfloat16):
        return False
    m, k = a.shape[-2:]
    n = b.shape[-1]
    batch = a.shape[0] if a.ndim == 3 else 1
    if (
        not (256 <= m <= 1024 and 128 <= n <= 1024 and 128 <= k <= 4096)
        or m % 32
        or n % 64
        or k % 128
    ):
        return False
    tiles = batch * (m // 32) * (n // 64)
    if not 64 <= tiles <= 512 or not a.is_contiguous() or not out.is_contiguous():
        return False
    a_strides = a.stride()
    b_strides = b.stride()
    out_strides = out.stride()
    column_major = b_strides[-2:] == (1, k)
    if not (
        b.is_contiguous() or (column_major and (b.ndim == 2 or b_strides[0] == k * n))
    ):
        return False
    if bias is None and (not column_major or tiles >= 256):
        return False
    if bias is not None and (bias.shape != out.shape or not bias.is_contiguous()):
        return False
    c_strides = out_strides if bias is None else bias.stride()
    if a.ndim == 2:
        a_strides = (0, *a_strides)
        b_strides = (0, *b_strides)
        out_strides = (0, *out_strides)
        c_strides = (0, *c_strides)
    bm = 64 if column_major and tiles >= 256 else 32
    bk = 64 if not column_major and tiles >= 256 else 128
    args = (
        a,
        b,
        out if bias is None else bias,
        out,
        m,
        n,
        k,
        *a_strides,
        *b_strides,
        *c_strides,
        *out_strides,
        1,
        int(bias is not None),
    )
    if tuner is not None and use_tuned_path(
        tuner.fn, A=a, B=b, Bias=out if bias is None else bias, Out=out
    ):
        grid = lambda cfg: (
            triton.cdiv(m, cfg["BLOCK_M"]) * triton.cdiv(n, cfg["BLOCK_N"]),
            batch,
        )
        tensors = dict(A=a, B=b, Bias=args[2], Out=out)
        launch_tuned_gemm(
            tuner, grid, tensors, *args[4:], BATCH=batch, matrix_instr_nonkdim=16
        )
        return True
    grid = (triton.cdiv(m, bm) * (n // 64), batch)
    baddbmm_kernel[grid](
        *args,
        bm,
        64,
        bk,
        1,
        BATCH=batch,
        num_warps=4 if bm == 64 else 2,
        num_stages=2,
        matrix_instr_nonkdim=16,
    )
    return True
