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

import importlib
import itertools
import random
import re
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pytest
import torch

import flag_gems

from .conftest import QUICK_MODE, TO_CPU
from .kernelgen_test_utils import fp8_is_supported as _fp8_compiles_on_device


def _is_npu_device(device):
    return device is not None and torch.device(device).type == "npu"


def randn(*size, dtype=None, device=None, requires_grad=False, **kwargs):
    """torch.randn wrapper with a CPU fallback for complex tensors on NPU.

    aclnnInplaceNormal does not support complex dtypes on Ascend NPU, so
    complex random tensors are generated on CPU and moved to the target device.
    """
    if dtype is not None and dtype.is_complex and _is_npu_device(device):
        out = torch.randn(*size, dtype=dtype, device="cpu", **kwargs).to(device)
        if requires_grad:
            out.requires_grad_(True)
        return out
    return torch.randn(
        *size,
        dtype=dtype,
        device=device,
        requires_grad=requires_grad,
        **kwargs,
    )


def randn_like(input, **kwargs):
    """torch.randn_like wrapper with a CPU fallback for complex tensors on NPU."""
    dtype = kwargs.get("dtype") or input.dtype
    if dtype.is_complex and input.device.type == "npu":
        requires_grad = kwargs.pop("requires_grad", False)
        out = torch.randn_like(input.cpu(), **kwargs).to(input.device)
        if requires_grad:
            out.requires_grad_(True)
        return out
    return torch.randn_like(input, **kwargs)


fp64_is_supported = flag_gems.runtime.device.support_fp64
bf16_is_supported = flag_gems.runtime.device.support_bf16
int64_is_supported = flag_gems.runtime.device.support_int64
fp8_is_supported = flag_gems.runtime.device.support_fp8
complex_is_supported = flag_gems.runtime.device.support_complex


def require_fp64_storage():
    # Some XPU runtimes narrow doubles on transfer, before any comparison.
    # Probe the actual round trip so a capable runtime still runs the test.
    if flag_gems.vendor_name == "mthreads":
        pytest.skip("MThreads does not implement FP64 storage arithmetic")
    if flag_gems.vendor_name == "kunlunxin" and not fp64_is_supported:
        probe = torch.tensor([16777216, 16777217], dtype=torch.float64)
        restored = probe.to(flag_gems.device).cpu()
        if restored.dtype == torch.float32 or restored[0] == restored[1]:
            pytest.skip("XPU cannot preserve adjacent FP64 values on transfer")


# The vendor flag says fp8 is advertised, not that the device can compile the
# kernel: Triton's CUDA backend only lowers fp8e4nv pointers on sm89+, so the
# shared KernelGen helper adds that arch check on NVIDIA and trusts the vendor
# flag elsewhere. ``fp8_is_supported`` above stays the plain vendor bool that
# other test files read directly.
FP8_DTYPES = (
    [torch.float8_e4m3fn, torch.float8_e5m2] if _fp8_compiles_on_device() else []
)

_SKIP_FP64 = pytest.mark.skipif(
    not fp64_is_supported, reason="FP64 is not supported on this backend"
)
_SKIP_COMPLEX = pytest.mark.skipif(
    not complex_is_supported, reason="Complex tensors are not supported on this backend"
)
_SKIP_CUDA_PROFILER_ON_NPU = pytest.mark.skipif(
    flag_gems.vendor_name in ("ascend", "tsingmicro"),
    reason="CUDA profiler cannot measure NPU kernel launches",
)


def TestForwardOnly():
    return flag_gems.vendor_name in []


def SkipVersion(module_name, skip_pattern):
    cmp = skip_pattern[0]
    assert cmp in ("=", "<", ">"), f"Invalid comparison operator: {cmp}"
    try:
        M, N = skip_pattern[1:].split(".")
        M, N = int(M), int(N)
    except Exception:
        raise ValueError("Cannot parse version number from skip_pattern.")

    try:
        module = importlib.import_module(module_name)
        version = module.__version__
        major, minor = map(int, version.split(".")[:2])
    except Exception:
        raise ImportError(f"Cannot determine version of module: {module_name}")

    if cmp == "=":
        return major == M and minor == N
    elif cmp == "<":
        return (major, minor) < (M, N)
    else:
        return (major, minor) > (M, N)


INT16_MIN = torch.iinfo(torch.int16).min
INT16_MAX = torch.iinfo(torch.int16).max
INT32_MIN = torch.iinfo(torch.int32).min
INT32_MAX = torch.iinfo(torch.int32).max

sizes_one = [1]
sizes_pow_2 = [2**d for d in range(4, 11, 2)]
sizes_noalign = [d + 17 for d in sizes_pow_2]
sizes_1d = sizes_one + sizes_pow_2 + sizes_noalign
sizes_2d_nc = [1] if QUICK_MODE else [1, 16, 64, 1000]
sizes_2d_nr = [1] if QUICK_MODE else [1, 5, 1024]

UT_SHAPES_1D = list((n,) for n in sizes_1d)
UT_SHAPES_2D = list(itertools.product(sizes_2d_nr, sizes_2d_nc))
_UNSAFE_MASKED_INDEX_PUT_SHAPES = [
    ((16,), (16,), (16,), (16,)),
    ((64,), (64,), (64,), (64,)),
    ((8, 32), (8, 32), (8, 32), (8, 32)),
    ((2, 16, 64), (2, 16, 64), (2, 16, 64), (2, 16, 64)),
]
POINTWISE_SHAPES = (
    [(2, 19, 7)]
    if QUICK_MODE
    else [(), (1,), (1024, 1024), (20, 320, 15), (16, 128, 64, 60), (16, 7, 57, 32, 29)]
)
SPECIAL_SHAPES = (
    [(2, 19, 7)]
    if QUICK_MODE
    else [(1,), (1024, 1024), (20, 320, 15), (16, 128, 64, 1280), (16, 7, 57, 32, 29)]
)

# Shapes that ``x.repeat(2, *[1] * (x.ndim - 1))[::2]`` can actually make
# non-contiguous: a 0-dim tensor has no stride to perturb, and doubling then
# striding a dim of size 1 collapses back to stride 1. Quick mode shrinks
# POINTWISE_SHAPES to a single already-suitable entry, so the filtered list
# stays non-empty there instead of skipping the whole test function.
POINTWISE_NONCONTIG_SHAPES = [
    s for s in POINTWISE_SHAPES if s and all(d != 1 for d in s)
] or [(2, 19, 7)]

FP8_QUANT_SHAPES = {
    "DTYPES": [torch.bfloat16],
    "NUM_TOKENS": [7] if QUICK_MODE else [7, 83, 2048],
    "D": [512] if QUICK_MODE else [512, 4096, 5120, 13824],
    "GROUP_SIZE": [512] if QUICK_MODE else [64, 128, 256, 512],
    "SEEDS": [0],
}
FUSED_INV_ROPE_FP8_QUANT_SHAPES = {
    "NUM_TOKENS": [7] if QUICK_MODE else [1, 7, 32, 128],
    "NUM_HEADS_AND_GROUPS": ([(64, 8)] if QUICK_MODE else [(32, 4), (64, 8), (128, 8)]),
    "OUTPUT_LAYOUT_NUM_TOKENS": [7] if QUICK_MODE else [1, 7, 32, 128],
    "OUTPUT_LAYOUT_NUM_HEADS_AND_GROUPS": (
        [(64, 8)] if QUICK_MODE else [(64, 8), (128, 8)]
    ),
    "PER_GROUP_CONTIGUITY_NUM_TOKENS": [7] if QUICK_MODE else [1, 7, 32, 128],
    "REAL_ROPE_NUM_TOKENS": [32] if QUICK_MODE else [1, 32, 256],
    "TMA_ALIGNED_SCALES": [False, True],
    "SEEDS": [0, 42],
}
DISTRIBUTION_SHAPES = [(20, 320, 15)]
REDUCTION_SHAPES = [(2, 32)] if QUICK_MODE else [(1, 2), (4096, 256), (200, 40999, 3)]
REDUCTION_SMALL_SHAPES = (
    [(1, 32)] if QUICK_MODE else [(1, 2), (4096, 256), (200, 2560, 3)]
)
SVD_FAST_SHAPES = [(2, 2), (8, 2), (2, 8), (16, 8), (8, 16), (64, 32), (32, 64)]
SVD_RANK1_SHAPES = [(8, 1), (1, 8), (2, 17, 1), (2, 1, 17), (1025, 1), (1, 1025)]
SVD_FALLBACK_SHAPES = [(5, 3), (3, 5), (2, 4, 4)]
SVD_GRAM_ILL_CONDITIONED_SHAPES = [(17, 17), (16, 16, 16)]
SVD_TINY_RANK_DEGENERATE_CASES = [
    "zero_2x2",
    "repeated_2x2",
    "zero_column_8x2",
    "zero_row_2x8",
]
SEGMENT_REDUCE_LENGTH_CASES = (
    ((5,), 0, [2, 0, 3]),
    ((2, 3), 1, [[1, 1, 1], [1, 1, 1]]),
    ((2, 3, 4), 1, [[1, 2], [2, 1]]),
    ((2, 3, 5), 2, [[[2, 3], [1, 4], [3, 2]], [[5, 0], [2, 3], [4, 1]]]),
)
SEGMENT_REDUCE_OFFSET_CASES = (
    ((5,), 0, [0, 2, 5]),
    ((2, 3, 4), 1, [[0, 1, 3], [0, 2, 3]]),
)
SEGMENT_REDUCE_LENGTH_OUT_CASE = SEGMENT_REDUCE_LENGTH_CASES[2]
SEGMENT_REDUCE_OFFSET_OUT_CASE = SEGMENT_REDUCE_OFFSET_CASES[1]
STACK_SHAPES = [
    [(16,), (16,)],
    [(16, 256), (16, 256)],
    [(20, 320, 15), (20, 320, 15), (20, 320, 15)],
]
# pdist CUDA kernel only supports float32; Half/BFloat16 raise RuntimeError
PDIST_SHAPES = [
    (4, 8),
    (8, 16),
    (16, 32),
    (32, 64),
    (64, 128),
    (128, 256),
]
CONTIGUOUS_SHAPE_STRIDES_1D = [
    ((1,), (1,)),
    ((1024,), (1,)),
    ((1000000,), (1,)),
]
DILATED_SHAPE_STRIDES_1D = [
    ((1,), (2,)),
    ((1024,), (2,)),
    ((1000000,), (2,)),
]
CONTIGUOUS_SHAPE_STRIDES_2D = [
    ((1, 1024), (1024, 1)),
    ((10000, 128), (128, 1)),
]
TRANSPOSED_SHAPE_STRIDES_2D = [
    ((1024, 1), (1, 1024)),
    ((128, 10000), (1, 128)),
]
CONTIGUOUS_SHAPE_STRIDES_3D = [
    ((20, 320, 15), (4800, 15, 1)),
    ((200, 40999, 3), (122997, 3, 1)),
]
TRANSPOSED_SHAPE_STRIDES_3D = [
    ((320, 20, 15), (15, 4800, 1)),
    ((3, 40999, 200), (1, 3, 122997)),
]
SHAPE_STRIDES = (
    CONTIGUOUS_SHAPE_STRIDES_1D
    + DILATED_SHAPE_STRIDES_1D
    + CONTIGUOUS_SHAPE_STRIDES_2D
    + TRANSPOSED_SHAPE_STRIDES_2D
    + CONTIGUOUS_SHAPE_STRIDES_3D
    + TRANSPOSED_SHAPE_STRIDES_3D
)

IRREGULAR_SHAPE_STRIDES = [((10, 10, 10, 10, 10), (1, 10000, 23, 399, 1024))]

UPSAMPLE_SHAPES = [
    (32, 16, 128, 128),
    (15, 37, 256, 256),
    (3, 5, 127, 127),
    (128, 192, 42, 51),
    (3, 7, 1023, 1025),
]

# 1D upsample uses (N, C, W) shapes derived from the 2D cases above.
UPSAMPLE_SHAPES_1D = [s[:3] for s in UPSAMPLE_SHAPES]

UPSAMPLE_SHAPES_3D = [
    (4, 8, 32, 32, 32),
    (3, 5, 17, 19, 23),
    (2, 16, 8, 64, 64),
    (12, 24, 16, 16, 16),
    (1, 2, 63, 65, 67),
]

SWIGLU_SPECIAL_SHAPES = (
    [(2, 19, 8)]
    if QUICK_MODE
    else [
        (2,),
        (64,),
        (32, 64),
        (256, 512),
        (1, 128),
        (8, 16, 32),
        (16, 32, 64),
        (20, 320, 16),
        (4, 8, 16, 32),
        (8, 16, 32, 64),
        (10,),
        (20, 30),
    ]
)

KRON_SHAPES = [
    [(), (2, 3)],
    [(2, 3), ()],
    [(0, 3), (2, 3)],
    # [(2, 3), (0,)],  # commented out to reduce CI timeout
    # [(0,), (0,)],  # commented out to reduce CI timeout
    [(), ()],
    [(1,), (2,)],
    # [(2,), (3,)],  # commented out to reduce CI timeout
    [(2, 2), (3, 3)],
    [(1, 2, 3), (2, 3, 4)],
    [(1,), (2, 2)],
    # [(1, 2), (3, 4, 5)],  # commented out to reduce CI timeout
    [(2,), (3, 4, 5, 6)],
    # [(2, 3, 4), (1,)],  # commented out to reduce CI timeout
    [(5, 5), (4, 4)],
    [(3, 3, 3), (2, 2, 2)],
    [(4, 4, 4, 4), (2, 2, 2, 2)],
    [(2, 3, 4), (3, 4, 5)],
    # [(1, 3, 5), (2, 4, 6)],  # commented out to reduce CI timeout
    # [(2, 4, 6, 8), (1, 3, 5, 7)],  # commented out to reduce CI timeout
    # [(1, 3), (1, 4)],  # commented out to reduce CI timeout
    # [(1, 1, 3), (1, 1, 2)],  # commented out to reduce CI timeout
    # [(2, 1, 4), (3, 1, 5)],  # commented out to reduce CI timeout
    # [(2, 2, 2, 2, 2), (1, 1, 1, 1, 1)],  # commented out to reduce CI timeout
    [(1, 2, 3, 4, 5), (2, 3, 4, 5, 6)],
    # [(1,), (1,)],  # commented out to reduce CI timeout
    # [(10,), (10,)],  # commented out to reduce CI timeout
    # [(2, 3), (3, 2)],  # commented out to reduce CI timeout
    [(3, 3), (3, 3)],
    # [(1, 1, 1), (2, 2, 2)],  # commented out to reduce CI timeout
]
# Add some test cases with zeor-dimensional tensor and zero-sized tensors.
PRIMARY_FLOAT_DTYPES = [torch.float16, torch.float32]
FLOAT_DTYPES = (
    ([torch.bfloat16] if bf16_is_supported else [torch.float32])
    if QUICK_MODE
    else (
        PRIMARY_FLOAT_DTYPES + [torch.bfloat16]
        if bf16_is_supported
        else PRIMARY_FLOAT_DTYPES
    )
)

ALL_FLOAT_DTYPES = FLOAT_DTYPES + [torch.float64] if fp64_is_supported else FLOAT_DTYPES
INT_DTYPES = [torch.int32] if QUICK_MODE else [torch.int16, torch.int32]
ALL_INT_DTYPES = INT_DTYPES + [torch.int64] if int64_is_supported else INT_DTYPES
# Sub-32-bit integer dtypes. ATen implements the math/bitwise pointwise ops for
# these on CPU and CUDA, so operators that accept integer inputs must cover them
# explicitly; the 16/32/64-bit list above misses both.
SMALL_INT_DTYPES = [torch.int8, torch.uint8]
BOOL_TYPES = [torch.bool]
COMPLEX_DTYPES = (
    ([torch.complex64] if QUICK_MODE else [torch.complex32, torch.complex64])
    if complex_is_supported
    else []
)

# Low-precision dtypes: int8/uint8 are always available; float8 only where the
# device exposes it (see FP8_DTYPES at the top of this module, arch-gated via
# kernelgen_test_utils.fp8_is_supported).
BYTE_DTYPES = [torch.int8, torch.uint8]

SCALARS = [0.001, -0.999, 100.001, -111.999]
STACK_DIM_LIST = [-1, 0] if QUICK_MODE else [-2, -1, 0, 1]

ARANGE_START = [0] if TO_CPU else [0, 1, 3]

GLU_SHAPES = (
    [(2, 19, 8)]
    if QUICK_MODE
    else [(2,), (128, 256), (20, 32, 16), (16, 128, 64, 60), (16, 7, 57, 32, 30)]
)


def random_indices(high, shape):
    """Sample int64 indices in [0, high) on the test device."""
    # Native EVAS randint can return the exclusive upper bound.
    if flag_gems.vendor_name == "evas":
        indices = randint_in_range(shape, torch.long, low=0, high=high)
        return indices.to(flag_gems.device)
    return torch.randint(0, high, shape, device=flag_gems.device)


def randint_in_range(shape, dtype, low=-0x7FFF, high=0x7FFF):
    """Build an integer tensor on CPU, clamped to the dtype's own value range.

    torch.randint rejects bounds outside the target dtype, so the default
    signed 16-bit window has to shrink for uint8, whose range starts at 0.
    """
    if dtype is torch.uint8:
        low, high = max(low, 0), min(high, 0xFF)
    elif dtype is torch.int8:
        low, high = max(low, -0x80), min(high, 0x7F)
    return torch.randint(low, high, shape, dtype=dtype, device="cpu")


# The five standard value ranges for accuracy sweeps. Two-element tuples are
# inclusive/exclusive like torch.randint; the "dtype_max"/"dtype_min" strings
# split the dtype's range at zero so signed and unsigned types both stay valid.
VALUE_RANGES = [
    (-1, 1),
    (0, 1),
    (-1, 0),
    ("dtype_max",),  # [0, dtype_max]
    ("dtype_min",),  # [dtype_min, 0)
]


def make_range_input(shape, dtype, value_range):
    """Build an input on the active device inside the requested value range.

    Supports the five VALUE_RANGES entries for float, int and fp8 dtypes.
    Float values are drawn in float64 and biased away from the exact range
    endpoints so fp16 does not overflow to inf; fp8 values are drawn in fp32
    the same way and encoded afterwards. Integer ranges are clamped to the
    dtype's own bounds, so ("dtype_max",) covers [0, dtype_max] for both
    signed and unsigned types.
    """
    if dtype in BOOL_TYPES:
        return torch.randint(0, 2, shape, dtype=dtype, device="cpu").to(
            flag_gems.device
        )

    if dtype.is_floating_point:
        info = torch.finfo(dtype)
        lo, hi = info.min, info.max
    else:
        info = torch.iinfo(dtype)
        lo, hi = int(info.min), int(info.max)

    if len(value_range) == 2:
        low, high = value_range
        low, high = max(low, lo), min(high, hi)
    elif value_range[0] == "dtype_max":
        low, high = max(0, lo), hi
    else:  # "dtype_min": [dtype_min, 0)
        low, high = lo, max(0, lo) + 1

    if low >= high:
        high = low + 1

    if dtype.is_floating_point:
        span = torch.empty(shape, dtype=torch.float64, device="cpu").uniform_()
        vals = (low + span * (high - low)).to(dtype)
        return vals.to(flag_gems.device)
    return torch.randint(low, high, shape, dtype=dtype, device="cpu").to(
        flag_gems.device
    )


def promoted_float_dtype(dtype, op):
    """Return the dtype ATen produces for a float-valued op applied to `dtype`.

    Integer inputs are promoted to the default float dtype; float inputs keep
    their own dtype. Querying the real op rather than hard-coding float32 keeps
    the expectation correct when the process default dtype is not float32.
    """
    if dtype.is_floating_point or dtype.is_complex:
        return dtype
    probe = torch.zeros(1, dtype=dtype)
    op_name = {
        "acosh": torch.acosh,
        "asin": torch.asin,
        "atanh": torch.atanh,
        "atan2": lambda t: torch.atan2(t, t),
        "arctan2": lambda t: torch.arctan2(t, t),
    }[op]
    return op_name(probe).dtype


def make_reduction_input(shape, dtype):
    """Build a reduction input on the active device for float, int or bool dtype.

    GPU random init has no integer or bool implementation, so those are built on
    CPU and moved over; the values are dense enough that a reduction over any
    dimension still sees several distinct inputs.
    """
    if dtype in BOOL_TYPES:
        return torch.randint(0, 2, shape, dtype=torch.bool, device="cpu").to(
            flag_gems.device
        )
    if dtype.is_complex:
        return torch.randn(shape, dtype=dtype, device=flag_gems.device)
    if dtype.is_floating_point:
        return torch.randn(shape, dtype=dtype, device=flag_gems.device)
    return randint_in_range(shape, dtype).to(flag_gems.device)


def to_reference(inp, upcast=False):
    if inp is None:
        return None
    ref_inp = inp
    # torch_txda cannot convert Byte (uint8) to float, which breaks both the
    # device reference and torch.isclose on uint8; compare those on CPU.
    if flag_gems.vendor_name == "tsingmicro" and inp.dtype == torch.uint8:
        ref_inp = ref_inp.to("cpu")
    if TO_CPU:
        ref_inp = ref_inp.to("cpu")
    if upcast:
        # When reference runs on CPU (TO_CPU=True), always upcast to float64/complex128
        # since CPU always supports fp64. This ensures the reference has high precision
        # for validating GPU float32 results, regardless of GPU fp64 support.
        can_use_fp64 = fp64_is_supported or TO_CPU
        if ref_inp.is_complex():
            ref_inp = ref_inp.to(torch.complex128 if can_use_fp64 else torch.complex64)
        else:
            ref_inp = ref_inp.to(torch.float64 if can_use_fp64 else torch.float32)
    return ref_inp


def ref_div_rounding(a, b, rounding_mode):
    # MUSA fp32 division is not correctly rounded, and the device aten uses the
    # same imprecise division; compute floor/trunc references on CPU so both
    # lanes compare against PyTorch's exact CPU semantics.
    if flag_gems.vendor_name == "mthreads" and rounding_mode in ("floor", "trunc"):
        orig_dtype = torch.result_type(a, b)
        if orig_dtype in (torch.float16, torch.bfloat16):
            wide = torch.float64 if fp64_is_supported else torch.float32
            a = a.to(wide) if isinstance(a, torch.Tensor) else a
            b = b.to(wide) if isinstance(b, torch.Tensor) else b
        a_cpu = a.cpu() if isinstance(a, torch.Tensor) else a
        b_cpu = b.cpu() if isinstance(b, torch.Tensor) else b
        ref = torch.div(a_cpu, b_cpu, rounding_mode=rounding_mode)
        if orig_dtype in (torch.float16, torch.bfloat16):
            ref = ref.to(orig_dtype)
        if not TO_CPU:
            dev = None
            for x in (a, b):
                if isinstance(x, torch.Tensor) and x.device.type != "cpu":
                    dev = x.device
                    break
            if dev is not None and isinstance(ref, torch.Tensor):
                ref = ref.to(dev)
        return ref
    # Kunlunxin eager does not implement div with a rounding_mode, or computes
    # it with fp32 opmath that differs from CPU half-precision semantics, so
    # compute the reference on CPU there. Other backends keep the on-device
    # reference (their eager implementation matches it).
    if flag_gems.vendor_name != "kunlunxin":
        # floor/trunc at low precision: the reference must be computed on a
        # wider type. Dividing in float16 rounds the quotient before the
        # rounding mode is applied, which moves results across integer
        # boundaries (the kernel follows the exact quotient, matching CUDA aten
        # and an fp64 reference). fp32/fp64 inputs are unaffected by this
        # upcast, so they keep the plain path.
        if rounding_mode in ("floor", "trunc"):
            orig_dtype = torch.result_type(a, b)
            if orig_dtype in (torch.float16, torch.bfloat16):
                wide = torch.float64 if fp64_is_supported else torch.float32
                a_wide = a.to(wide) if isinstance(a, torch.Tensor) else a
                b_wide = b.to(wide) if isinstance(b, torch.Tensor) else b
                return torch.div(a_wide, b_wide, rounding_mode=rounding_mode).to(
                    orig_dtype
                )
        return torch.div(a, b, rounding_mode=rounding_mode)
    a_cpu = a.cpu() if isinstance(a, torch.Tensor) else a
    b_cpu = b.cpu() if isinstance(b, torch.Tensor) else b
    ref = torch.div(a_cpu, b_cpu, rounding_mode=rounding_mode)
    if not TO_CPU:
        dev = None
        for x in (a, b):
            if isinstance(x, torch.Tensor) and x.device.type != "cpu":
                dev = x.device
                break
        if dev is not None and isinstance(ref, torch.Tensor):
            ref = ref.to(dev)
    return ref


def _reference_fmod_scalar_dtype(a, dtype):
    # MUSA 2.9.1 and later use FP32 scalar opmath; the older singleton path
    # also uses FP32. Other backends use the result/storage scalar type.
    if flag_gems.vendor_name == "mthreads" and dtype in (
        torch.float16,
        torch.bfloat16,
    ):
        import torch_musa

        release = re.match(r"(\d+)\.(\d+)\.(\d+)", torch_musa.__version__)
        if a.numel() == 1 or (
            release and tuple(map(int, release.groups())) >= (2, 9, 1)
        ):
            return torch.float32
    return dtype


def ref_fmod(a, b, *, scalar_dtype=None):
    # Kunlunxin eager fmod is not exact on lanes whose quotient is within one
    # ulp of an integer: it returns ~0 there instead of the correct remainder
    # (~|y|), so the reference is computed in float64 on CPU there. The kernel
    # follows the exact remainder, which is what this reference produces.
    # Other backends keep the on-device reference (their eager implementation
    # matches it).
    #
    # In quick-cpu mode the float reference is also computed in float64: the
    # vectorized ATen CPU bf16 fmod_ path (n >= 32) returns NaN for pairs whose
    # quotient overflows fp32, where the non-vectorized path, the fp64 path and
    # the FlagGems kernel all return the correct signed remainder (fmod is an
    # exact operation, so fp32, fp64 and the device results agree).
    cpu_ref = (
        TO_CPU and isinstance(a, torch.Tensor) and a.dtype.is_floating_point
    ) or flag_gems.vendor_name == "kunlunxin"
    if (
        (cpu_ref or scalar_dtype is not None)
        and isinstance(a, torch.Tensor)
        and not isinstance(b, torch.Tensor)
    ):
        dtype = _reference_fmod_scalar_dtype(a, scalar_dtype or a.dtype)
        if dtype.is_floating_point:
            # A Python scalar participates in ATen promotion *before* opmath.
            # Preserve that rounding (e.g. -0.999 -> -1 in BF16) even if the
            # mathematical reference is evaluated in FP64 to avoid overflow.
            b = torch.tensor(b, dtype=dtype, device="cpu").item()
    if TO_CPU and isinstance(a, torch.Tensor) and a.dtype.is_floating_point:
        a_cpu = a.cpu().to(torch.float64)
        b_cpu = b.cpu().to(torch.float64) if isinstance(b, torch.Tensor) else b
        return torch.fmod(a_cpu, b_cpu)
    if flag_gems.vendor_name != "kunlunxin":
        return torch.fmod(a, b)
    a_cpu = a.cpu().to(torch.float64) if isinstance(a, torch.Tensor) else a
    b_cpu = b.cpu().to(torch.float64) if isinstance(b, torch.Tensor) else b
    ref = torch.fmod(a_cpu, b_cpu)
    if not TO_CPU:
        # assert_close casts the reference to the result dtype anyway; casting
        # here lets the reference travel back to a device without fp64 support.
        ref = ref.to(a.dtype).to(a.device)
    return ref


def _max_nan_reference_leaf(inp):
    """Leaf for the NaN-propagating max/max_dim reference.

    Kunlunxin: the native device max/max_dim drops NaN and the backend advertises
    no fp64, so the reference runs on CPU in float64 (``to_reference(...,
    upcast=True)`` would only reach float32 there). Other backends keep the
    shared ``to_reference(..., upcast=True)`` path.
    """
    if flag_gems.vendor_name == "kunlunxin":
        return inp.detach().to("cpu", torch.float64).requires_grad_(True)
    return to_reference(inp, True).requires_grad_(True)


def ref_max_nan(inp):
    """Reference full-reduction max for an input that may contain NaN.

    Kunlunxin's native device max drops NaN while the FlagGems reduction follows
    the NaN-propagating contract; there the reference is computed on CPU in
    float64 and returned in the input dtype/device (or CPU under ``--ref cpu``).
    Other backends keep the shared ``to_reference`` path.
    """
    if flag_gems.vendor_name != "kunlunxin":
        return torch.max(to_reference(inp))
    ref = torch.max(inp.detach().to("cpu", torch.float64))
    return ref.to(inp.dtype).to("cpu" if TO_CPU else inp.device)


def ref_max_dim_nan(inp, dim, keepdim=False):
    """Reference ``(values, indices)`` of ``torch.max(inp, dim, keepdim)``.

    Uses the same vendor-aware reference leaf as :func:`ref_max_nan`; values and
    indices are on the leaf's dtype/device (CPU float64 on kunlunxin).
    """
    leaf = _max_nan_reference_leaf(inp)
    return torch.max(leaf, dim=dim, keepdim=keepdim)


def ref_max_backward_nan(grad_output, inp, dim=None, keepdim=False):
    """Reference gradient of ``torch.max`` for a NaN-containing input.

    Kunlunxin: computed on CPU in float64 because the backend advertises no
    fp64, so ``to_reference(..., upcast=True)`` would only reach float32 there.
    Other backends use the shared ``to_reference(..., upcast=True)`` path.
    """
    leaf = _max_nan_reference_leaf(inp)
    if flag_gems.vendor_name == "kunlunxin":
        grad_ref = grad_output.detach().to("cpu", torch.float64)
    else:
        grad_ref = to_reference(grad_output, True)
    if dim is None:
        ref_out = torch.max(leaf)
    else:
        ref_out = torch.max(leaf, dim=dim, keepdim=keepdim).values
    return torch.autograd.grad(ref_out, leaf, grad_ref)[0]


def ref_thnn_fused_lstm_cell(input_gates, hidden_gates, cx, input_bias, hidden_bias):
    """Reference ``(hy, cy)`` for the fused LSTM-cell forward.

    Kunlunxin: the native fused LSTM-cell forward is not a usable oracle on
    this backend.  It has no CPU kernel (so the shared test is skipped under
    ``--ref cpu``), and on device the fp16/bf16 forward with bias is
    non-deterministic for identical inputs and deviates from the float64
    formula by up to 0.9 (hy) / 1.4 (cy); without bias it is farther from the
    formula than the kernel.  The kernel agrees with the float64 formula to
    the dtype's rounding (fp32 1e-7, fp16 1.9e-4, bf16 1.9e-3), so here the
    reference is that float64 formula, computed from float64 copies of the
    ``to_reference(..., upcast=True)`` inputs on CPU (the promotion to float64
    must be explicit because this backend advertises no fp64).  Other backends
    keep the native aten forward (their eager implementation matches it).
    """
    if flag_gems.vendor_name != "kunlunxin":
        hy, cy, _ = torch.ops.aten._thnn_fused_lstm_cell(
            input_gates, hidden_gates, cx, input_bias, hidden_bias
        )
        return hy, cy

    def _f64(x):
        return to_reference(x, True).cpu().to(torch.float64)

    gates = _f64(input_gates) + _f64(hidden_gates)
    if input_bias is not None:
        gates = gates + _f64(input_bias)
    if hidden_bias is not None:
        gates = gates + _f64(hidden_bias)
    hidden_size = cx.shape[1]
    in_gate = torch.sigmoid(gates[:, :hidden_size])
    forget_gate = torch.sigmoid(gates[:, hidden_size : 2 * hidden_size])
    cell_gate = torch.tanh(gates[:, 2 * hidden_size : 3 * hidden_size])
    out_gate = torch.sigmoid(gates[:, 3 * hidden_size :])
    cy = forget_gate * _f64(cx) + in_gate * cell_gate
    hy = out_gate * torch.tanh(cy)
    return hy.to(cx.dtype), cy.to(cx.dtype)


def ref_thnn_fused_lstm_cell_backward(grad_hy, grad_cy, cx, cy, workspace, has_bias):
    """Reference for ``aten::_thnn_fused_lstm_cell_backward``.

    Kunlunxin: the native fp32 kernel returns a different result for the same
    logical values when the inputs are strided (non-contiguous), so there the
    reference is taken on contiguous copies of the same values; the kernel
    under test still receives the inputs as given.  Ascend: the native wrapper
    returns an unused bias tensor even when ``has_bias`` is false, while the
    ATen contract (and the kernel under test) returns None for those outputs;
    normalize that case.  Other backends keep the native call on the inputs
    unchanged.
    """
    args = (grad_hy, grad_cy, cx, cy, workspace, has_bias)
    if flag_gems.vendor_name == "kunlunxin":
        args = tuple(
            value.contiguous() if isinstance(value, torch.Tensor) else value
            for value in args
        )
    args = tuple(
        to_reference(value) if isinstance(value, torch.Tensor) else value
        for value in args
    )
    result = torch.ops.aten._thnn_fused_lstm_cell_backward(*args)
    if flag_gems.vendor_name == "ascend" and not has_bias:
        result = result[:3] + (None, None)
    return result


def to_cpu(res, ref):
    # Compare on the CPU whenever the reference is there (e.g. a CPU-only
    # eager op on a backend without fp64); the result tensor follows it.
    if isinstance(res, torch.Tensor) and isinstance(ref, torch.Tensor):
        if TO_CPU or ref.device.type == "cpu":
            res = res.to("cpu")
    return res


def attention_backward_reference(
    Q, K, V, dOut, attn_bias, scale, is_causal, top_left_causal=True
):
    """Independent float64 math reference for softmax-attention backward.

    Inputs use the (B, H, S, D) layout and may live on any device.  The math
    runs in float64 on the CPU because some devices (e.g. Iluvatar BI-V150)
    silently return zeros from a device-side fp64 cast.  GQA/MQA head groups
    are expanded for the math and the K/V gradients are reduced back to the
    KV head count.  Causal masking is upper-left aligned, matching the
    attention kernels exercised by these tests.

    Returns ``(out, lse, dQ, dK, dV, dBias)`` as CPU float64 tensors; ``dBias``
    has the score shape ``(B, H, S_q, S_k)`` (None when no bias is given).
    """
    q = Q.detach().cpu().double()
    k = K.detach().cpu().double()
    v = V.detach().cpu().double()
    do = dOut.detach().cpu().double()
    bias = None if attn_bias is None else attn_bias.detach().cpu().double()

    hq, hk = q.shape[1], k.shape[1]
    group = hq // hk
    if group > 1:
        k = k.repeat_interleave(group, dim=1)
        v = v.repeat_interleave(group, dim=1)

    sq, sk = q.shape[2], k.shape[2]
    scores = torch.matmul(q, k.transpose(-1, -2)) * scale
    if bias is not None:
        scores = scores + bias
    if is_causal:
        # Upper-left alignment by default (flash); cuDNN/xformers-style
        # attention uses bottom-right alignment for q_len != kv_len.
        q_idx = torch.arange(sq)[:, None]
        k_idx = torch.arange(sk)[None, :]
        offset = 0 if top_left_causal else sk - sq
        scores = scores.masked_fill(k_idx > q_idx + offset, float("-inf"))

    p = torch.softmax(scores, dim=-1)
    lse = torch.logsumexp(scores, dim=-1)
    out = torch.matmul(p, v)
    dv = torch.matmul(p.transpose(-1, -2), do)
    dp = torch.matmul(do, v.transpose(-1, -2))
    ds = p * (dp - (dp * p).sum(-1, keepdim=True))
    dq = torch.matmul(ds, k) * scale
    dk = torch.matmul(ds.transpose(-1, -2), q) * scale
    if group > 1:
        batch = dk.shape[0]
        dk = dk.view(batch, hk, group, *dk.shape[2:]).sum(2)
        dv = dv.view(batch, hk, group, *dv.shape[2:]).sum(2)
    return out, lse, dq, dk, dv, ds


def gems_assert_close(
    res, ref, dtype, equal_nan=False, reduce_dim=1, atol=1e-4, *, rtol=None
):
    res = to_cpu(res, ref)
    flag_gems.testing.assert_close(
        res,
        ref,
        dtype,
        equal_nan=equal_nan,
        reduce_dim=reduce_dim,
        atol=atol,
        rtol=rtol,
    )


def gems_assert_equal(res, ref, equal_nan=False):
    res = to_cpu(res, ref)
    flag_gems.testing.assert_equal(res, ref, equal_nan=equal_nan)


def unsqueeze_tuple(t, max_len):
    for _ in range(len(t), max_len):
        t = t + (1,)
    return t


def unsqueeze_tensor(inp, max_ndim):
    for _ in range(inp.ndim, max_ndim):
        inp = inp.unsqueeze(-1)
    return inp


def init_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _vendor_arch_names():
    """Return the arch directory names of the current vendor backend.

    ``BackendArchEvent`` treats every sub-directory of ``_<vendor>`` other than
    ``ops``/``fused`` and private ones as an arch (e.g. ``hopper``, ``gcu300``).
    """
    backend_dir = Path(flag_gems.__file__).parent / "runtime" / "backend"
    vendor_dir = backend_dir / f"_{flag_gems.vendor_name}"
    if not vendor_dir.is_dir():
        return set()
    excluded = ("ops", "deprecated")
    return {
        p.name
        for p in vendor_dir.iterdir()
        if p.is_dir() and p.name not in excluded and not p.name.startswith("_")
    }


def gems_log_prefix(fn):
    """Return the expected log prefix for an operator implementation.

    Three module naming conventions exist across backends:

    1. Generic ops: ``flag_gems.ops.<op>`` -> prefix ``GEMS``
    2. Vendor override loaded via ``import_vendor_extra_lib``:
       ``_<vendor>.ops.<op>``, or a fully qualified
       ``flag_gems.runtime.backend._<vendor>.ops.<op>``.
    3. Arch-specific ops loaded by ``BackendArchEvent`` via ``sys.path``
       injection: ``<arch>.ops.<op>`` with a bare arch name such as ``gcu300``,
       ``hopper``, ``rdna4``, or ``tx81``, outside the ``flag_gems.*`` namespace.

    Vendor-level modules map to ``GEMS_<VENDOR>``. Arch-specific modules carry
    the arch segment as a suffix so the hardware target is visible in the log:
    ``_enflame/gcu400/ops`` -> ``GEMS_ENFLAME_GCU400`` and
    ``_enflame/gcu300/ops`` -> ``GEMS_ENFLAME_GCU300``. Segments are matched on
    whole path segments, so a module that merely shares a prefix with the
    vendor or arch name (e.g. ``_<vendor>_extra``) stays ``GEMS``.
    """
    module_parts = fn.__module__.split(".")
    vendor = flag_gems.vendor_name
    vendor_prefix = f"GEMS_{vendor.upper()}"
    arch_names = _vendor_arch_names()
    if f"_{vendor}" in module_parts or module_parts[0] in arch_names:
        if "deprecated" not in module_parts:
            for part in module_parts:
                if part in arch_names:
                    return f"{vendor_prefix}_{part.upper()}"
        return vendor_prefix
    return "GEMS"


def gems_log_logger(fn):
    """Return the logger name used by an operator implementation.

    Operator modules log with ``logging.getLogger(__name__)``, so the logger
    name is just the resolved function's module: ``flag_gems.ops.<operator>``
    for the generic implementation, or the vendor module's own dotted path
    (e.g. ``_kunlunxin.ops.<operator>``) for vendor overrides, since backend
    packages are imported under their short name.
    """
    return fn.__module__


@contextmanager
def scoped_reduction_registration(*ops):
    lib = torch.library.Library("aten", "IMPL")
    previous_registrar = flag_gems.current_work_registrar
    try:
        flag_gems.only_enable(lib=lib, include=list(ops))
        yield
    finally:
        lib._destroy()
        flag_gems.current_work_registrar = previous_registrar
