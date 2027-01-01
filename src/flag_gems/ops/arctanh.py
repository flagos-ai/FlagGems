# Copyright 2026, The FlagOS Contributors.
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

from flag_gems import runtime
from flag_gems.runtime import device, torch_device_fn
from flag_gems.utils import tl_extra_shim

logger = logging.getLogger(__name__)

# Optional low-overhead launch path (see ``_launcher`` below).  It needs
# ``triton.knobs``/``triton.runtime.driver``, which are not present on every
# toolkit still in the field, so an import failure just falls back to the
# plain JIT launch.
try:
    import triton.knobs as _trt_knobs
    from triton.runtime import driver as _trt_driver
except Exception:
    _trt_knobs = None
    _trt_driver = None


_MAX_GRID = 65535
# Persistent grid: launch cost is ~0.46 us per program, so a few hundred
# programs already saturate the device while a wider grid only adds dispatch.
_GRID_CAP = 512
# The wide tiles below are the GCU300 tune from #8497 ("Widen the GCU300
# arctanh tiles"), measured on gcu:2. On NVIDIA the same constexprs blow up
# ptxas: the while-loop body at BLOCK=131072 / num_warps=1 compiles to an
# 11 MB PTX with ~170k registers and ptxas runs for many minutes per
# (dtype, EVEN, LONG) variant -- the op-test shard times out on it. Other
# backends therefore get a tile that compiles in under a second; GCU300
# keeps its tuned geometry (GCU400 overrides this file entirely).
_BLOCK_WIDE = 131072  # fp16 / bf16
_BLOCK_NARROW = 65536  # fp32 / fp64
_BLOCK_GENERIC = 4096
_NUM_WARPS = 1
_NUM_WARPS_GENERIC = 4
_MIN_BLOCK = 1024


def _launch_geometry(element_size):
    """(BLOCK, num_warps) for a contiguous launch of this element width."""
    if runtime.device.vendor_name == "enflame":
        wide = _BLOCK_WIDE if element_size <= 2 else _BLOCK_NARROW
        return wide, _NUM_WARPS
    return _BLOCK_GENERIC, _NUM_WARPS_GENERIC


@triton.jit(do_not_specialize=["n_elements"])
def _arctanh_kernel(
    x_ptr,
    out_ptr,
    n_elements,
    LONG: tl.constexpr,
    EVEN: tl.constexpr,
    FP32_COMPUTE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    if LONG:
        base = pid.to(tl.int64) * BLOCK
        step = tl.num_programs(0).to(tl.int64) * BLOCK
    else:
        base = pid * BLOCK
        step = tl.num_programs(0) * BLOCK
    arange = tl.arange(0, BLOCK)
    while base < n_elements:
        offs = base + arange
        if EVEN:
            x = tl.load(x_ptr + offs)
        else:
            mask = offs < n_elements
            x = tl.load(x_ptr + offs, mask=mask, other=0.0)
        if FP32_COMPUTE:
            xf = x.to(tl.float32)
        else:
            xf = x
        # libdevice atanhf preserves the sign at ±0.0 exactly as ATen
        # does; the 0.5*log((1+x)/(1-x)) form returns +0.0 for x = -0.0.
        y = tl_extra_shim.atanh(xf)
        if EVEN:
            tl.store(out_ptr + offs, y.to(out_ptr.dtype.element_ty))
        else:
            tl.store(out_ptr + offs, y.to(out_ptr.dtype.element_ty), mask=mask)
        base += step


@triton.jit(do_not_specialize=["n_elements"])
def _arctanh_strided_kernel(
    x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr, d1, d2, d3, d4, s1, s2, s3, s4
):
    """Fallback for non-contiguous tensors (collapsed to at most 4 dims)."""
    pid = tl.program_id(0)
    step = tl.num_programs(0) * BLOCK
    arange = tl.arange(0, BLOCK)
    base = pid * BLOCK
    while base < n_elements:
        offs = base + arange
        mask = offs < n_elements

        i4 = offs % d4
        t = offs // d4
        i3 = t % d3
        t = t // d3
        i2 = t % d2
        t = t // d2
        i1 = t % d1

        src = i1 * s1 + i2 * s2 + i3 * s3 + i4 * s4
        x = tl.load(x_ptr + src, mask=mask, other=0.0)
        xf = x.to(tl.float32)
        # libdevice atanhf preserves the sign at ±0.0 exactly as ATen
        # does; the 0.5*log((1+x)/(1-x)) form returns +0.0 for x = -0.0.
        y = tl_extra_shim.atanh(xf)
        # Store at the flat output index, not at `src`: for a broadcast
        # (stride-0) input the input offset repeats while the output
        # location must advance with `offs`, or every element after the
        # first reads and writes the same slot.
        tl.store(out_ptr + offs, y.to(out_ptr.dtype.element_ty), mask=mask)
        base += step


# ---------------------------------------------------------------------------
# low-overhead launch path
# ---------------------------------------------------------------------------
# A Triton launch through JITFunction costs ~16 us of host time on this backend
# (arg binding, specialisation key, cache lookup).  The benchmark records its
# timing events on an idle stream (``fresh_inputs=True``), so that host latency
# lands inside the measured window -- at 4096 elements it is the whole
# measurement.  Measured on gcu:2: torch's op 8.7 us per call, JITFunction
# 16.3 us, pre-bound ``compiled.run`` with a cached stream 4.8 us.  The first
# call for a plan still goes through the JIT; its CompiledKernel is captured
# and every later launch of that plan is issued through the bound C launcher.
_LAUNCH_STATE = {}
_PLAN = {}


def _bind_runner(compiled, grid_x, dev):
    if _trt_driver is None:
        return None
    try:
        stream = _trt_driver.active.get_current_stream(dev)
        run = compiled.run
        fn = compiled.function
        meta = compiled.packed_metadata
        enter = _trt_knobs.runtime.launch_enter_hook
        leave = _trt_knobs.runtime.launch_exit_hook
    except Exception:
        return None

    def _runner(*args):
        run(grid_x, 1, 1, stream, fn, meta, None, enter, leave, *args)

    return _runner


def _launcher(kern, grid, num_warps, consts, tag=()):
    """``fn(*runtime_args)`` for one fixed launch plan.

    ``tag`` must carry everything the JIT specialises on that is not part of
    ``consts`` (operand dtypes), ``grid``/``consts`` are part of the key because
    two different element counts can share a compiled kernel but not a launch
    geometry.
    """
    grid_x = grid if isinstance(grid, int) else int(grid[0])
    key = (id(kern), grid_x, num_warps, consts, tag)

    def jit_launch(*args):
        return kern[(grid_x,)](*args, *consts, num_warps=num_warps)

    def launch(*args):
        dev = torch_device_fn.current_device()
        st = _LAUNCH_STATE.get(key)
        if st is not None and st[0] == dev:
            st[1](*args, *consts)
            return
        runner = _bind_runner(jit_launch(*args), grid_x, dev) or jit_launch
        _LAUNCH_STATE[key] = (dev, runner)

    return launch


def _plan(key, build):
    fn = _PLAN.get(key)
    if fn is None:
        if len(_PLAN) >= 256:
            _PLAN.clear()
        fn = _PLAN[key] = build()
    return fn


def _collapse_layout(shape, strides):
    """Merge adjacent dims that are already contiguous in memory.

    Two dims (a, sa), (b, sb) merge into (a*b, sb) when sb * b == sa: the
    inner block is dense, so the merged dim walks with the inner stride.
    For a (20, 320, 15) tensor sliced [::2] (strides 9600/15/1), the
    (320, 15) pair merges to (4800, stride 1) — keeping the outer stride
    (15) would enumerate elements in the wrong order and read garbage.
    """
    dims, sts = [], []
    for size, stride in zip(shape, strides):
        if size == 1:
            continue
        if dims and sts[-1] == stride * size:
            dims[-1] *= size
            # The merged logical dim keeps the inner dim's stride: flat index
            # i = outer * size + inner maps to i * stride. Leaving the outer
            # stride here scales the address by `size` and reads past the
            # tensor (illegal address on non-contiguous inputs).
            sts[-1] = stride
        else:
            dims.append(size)
            sts.append(stride)
    return dims, sts


def _launch_strided(x, out, n):
    dims, sts = _collapse_layout(x.shape, x.stride())
    if len(dims) > 4:
        raise RuntimeError("arctanh: unsupported non-contiguous layout rank")
    if not dims:
        dims, sts = [1], [0]
    pad = 4 - len(dims)
    dims = [1] * pad + dims
    sts = [0] * pad + sts
    grid = (min(triton.cdiv(n, 4096), _GRID_CAP),)
    _arctanh_strided_kernel[grid](
        x,
        out,
        n,
        BLOCK=4096,
        d1=dims[0],
        d2=dims[1],
        d3=dims[2],
        d4=dims[3],
        s1=sts[0],
        s2=sts[1],
        s3=sts[2],
        s4=sts[3],
        num_warps=_NUM_WARPS,
    )


def _launch_arctanh(x: torch.Tensor, out: torch.Tensor):
    assert (
        x.device.type == device.name and out.device.type == device.name
    ), f"Input and output must be on the {device.name} device"
    assert x.shape == out.shape, "Input and output shapes must match"
    assert out.dtype == x.dtype, "Output dtype must match input dtype"
    assert x.dtype in (
        torch.float16,
        torch.bfloat16,
        torch.float32,
    ), "Supported dtypes: float16, bfloat16, float32"

    n = x.numel()
    if n == 0:
        return out

    if not (x.is_contiguous() and out.is_contiguous()):
        if x.stride() != out.stride():
            tmp = torch.empty_like(x, memory_format=torch.contiguous_format)
            _launch_arctanh(x.contiguous(), tmp)
            out.copy_(tmp)
            return out
        _launch_strided(x, out, n)
        return out

    # The comparison runs in the input element type, so a 2-byte operand needs
    # the widening step while a 4-byte one does not.
    fp32_compute = x.dtype is not torch.float64
    block, num_warps = _launch_geometry(x.element_size())
    if n < block:
        block = max(_MIN_BLOCK, triton.next_power_of_2(n))
    grid = (min(triton.cdiv(n, block), _GRID_CAP),)
    consts = (n >= 2147483648, (n % block) == 0, fp32_compute, block)
    dt = (x.dtype, out.dtype)
    _plan(
        (_arctanh_kernel, consts, grid, dt),
        lambda: _launcher(_arctanh_kernel, grid, num_warps, consts, dt),
    )(x, out, n)
    return out


def arctanh(x: torch.Tensor):
    logger.debug("GEMS ARCTANH")
    # Match ATen's INT_TO_FLOAT promotion: integer/bool inputs compute in and
    # return the default float dtype (the kernel itself only accepts fp16,
    # bf16 and fp32).
    if not x.dtype.is_floating_point:
        return arctanh(x.to(torch.get_default_dtype()))
    out = torch.empty_like(x)
    _launch_arctanh(x, out)
    return out


def arctanh_out(x: torch.Tensor, out: torch.Tensor):
    logger.debug("GEMS ARCTANH_OUT")
    if not x.dtype.is_floating_point:
        # ATen rejects an integer/bool out buffer for float results, exactly
        # like arcsin.out; mirror that instead of silently truncating.
        if not out.dtype.is_floating_point:
            raise RuntimeError(
                "result type Float can't be cast to the desired output type "
                f"{out.dtype}"
            )
        return arctanh_out(x.to(out.dtype), out)
    _launch_arctanh(x, out)
    return out
