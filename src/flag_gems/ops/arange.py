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
import math
import re
import struct

import numpy as np
import torch
import triton
import triton.language as tl
from packaging.version import parse as parse_version

from flag_gems import runtime
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry
from flag_gems.utils import triton_lang_extension as ext

logger = logging.getLogger(__name__)

# ATen takes an instance of int, of a NumPy integer or of torch.SymInt as an integer Scalar, and
# no other object. A class that only registers itself with numbers.Integral is rejected by it.
_INTEGER_TYPES = (int, np.integer, torch.SymInt)

# pytorch/pytorch#185812, merged on 2026-07-10, takes the length of an int64
# range in double whenever a bound is not an integer scalar. Before it ATen cut
# the three bounds off to int64 first. It is in every release from 2.14 on and
# in none before, and in the nightlies of the 2.14 cycle from 20260711 on. The
# installed torch decides, by its version. A build from a checkout of that cycle
# has no date in its version and gets the rule of the release. It decides for
# the backends that share this function as well.
_NIGHTLY_DATE = re.compile(r"\.dev(\d{8})")


def _int64_length_in_double(version):
    parsed = parse_version(version)
    if parsed.release >= (2, 15):
        return True
    if parsed.release < (2, 14):
        return False
    nightly = _NIGHTLY_DATE.search(version)
    return nightly is None or int(nightly.group(1)) >= 20260711


_INT64_FRACTIONAL_LENGTH_IN_DOUBLE = _int64_length_in_double(torch.__version__)


def _is_integer(value):
    return isinstance(value, _INTEGER_TYPES)


def _prepare_arange_args(start, end, step, dtype):
    if dtype is None:
        integer_args = all(_is_integer(v) for v in (start, end, step))
        dtype = torch.int64 if integer_args else torch.get_default_dtype()
    if dtype not in (
        torch.uint8,
        torch.int8,
        torch.int16,
        torch.int32,
        torch.int64,
        torch.float16,
        torch.bfloat16,
        torch.float32,
        torch.float64,
    ):
        raise RuntimeError(f"arange is not implemented for {dtype}")
    dstart, dend, dstep = float(start), float(end), float(step)
    if not (dstep > 0 or dstep < 0):
        raise RuntimeError("step must be nonzero")
    if not (math.isfinite(dstart) and math.isfinite(dend)):
        raise RuntimeError("unsupported non-finite range")
    if (dstep > 0 and dend < dstart) or (dstep < 0 and dend > dstart):
        raise RuntimeError("upper bound and lower bound inconsistent with step sign")
    # RangeUtils.h takes the length of an int64 range in int64 arithmetic only
    # when start, end and step are all integer scalars (a bool is not one), and
    # every other length in double, even when the Scalar values are integers.
    # Before torch 2.14 it took the length of every int64 range that way. A
    # fractional bound is cut off only where ATen forms the values. Three
    # Python integers are the common case and are told without the rest.
    integer_length = dtype == torch.int64 and (
        not _INT64_FRACTIONAL_LENGTH_IN_DOUBLE
        or all(type(v) is int for v in (start, end, step))
        or not any(
            isinstance(v, bool) or not _is_integer(v) for v in (start, end, step)
        )
    )
    if integer_length:
        start, end, step = int(start), int(end), int(step)
        if step == 0:
            raise RuntimeError("step must be nonzero")
        size = (end - start + step - ((step > 0) - (step < 0))) // step
    else:
        length = (dend - dstart) / dstep
        if not math.isfinite(length):
            raise RuntimeError("invalid size, possible overflow")
        size = math.ceil(length)
    if dtype.is_floating_point:
        # Keep the expression floating even when the Python Scalars were ints.
        # Otherwise a short range crossing INT32_MAX can wrap before the store.
        start, step = dstart, dstep
    else:
        start, step = int(start), int(step)
        info = torch.iinfo(torch.int64)
        # ATen converts end to int64 only for the integer length of an int64
        # range; start and step are converted wherever the output is integral.
        checked = (start, end, step) if integer_length else (start, step)
        if any(value < info.min or value > info.max for value in checked):
            raise RuntimeError(
                "arange scalar cannot be converted to int64 without overflow"
            )
    if size < 0 or size > torch.iinfo(torch.int64).max:
        raise RuntimeError("invalid size, possible overflow")
    return start, end, step, int(size), dtype


@libentry()
@triton.jit
def arange_func(
    y_ptr, start, end, step, size, BLOCK_SIZE: tl.constexpr, FP64_SCALARS: tl.constexpr
):
    if FP64_SCALARS:
        start = start.to(tl.int64).to(tl.float64, bitcast=True)
        step = step.to(tl.int64).to(tl.float64, bitcast=True)
    pid = ext.program_id(0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    tl.store(y_ptr + offset, start + step * offset, mask=offset < size)


def arange_start(
    start, end, step=1, *, dtype=None, layout=None, device=None, pin_memory=None
):
    logger.debug("GEMS ARANGE")
    start, end, step, size, dtype = _prepare_arange_args(start, end, step, dtype)

    BLOCK_SIZE = 128
    grid = triton.cdiv(size, BLOCK_SIZE)

    if pin_memory is None:
        pin_memory = False

    if device is None:
        device = (
            runtime.device.name
        )  # Note(Zhengzekang): Torch default value is CPU, but triton is target to GPU.

    result = torch.empty((size,), device=device, dtype=dtype, pin_memory=pin_memory)
    if size == 0:
        return result
    fp64_scalars = dtype == torch.float64
    if fp64_scalars:
        start = struct.unpack("q", struct.pack("d", float(start)))[0]
        step = struct.unpack("q", struct.pack("d", float(step)))[0]
    with torch_device_fn.device(result.device):
        arange_func[grid,](result, start, end, step, size, BLOCK_SIZE, fp64_scalars)
    return result


def arange(end, *, dtype=None, layout=None, device=None, pin_memory=None):
    logger.debug("GEMS ARANGE")
    return arange_start(
        0, end, 1, dtype=dtype, layout=layout, device=device, pin_memory=pin_memory
    )
