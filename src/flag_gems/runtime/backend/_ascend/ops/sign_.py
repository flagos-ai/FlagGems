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
from functools import lru_cache

import torch
import triton
import triton.language as tl
from torch import is_inference_mode_enabled
from torch.autograd.forward_ad import unpack_dual

from flag_gems.runtime import torch_device_fn
from flag_gems.utils.codegen_config_utils import get_codegen_config
from flag_gems.utils.tensor_wrapper import TypedPtr

logger = logging.getLogger(__name__)


@triton.jit
def _narrow_bf16_sign(value):
    bits = value.to(tl.int16, bitcast=True)
    # Round any nonzero fraction into the exponent field. Zeros retain
    # exponent zero and NaNs carry out of the field, leaving zero as well.
    magnitude = (
        (bits + tl.full((), 127, tl.int16)) & tl.full((), 0x7F80, tl.int16)
    ).to(tl.int16)
    signed_unit = (bits & tl.full((), -32768, tl.int16)) + tl.full((), 0x3F80, tl.int16)
    encoded = signed_unit * tl.minimum(magnitude, tl.full((), 1, tl.int16))
    return (
        encoded.to(tl.int16).to(tl.float16, bitcast=True).to(value.dtype, bitcast=True)
    )


@triton.jit
def _narrow_fp32_sign(value):
    # Scaling keeps even the smallest FP32 subnormal nonzero after BF16
    # conversion. Overflow preserves the sign and NaNs still yield zero.
    scaled = (value * tl.full((), 65536.0, tl.float32)).to(tl.bfloat16)
    return _narrow_bf16_sign(scaled).to(tl.float32)


@triton.jit
def _sign_value(value, NEGATED: tl.constexpr):
    dtype: tl.constexpr = value.dtype
    if dtype.is_floating():
        if dtype == tl.bfloat16:
            # The half encoding of 1.875 is the bfloat16 encoding of 1.0.
            comparison = value.to(tl.float32)
            unit = tl.full((), 1.875, tl.float16)
        else:
            comparison = value
            unit = tl.full((), 1.0, dtype)
        zero = tl.full((), 0.0, unit.dtype)
        if NEGATED:
            # The logical +0 of a negative view has negative-zero storage.
            if unit.dtype == tl.float16:
                zero = tl.full((), -32768, tl.int16).to(tl.float16, bitcast=True)
            else:
                zero = tl.full((), -2147483648, tl.int32).to(tl.float32, bitcast=True)
        signed = tl.where(comparison > 0, unit, tl.where(comparison < 0, -unit, zero))
        return signed.to(dtype, bitcast=True)

    else:
        if NEGATED:
            value = (-value).to(dtype)
        if dtype == tl.uint8:
            result = tl.minimum(value, 1)
        elif dtype == tl.int64:
            high = (value >> 32).to(tl.int32)
            low = value.to(tl.int32)
            result = tl.where(high < 0, -1, ((high | low) != 0).to(tl.int32))
        else:
            result = tl.minimum(tl.maximum(value.to(tl.int32), -1), 1)
        if NEGATED:
            result = -result
        return result.to(dtype)


@triton.jit(do_not_specialize=["n", "head", "raw"])
def _sign_dense(
    x,
    out,
    raw,
    n,
    head,
    BLOCK: tl.constexpr,
    WIDE: tl.constexpr,
    NEGATED: tl.constexpr,
):
    pid = tl.program_id(0)
    workers = tl.num_programs(0)
    lane = tl.arange(0, BLOCK)
    dtype: tl.constexpr = x.dtype.element_ty

    if out is None:
        offset = pid * BLOCK + lane
        # Larger FP32 waves have room for full, unpredicated transfers.
        # Only a partial last block requires a mask on that path.
        if dtype == tl.float32 and BLOCK > 8192:
            if pid < n // BLOCK:
                value = tl.load(x + offset)
                tl.store(x + offset, _sign_value(value, NEGATED))
            else:
                valid = offset < n
                value = tl.load(x + offset, valid)
                tl.store(x + offset, _sign_value(value, NEGATED), valid)
        elif dtype == tl.float32 and not NEGATED:
            # Restrict the mask to the lanes of this transfer.
            base = pid * BLOCK
            valid = lane < tl.minimum(n - base, BLOCK)
            value = tl.load(x + base + lane, valid)
            tl.store(x + base + lane, _sign_value(value, False), valid)
        else:
            valid = offset < n
            # The output mask discards inactive lanes. No reduction reads them.
            value = tl.load(x + offset, valid)
            if dtype == tl.bfloat16 and not NEGATED:
                result = _narrow_bf16_sign(value)
            else:
                result = _sign_value(value, NEGATED)
            tl.store(x + offset, result, valid)
    elif raw is None:
        if dtype == tl.float16:
            # Between one and two full waves there are two complete
            # half-tile waves and up to two masked waves.
            for t in tl.static_range(4):
                start = (pid + t * workers) * BLOCK
                offset = start + lane
                if t < 2:
                    value = tl.load(x + offset)
                    tl.store(out + offset, _sign_value(value, False))
                else:
                    if start < n:
                        value = tl.load(x + offset, offset < n)
                        tl.store(out + offset, _sign_value(value, False), offset < n)
        else:
            for tile in tl.range(pid, tl.cdiv(n, BLOCK), workers, num_stages=2):
                offset = tile * BLOCK + lane
                value = tl.load(x + offset, offset < n)
                if dtype == tl.float32:
                    result = _narrow_fp32_sign(value)
                else:
                    result = _narrow_bf16_sign(value)
                tl.store(out + offset, result, offset < n)
    else:
        # Contiguous tile intervals avoid a core-count stride between DMAs.
        tiles = n // BLOCK + (n % BLOCK != 0)
        per_worker = tiles // workers
        extra = tiles % workers
        start = pid * per_worker + tl.minimum(pid, extra)
        end = start + per_worker + (pid < extra).to(tl.int32)
        if dtype == tl.float16 and not NEGATED and head is None:
            # With no prefix, every worker owns at least one tile. Only
            # its last tile can be partial, so all carried stores are full.
            index = start.to(tl.int64) if WIDE else start
            offset = index * BLOCK + lane
            previous = tl.load(x + offset, offset < n, other=0)
            for tile in tl.range(start + 1, end, num_stages=2):
                index = tile.to(tl.int64) if WIDE else tile
                offset = index * BLOCK + lane
                current = tl.load(x + offset, offset < n, other=0)
                tl.store(out + (offset - BLOCK), _sign_value(previous, False))
                previous = current
            index = end.to(tl.int64) if WIDE else end
            offset = (index - 1) * BLOCK + lane
            tl.store(out + offset, _sign_value(previous, False), offset < n)
        else:
            for tile in tl.range(start, end, num_stages=2):
                index = tile.to(tl.int64) if WIDE else tile
                offset = index * BLOCK + lane
                value = tl.load(x + offset, offset < n, other=0)
                if dtype == tl.bfloat16 and not NEGATED:
                    result = _narrow_bf16_sign(value)
                elif dtype == tl.float32 and not NEGATED:
                    result = _narrow_fp32_sign(value)
                else:
                    result = _sign_value(value, NEGATED)
                tl.store(out + offset, result, offset < n)

        if head is not None:
            if pid == 0:
                # A 32-byte aligned body is disjoint from the sub-line prefix.
                prefix = tl.arange(0, 32)
                valid = prefix < head
                value = tl.load(raw + prefix, valid, other=0)
                tl.store(raw + prefix, _sign_value(value, NEGATED), valid)


@triton.jit
def _sign_column(x, out, length, step, live, HEIGHT: tl.constexpr, BLOCK: tl.constexpr):
    # Gather the live column in each one- or two-line UB row.
    # The contiguous input window ends at the last selected address.
    lane = tl.arange(0, HEIGHT * BLOCK)
    limit = (tl.minimum(length, HEIGHT) - 1) * step + 1
    data = tl.load(x + lane, lane < limit, other=0)
    selected = tl.gather(data, (lane // BLOCK) * step, 0)
    row = tl.arange(0, HEIGHT)
    col = tl.arange(0, BLOCK)
    idx = row[:, None] * step + col[None, :]
    mask = (row[:, None] < length) & (col[None, :] < live)
    result = tl.reshape(_sign_value(selected, False), (HEIGHT, BLOCK))
    tl.store(out + idx, result, mask)


@triton.jit(do_not_specialize=["x", "out", "rows", "cols", "stride", "step", "live"])
def _sign_rows(
    x,
    out,
    rows,
    cols,
    stride,
    step,
    live,
    HEIGHT: tl.constexpr,
    BLOCK: tl.constexpr,
    WIDE: tl.constexpr,
):
    if HEIGHT > 1:
        p = tl.program_id(0)
        w = tl.num_programs(0)
        if stride is None:
            # Divide a single long line evenly, including its partial tile.
            size = cols // w + (cols % w != 0)
            first = (p.to(tl.int64) if WIDE else p) * size
            end = tl.minimum(first + size, cols)
            for start in tl.range(first, end, HEIGHT, num_stages=2):
                addr = (start.to(tl.int64) if WIDE else start) * step
                _sign_column(
                    x + addr, out + addr, end - start, step, live, HEIGHT, BLOCK
                )
        else:
            chunks = cols // HEIGHT + (cols % HEIGHT != 0)
            for tile in tl.range(p, rows * chunks, w, num_stages=2):
                index = tile.to(tl.int64) if WIDE else tile
                start = (index % chunks) * HEIGHT
                addr = (index // chunks) * stride + start * step
                _sign_column(
                    x + addr, out + addr, cols - start, step, live, HEIGHT, BLOCK
                )
    else:
        tiles_per_row = cols // BLOCK + (cols % BLOCK != 0)
        tiles = rows * tiles_per_row
        lane = tl.arange(0, BLOCK)
        for tile in tl.range(tl.program_id(0), tiles, tl.num_programs(0), num_stages=2):
            row = tile // tiles_per_row
            if WIDE:
                row = row.to(tl.int64)
            col_tile = tile % tiles_per_row
            if WIDE:
                col_tile = col_tile.to(tl.int64)
            column = col_tile * BLOCK + lane
            index = row * stride + column
            valid = column < cols
            value = tl.load(x + index, valid, other=0)
            tl.store(out + index, _sign_value(value, False), valid)


@triton.jit(do_not_specialize=["n", "x"])
def _sign_strided(
    x,
    n,
    encoded_sizes,
    encoded_strides,
    BLOCK: tl.constexpr,
    WIDE: tl.constexpr,
    NEGATED: tl.constexpr,
    DOUBLE_WORDS: tl.constexpr,
):
    tiles = n // BLOCK + (n % BLOCK != 0)
    for tile in range(tl.program_id(0), tiles, tl.num_programs(0)):
        index = (tile.to(tl.int64) if WIDE else tile) * BLOCK + tl.arange(0, BLOCK)
        remaining = index
        offset = tl.zeros_like(index)
        for axis in tl.static_range(len(encoded_sizes) - 1, 0, -1):
            size = encoded_sizes[axis] >> 1
            coord = remaining % size
            remaining = remaining // size
            offset += coord * (encoded_strides[axis] >> 1)
        offset += remaining * (encoded_strides[0] >> 1)
        valid = index < n
        if DOUBLE_WORDS:
            # Load the little-endian double as two words so that neither f64
            # vector broadcast nor 32-to-64 bit vector conversion is needed.
            words = 2 * offset[:, None] + tl.arange(0, 2)[None, :]
            low, high = tl.split(tl.load(x + words, valid[:, None], other=0))
            magnitude = high & 0x7FFFFFFF
            nonzero = (magnitude | low) != 0
            not_nan = (magnitude < 0x7FF00000) | (
                (magnitude == 0x7FF00000) & (low == 0)
            )
            signed_unit = (high & -2147483648) | 0x3FF00000
            zero_high = -2147483648 if NEGATED else 0
            out_high = tl.where(nonzero & not_nan, signed_unit, zero_high)
            encoded = tl.interleave(tl.zeros_like(out_high), out_high)
            tl.store(x + words, tl.reshape(encoded, (BLOCK, 2)), valid[:, None])
        else:
            value = tl.load(x + offset, valid, other=0)
            tl.store(x + offset, _sign_value(value, NEGATED), valid)


def _resolve_layout(x):
    dimensions = sorted(
        (stride, size) for size, stride in zip(x.shape, x.stride()) if size > 1
    )
    span = 1
    possibly_overlapping = False
    sizes, strides = [], []
    for stride, size in dimensions:
        if stride == 0:
            raise RuntimeError(
                "unsupported operation: more than one element of the written-to tensor "
                "refers to a single memory location. Please clone() the tensor before "
                "performing the operation."
            )
        possibly_overlapping |= stride < span
        span += (size - 1) * stride
        if sizes and strides[-1] * sizes[-1] == stride:
            sizes[-1] *= size
        else:
            sizes.append(size)
            strides.append(stride)
    return tuple(reversed(sizes)), tuple(reversed(strides)), span, possibly_overlapping


@lru_cache(maxsize=None)
def _vector_cores(device):
    props = torch_device_fn.get_device_properties(device)
    return min(int(props.vector_core_num), get_codegen_config().max_grid_size[0])


class _InplaceSign(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        ctx.mark_dirty(x)
        return _apply_sign(x)

    @staticmethod
    def backward(ctx, grad):
        return torch.zeros_like(grad)

    @staticmethod
    def jvp(ctx, tangent):
        # The tangent aliases the original dual. Only clear the selected view.
        return tangent.zero_()


def sign_(x: torch.Tensor):
    """Set each element to its sign in place, preserving its view and storage."""
    logger.debug("GEMS_ASCEND SIGN_")
    # ATen already owns autograd and versioning below ADInplaceOrView.
    if (
        torch._C._dispatch_tls_is_dispatch_key_excluded(
            torch._C.DispatchKey.ADInplaceOrView
        )
        and not is_inference_mode_enabled()
    ):
        return _apply_sign(x)

    if x.is_inference() and not is_inference_mode_enabled():
        raise RuntimeError(
            "Inplace update to inference tensor outside InferenceMode is not allowed."
        )
    grad = torch.is_grad_enabled() and x.requires_grad
    if grad:
        # Function.apply checks dirty views only after forward returns. Reject
        # protected views before launching a kernel that mutates their base.
        if x._is_view():
            meta = torch._C._autograd._get_creation_meta(x)
            creation = torch._C._autograd.CreationMeta
            if meta == creation.MULTI_OUTPUT_NODE:
                raise RuntimeError(
                    "A view from a function that returns multiple views "
                    "cannot be modified inplace."
                )
            if meta in (creation.NO_GRAD_MODE, creation.INFERENCE_MODE):
                mode = "no_grad" if meta == creation.NO_GRAD_MODE else "inference"
                raise RuntimeError(
                    f"A view was created in {mode} mode and is being modified "
                    "inplace with grad mode enabled."
                )
            if meta == creation.IN_CUSTOM_FUNCTION:
                raise RuntimeError(
                    "Modifying a view created inside a custom Function inplace "
                    "would override its custom backward."
                )
        if x.is_leaf:
            raise RuntimeError(
                "a leaf Variable that requires grad is being used in an in-place operation."
            )
        # Reject a view of a leaf before a raw kernel can write its storage.
        base = x._base
        if base is not None and base.is_leaf and base.requires_grad:
            raise RuntimeError(
                "a view of a leaf Variable that requires grad is being used in an in-place operation."
            )
    if grad or unpack_dual(x).tangent is not None:
        return _InplaceSign.apply(x)
    result = _apply_sign(x)
    torch.autograd.graph.increment_version(x)
    return result


def _apply_sign(x):
    if x.is_complex():
        raise NotImplementedError(
            "Complex dtypes are not supported. Use torch.sgn for complex numbers."
        )
    n = x.numel()
    if n == 0:
        return x

    dense = x.is_contiguous() or torch.ops.aten.is_non_overlapping_and_dense(x)
    double = x.dtype == torch.float64
    if not dense:
        sizes, strides, span, possibly_overlapping = _resolve_layout(x)
    elif double:
        sizes, strides, span, possibly_overlapping = (n,), (1,), n, False
    if x.dtype == torch.bool:
        return x

    negated = x.is_neg()
    width = x.element_size()
    with torch_device_fn.device(x.device):
        cores = _vector_cores(x.device)
        # Matrix tiles can gather from two 32-byte lines per logical
        # element while keeping the FP32 input window within 16 KiB.
        window = (
            64 if not dense and len(sizes) == 2 and x.dtype == torch.float32 else 32
        )
        if dense and not double:
            address = x.data_ptr()
            head = min(n, (-address % 32) // width)
            # Keep 32 KiB per operand. Integer lowering uses at least
            # 32-bit arithmetic, including for byte inputs.
            arithmetic_width = width if x.is_floating_point() else max(width, 4)
            max_block = 32768 // arithmetic_width
            wave_block = 2048 if x.dtype in (torch.float16, torch.float32) else 1024
            per_core = triton.cdiv(n, cores)
            # Limit the short-vector footprint before growing to the
            # regular wave. A single FP32 wave needs no pipeline buffers,
            # so each operand can occupy up to 44 KiB in this case.
            capacity = max_block
            if x.dtype == torch.float32 and not negated:
                capacity = 44 * 1024 // width
                # A sub-page vector can be divided into 1 KiB transfers.
                # A 4 KiB transfer should only be used with at least two workers.
                if n * width <= 4096:
                    wave_block = 256
                elif n // wave_block < 2:
                    # Grow to 8 KiB once there are two complete tiles.
                    wave_block //= 2
                else:
                    # Avoid a full grid of small concurrent memory requests.
                    # Grow up to a 16 KiB transfer before filling the grid.
                    share = triton.cdiv(n, max(1, cores // 2))
                    wave_block = max(wave_block, min(max_block // 2, share))
            if not head and per_core <= capacity:
                block = min(capacity, triton.next_power_of_2(max(wave_block, per_core)))
                _sign_dense[(triton.cdiv(n, block),)](
                    x, None, None, n, None, block, False, negated
                )
            elif (
                not head
                and not negated
                and x.dtype in (torch.float16, torch.bfloat16, torch.float32)
                and per_core <= (2 if x.dtype == torch.float16 else 4) * max_block
            ):
                # Two-stage buffering at half the single-wave capacity.
                block = max_block // 2
                _sign_dense[(cores,)](x, x, None, n, None, block, False, False)
            else:
                # Separate read and write operands let the compiler overlap
                # disjoint tiles. The masked prefix and body do not overlap.
                body = TypedPtr(address + head * width, x.dtype) if head else x
                body_n = n - head
                block = min(max_block, max(256, triton.next_power_of_2(per_core)))
                workers = max(1, min(cores, triton.cdiv(body_n, block)))
                _sign_dense[(workers,)](
                    body,
                    body,
                    x,
                    body_n,
                    head or None,
                    block,
                    body_n + block >= 2**31,
                    negated,
                )
        elif (
            x.dtype in (torch.float16, torch.bfloat16, torch.float32)
            and not negated
            and not possibly_overlapping
            and (
                len(sizes) <= 2
                and 1 < strides[-1] <= window // width
                or len(sizes) == 2
                and sizes[1] * width >= 32
                and strides[1] == 1
                and strides[0] * width % 32 == 0
                and x.data_ptr() % 32 == 0
            )
        ):
            rows, cols = (1, n) if len(sizes) == 1 else sizes
            stride = None if len(sizes) == 1 else strides[0]
            step = strides[-1]
            if step > 1:
                height = 128 if stride is None else 256
                block = (64 if step * width > 32 else 32) // width
                workers = min(cores, rows * triton.cdiv(cols, height))
            else:
                # Keep one row per tile while two 16 KiB operands and
                # their pipelined temporaries fit in local memory.
                height, block = 1, min(16384 // width, triton.next_power_of_2(cols))
                workers = min(cores, rows * triton.cdiv(cols, block))
            _sign_rows[(workers,)](
                x,
                x,
                rows,
                cols,
                stride,
                step if height > 1 else None,
                1 if height > 1 else None,
                height,
                block,
                span + height * block >= 2**31,
            )
        else:
            # Address only the selected elements. Serialize views with
            # potential internal overlap, including non-idempotent negation.
            per_worker = triton.cdiv(n, cores) if not possibly_overlapping else n
            # Limit scatter work to one vector of 32-bit address lanes.
            block = min(64, max(32, triton.next_power_of_2(per_worker)))
            workers = 1 if possibly_overlapping else min(cores, triton.cdiv(n, block))
            address = triton.reinterpret(x, tl.int32) if double else x
            word_scale = 2 if double else 1
            # Triton recursively specializes tuple elements. Encode positive
            # sizes and strides as odd values greater than one so neither
            # equality to one nor alignment creates shape-specific binaries.
            encoded_sizes = tuple(size * 2 + 1 for size in sizes)
            encoded_strides = tuple(stride * 2 + 1 for stride in strides)
            _sign_strided[(workers,)](
                address,
                n,
                encoded_sizes,
                encoded_strides,
                block,
                word_scale * max(span, n + block) >= 2**31,
                negated,
                double,
            )
    return x
