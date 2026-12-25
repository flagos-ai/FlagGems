import importlib.util
import logging
import math
import os

import torch
import triton

from flag_gems.runtime import torch_device_fn
from flag_gems.utils.code_cache import code_cache_dir
from flag_gems.utils.code_utils import IndentedBuffer, write_atomic

from ..utils.double_die import is_double_die_enabled

logger = logging.getLogger(__name__)


def _emit_multi_index(code, rank):
    code.writeline("# multi index reconstruction")
    for i in reversed(range(rank)):
        if i > 0:
            code.writeline(f"i{i} = tid % s{i}")
            code.writeline(f"tid //= s{i}")
        else:
            code.writeline(f"i{i} = tid")


def _load_expr(ptr, rank):
    # Express modulo via div-mul-sub (non-affine) so EVAS bufferization does
    # not fold (tid % N) * 1 into a contiguous line_copy across wrap boundaries.
    terms = " + ".join(
        f"(i{j} - (i{j} // in_s{j}) * in_s{j}) * in_stride{j}" for j in range(rank)
    )
    return f"{ptr} + {terms}"


def _generate_repeat_kernel_source(rank):
    code = IndentedBuffer()
    code.writeline("import triton")
    code.writeline("from triton import language as tl")
    code.writeline("from flag_gems.runtime.backend._evas.utils.entry import libentry")
    code.newline()
    code.newline()

    code.writeline("@libentry()")
    code.writeline("@triton.jit")
    code.writeline("def _repeat_kernel(")
    with code.indent():
        code.writeline("in_ptr, out_ptr,")
        code.writeline(", ".join(f"in_stride{j}" for j in range(rank)) + ",")
        code.writeline(", ".join(f"s{j}" for j in range(rank)) + ",")
        code.writeline(", ".join(f"in_s{j}" for j in range(rank)) + ",")
        code.writeline("num_tasks,")
        code.writeline("tile_size: tl.constexpr,")
    code.writeline("):")
    with code.indent():
        code.writeline("pid = tl.program_id(0)")
        code.writeline("tid = pid * tile_size + tl.arange(0, tile_size)")
        code.writeline("mask = tid < num_tasks")
        code.writeline("orig_tid = tid")
        code.newline()
        _emit_multi_index(code, rank)
        code.newline()
        code.writeline(f"val = tl.load({_load_expr('in_ptr', rank)}, mask=mask)")
        code.writeline("tl.store(out_ptr + orig_tid, val, mask=mask)")

    return code.getvalue()


def _generate_repeat_row_kernel_source(outer_rank):
    """Contiguous row-based repeat kernel with zero GATHER_MD.

    Outer indices (0..outer_rank-1) are scalar per program; the innermost axis
    is loaded once with a unit-stride 1D visa.line_copy and written across
    rep_last contiguous output segments.
    """
    code = IndentedBuffer()
    code.writeline("import triton")
    code.writeline("from triton import language as tl")
    code.writeline("from flag_gems.runtime.backend._evas.utils.entry import libentry")
    code.newline()
    code.newline()

    code.writeline("@libentry()")
    code.writeline("@triton.jit")
    code.writeline("def _repeat_row_kernel(")
    with code.indent():
        code.writeline("in_ptr, out_ptr,")
        if outer_rank > 0:
            code.writeline(", ".join(f"in_stride{j}" for j in range(outer_rank)) + ",")
            code.writeline(", ".join(f"s{j}" for j in range(outer_rank)) + ",")
            code.writeline(", ".join(f"in_s{j}" for j in range(outer_rank)) + ",")
        code.writeline("in_last, rep_last, out_last,")
        code.writeline("BLOCK_LAST: tl.constexpr,")
    code.writeline("):")
    with code.indent():
        code.writeline("pid_col = tl.program_id(0)")
        code.writeline("pid_row = tl.program_id(1)")
        code.writeline("col = pid_col * BLOCK_LAST + tl.arange(0, BLOCK_LAST)")
        code.writeline("mask = col < in_last")
        if outer_rank > 0:
            code.writeline("rem = pid_row")
            for i in reversed(range(outer_rank)):
                if i > 0:
                    code.writeline(f"i{i} = rem % s{i}")
                    code.writeline(f"rem = rem // s{i}")
                else:
                    code.writeline(f"i{i} = rem")
            src_terms = " + ".join(
                f"(i{j} % in_s{j}) * in_stride{j}" for j in range(outer_rank)
            )
            code.writeline(f"src_base = {src_terms}")
        else:
            code.writeline("src_base = 0")
        code.writeline("val = tl.load(in_ptr + src_base + col, mask=mask)")
        code.writeline("dst_row = out_ptr + pid_row * out_last")
        code.writeline("for rep in range(rep_last):")
        with code.indent():
            code.writeline("tl.store(dst_row + rep * in_last + col, val, mask=mask)")

    return code.getvalue()


class _RepeatKernelCache:
    def __init__(self):
        self.pid = os.getpid()
        self.kernels = {}
        self.row_kernels = {}

    def get(self, rank):
        kernel = self.kernels.get(rank)
        if kernel is not None:
            return kernel
        source = _generate_repeat_kernel_source(rank)
        file_name = f"repeat_evas_rank_{rank}.py"
        file_path = code_cache_dir() / file_name
        write_atomic(file_path, source)
        spec = importlib.util.spec_from_file_location(
            f"_repeat_evas_rank_{rank}", file_path
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        kernel = getattr(module, "_repeat_kernel")
        self.kernels[rank] = kernel
        return kernel

    def get_row(self, outer_rank):
        kernel = self.row_kernels.get(outer_rank)
        if kernel is not None:
            return kernel
        source = _generate_repeat_row_kernel_source(outer_rank)
        file_name = f"repeat_evas_row_rank_{outer_rank}.py"
        file_path = code_cache_dir() / file_name
        write_atomic(file_path, source)
        spec = importlib.util.spec_from_file_location(
            f"_repeat_evas_row_rank_{outer_rank}", file_path
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        kernel = getattr(module, "_repeat_row_kernel")
        self.row_kernels[outer_rank] = kernel
        return kernel


_repeat_kernels = _RepeatKernelCache()


def _repeat_impl(inp, sizes):
    if len(sizes) == 0:
        return inp
    if inp.ndim == 0:
        inp = inp.reshape(1)

    inp = inp.contiguous()
    in0_rank = inp.dim()
    sizes_rank = len(sizes)
    in0_shape = list(inp.shape)
    in0_strides = list(inp.stride())
    sizes_shape = list(sizes)

    assert sizes_rank >= in0_rank, (
        "Number of dimensions of repeat dims can not be smaller than "
        "number of dimensions of tensor"
    )
    if sizes_rank > in0_rank:
        diff = sizes_rank - in0_rank
        in0_shape = [1] * diff + in0_shape
        in0_strides = [0] * diff + in0_strides

    is_empty = False
    out_shape = []
    for i in range(len(in0_shape)):
        assert sizes_shape[i] >= 0, (
            "the number of repetitions per dimension out of range "
            f"(expected to >= 0) but got {sizes_shape[i]}"
        )
        if in0_shape[i] * sizes_shape[i] == 0:
            is_empty = True
        out_shape.append(in0_shape[i] * sizes_shape[i])

    if is_empty:
        return torch.empty(out_shape, device=inp.device, dtype=inp.dtype)

    if is_double_die_enabled():
        use_split = out_shape[0] > 1
        out = torch.ops.lpu.empty_with_format(
            out_shape,
            dtype=inp.dtype,
            device=inp.device,
            split_dim=0 if use_split else None,
            die_affinity=None if use_split else 0,
        )
    else:
        out = torch.empty(out_shape, dtype=inp.dtype, device=inp.device)

    rank = len(out_shape)
    in_last = in0_shape[-1]
    rep_last = sizes_shape[-1]
    out_last = out_shape[-1]
    outer_rows = math.prod(out_shape[:-1]) if rank > 1 else 1

    # Use contiguous 1D line_copy row-repeat whenever the innermost input dim is
    # wide enough to amortize row launches (eliminates GATHER_MD completely).
    if in_last >= 16 and (outer_rows >= 4 or rep_last <= 64):
        outer_rank = rank - 1
        block_last = min(1024, triton.next_power_of_2(in_last))
        grid = (triton.cdiv(in_last, block_last), outer_rows)
        kernel = _repeat_kernels.get_row(outer_rank)
        args = []
        if outer_rank > 0:
            args.extend(in0_strides[:-1])
            args.extend(out_shape[:-1])
            args.extend(in0_shape[:-1])
        with torch_device_fn.device(inp.device):
            kernel[grid](
                inp,
                out,
                *args,
                in_last,
                rep_last,
                out_last,
                BLOCK_LAST=block_last,
                num_warps=1,
                num_stages=1,
            )
        return out

    total = out.numel()
    tile = min(512, triton.next_power_of_2(total))
    grid = (triton.cdiv(total, tile),)

    kernel = _repeat_kernels.get(rank)
    with torch_device_fn.device(inp.device):
        kernel[grid](
            inp,
            out,
            *in0_strides,
            *out_shape,
            *in0_shape,
            total,
            tile_size=tile,
            num_warps=1,
            num_stages=1,
        )
    return out


def repeat(inp: torch.Tensor, sizes) -> torch.Tensor:
    logger.debug("GEMS_EVAS REPEAT")
    # EPU does not support i64 natively (RewriteDataType converts all i64 to
    # i32). Work around this by casting i64 <-> i32 transparently.
    is_int64 = inp.dtype == torch.int64
    if is_int64:
        inp = inp.to(torch.int32)

    out = _repeat_impl(inp, sizes)

    if is_int64:
        out = out.to(torch.int64)
    return out
