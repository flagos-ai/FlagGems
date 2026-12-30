import importlib
import logging
import math
import os
from typing import Any, Callable, List, Mapping, Tuple

import torch
import triton
import triton.language as tl

from flag_gems.utils import libentry
from flag_gems.utils.code_cache import code_cache_dir
from flag_gems.utils.code_utils import IndentedBuffer

logger = logging.getLogger(__name__)


def generate_imports(code: IndentedBuffer) -> IndentedBuffer:
    code.writeline("import triton")
    code.writeline("import triton.language as tl")
    code.writeline("from flag_gems.utils import libentry")
    code.writeline("from flag_gems.runtime import device as runtime_device")

    code.newline()
    code.newline()

    return code


def generate_index_copy_kernel(
    rank: int,
    kernel_name: str,
    code: IndentedBuffer,
) -> IndentedBuffer:
    # the decorators
    code.writeline("@libentry()")
    code.writeline("@triton.jit")

    # signature
    code.writeline(f"def {kernel_name}(")
    with code.indent():
        if rank > 0:
            code.writeline("index,")
            code.writeline("src,")
            code.writeline("out,")
            code.writeline("N,")
            code.writeline("inp_numel,")
            code.writeline("inp_stride_dim,")
            code.writeline("inp_shape_dim,")
            code.writeline("src_shape_dim,")
            code.writeline("delta,")

            stride_args = ", ".join(f"src_stride_{i}: int" for i in range(rank))
            code.writeline(f"{stride_args}, # stride for src")

            shape_args = ", ".join(f"src_shape_{i}: int" for i in range(rank))
            code.writeline(f"{shape_args}, # shape for src")

            code.writeline("BLOCK_SIZE: tl.constexpr,")
            code.writeline("ADDRESS_WIDE: tl.constexpr,")

        code.writeline("):")

        # Kernel Code
        with code.indent():
            code.writeline("pid = tl.program_id(axis=0)")
            code.writeline("offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)")
            code.writeline("mask = offsets < N")
            code.writeline(
                "offset_dtype: tl.constexpr = tl.int64 if ADDRESS_WIDE else tl.int32"
            )

            for i in range(rank - 1, -1, -1):
                code.writeline(f"src_offset{i} = offsets % src_shape_{i}")
                code.writeline(f"offsets = offsets // src_shape_{i}")
            code.newline()
            comp = [f"src_offset{i} * src_stride_{i}" for i in range(rank)]
            code.writeline(f"src_offset = {' + '.join(comp)}")

            code.writeline("pre_cal = (inp_stride_dim * src_shape_dim)")

            # index copy
            code.writeline("pre_idx = (src_offset // pre_cal).to(offset_dtype)")
            code.writeline(
                "dim_idx = (src_offset % pre_cal // inp_stride_dim).to(offset_dtype)"
            )
            code.writeline(
                "src_dim_idx = (tl.load(index + dim_idx, mask=mask, other=0)).to(offset_dtype)"
            )
            code.writeline(
                'assert src_dim_idx >= 0 and src_dim_idx < inp_shape_dim, "0 <= index < self.size(dim)"'
            )
            code.writeline(
                "input_idx = (src_offset + (delta * pre_idx + src_dim_idx - dim_idx) * inp_stride_dim).to(offset_dtype)"
            )

            code.writeline("input_mask = (input_idx >= 0) & (input_idx < inp_numel)")
            code.writeline("store_mask = mask & input_mask")
            code.writeline("src_val = tl.load(src + src_offset, mask=mask, other=0)")
            code.writeline("tl.store(out + input_idx, src_val, mask=store_mask)")

        code.newline()
        code.newline()
        return code


def parameter_for_wrapper() -> str:
    # out, index, src, dim, inp_stride_dim, src_shape_dim, delta, N, inp.numel()
    parameters: List[str] = []
    parameters.append("out")
    parameters.append("index")
    parameters.append("src")
    parameters.append("dim")
    parameters.append("inp_stride_dim")
    parameters.append("inp_shape_dim")
    parameters.append("src_shape_dim")
    parameters.append("delta")
    parameters.append("N")
    parameters.append("inp_numel")

    return ", ".join(parameters)


def generate_destination_passing_wrapper(
    rank: int,
    wrapper_name: str,
    kernel_name: str,
    code: IndentedBuffer,
) -> IndentedBuffer:
    parameters: str = parameter_for_wrapper()
    wrapper_signature: str = f"def {wrapper_name} ({parameters}):"
    code.writeline(wrapper_signature)

    with code.indent():
        code.writeline("src_strides = list(src.stride())")
        code.writeline("src_shapes = list(src.shape)")

        # kernel launch
        code.writeline("BLOCK_SIZE = 128")  # BLOCK_SIZE setting
        code.writeline("address_wide = True")
        code.writeline('if runtime_device.vendor_name == "evas":')
        with code.indent():
            # Dense coordinates bound every intermediate in the shared formula.
            # Include the padded lanes, dimension product and all stride args.
            code.writeline("expected_stride = 1")
            code.writeline("for size in out.shape[dim + 1:]:")
            with code.indent():
                code.writeline("expected_stride *= size")
            code.writeline("address_wide = not (")
            with code.indent():
                code.writeline("src.is_contiguous() and out.is_contiguous()")
                code.writeline("and inp_stride_dim == out.stride(dim)")
                code.writeline("and inp_stride_dim == expected_stride")
                code.writeline("and 0 <= N <= 2**31 - BLOCK_SIZE")
                code.writeline("and 0 <= inp_numel < 2**31")
                code.writeline("and 0 < inp_stride_dim < 2**31")
                code.writeline("and 0 < inp_shape_dim < 2**31")
                code.writeline("and 0 < src_shape_dim < 2**31")
                code.writeline("and inp_stride_dim * src_shape_dim < 2**31")
                code.writeline("and all(0 <= stride < 2**31 for stride in src_strides)")
            code.writeline(")")
        code.writeline("grid = (triton.cdiv(N, BLOCK_SIZE),)")
        kernel_launch: str = f"{kernel_name}[grid]("
        code.writeline(kernel_launch)
        with code.indent():
            code.writeline(
                "index, src, out, N, inp_numel, inp_stride_dim, inp_shape_dim, src_shape_dim, delta, "
            )
            if rank > 0:
                s = ", ".join(f"src_strides[{i}]" for i in range(rank))
                code.writeline(f"{s},")

                s = ", ".join(f"src_shapes[{i}]" for i in range(rank))
                code.writeline(f"{s},")
            code.writeline("BLOCK_SIZE=BLOCK_SIZE,")
            code.writeline("ADDRESS_WIDE=address_wide,")
        code.writeline(")")
        code.writeline("return out")

    return code


def generate_code(
    inputs: Tuple[Any],
    wrapper_name: str,
    kernel_name: str,
    code: IndentedBuffer,
) -> IndentedBuffer:
    # inputs: [out, index, src, dim, inp_stride_dim, inp_shape_dim, src_shape_dim, delta, N, inp.numel()]
    shape = inputs[2].shape
    rank = len(shape)

    code = generate_imports(code)
    code = generate_index_copy_kernel(rank, kernel_name, code)
    code = generate_destination_passing_wrapper(rank, wrapper_name, kernel_name, code)
    return code


class IndexCopyFunction:
    def __init__(self):
        self.pid = os.getpid()
        self.overloads: Mapping[str, Callable] = {}

    def __call__(self, *args, **kwargs):
        key = f"{self.arg_key(*args)}"
        if key in self.overloads:
            return self.overloads[key](*args, **kwargs)

        code = IndentedBuffer()
        code = generate_code(
            args,
            "_index_copy_wrapper",
            "_index_copy_jit_function",
            code,
        )

        file_name = f"index_copy_rank_{key}_pid_{self.pid}.py"

        try:
            with open(code_cache_dir() / file_name, "wt", encoding="utf-8") as f:
                f.write(code.getvalue())

            # load
            spec = importlib.util.spec_from_file_location(
                f"_gen_module_rank_{key}_pid_{self.pid}",
                f.name,
            )

            m = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(m)
            overload = getattr(m, "_index_copy_wrapper")
            self.overloads[key] = overload
        except Exception as e:
            raise RuntimeError(
                f"Failed to generate or load index_copy kernel: {e}"
            ) from e

        return overload(*args, **kwargs)

    def arg_key(self, *args):
        tensors = [item for item in args if torch.is_tensor(item)]
        max_rank = max(item.ndim for item in tensors)
        return max_rank


_index_copy_func = IndexCopyFunction()


_FALLBACK_KEYSET = torch._C.DispatchKeySet(
    torch._C.DispatchKey.CompositeExplicitAutograd
)


def _native_clone(inp):
    out = torch.ops.aten.clone.default.redispatch(  # allow-torch-compute: native non-recursive clone
        _FALLBACK_KEYSET, inp
    )
    return out


@libentry()
@triton.jit(do_not_specialize=["K", "inner"])
def _index_copy_dim0_contig_kernel(
    out,
    src,
    index,
    K,
    inner,
    BLOCK_INNER: tl.constexpr,
    BLOCK_P: tl.constexpr,
):
    p_base = tl.program_id(1) * BLOCK_P
    cols = tl.program_id(0) * BLOCK_INNER + tl.arange(0, BLOCK_INNER)
    valid = cols < inner
    for pi in range(BLOCK_P):
        k = p_base + pi
        if k < K:
            dst = tl.load(index + k).to(tl.int32)
            v = tl.load(src + k * inner + cols, mask=valid, other=0)
            tl.store(out + dst * inner + cols, v, mask=valid)


@libentry()
@triton.jit(do_not_specialize=["M", "N", "K"])
def _index_copy_last_dim_kernel(
    inp,
    out,
    index,
    src,
    M,
    N,
    K,
    INPLACE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid = tl.program_id(0)
    base_m = pid * BLOCK_M
    if not INPLACE:
        for i in range(BLOCK_M):
            m = base_m + i
            if m < M:
                out_row = m * N
                for col_start in range(0, N, BLOCK_N):
                    cols = col_start + tl.arange(0, BLOCK_N)
                    valid_n = cols < N
                    v = tl.load(inp + out_row + cols, mask=valid_n, other=0)
                    tl.store(out + out_row + cols, v, mask=valid_n)
    for k_start in range(0, K, BLOCK_K):
        ks = k_start + tl.arange(0, BLOCK_K)
        valid_k = ks < K
        dst_cols = tl.load(index + ks, mask=valid_k, other=0).to(tl.int32)
        for i in range(BLOCK_M):
            m = base_m + i
            if m < M:
                val = tl.load(src + m * K + ks, mask=valid_k, other=0)
                dst_off = tl.where(valid_k, m * N + dst_cols, 0)
                tl.store(out + dst_off, val, mask=valid_k)


def _select_copy_block_p(K: int) -> int:
    if K >= 512:
        return 16
    if K >= 128:
        return 4
    return 1


def _try_fast_index_copy(inp, dim, index, src, inplace):
    if (
        inp.ndim == 0
        or src.numel() == 0
        or inp.element_size() > 4
        or not inp.is_contiguous()
        or not src.is_contiguous()
        or not index.is_contiguous()
        or inp.storage_offset() != 0
        or src.storage_offset() != 0
        or index.storage_offset() != 0
        or inp.numel() > 2**31 - 1
        or src.numel() > 2**31 - 1
    ):
        return None
    outer = math.prod(inp.shape[:dim])
    dim_size = inp.size(dim)
    inner = math.prod(inp.shape[dim + 1 :])
    K = index.numel()
    idx_flat = index.reshape(-1)
    if outer == 1 and inner >= 32:
        out = inp if inplace else _native_clone(inp)
        block_inner = min(4096, max(64, triton.next_power_of_2(inner)))
        block_p = _select_copy_block_p(K)
        _index_copy_dim0_contig_kernel[
            (triton.cdiv(inner, block_inner), triton.cdiv(K, block_p))
        ](
            out,
            src,
            idx_flat,
            K,
            inner,
            BLOCK_INNER=block_inner,
            BLOCK_P=block_p,
            num_warps=1,
            num_stages=1,
        )
        return out
    if inner == 1:
        M, N = outer, dim_size
        if M >= 32:
            # Transpose (M, N) -> (N, M) so dim=0 updates use contiguous TE line_copy.
            out_t = inp.reshape(M, N).transpose(0, 1).contiguous()
            src_t = src.reshape(M, K).transpose(0, 1).contiguous()
            block_inner = min(4096, max(64, triton.next_power_of_2(M)))
            block_p = _select_copy_block_p(K)
            _index_copy_dim0_contig_kernel[
                (triton.cdiv(M, block_inner), triton.cdiv(K, block_p))
            ](
                out_t,
                src_t,
                idx_flat,
                K,
                M,
                BLOCK_INNER=block_inner,
                BLOCK_P=block_p,
                num_warps=1,
                num_stages=1,
            )
            res = out_t.transpose(0, 1).contiguous().reshape(inp.shape)
            if inplace:
                inp.copy_(res)
                return inp
            return res
        out = inp if inplace else torch.empty_like(inp)
        block_n = min(8192, max(64, triton.next_power_of_2(N)))
        block_k = min(2048, max(64, triton.next_power_of_2(K)))
        _index_copy_last_dim_kernel[(M,)](
            inp,
            out,
            idx_flat,
            src,
            M,
            N,
            K,
            INPLACE=inplace,
            BLOCK_M=1,
            BLOCK_N=block_n,
            BLOCK_K=block_k,
            num_warps=1,
            num_stages=1,
        )
        return out
    return None


def index_copy(inp, dim, index, src, *, _validated=False):
    logger.debug("GEMS_EVAS INDEX_COPY")
    if not _validated:
        assert ((0 <= index) * (index < inp.size(dim))).equal(
            torch.ones(tuple(index.shape), dtype=torch.bool, device=inp.device)
        ), "0 <= index < self.size(dim)"
    assert dim >= -inp.ndim and dim < inp.ndim, "Invalid dim"
    assert index.numel() == src.size(
        dim
    ), "The dimth dimension of source must have the same size as the length of index"
    assert (
        inp.ndim == src.ndim
    ), "Self and source should have the same number of dimensions"
    assert all(
        (inp.size(i) == src.size(i)) or i == dim for i in range(0, inp.ndim)
    ), "src.size(d) == self.size(d) for all dimensions d != dim"

    dim %= inp.ndim
    fast_out = _try_fast_index_copy(inp, dim, index, src, inplace=False)
    if fast_out is not None:
        return fast_out

    # Use native clone to avoid potential issues with FlagGems copy_ dispatch
    out = _native_clone(inp)

    inp_stride_dim = inp.stride(dim)
    src_shape_dim = src.size(dim)
    inp_shape_dim = inp.size(dim)
    delta = inp.size(dim) - src_shape_dim
    N = src.numel()

    _index_copy_func(
        out,
        index,
        src,
        dim,
        inp_stride_dim,
        inp_shape_dim,
        src_shape_dim,
        delta,
        N,
        inp.numel(),
    )
    return out


def index_copy_(inp, dim, index, src, *, _validated=False):
    logger.debug("GEMS_EVAS INDEX_COPY_")
    if not _validated:
        assert ((0 <= index) * (index < inp.size(dim))).equal(
            torch.ones(tuple(index.shape), dtype=torch.bool, device=inp.device)
        ), "0 <= index < self.size(dim)"
    assert dim >= -inp.ndim and dim < inp.ndim, "Invalid dim"
    assert index.numel() == src.size(
        dim
    ), "The dimth dimension of source must have the same size as the length of index"
    assert (
        inp.ndim == src.ndim
    ), "Self and source should have the same number of dimensions"
    assert all(
        (inp.size(i) == src.size(i)) or i == dim for i in range(0, inp.ndim)
    ), "src.size(d) == self.size(d) for all dimensions d != dim"

    dim %= inp.ndim
    fast_out = _try_fast_index_copy(inp, dim, index, src, inplace=True)
    if fast_out is not None:
        return fast_out

    inp_stride_dim = inp.stride(dim)
    src_shape_dim = src.size(dim)
    inp_shape_dim = inp.size(dim)
    delta = inp.size(dim) - src_shape_dim
    N = src.numel()

    _index_copy_func(
        inp,
        index,
        src,
        dim,
        inp_stride_dim,
        inp_shape_dim,
        src_shape_dim,
        delta,
        N,
        inp.numel(),
    )
    return inp
