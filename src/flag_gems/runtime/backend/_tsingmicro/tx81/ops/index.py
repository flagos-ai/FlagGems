import importlib
import logging
import os
from typing import Any, Callable, List, Mapping, Tuple

import torch
import triton
import triton.language as tl

from flag_gems.utils.code_cache import code_cache_dir
from flag_gems.utils.code_utils import IndentedBuffer, write_atomic

from .contiguous import contiguous

logger = logging.getLogger(__name__)

# TSM_FORCE_CUDAGRAPH: when set, index never falls back to CPU for advanced
# indexing (full on-device path incl. bool masks / broadcast / transpose),
# so the op graph can be captured by CUDA Graph.
_FORCE_CUDAGRAPH = os.environ.get("TSM_FORCE_CUDAGRAPH") is not None

_INT_INDEX_DTYPES = (torch.int32, torch.int64, torch.long, torch.int)
# inp larger than this uses device-native aten.index; smaller tensors use CPU fallback.
_INDEX_CPU_FALLBACK_MAX_BYTES = int(
    os.environ.get("FLAGGEMS_INDEX_CPU_FALLBACK_MAX_BYTES", str(1 << 30))
)


def _inp_nbytes(inp: torch.Tensor) -> int:
    return inp.numel() * inp.element_size()


def _native_index(inp: torch.Tensor, indices: list) -> torch.Tensor:
    """Device-native aten.index (avoid CPU round-trip on large tensors)."""
    return torch.ops.aten.index(inp, indices)


def _tail_dense_from(inp: torch.Tensor, start_dim: int) -> bool:
    """True when inp[..., *] from ``start_dim`` is a packed contiguous tail."""
    if start_dim >= inp.ndim:
        return True
    stride = inp.stride()
    shape = inp.shape
    step = 1
    for d in range(inp.ndim - 1, start_dim - 1, -1):
        if stride[d] != step:
            return False
        step *= shape[d]
    return True


def _try_fast_leading_two(inp: torch.Tensor, indices: list):
    """Fast path for ``inp[i0, i1]`` (QSA paged gather: cache[phys, page_offset]).

    Folds the first two axes into a linear dim0 gather and reuses
    ``index_select``'s 16-CTA kernel. Supports fat page stride
    (``stride0 > shape1 * stride1``), e.g. field ``[40960,512,1,256]``
    with ``stride0=262144``.
    """
    if len(indices) != 2:
        return None
    i0, i1 = indices[0], indices[1]
    if i0 is None or i1 is None:
        return None
    if i0.dtype not in _INT_INDEX_DTYPES or i1.dtype not in _INT_INDEX_DTYPES:
        return None
    if inp.ndim < 2:
        return None
    if not _tail_dense_from(inp, start_dim=2):
        return None

    s0 = int(inp.stride(0))
    s1 = int(inp.stride(1))
    if s1 <= 0 or s0 % s1 != 0:
        return None
    page_span = s0 // s1
    if page_span < int(inp.shape[1]):
        return None

    try:
        i0b, i1b = torch.broadcast_tensors(i0, i1)
    except RuntimeError:
        return None

    flat_idx = (
        i0b.to(dtype=torch.int64) * page_span + i1b.to(dtype=torch.int64)
    ).reshape(-1)
    flat_idx = flat_idx.contiguous()

    tail_shape = tuple(inp.shape[2:])
    n_rows = (int(inp.shape[0]) - 1) * page_span + int(inp.shape[1])
    if n_rows <= 0:
        return None

    from .index_select import dim0_rows_are_dense, index_select

    if tail_shape:
        row_view = inp.as_strided(
            size=(n_rows, *tail_shape),
            stride=(s1, *inp.stride()[2:]),
        )
        if not dim0_rows_are_dense(row_view):
            return None
        out = index_select(row_view, 0, flat_idx)
        return out.view(*i0b.shape, *tail_shape)

    # 2D inp[i0, i1] → scalar cells (e.g. block_table[req, page]).
    # index_select dim0 on a dense [n_rows, 1] view.
    row_view2 = inp.as_strided(size=(n_rows, 1), stride=(s1, 1))
    if not dim0_rows_are_dense(row_view2):
        return None
    out = index_select(row_view2, 0, flat_idx).reshape(-1)
    return out.view(*i0b.shape)


def _try_fast_dim0(inp, indices):
    """Reuse index_select 16-CTA gather for common advanced-index patterns."""
    fast2 = _try_fast_leading_two(inp, indices)
    if fast2 is not None:
        return fast2

    if len(indices) != 1:
        return None
    index = indices[0]
    if index is None:
        return None
    if index.dtype not in _INT_INDEX_DTYPES:
        return None
    from .index_select import dim0_rows_are_dense, index_select

    if not dim0_rows_are_dense(inp):
        return None

    # Multi-dim index (e.g. [B,T] gather on embedding [V,H]): flatten → select → view.
    # Profiler hotspot: inp[1048576,64] bf16 with 2D indices fell to CPU (~52ms) when
    # we rejected ndim>1.
    index_shape = tuple(index.shape)
    flat = index.reshape(-1) if index.ndim != 1 else index
    if not flat.is_contiguous():
        flat = flat.contiguous()
    out = index_select(inp, 0, flat)
    if index.ndim == 1:
        return out
    return out.view(*index_shape, *inp.shape[1:])


def _try_fast_2d_dim0(inp, indices):
    """Backward-compatible alias."""
    return _try_fast_dim0(inp, indices)


def _fallback_cpu(inp, indices):
    """Mirror torch_txda PrivateUse1 index backend fallback (same idea as index_select)."""
    device = inp.device
    indices_cpu = [None if idx is None else idx.cpu() for idx in indices]
    out = torch.ops.aten.index(inp.cpu(), indices_cpu)
    return out.to(device=device, non_blocking=False)


def get_max_rank_shape(indices: List[torch.Tensor]) -> List[int]:
    # Filter out None values (basic indexing markers)
    tensor_indices = [idx for idx in indices if idx is not None]
    if len(tensor_indices) == 0:
        return []
    max_rank = max([len(index.shape) for index in tensor_indices])
    shape = [0 for _ in range(max_rank)]
    for i in range(max_rank):
        max_num = 0
        for index in tensor_indices:
            axis = len(index.shape) - 1 - i
            if axis >= 0:
                max_num = max(max_num, index.shape[axis])  #
        shape[max_rank - 1 - i] = max_num
    return shape


def broadcast_indices(indices, target_shape):
    for i, index in enumerate(indices):
        if index is not None and tuple(index.shape) != tuple(target_shape):
            indices[i] = torch.broadcast_to(index, target_shape)


def generate_imports(code: IndentedBuffer) -> IndentedBuffer:
    code.writeline("import triton")
    code.writeline("import triton.language as tl")
    code.newline()
    code.writeline("from flag_gems.utils import libentry, libtuner")
    code.writeline("from flag_gems import runtime")
    code.writeline("from flag_gems.utils.shape_utils import volume")
    code.writeline("from flag_gems.utils import triton_lang_extension as tle")

    code.newline()
    code.newline()
    return code


def generate_index_kernel(
    inp_rank, indices_len, index_rank, kernel_name: str, code: IndentedBuffer
):
    code.writeline("@libentry()")
    code.writeline("@libtuner(")
    with code.indent():
        code.writeline('configs=runtime.get_tuned_config("index"),')
        code.writeline('key=["M", "N"],')
        code.writeline('strategy=["align32", "align32"],')
        code.writeline("warmup=1,")
        code.writeline("rep=2,")
    code.writeline(")")
    code.writeline("@triton.jit")
    code.writeline(f"def {kernel_name}(")
    with code.indent():
        args = ["input_ptr,"]
        args += [f"indices{i}_ptr," for i in range(indices_len)]
        args += ["out_ptr,"]
        args += [f"input_shape{i}," for i in range(inp_rank)]
        for i in range(indices_len):
            args += [f"indices{i}_shape{j}," for j in range(index_rank)]
        args += [f"input_stride{i}," for i in range(inp_rank)]
        for i in range(indices_len):
            args += [f"indices{i}_stride{j}," for j in range(index_rank)]
        args += [f"out_stride{i}," for i in range(index_rank + inp_rank - indices_len)]
        args += [
            "M,",
            "N,",
            "BLOCK_SIZE0: tl.constexpr,",
            "BLOCK_SIZE1: tl.constexpr,",
        ]
        code.writelines(args)
    code.writeline("):")

    with code.indent():
        code.writeline("pid0 = tle.program_id(axis=0)")
        code.writeline("pid1 = tle.program_id(axis=1)")
        code.writeline(
            "offset0 = pid0.to(tl.int64)* BLOCK_SIZE0 + tl.arange(0, BLOCK_SIZE0).to(tl.int64)[:, None]"
        )
        if inp_rank == indices_len:
            code.writeline(
                "offset1 = pid1.to(tl.int64) * 1 + tl.arange(0, 1).to(tl.int64)[None, :]"
            )
        else:
            code.writeline(
                "offset1 = pid1.to(tl.int64) * BLOCK_SIZE1 + tl.arange(0, BLOCK_SIZE1).to(tl.int64)[None, :]"
            )
        code.newline()
        code.writeline("cur_idx = offset0")
        for i in range(index_rank - 1, -1, -1):
            code.writeline(f"indices_idx{i} = cur_idx % indices0_shape{i}")
            code.writeline(f"cur_idx = cur_idx // indices0_shape{i}")
        code.newline()
        code.writeline("cur_idx = offset1")
        for i in range(inp_rank - 1, indices_len - 1, -1):
            code.writeline(f"input_idx{i} = cur_idx % input_shape{i}")
            code.writeline(f"cur_idx = cur_idx // input_shape{i}")
        code.newline()
        code.writeline("mask0 = offset0 < M")
        for i in range(indices_len):
            comp = [f"indices_idx{j} * indices{i}_stride{j}" for j in range(index_rank)]
            code.writeline(
                f"cur_index{i} = tl.load(indices{i}_ptr + {' + '.join(comp)}, mask=mask0, other=0)"
            )
        code.newline()
        index_mask = [
            f"(cur_index{i} >= 0) & (cur_index{i} < input_shape{i})"
            for i in range(indices_len)
        ]
        code.writeline(f"index_mask = {' & '.join(index_mask)}")
        code.writeline("mask1 = offset1 < N")
        code.writeline("mask = index_mask & mask0 & mask1")
        code.newline()
        comp = [f"cur_index{i} * input_stride{i}" for i in range(indices_len)]
        comp += [
            f"input_idx{i} * input_stride{i}" for i in range(indices_len, inp_rank)
        ]
        code.writeline(f"input_offset = {' + '.join(comp)}")
        comp = [f"indices_idx{i} * out_stride{i}" for i in range(index_rank)]
        comp += [
            f"input_idx{indices_len + i} * out_stride{index_rank + i}"
            for i in range(inp_rank - indices_len)
        ]
        code.writeline(f"out_offset = {' + '.join(comp)}")
        code.newline()
        code.writeline("cur_value = tl.load(input_ptr + input_offset , mask = mask)")
        code.writeline("tl.store(out_ptr + out_offset, cur_value, mask=mask)")

    code.newline()
    code.newline()
    return code


def generate_index_wrapper(
    inp_rank,
    indices_len,
    index_rank,
    wrapper_name: str,
    kernel_name: str,
    code: IndentedBuffer,
):
    code.writeline(f"def {wrapper_name}(input, indices, out):")
    with code.indent():
        code.writeline("input_shape = input.shape")
        code.writeline("input_stride = input.stride()")
        for i in range(indices_len):
            code.writeline(f"indices{i}_shape = indices[{i}].shape")
            code.writeline(f"indices{i}_stride = indices[{i}].stride()")
        code.writeline("out_shape = out.shape")
        code.writeline("out_stride = out.stride()")
        code.writeline("M = indices[0].numel()")
        code.writeline(f"N = volume(input_shape[{indices_len}: ])")
        code.newline()
        code.writeline("grid = lambda meta: (")
        with code.indent():
            code.writeline("triton.cdiv(M, meta['BLOCK_SIZE0']), ")
            code.writeline("triton.cdiv(N, meta['BLOCK_SIZE1']), ")
        code.writeline(")")
        code.newline()
        code.writeline(f"{kernel_name}[grid](")
        with code.indent():
            args = ["input,"]
            args += [f"indices[{i}]," for i in range(indices_len)]
            args += ["out,"]
            args += [f"input_shape[{i}]," for i in range(inp_rank)]
            for i in range(indices_len):
                args += [f"indices{i}_shape[{j}]," for j in range(index_rank)]
            args += [f"input_stride[{i}]," for i in range(inp_rank)]
            for i in range(indices_len):
                args += [f"indices{i}_stride[{j}]," for j in range(index_rank)]
            args += [
                f"out_stride[{i}]," for i in range(index_rank + inp_rank - indices_len)
            ]
            args += ["M,", "N,"]
            code.writelines(args)
        code.writeline(")")
        code.writeline("return input")
    code.newline()
    code.newline()
    return code


def generate_code(
    inputs: Tuple[Any],
    wrapper_name: str,
    kernel_name: str,
    code: IndentedBuffer,
):
    inp_rank = inputs[0].ndim
    # Filter out None values to get actual tensor indices
    tensor_indices = [idx for idx in inputs[1] if idx is not None]
    indices_len = len(tensor_indices)
    if indices_len == 0:
        raise ValueError("At least one non-None index tensor is required")
    index_rank = tensor_indices[0].ndim
    code = generate_imports(code)
    generate_index_kernel(inp_rank, indices_len, index_rank, kernel_name, code)
    generate_index_wrapper(
        inp_rank, indices_len, index_rank, wrapper_name, kernel_name, code
    )
    return code


class IndexFunction:
    def __init__(self):
        self.pid = os.getpid()
        self.overloads: Mapping[str, Callable] = {}

    def __call__(self, *args, **kwargs):
        inp, tensor_indices, out = args
        full_args = (inp, tensor_indices)

        key = self.arg_key(*full_args)
        if key in self.overloads:
            overload = self.overloads[key]
        else:
            code = IndentedBuffer()
            code = generate_code(
                full_args,
                "_index_wrapper",
                "_index_jit_function",
                code,
            )

            file_name = f"index_{key}.py"
            file_path = code_cache_dir() / file_name
            write_atomic(file_path, code.getvalue())

            spec = importlib.util.spec_from_file_location(
                f"_gen_module_rank_{key}",
                file_path,
            )

            m = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(m)
            overload = getattr(m, "_index_wrapper")
            self.overloads[key] = overload

        return overload(*args)

    def arg_key(self, *args, **kwargs):
        inp, tensor_indices = args[0], args[1]
        inp_rank = inp.ndim
        indices_len = len(tensor_indices)
        if indices_len == 0:
            index_rank = 0
        else:
            index_rank = tensor_indices[0].ndim
        return f"inp_rank_{inp_rank}_indices_len_{indices_len}_index_rank_{index_rank}"


_index_func = IndexFunction()


def _cudagraph_index(inp, indices):
    """On-device-only advanced indexing path (TSM_FORCE_CUDAGRAPH).

    Mirrors PyTorch's meta implementation: bool/int8 masks are converted to
    long indices, tensor indices are broadcast together, non-contiguous
    index subspaces are gathered through a permute, and every intermediate
    stays on device (contiguous materializes dense copies) — no
    CPU round-trip anywhere.
    """
    original_indices = list(indices)  # Save original indices for later checks
    indices = list(indices)

    if not indices:
        raise ValueError("at least one index must be provided")

    fast = _try_fast_dim0(inp, indices)
    if fast is not None:
        return fast

    indices = [
        (
            index.to(inp.device)
            if index is not None and index.device != inp.device
            else index
        )
        for index in indices
    ]

    # Step 1: Process indices (convert bool/int8 to long, handle None)
    # Following PyTorch meta implementation
    processed_indices = []
    for i, index in enumerate(indices):
        if index is not None:
            # Check dtype
            if index.dtype in [torch.int8, torch.bool]:
                # Convert boolean/int8 mask to long indices
                nonzero = index.nonzero()
                k = len(processed_indices)
                if k + index.ndim > inp.ndim:
                    raise IndexError(
                        f"too many indices for tensor of dimension {inp.ndim}"
                    )
                # Check shape matches
                for j in range(index.ndim):
                    if index.shape[j] != inp.shape[k + j]:
                        raise IndexError(
                            f"The shape of the mask {index.shape} at index {i} "
                            f"does not match the shape of the indexed tensor {inp.shape} at dimension {k + j}"
                        )
                # Extract indices from nonzero
                for j in range(index.ndim):
                    processed_indices.append(nonzero.select(1, j))
            elif index.dtype in [torch.long, torch.int, torch.int32, torch.int64]:
                processed_indices.append(index)
            else:
                raise TypeError(
                    "tensors used as indices must be long, int, byte or bool tensors"
                )
        else:
            processed_indices.append(None)

    indices = processed_indices

    # Check indices count
    if len(indices) > inp.ndim:
        raise IndexError(
            f"too many indices for tensor of dimension {inp.ndim} (got {len(indices)})"
        )

    # Save for later use
    has_any_tensor = any(idx is not None for idx in indices)
    starts_with_none = indices[0] is None if indices else False

    # Step 2: Broadcast indices (only tensor indices, not None)
    tensor_indices = [idx for idx in indices if idx is not None]
    if tensor_indices:
        # Broadcast all tensor indices together
        if len(tensor_indices) > 1:
            tensor_indices = list(torch.broadcast_tensors(*tensor_indices))
        # Update indices list with broadcasted tensors
        tensor_idx = 0
        for i in range(len(indices)):
            if indices[i] is not None:
                indices[i] = tensor_indices[tensor_idx]
                tensor_idx += 1

    # Step 3: Add missing None indices (pad to input.ndim)
    while len(indices) < inp.ndim:
        indices.append(None)

    # Step 4: Check if has contiguous subspace
    # (all non-None tensors are adjacent)
    state = 0
    has_contiguous_subspace = False
    for index in indices:
        if state == 0:
            if index is not None:
                state = 1
        elif state == 1:
            if index is None:
                state = 2
        else:
            if index is not None:
                break
    else:
        has_contiguous_subspace = True

    # Transpose if not contiguous OR starts with None (and has tensor indices)
    need_post_process = False
    first_tensor_dim = None
    if not has_contiguous_subspace or (starts_with_none and has_any_tensor):
        dims = []
        transposed_indices = []
        # First add all non-None index positions
        for i, index in enumerate(indices):
            if index is not None:
                dims.append(i)
                transposed_indices.append(index)
        # Then add all None positions
        for i, index in enumerate(indices):
            if index is None:
                dims.append(i)
                transposed_indices.append(index)
        # Permute input
        inp = inp.permute(dims)
        indices = transposed_indices

        # Check if we need post-processing
        # (only when originally started with None and was contiguous)
        if starts_with_none and has_any_tensor and has_contiguous_subspace:
            need_post_process = True
            # Find first tensor dimension in original indices
            for i, idx in enumerate(original_indices):
                if idx is not None:
                    first_tensor_dim = i
                    break

    # Step 5: Now indices have contiguous subspace (after potential transpose)
    # Calculate output shape: before_shape + replacement_shape + after_shape
    before_shape = []
    after_shape = []
    replacement_shape = []

    for dim, index in enumerate(indices):
        if index is None:
            if replacement_shape:
                # None after tensor indices -> goes to after_shape
                after_shape.append(inp.shape[dim])
            else:
                # None before tensor indices -> goes to before_shape
                before_shape.append(inp.shape[dim])
        else:
            # First tensor index determines replacement_shape
            if not replacement_shape:
                replacement_shape = list(index.shape)

    # Step 6: Build output shape and create output tensor
    out_shape = before_shape + replacement_shape + after_shape
    out = torch.empty(out_shape, dtype=inp.dtype, device=inp.device)

    # Step 7: Handle empty tensor case
    if inp.numel() == 0:
        return contiguous(out)

    # Step 8: Extract only tensor indices for kernel
    tensor_indices = [idx for idx in indices if idx is not None]
    if not tensor_indices:
        # All None, just reshape
        return contiguous(inp.view(*out_shape))

    # Step 9: Call kernel with tensor indices
    _index_func(inp, tensor_indices, out)

    # Step 10: Post-process if needed (for originally contiguous tensor indices starting with None)
    if need_post_process:
        # Calculate index_rank from the first tensor index
        index_rank = tensor_indices[0].ndim
        # Create permutation order to move broadcast dimensions to correct position
        pre_dims = list(range(index_rank, index_rank + first_tensor_dim))
        broadcast_dims = list(range(index_rank))
        post_dims = list(range(index_rank + first_tensor_dim, out.ndim))
        new_order = pre_dims + broadcast_dims + post_dims
        out = out.permute(new_order)

    return contiguous(out)


def _index_forward_impl(inp, indices):
    if _FORCE_CUDAGRAPH:
        return _cudagraph_index(inp, indices)
    indices = list(indices)

    if not indices:
        raise ValueError("at least one index must be provided")

    fast = _try_fast_dim0(inp, indices)
    if fast is not None:
        return fast
    # if _inp_nbytes(inp) > _INDEX_CPU_FALLBACK_MAX_BYTES:
    #     return _native_index(inp, indices)
    return _fallback_cpu(inp, indices)


@triton.jit
def _is_start_kernel(rows_ptr, is_start_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    r = tl.load(rows_ptr + offs, mask=mask, other=0)
    has_prev = offs > 0
    r_prev = tl.load(rows_ptr + offs - 1, mask=mask & has_prev, other=0)
    diff = r != r_prev
    s = tl.where(has_prev, diff.to(tl.int32), 1)
    tl.store(is_start_ptr + offs, s, mask=mask)


@triton.jit
def _seg_sum_kernel(
    g_ptr, starts_ptr, ends_ptr, rows_ptr, out_ptr, R, BLOCK: tl.constexpr
):
    k = tl.program_id(0)
    blk = tl.program_id(1)
    offs = blk * BLOCK + tl.arange(0, BLOCK)
    mask = offs < R
    s = tl.load(starts_ptr + k)
    e = tl.load(ends_ptr + k)
    row = tl.load(rows_ptr + k).to(tl.int64)
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for i in range(s, e):
        acc += tl.load(g_ptr + i.to(tl.int64) * R + offs, mask=mask, other=0.0)
    tl.store(out_ptr + row * R + offs, acc, mask=mask)


def _scatter_add_rows(grad_flat, row_offsets, num_rows):
    """out[row_offsets[i]] += grad_flat[i] without atomics.

    Sorts the source rows by target row so equal targets become contiguous,
    then takes the difference of a prefix sum over the sorted rows. This is
    much faster than the ``index_put_(accumulate=True)`` kernel, which is
    serialised on duplicate indices on this backend.
    """
    import flag_gems

    n, row_numel = grad_flat.shape
    sorted_rows, order = flag_gems.sort(row_offsets)
    grad_sorted = _index_forward_impl(grad_flat, [order])
    is_start = torch.empty(n, dtype=torch.int32, device=grad_flat.device)
    BLOCK = 1024
    _is_start_kernel[(triton.cdiv(n, BLOCK),)](sorted_rows, is_start, n, BLOCK=BLOCK)
    starts = flag_gems.nonzero(is_start).reshape(-1).to(torch.int64)
    ends = torch.cat(
        [starts[1:], torch.full((1,), n, dtype=torch.int64, device=grad_flat.device)]
    )
    rows = _index_forward_impl(sorted_rows.unsqueeze(1), [starts.unsqueeze(1)]).reshape(
        -1
    )
    out = torch.zeros(
        (num_rows, row_numel), dtype=grad_flat.dtype, device=grad_flat.device
    )
    _seg_sum_kernel[(starts.shape[0], triton.cdiv(row_numel, BLOCK))](
        grad_sorted, starts, ends, rows, out, row_numel, BLOCK=BLOCK
    )
    return out


def index_backward(grad_output, indices, input_size):
    """Scatter the output gradient back to the indexed rows, accumulating on
    duplicate indices to match ``torch.ops.aten.index`` autograd."""
    logger.debug("GEMS_TSINGMICRO_TX81 INDEX_BACKWARD")
    compute_dtype = (
        torch.float32
        if grad_output.dtype in (torch.float16, torch.bfloat16)
        else grad_output.dtype
    )
    grad = grad_output.to(compute_dtype).contiguous()
    tensors = [t for t in indices if t is not None]
    if (
        not tensors
        or any(t is None for t in indices[: len(tensors)])
        or len(tensors) != len(indices)
    ):
        from .index_put import index_put_

        inp = torch.zeros(input_size, dtype=compute_dtype, device=grad.device)
        return index_put_(inp, list(indices), grad, accumulate=True).to(
            grad_output.dtype
        )

    broadcasted = torch.broadcast_tensors(*tensors)
    bshape = tuple(broadcasted[0].shape)
    idx_numel = 1
    for s in bshape:
        idx_numel *= s
    tail = tuple(input_size[len(tensors) :])
    row_numel = 1
    for s in tail:
        row_numel *= s
    num_rows = 1
    for s in input_size[: len(tensors)]:
        num_rows *= s

    grad_flat = grad.reshape(idx_numel, row_numel)
    row_offsets = torch.zeros(bshape, dtype=torch.int64, device=grad.device)
    row_stride = 1
    for dim in range(len(tensors) - 1, -1, -1):
        row_offsets = row_offsets + broadcasted[dim].to(torch.int64) * row_stride
        row_stride *= input_size[dim]
    row_offsets = row_offsets.reshape(-1)

    if idx_numel == 0 or row_numel == 0:
        return torch.zeros(input_size, dtype=grad_output.dtype, device=grad.device)

    out = _scatter_add_rows(grad_flat, row_offsets, num_rows)
    return out.reshape(input_size).to(grad_output.dtype)


class IndexFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, inp, indices):
        ctx.save_for_backward(inp)
        ctx.indices = list(indices)
        ctx.input_size = tuple(inp.shape)
        return _index_forward_impl(inp, indices)

    @staticmethod
    def backward(ctx, grad_output):
        return index_backward(grad_output, ctx.indices, ctx.input_size), None


def index(inp, indices):
    logger.debug("GEMS_TSINGMICRO_TX81 INDEX")
    if torch.is_grad_enabled() and inp.requires_grad:
        return IndexFunction.apply(inp, list(indices))
    return _index_forward_impl(inp, indices)
