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
import logging
import os
from typing import Any, Callable, List, Mapping, Tuple

import torch

from flag_gems.utils.code_cache import code_cache_dir
from flag_gems.utils.code_utils import IndentedBuffer, write_atomic

logger = logging.getLogger(__name__)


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
    code.writeline("import torch")
    code.writeline("import triton")
    code.writeline("import triton.language as tl")
    code.newline()
    code.writeline("from flag_gems.utils import libentry")
    code.writeline("from flag_gems.utils.shape_utils import volume")
    code.writeline("from flag_gems.utils import triton_lang_extension as ext")
    code.newline()
    code.writeline("from flag_gems.utils.tensor_wrapper import StridedBuffer")
    code.writeline("_has_strided_buffer = True")

    code.newline()
    code.writeline("# GCU300 hardware limits")
    code.writeline("_GCU_MMU_SOFT = 512 * 1024 * 1024  # 512MB")
    code.writeline("_GCU_MMU_HARD = 766 * 1024 * 1024  # 766MB")
    code.writeline("_GCU_MAX_GRID = 65535")
    code.writeline("_GCU_MAX_GRID_Y = 255")
    code.newline()
    code.writeline("def _gcu_max_block(stride, budget, esz):")
    with code.indent():
        code.writeline("if stride == 0:")
        with code.indent():
            code.writeline("return 1024")
        code.writeline(
            "return max(1, 1 << ((budget // esz // stride + 1).bit_length() - 1))"
        )
    code.newline()
    code.newline()
    return code


def generate_index_kernel(
    inp_rank, indices_len, index_rank, kernel_name: str, code: IndentedBuffer
):
    code.writeline("@libentry()")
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
            "m_offset,",
            "n_offset,",
        ]
        args += [f"indices{i}_empty: tl.constexpr," for i in range(indices_len)]
        args += [f"indices{i}_safe_ptr," for i in range(indices_len)]
        args += [
            "BLOCK_SIZE0: tl.constexpr,",
            "BLOCK_SIZE1: tl.constexpr,",
        ]
        code.writelines(args)
    code.writeline("):")

    with code.indent():
        code.writeline("pid0 = tl.program_id(axis=0)")
        code.writeline("pid1 = tl.program_id(axis=1)")
        code.writeline(
            "offset0 = pid0 * BLOCK_SIZE0 + tl.arange(0, BLOCK_SIZE0)[:, None]"
        )
        if inp_rank == indices_len:
            code.writeline("offset1 = pid1 * 1 + tl.arange(0, 1)[None, :]")
        else:
            code.writeline(
                "offset1 = pid1 * BLOCK_SIZE1 + tl.arange(0, BLOCK_SIZE1)[None, :]"
            )
        code.newline()
        code.writeline("cur_idx = offset0")
        for i in range(index_rank - 1, -1, -1):
            code.writeline(f"indices_idx{i} = cur_idx % indices0_shape{i}")
            code.writeline(f"cur_idx = cur_idx // indices0_shape{i}")
        code.newline()
        code.writeline("cur_idx = offset1 + n_offset")
        for i in range(inp_rank - 1, indices_len - 1, -1):
            code.writeline(f"input_idx{i} = cur_idx % input_shape{i}")
            code.writeline(f"cur_idx = cur_idx // input_shape{i}")
        code.newline()
        code.writeline("mask0 = offset0 < M")
        # GCU hardware validates addresses at instruction issue time, before mask.
        # When indices tensor is empty (null pointer), substitute input_ptr as safe
        # address and force mask to False to prevent null pointer access.
        for i in range(indices_len):
            code.writeline(
                f"_idx_ptr{i} = tl.where(indices{i}_empty != 0, indices{i}_safe_ptr, indices{i}_ptr)"
            )
            code.writeline(f"_idx_mask{i} = mask0 & (indices{i}_empty == 0)")
        for i in range(indices_len):
            comp = [f"indices_idx{j} * indices{i}_stride{j}" for j in range(index_rank)]
            code.writeline(
                f"cur_index{i} = tl.load(_idx_ptr{i} + {' + '.join(comp)}, mask=_idx_mask{i}, other=0)"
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
        # GCU hardware validates addresses at instruction issue time, before mask.
        # Clamp indices to valid range to prevent invalid address computation.
        for i in range(indices_len):
            code.writeline(
                f"safe_index{i} = tl.where(cur_index{i} >= 0, "
                f"tl.minimum(cur_index{i}, input_shape{i} - 1), 0)"
            )
        comp = [f"safe_index{i} * input_stride{i}" for i in range(indices_len)]
        comp += [
            f"input_idx{i} * input_stride{i}" for i in range(indices_len, inp_rank)
        ]
        code.writeline(f"input_offset = {' + '.join(comp)}")
        # indices_idx{i} is relative to M-chunk; add m_offset for absolute position
        comp = ["(indices_idx0 + m_offset) * out_stride0"]
        comp += [f"indices_idx{i} * out_stride{i}" for i in range(1, index_rank)]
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
        # --- dtype conversion (int64 -> int32 for GCU300) ---
        code.writeline("# convert all the inputs to int32 only if they are int64")
        code.writeline("if input.dtype == torch.int64:")
        code.writeline("  if _has_strided_buffer and isinstance(input, StridedBuffer):")
        code.writeline("    input.convert_to_int32()")
        code.writeline("  else:")
        code.writeline("    input = input.to(torch.int32)")
        for i in range(indices_len):
            code.writeline(
                f"if indices[{i}] is not None and indices[{i}].dtype == torch.int64:"
            )
            code.writeline(f"   indices[{i}] = indices[{i}].to(torch.int32)")
        code.writeline("out_int64 = None")
        code.writeline("if out.dtype == torch.int64:")
        code.writeline("  out_int64 = out")
        code.writeline("  out = out.to(torch.int32)")
        code.newline()

        # --- safe dummy buffers for null pointer protection on GCU ---
        # Same dtype as each indices tensor so tl.where can select between them.
        for i in range(indices_len):
            code.writeline(
                f"_safe_buf{i} = torch.zeros(1, dtype=indices[{i}].dtype, device=indices[{i}].device)"
            )
        code.newline()

        # --- shape/stride setup ---
        code.writeline("input_shape = input.shape")
        code.writeline("input_stride = input.stride()")
        for i in range(indices_len):
            code.writeline(f"indices{i}_shape = indices[{i}].shape")
            code.writeline(f"indices{i}_stride = indices[{i}].stride()")
        code.writeline("out_shape = out.shape")
        code.writeline("out_stride = out.stride()")
        code.writeline("M = indices[0].numel()")
        code.writeline(f"N = volume(input_shape[{indices_len}: ])")
        code.writeline("element_size = input.element_size()")
        code.newline()

        # --- BLOCK_SIZE0 = 1 (required for indirect indexing on GCU) ---
        # safe_index is an indirect index loaded from the indices tensor.
        # Its value range is [0, input_shape-1], so the MMU span for
        # indexed dims is (shape-1)*stride*element_size, independent of
        # BLOCK_SIZE0. Setting BLOCK_SIZE0=1 makes each block touch
        # exactly 1 row, so indexed dims contribute 0 to per-block span.
        code.writeline("BLOCK_SIZE0 = 1")
        code.newline()

        # --- BLOCK_SIZE1: auto-select from MMU budget ---
        # Only non-indexed (direct/contiguous) dims contribute to MMU span:
        #   span = sum(stride_i * (BLOCK_i - 1)) * element_size
        # For BLOCK_SIZE0=1, indexed dims contribute 0.
        # For non-indexed dims, we use a single BLOCK_SIZE1 for all of them.
        # Compute the effective stride sum for non-indexed dims.
        code.writeline("_mmu_stride_sum = 0")
        for i in range(indices_len, inp_rank):
            code.writeline(f"_mmu_stride_sum += input_stride[{i}]")
        for i in range(inp_rank - indices_len):
            out_idx = index_rank + i
            code.writeline(f"_mmu_stride_sum += out_stride[{out_idx}]")
        code.writeline(
            "BLOCK_SIZE1 = min(_gcu_max_block(_mmu_stride_sum, _GCU_MMU_SOFT, element_size), 1024)"
        )
        code.writeline("BLOCK_SIZE1 = max(BLOCK_SIZE1, 1)")
        code.newline()

        # --- MMU span verification ---
        code.writeline("_mmu_span = _mmu_stride_sum * (BLOCK_SIZE1 - 1) * element_size")
        code.writeline("if _mmu_span > _GCU_MMU_HARD:")
        code.writeline(
            '  raise RuntimeError(f"[MMU] span {{_mmu_span/(1024*1024):.1f}}MB '
            'exceeds 766MB. BLOCK_SIZE1={{BLOCK_SIZE1}}")'
        )
        code.newline()

        # --- chunked launch along dim0 and N dimensions ---
        # Chunk along indices dim0 (not flat M) to keep flat-to-multidim
        # decomposition consistent within each chunk.
        # grid_x <= _GCU_MAX_GRID (65535), grid_y <= _GCU_MAX_GRID_Y (255)
        code.writeline("_dim0_size = indices[0].shape[0]")
        code.writeline("_inner_size = M // _dim0_size if _dim0_size > 0 else 1")
        code.writeline(
            "_d0_chunk = _GCU_MAX_GRID // _inner_size if _inner_size > 0 else _GCU_MAX_GRID"
        )
        code.writeline("_d0_chunk = max(_d0_chunk, 1)")
        code.writeline("_n_d0chunks = (_dim0_size + _d0_chunk - 1) // _d0_chunk")
        code.writeline("_n_chunk = _GCU_MAX_GRID_Y * BLOCK_SIZE1")
        code.writeline("_n_nchunks = (N + _n_chunk - 1) // _n_chunk")
        code.newline()
        code.writeline("for _mi in range(_n_d0chunks):")
        with code.indent():
            code.writeline("_d0s = _mi * _d0_chunk")
            code.writeline("_d0e = min(_d0s + _d0_chunk, _dim0_size)")
            code.writeline("_cD0 = _d0e - _d0s")
            code.writeline("if _cD0 == 0:")
            with code.indent():
                code.writeline("continue")
            code.writeline("_cM = _cD0 * _inner_size")
            code.writeline("_gx = (_cM + BLOCK_SIZE0 - 1) // BLOCK_SIZE0")
            code.writeline(
                'assert _gx <= _GCU_MAX_GRID, f"grid_x={{_gx}} > {{_GCU_MAX_GRID}}"'
            )
            code.newline()
            # Slice indices along dim0 for this chunk
            for i in range(indices_len):
                code.writeline(f"_cidx{i} = indices[{i}][_d0s:_d0e]")
            code.newline()
            # m_offset in output dim0 units (not flat)
            code.writeline("_m_offset = _d0s")
            code.newline()
            code.writeline("for _ni in range(_n_nchunks):")
            with code.indent():
                code.writeline("_ns = _ni * _n_chunk")
                code.writeline("_ne = min(_ns + _n_chunk, N)")
                code.writeline("_cN = _ne - _ns")
                code.writeline("_gy = (_cN + BLOCK_SIZE1 - 1) // BLOCK_SIZE1")
                code.writeline(
                    "assert _gy <= _GCU_MAX_GRID_Y, "
                    'f"grid_y={{_gy}} > {{_GCU_MAX_GRID_Y}}"'
                )
                code.newline()
                # Kernel launch with full output tensor + offsets
                code.writeline(f"{kernel_name}[(_gx, _gy)](")
                with code.indent():
                    args = ["input,"]
                    for i in range(indices_len):
                        args += [f"_cidx{i},"]
                    args += ["out,"]  # full output tensor
                    args += [f"input_shape[{i}]," for i in range(inp_rank)]
                    for i in range(indices_len):
                        args += [f"_cidx{i}.shape[{j}]," for j in range(index_rank)]
                    args += [f"input_stride[{i}]," for i in range(inp_rank)]
                    for i in range(indices_len):
                        args += [f"indices{i}_stride[{j}]," for j in range(index_rank)]
                    args += [
                        f"out_stride[{i}],"
                        for i in range(index_rank + inp_rank - indices_len)
                    ]
                    args += ["_cM,", "_cN,", "_m_offset,", "_ns,"]
                    code.writelines(args)
                code.writeline("BLOCK_SIZE0=BLOCK_SIZE0,")
                code.writeline("BLOCK_SIZE1=BLOCK_SIZE1,")
                # constexpr flags and safe ptrs as kwargs
                for i in range(indices_len):
                    code.writeline(f"indices{i}_empty=0,")
                for i in range(indices_len):
                    code.writeline(f"indices{i}_safe_ptr=_safe_buf{i},")
                code.writeline(")")
        code.newline()

        # --- post-process ---
        code.writeline("if out_int64 is not None:")
        code.writeline("  out_int64.copy_(out.to(torch.int64))")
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


def index(inp, indices):
    logger.debug("GEMS_ENFLAME_GCU300 INDEX")
    # The generated GCU300 kernels use int32 element offsets. Tensors whose
    # element ranges exceed int32 need the generic implementation, which
    # promotes the offset arithmetic to int64 (issue #4153); otherwise the
    # wrap-around reads out of bounds (e.g. a (2**28+1, 8) int8 input).
    from flag_gems.utils.shape_utils import can_use_int32_index

    if not can_use_int32_index(inp) or any(
        idx is not None and not can_use_int32_index(idx) for idx in indices
    ):
        from flag_gems.ops.index import index as _generic_index

        return _generic_index(inp, indices)

    original_indices = list(indices)  # Save original indices for later checks
    indices = list(indices)

    if not indices:
        raise ValueError("at least one index must be provided")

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
                            f"does not match the shape of the indexed tensor {inp.shape} at index {k + j}"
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
        return out.contiguous()

    # Step 8: Extract only tensor indices for kernel
    tensor_indices = [idx for idx in indices if idx is not None]
    if not tensor_indices:
        # All None, just reshape
        return inp.view(*out_shape)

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
        result = torch.empty(out.shape, dtype=out.dtype, device=out.device)
        result.copy_(out)
        out = result

    return out.view(out.shape)
