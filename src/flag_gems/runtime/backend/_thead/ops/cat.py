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

"""thead specialization for ``cat`` / ``cat_out``.

The generic ``_cat_run_kernel`` selects the source tensor of each program with
an ``if/elif`` chain on ``program_id(1)``.  The PPU compiler lowers
``pid_y == 2`` into the ``pid_y == 1`` branch, so the third and fourth inputs
of a batch were silently skipped (their output region kept ``torch.empty``
contents).

Only the Triton copy kernel is replaced here, with a branchless one that
selects the per-tensor parameters with scalar ``tl.where`` and reads every
input through a masked load (three of the four loads are fully masked for a
given program).  The generic host layer -- validation, dtype promotion, the
single-input copy semantics and autograd -- is reused unchanged.  Swapping the
kernel also covers ``torch.concatenate`` / ``torch.concat`` and
``flag_gems.concatenate`` / ``flag_gems.concat``: those bind the generic host
functions, which resolve the kernel from the module at call time.
"""

import importlib
import logging

import triton
import triton.language as tl

logger = logging.getLogger(__name__)

_generic_cat = importlib.import_module("flag_gems.ops.cat")


@triton.jit
def _thead_cat_copy_func_kernel_4(
    out_ptr,
    in_ptr_a,
    in_ptr_b,
    in_ptr_c,
    in_ptr_d,
    dim_size_in_a: tl.int64,
    dim_size_in_b: tl.int64,
    dim_size_in_c: tl.int64,
    dim_size_in_d: tl.int64,
    dim_size_out,
    dim_prod_post,
    dim_offset_a: tl.int64,
    dim_offset_b: tl.int64,
    dim_offset_c: tl.int64,
    dim_offset_d: tl.int64,
    total_elements_a: tl.int64,
    total_elements_b: tl.int64,
    total_elements_c: tl.int64,
    total_elements_d: tl.int64,
    BLOCK_X: tl.constexpr,
):
    pid_x = tl.program_id(0)
    pid_y = tl.program_id(1)
    idx = pid_x * BLOCK_X + tl.arange(0, BLOCK_X)

    is_a = pid_y == 0
    is_b = pid_y == 1
    is_c = pid_y == 2

    dim_size_in = tl.where(
        is_a,
        dim_size_in_a,
        tl.where(is_b, dim_size_in_b, tl.where(is_c, dim_size_in_c, dim_size_in_d)),
    )
    dim_offset = tl.where(
        is_a,
        dim_offset_a,
        tl.where(is_b, dim_offset_b, tl.where(is_c, dim_offset_c, dim_offset_d)),
    )
    total_elements = tl.where(
        is_a,
        total_elements_a,
        tl.where(
            is_b,
            total_elements_b,
            tl.where(is_c, total_elements_c, total_elements_d),
        ),
    )
    # Padding slots and empty tensors pass dim_size_in == 0; the branchless
    # selection evaluates every slot's index math, so keep the divisor valid.
    dim_size_in = tl.maximum(dim_size_in, 1)

    pre_idx = idx // (dim_size_in * dim_prod_post)
    dim_idx = (idx // dim_prod_post) % dim_size_in
    post_idx = idx % dim_prod_post

    out_idx = (
        pre_idx * dim_size_out * dim_prod_post
        + (dim_idx + dim_offset) * dim_prod_post
        + post_idx
    )

    valid = idx < total_elements
    val_a = tl.load(in_ptr_a + idx, mask=valid & is_a)
    val_b = tl.load(in_ptr_b + idx, mask=valid & is_b)
    val_c = tl.load(in_ptr_c + idx, mask=valid & is_c)
    val_d = tl.load(in_ptr_d + idx, mask=valid & (pid_y == 3))
    data = tl.where(is_a, val_a, tl.where(is_b, val_b, tl.where(is_c, val_c, val_d)))
    tl.store(out_ptr + out_idx, data, mask=valid)


def _install_kernel_override():
    kernel_name = "cat_copy_func_kernel_4"
    if not hasattr(_generic_cat, kernel_name):
        raise RuntimeError(
            f"thead cat specialization: flag_gems.ops.cat.{kernel_name} is "
            "missing; update runtime/backend/_thead/ops/cat.py for the new "
            "generic cat implementation"
        )
    setattr(_generic_cat, kernel_name, _thead_cat_copy_func_kernel_4)


_install_kernel_override()


def cat_out(A, dim=0, *, out):
    if not out.is_contiguous() or any(
        t.ndim == 0
        or t.numel() == 0
        or not t.is_contiguous()
        or t.numel() > 2**31 - 1
        or t.dtype != A[0].dtype
        for t in A
    ):
        from flag_gems.ops.cat import cat_out as common_cat_out

        return common_cat_out(A, dim, out=out)
    logger.debug("GEMS_THEAD CAT_OUT")
    return _generic_cat.cat_out(A, dim, out=out)


def cat(A, dim=0):
    if any(
        t.ndim == 0
        or t.numel() == 0
        or not t.is_contiguous()
        or t.numel() > 2**31 - 1
        or t.dtype != A[0].dtype
        for t in A
    ):
        from flag_gems.ops.cat import cat as common_cat

        return common_cat(A, dim)
    logger.debug("GEMS_THEAD CAT")
    return _generic_cat.cat(A, dim)
