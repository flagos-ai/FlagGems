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

"""Im2col + batched-GEMM convolution for Kunlunxin XPUs.

The scalar-gather Triton conv kernels in this backend run at a few GFLOP/s on
this stack (the k3 core shapes take milliseconds to seconds), while the
flag_gems GEMM kernels reach ~90 TFLOPS fp16 / ~50 TFLOPS fp32.  This module
expresses a convolution as a patch matrix times a weight matrix and hands the
reduction to the tuned Gems batched GEMM.

Correctness notes for this backend:
  * fp32 GEMMs must disable TF32 (the Gems mm kernel already passes
    allow_tf32=False), so the fp32 column stays exact.
  * the patch matrix is materialised with the plain tensor layout ops
    (as_strided + reshape) instead of a custom tiled Triton kernel: masked /
    tl.where'ed dot operands fault on this backend, and the gather-plus-GEMM
    composition avoids that class of failure entirely.
"""

import logging

import torch

import flag_gems

logger = logging.getLogger(__name__)


def _output_spatial(input_spatial, kernel, stride, padding, dilation):
    out = []
    for size, k, s, p, d in zip(input_spatial, kernel, stride, padding, dilation):
        out.append((size + 2 * p - d * (k - 1) - 1) // s + 1)
    return out


def conv_nd_gemm(input, weight, bias, stride, padding, dilation, groups):
    """Conv1d/2d/3d as (per-group) patch-matrix x weight-matrix GEMMs.

    ``padding``/``stride``/``dilation`` are per-spatial-dimension tuples.
    Returns None when the call is not eligible (the caller then falls back to
    the scalar kernels).
    """
    nd = input.ndim - 2
    if nd not in (1, 2, 3) or weight.ndim != nd + 2:
        return None
    if not input.is_cuda or not weight.is_cuda:
        return None
    if bias is not None and (bias.ndim != 1 or bias.numel() != weight.shape[0]):
        return None
    if any(s <= 0 for s in stride) or any(d <= 0 for d in dilation):
        return None
    if any(p < 0 for p in padding):
        return None
    n, cin = input.shape[0], input.shape[1]
    cout, cpg = weight.shape[0], weight.shape[1]
    if groups <= 0 or cpg * groups != cin or cout % groups:
        return None
    kernel = tuple(weight.shape[2:])
    in_spatial = tuple(input.shape[2:])
    out_spatial = _output_spatial(in_spatial, kernel, stride, padding, dilation)
    if any(o <= 0 for o in out_spatial):
        return None
    opg = cout // groups
    spatial = 1
    for o in out_spatial:
        spatial *= o

    # Zero-padded, group-split, contiguous input: (n, groups, cpg, *padded).
    spatial_strides = []
    padded_shape = []
    for size, p in zip(in_spatial, padding):
        padded_shape.append(size + 2 * p)
    padded_strides = []
    acc = 1
    for size in reversed(padded_shape):
        padded_strides.append(acc)
        acc *= size
    padded_strides.reverse()
    padded_strides = tuple(padded_strides)
    need_pad = any(p != 0 for p in padding)
    base = input if (not need_pad and input.is_contiguous()) else None
    if base is None:
        padded = torch.zeros(
            (n, groups, cpg, *padded_shape),
            device=input.device,
            dtype=input.dtype,
        )
        src = input.reshape(n, groups, cpg, *in_spatial)
        dst = padded
        if need_pad:
            index = tuple(slice(p, p + size) for p, size in zip(padding, in_spatial))
            dst[(slice(None), slice(None), slice(None)) + index].copy_(src)
        else:
            dst.copy_(src)
        x_view = padded
        x_strides = padded.stride()
    else:
        x_view = input.view(n, groups, cpg, *in_spatial)
        x_strides = x_view.stride()

    # Patch view: (n, groups, cpg, *out_spatial, *kernel).
    patch_shape = (n, groups, cpg, *out_spatial, *kernel)
    patch_strides = (
        x_strides[0],
        x_strides[1],
        x_strides[2],
        *[s * st for s, st in zip(stride, x_strides[3:])],
        *[d * st for d, st in zip(dilation, x_strides[3:])],
    )
    patches = x_view.as_strided(patch_shape, patch_strides)

    # A: (groups, cpg * prod(kernel), n * prod(out_spatial)); one materialising
    # copy is issued by reshape.
    ksize = 1
    for k in kernel:
        ksize *= k
    perm = (
        [1, 2]
        + list(range(3 + nd, 3 + 2 * nd))
        + [0]
        + list(range(3, 3 + nd))
    )
    a = patches.permute(*perm).reshape(groups, cpg * ksize, n * spatial)

    # W: (groups, opg, cpg * prod(kernel)).
    w = weight.reshape(groups, opg, cpg * ksize)

    if groups == 1:
        c = flag_gems.mm(w[0], a[0])
    else:
        c = flag_gems.bmm(w, a)
    # C: (groups, opg, n, *out_spatial) -> (n, groups, opg, *out_spatial)
    c = c.reshape(groups, opg, n, *out_spatial).permute(
        2, 0, 1, *range(3, 3 + nd)
    )
    out = c.reshape(n, cout, *out_spatial)
    # reshape cannot view the permuted result, so it already materialised a
    # contiguous tensor; make that explicit for the caller's device contract.
    out = out.contiguous()
    if bias is not None:
        out = out + bias.to(out.dtype).reshape(1, cout, *([1] * nd))
    return out
