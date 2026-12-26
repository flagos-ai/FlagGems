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
#
# ``tl.dot`` kernels for the Kunlunxin quantized GRU.
#
# They live in their own module on purpose: on this backend, kernels that
# carry ``tl.dot`` do not support elementwise transcendentals reliably.
# Keeping the dot kernels free of transcendentals - and physically separate
# from the gate kernel - is the combination that is correct and compiles
# cleanly.  The gate math therefore runs in ``quantized_gru.py`` on a value
# that was *materialised to global memory* by these kernels.
#
# Only affine, mask-free, power-of-two tiles are used and every operand is
# load-rooted (never the register value returned by ``tl.dot``).

import triton
import triton.language as tl


@triton.jit
def _proj_dot_kernel(
    x_ptr,
    wt_ptr,
    pre_ptr,
    IP: tl.constexpr,
    HP: tl.constexpr,
    BR: tl.constexpr,
    BHC: tl.constexpr,
    NK: tl.constexpr,
):
    """pre[row, o] = x[row, :] @ W_ih^T[:, o] for one tile of rows/columns.

    ``wt_ptr`` is the transposed, zero-padded weight ([IP, 3*HP]) so both dot
    operands have a unit innermost stride.  No bias, no transcendentals: the
    gate kernel adds both biases.
    """
    HP3: tl.constexpr = 3 * HP
    r = tl.program_id(0) * BR + tl.arange(0, BR)
    o = tl.program_id(1) * BHC + tl.arange(0, BHC)
    acc = tl.zeros([BR, BHC], dtype=tl.float32)
    for k0 in tl.static_range(0, NK):
        ki = k0 * BHC + tl.arange(0, BHC)
        xv = tl.load(x_ptr + r[:, None] * IP + ki[None, :])
        wv = tl.load(wt_ptr + ki[:, None] * HP3 + o[None, :])
        acc = tl.dot(xv, wv, acc, input_precision="ieee")
    tl.store(pre_ptr + r[:, None] * HP3 + o[None, :], acc)


@triton.jit
def _rec_dot_kernel(
    h_ptr,
    wth_ptr,
    raw_ptr,
    HP: tl.constexpr,
    BN: tl.constexpr,
    BHC: tl.constexpr,
    NK: tl.constexpr,
):
    """raw[n, o] = h[n, :] @ W_hh^T[:, o] for all three gates of one timestep.

    The batch block is the M dimension, so the recurrent weight tile is shared by
    every row of the block - that is what makes the per-step matvec fast here
    (the plain SIMT form re-reads the whole weight slice once per batch row).
    """
    HP3: tl.constexpr = 3 * HP
    n = tl.arange(0, BN)
    o = tl.program_id(0) * BHC + tl.arange(0, BHC)
    acc = tl.zeros([BN, BHC], dtype=tl.float32)
    for k0 in tl.static_range(0, NK):
        ki = k0 * BHC + tl.arange(0, BHC)
        hv = tl.load(h_ptr + n[:, None] * HP + ki[None, :])
        wv = tl.load(wth_ptr + ki[:, None] * HP3 + o[None, :])
        acc = tl.dot(hv, wv, acc, input_precision="ieee")
    tl.store(raw_ptr + n[:, None] * HP3 + o[None, :], acc)
