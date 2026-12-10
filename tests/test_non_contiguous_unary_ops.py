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

import pytest
import torch

import flag_gems

from . import accuracy_utils as utils


@pytest.mark.parametrize(
    "op_name,fn",
    [
        ("logit", torch.logit),
        ("digamma", torch.digamma),
        ("special_erfinv", torch.special.erfinv),
        ("special_bessel_y1", torch.special.bessel_y1),
        ("special_i1e", torch.special.i1e),
        ("arctanh", torch.arctanh),
    ],
)
@pytest.mark.parametrize("layout", ["transposed", "channels_last", "strided_slice"])
def test_non_contiguous_unary_ops(op_name, fn, layout):
    torch.manual_seed(0)
    base = torch.empty(2, 4, 8, 8, device=flag_gems.device, dtype=torch.float32).uniform_(
        0.05, 0.95
    )
    if layout == "transposed":
        inp = base.transpose(1, 2)
    elif layout == "channels_last":
        inp = base.to(memory_format=torch.channels_last)
    else:
        inp = base[:, :, ::2, ::2]

    ref_out = fn(utils.to_reference(inp))
    with flag_gems.use_gems():
        guard = fn(base)
        res_out = fn(inp)
    utils.gems_assert_close(res_out, ref_out, torch.float32)
    # Guard tensor must remain intact (catches OOB writes in strided kernels).
    utils.gems_assert_close(guard, fn(utils.to_reference(base)), torch.float32)


@pytest.mark.parametrize(
    "op_name,fn",
    [
        ("logit", torch.logit),
        ("special_erfinv", torch.special.erfinv),
        ("special_i1e", torch.special.i1e),
        ("arctanh", torch.arctanh),
    ],
)
def test_non_contiguous_unary_ops_out_mismatched_strides(op_name, fn):
    torch.manual_seed(0)
    base = torch.empty(2, 4, 8, 8, device=flag_gems.device, dtype=torch.float32).uniform_(
        0.05, 0.95
    )
    inp_t = base.transpose(1, 2)
    ref = fn(utils.to_reference(inp_t))

    out_contig = torch.empty(inp_t.shape, device=flag_gems.device, dtype=torch.float32)
    with flag_gems.use_gems():
        fn(inp_t, out=out_contig)
    utils.gems_assert_close(out_contig, ref, torch.float32)

    out_transp = torch.empty(base.shape, device=flag_gems.device, dtype=torch.float32).transpose(
        1, 2
    )
    with flag_gems.use_gems():
        fn(inp_t.contiguous(), out=out_transp)
    utils.gems_assert_close(out_transp, ref, torch.float32)
