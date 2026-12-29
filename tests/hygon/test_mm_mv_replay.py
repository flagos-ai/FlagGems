# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Check that warmed Hygon GEMM graphs read fresh inputs on replay."""

import pytest
import torch

import flag_gems
from tests import accuracy_utils as utils
from tests.gemm_utils import GEMM_DTYPES

pytestmark = pytest.mark.skipif(
    flag_gems.vendor_name != "hygon", reason="Hygon kernels"
)


def _check_replay(call, a, b, reference):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            call()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            output = call()
        for _ in range(2):
            b.normal_()
            output.fill_(float("nan"))
            graph.replay()
            expected = reference(
                utils.to_reference(a, upcast=True), utils.to_reference(b, upcast=True)
            )
            utils.gems_assert_close(output, expected, a.dtype, reduce_dim=a.shape[1])
    torch.cuda.current_stream().wait_stream(stream)


@pytest.mark.mm
@pytest.mark.mm_out
@pytest.mark.parametrize("dtype", GEMM_DTYPES)
@pytest.mark.parametrize(
    "m,n,k,layout",
    [
        (32, 2048, 512, "NN"),
        (48, 1472, 2560, "NN"),
        (192, 1536, 896, "NN"),
        (160, 2176, 768, "NN"),
        (37, 105, 1027, "NN"),
        (65, 247, 2045, "NT"),
        (40, 6, 8192, "NT"),
        (103, 103, 517, "gram"),
        (128, 768, 512, "unaligned"),
        (93, 128, 160, "strided_out"),
    ],
)
def test_hygon_mm_out_replay(m, n, k, layout, dtype):
    def rand(*shape):
        return torch.randn(shape, device=flag_gems.device, dtype=dtype)

    if layout == "gram":
        a = rand(k, m).t()
        b = a.t()
    else:
        a = rand(m * k + 1)[1:].view(m, k) if layout == "unaligned" else rand(m, k)
        b = rand(n, k).t() if layout == "NT" else rand(k, n)
    out = rand(n, m).t() if layout == "strided_out" else rand(m, n)

    def run():
        assert flag_gems.mm_out(a, b, out=out) is out
        return out

    _check_replay(run, a, b, torch.mm)


@pytest.mark.mv
@pytest.mark.parametrize("dtype", GEMM_DTYPES)
@pytest.mark.parametrize(
    "m,k,column_major", [(300, 1536, False), (157, 2053, False), (97, 3967, True)]
)
def test_hygon_mv_replay(m, k, column_major, dtype):
    matrix = torch.randn(
        (k, m) if column_major else (m, k), device=flag_gems.device, dtype=dtype
    )
    if column_major:
        matrix = matrix.t()
    vector = torch.randn(k, device=flag_gems.device, dtype=dtype)
    _check_replay(lambda: flag_gems.mv(matrix, vector), matrix, vector, torch.mv)
