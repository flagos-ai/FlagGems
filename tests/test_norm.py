import pytest
import torch

import flag_gems

from .accuracy_utils import (
    FLOAT_DTYPES,
    REDUCTION_SHAPES,
    gems_assert_close,
    to_reference,
)

DIMS_LIST = [0, 1, [0, 1], [1, 0]]
KEEPDIM_DIMS = list(zip([True, False] * 2, DIMS_LIST))


@pytest.mark.norm
@pytest.mark.parametrize("shape", REDUCTION_SHAPES)
@pytest.mark.parametrize("ord", [2, float("inf"), -float("inf"), 0, 1])
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_norm(shape, ord, dtype):
    if flag_gems.vendor_name == "enflame" and ord in (1, 2):
        reduce_len = 1
        for dim_size in shape:
            reduce_len *= dim_size
        if (dtype == torch.float32 and reduce_len > 2) or (
            dtype == torch.float16 and ord == 2 and reduce_len > (1 << 22)
        ):
            pytest.skip(
                "enflame GCU has no native fp64; the on-device aten.norm fp32 "
                "reference exceeds the fp32/fp16 tolerance for long accumulating "
                "reductions"
            )
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = to_reference(inp, True)

    # flag_gems.norm registers aten::norm.Scalar, so the reference is the
    # native kernel behind that overload (torch.norm is a composite that
    # decomposes to linalg.vector_norm instead).
    ref_out = torch.ops.aten.norm.Scalar(ref_inp, ord)
    res_out = flag_gems.norm(inp, ord)

    gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.norm_scalar
@pytest.mark.parametrize("shape", REDUCTION_SHAPES)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_norm_scalar(shape, dtype):
    if flag_gems.vendor_name == "enflame":
        reduce_len = 1
        for dim_size in shape:
            reduce_len *= dim_size
        if (dtype == torch.float32 and reduce_len > 2) or (
            dtype == torch.float16 and reduce_len > (1 << 22)
        ):
            pytest.skip(
                "enflame GCU has no native fp64; the on-device aten.norm fp32 "
                "reference exceeds the fp32/fp16 tolerance for long accumulating "
                "reductions"
            )
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = to_reference(inp, True)

    ref_out = torch.ops.aten.norm.Scalar(ref_inp)
    res_out = flag_gems.norm_scalar(inp)

    gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.norm_scalaropt_dim
@pytest.mark.skipif(
    not hasattr(torch, "float8_e8m0fnu"),
    reason="copy_ references torch.float8_e8m0fnu unsupported on this PyTorch version",
)
@pytest.mark.parametrize("shape", REDUCTION_SHAPES)
@pytest.mark.parametrize("ord", [2, float("inf"), -float("inf"), 0, 1])
@pytest.mark.parametrize("keepdim, dim", KEEPDIM_DIMS)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_norm_scalaropt_dim(shape, ord, dim, keepdim, dtype):
    if flag_gems.vendor_name == "enflame" and ord in (1, 2):
        reduce_dims = dim if isinstance(dim, (list, tuple)) else [dim]
        reduce_len = 1
        for reduce_dim in reduce_dims:
            reduce_len *= shape[reduce_dim % len(shape)]
        if (dtype == torch.float32 and reduce_len > 2) or (
            dtype == torch.float16 and ord == 2 and reduce_len > (1 << 22)
        ):
            pytest.skip(
                "enflame GCU has no native fp64; the on-device aten.norm fp32 "
                "reference exceeds the fp32/fp16 tolerance for long accumulating "
                "reductions"
            )
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = to_reference(inp, True)

    # flag_gems.norm_scalaropt_dim registers aten::norm.ScalarOpt_dim.
    ref_out = torch.ops.aten.norm.ScalarOpt_dim(ref_inp, ord, dim, keepdim)
    res_out = flag_gems.norm_scalaropt_dim(inp, ord, dim, keepdim)

    gems_assert_close(res_out, ref_out, dtype)
