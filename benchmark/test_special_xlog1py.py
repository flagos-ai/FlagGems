import pytest
import torch

import flag_gems

from . import base, consts


@pytest.mark.special_xlog1py
def test_special_xlog1py():
    bench = base.BinaryPointwiseBenchmark(
        op_name="special_xlog1py",
        torch_op=torch.ops.aten.special_xlog1py,
        dtypes=consts.FLOAT_DTYPES,
    )
    bench.run()


def xlog1py_backward_input_fn(shape, dtype, device):
    inp1 = torch.randn(shape, dtype=dtype, device=device)
    inp2 = torch.rand(shape, dtype=dtype, device=device) + 0.5  # keep 1+B away from 0
    yield inp1, inp2


def xlog1py_tensor_scalar_backward_input_fn(shape, dtype, device):
    inp = torch.randn(shape, dtype=dtype, device=device)
    yield inp, 0.25


def xlog1py_scalar_tensor_backward_input_fn(shape, dtype, device):
    inp = torch.rand(shape, dtype=dtype, device=device) + 0.5
    yield 0.25, inp


@pytest.mark.special_xlog1py_backward
def test_special_xlog1py_backward_tensor_scalar():
    bench = base.GenericBenchmark(
        input_fn=xlog1py_tensor_scalar_backward_input_fn,
        op_name="special_xlog1py_backward_tensor_scalar",
        torch_op=torch.special.xlog1py,
        gems_op=flag_gems.special_xlog1py,
        dtypes=consts.FLOAT_DTYPES,
        is_backward=True,
    )
    bench.run()


@pytest.mark.special_xlog1py_backward
def test_special_xlog1py_backward_scalar_tensor():
    bench = base.GenericBenchmark(
        input_fn=xlog1py_scalar_tensor_backward_input_fn,
        op_name="special_xlog1py_backward_scalar_tensor",
        torch_op=torch.special.xlog1py,
        gems_op=flag_gems.special_xlog1py,
        dtypes=consts.FLOAT_DTYPES,
        is_backward=True,
    )
    bench.run()


@pytest.mark.special_xlog1py_backward
def test_special_xlog1py_backward():
    bench = base.GenericBenchmark(
        input_fn=xlog1py_backward_input_fn,
        op_name="special_xlog1py_backward",
        torch_op=torch.special.xlog1py,
        gems_op=flag_gems.special_xlog1py,
        dtypes=consts.FLOAT_DTYPES,
        is_backward=True,
    )
    bench.run()
