import pytest
import torch

import flag_gems

from . import base, consts, utils


class FractionalMaxPool2dBenchmark(base.GenericBenchmark):
    def set_more_shapes(self):
        # The generic additions are not NCHW pooling inputs.
        return []


def fractional_max_pool2d_cases(shape, dtype):
    output_divisors = [2]
    if base.Config.bench_level == consts.BenchLevel.COMPREHENSIVE:
        if shape[-2] > 5 and shape[-1] > 5:
            output_divisors.append(4)
    for divisor in output_divisors:
        output_size = (shape[-2] // divisor, shape[-1] // divisor)
        yield base.BenchmarkCasePlan(
            shape={"input": shape},
            params={"kernel_size": [2, 2], "output_size": output_size},
            builder_args=(shape, output_size),
        )


def fractional_max_pool2d_build_inputs(plan, dtype, device):
    shape, output_size = plan.builder_args
    inp = utils.generate_tensor_input(shape, dtype, device)
    samples = torch.rand((*shape[:2], 2), dtype=dtype, device=device)
    return inp, {
        "kernel_size": (2, 2),
        "output_size": output_size,
        "return_indices": True,
        "_random_samples": samples,
    }


@pytest.mark.fractional_max_pool2d
def test_fractional_max_pool2d():
    bench = FractionalMaxPool2dBenchmark(
        case_fn=fractional_max_pool2d_cases,
        build_inputs_fn=fractional_max_pool2d_build_inputs,
        op_name="fractional_max_pool2d",
        torch_op=torch.nn.functional.fractional_max_pool2d,
        dtypes=consts.FLOAT_DTYPES,
    )
    bench.set_gems(flag_gems.fractional_max_pool2d)
    bench.run()


def fractional_max_pool2d_backward_input_fn(shape, dtype, device):
    inp = utils.generate_tensor_input(shape, dtype, device)
    inp.requires_grad_(True)
    output_size = (shape[2] // 2, shape[3] // 2)
    output, indices = flag_gems.fractional_max_pool2d(
        inp, kernel_size=2, output_size=output_size
    )
    grad_output = torch.randn_like(output)
    yield grad_output, inp, {
        "kernel_size": 2,
        "output_size": output_size,
        "indices": indices,
    }


def torch_fractional_max_pool2d_backward_wrapper(grad_output, input, **kwargs):
    return torch.ops.aten.fractional_max_pool2d_backward(
        grad_output,
        input,
        kwargs["kernel_size"],
        kwargs["output_size"],
        kwargs["indices"],
    )


@pytest.mark.fractional_max_pool2d_backward
def test_fractional_max_pool2d_backward():
    bench = FractionalMaxPool2dBenchmark(
        input_fn=fractional_max_pool2d_backward_input_fn,
        op_name="fractional_max_pool2d_backward",
        torch_op=torch_fractional_max_pool2d_backward_wrapper,
        dtypes=consts.FLOAT_DTYPES,
    )
    bench.set_gems(flag_gems.fractional_max_pool2d_backward)
    bench.run()
