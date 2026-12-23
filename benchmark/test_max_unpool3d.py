import json
import math

import pytest
import torch

import flag_gems

from . import base, consts

# Benchmark shapes for max_unpool3d
MAX_UNPOOL3D_BENCH_SHAPES = [
    (1, 1, 4, 4, 4),
    (2, 3, 8, 8, 8),
    (1, 1, 16, 16, 16),
    (4, 4, 8, 8, 8),
]


class MaxUnpool3dBenchmark(base.Benchmark):
    def set_shapes(self, shape_file_path=None):
        self.shapes = MAX_UNPOOL3D_BENCH_SHAPES

    def set_dtypes(self, user_desired_dtypes):
        if user_desired_dtypes:
            selected = [d for d in self.dtypes if d in user_desired_dtypes]
            if not selected:
                pytest.skip("dtype not selected")
            return super().set_dtypes(selected)
        return super().set_dtypes(user_desired_dtypes)

    def _kernel_check_subject(self):
        if base.Config.skip_native:
            return self.gems_op, "candidate"
        return super()._kernel_check_subject()

    def record_shapes(self, *args, **kwargs):
        detail = super().record_shapes(*args, **kwargs)
        # optest keys this benchmark by the pre-pool volume. Keep the
        # argument details and fall back to ordinary lookup for other files.
        if not self.is_backward and base.Config.base_data and len(args) == 6:
            shape = (*args[0].shape[:2], *args[-1])
            key = json.dumps(
                {"case": self.shapes.index(shape), "shape": shape, "variant": 0},
                separators=(",", ":"),
            )
            if key in base.Config.base_data.get(self.op_name, {}).get("shapes", {}):
                return {"baseline_key": key, "detail": detail}
        return detail

    @staticmethod
    def _profile_invokes_kernel(fn):
        if flag_gems.vendor_name != "ascend":
            return base.Benchmark._profile_invokes_kernel(fn)
        # NPU events are collected by the Ascend profiler in the device timer.
        ms = base.triton.backends.ascend.testing.do_bench_npu(fn, warmup=1, active=2)
        return math.isfinite(ms) and ms > 0

    def get_input_iter(self, cur_dtype):
        for shape in self.shapes:
            # Generate pooled input and indices from max_pool3d
            x = torch.randn(shape, dtype=cur_dtype, device=self.device)
            pool = torch.nn.MaxPool3d(kernel_size=2, stride=2, return_indices=True)
            output, indices = pool(x)
            # Output size should be the original input shape
            yield output, indices, 2, 2, 0, shape[
                2:
            ]  # kernel_size, stride, padding, output_size(D,H,W)


def _dtype_groups():
    if (
        flag_gems.vendor_name == "ascend"
        and torch.npu.get_device_name().startswith("Ascend910B")
        and torch.bfloat16 in consts.FLOAT_DTYPES
    ):
        return [
            [d for d in consts.FLOAT_DTYPES if d != torch.bfloat16],
            pytest.param(
                [torch.bfloat16],
                id="bf16",
                marks=pytest.mark.skip_native(
                    vendors=["ascend"],
                    reason="910B aclnnMaxUnpool3d rejects BF16 input (161002)",
                ),
            ),
        ]
    return [consts.FLOAT_DTYPES]


@pytest.mark.max_unpool3d
@pytest.mark.parametrize("dtypes", _dtype_groups())
def test_max_unpool3d(dtypes):
    def max_unpool3d_ref(input, indices, kernel_size, stride, padding, output_size):
        return torch.nn.functional.max_unpool3d(
            input,
            indices,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            output_size=output_size,
        )

    bench = MaxUnpool3dBenchmark(
        op_name="max_unpool3d",
        torch_op=max_unpool3d_ref,
        dtypes=dtypes,
    )
    bench.set_gems(flag_gems.max_unpool3d)
    bench.run()


@pytest.mark.max_unpool3d_backward
@pytest.mark.parametrize("dtypes", _dtype_groups())
def test_max_unpool3d_backward(dtypes):
    bench = MaxUnpool3dBenchmark(
        op_name="max_unpool3d",
        torch_op=torch.nn.functional.max_unpool3d,
        dtypes=dtypes,
        is_backward=True,
    )
    bench.set_gems(flag_gems.max_unpool3d)
    bench.run()
