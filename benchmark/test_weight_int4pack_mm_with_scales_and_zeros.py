import pytest
import torch

import flag_gems

from . import base, consts

# Representative shapes for the int4 matmul with scales and zeros.
# (M, K, N) where K must be even and K % qGroupSize == 0.
MM_SHAPES = [
    (4, 16, 8),
    (8, 32, 16),
    (4, 64, 16),
    (8, 128, 32),
]


QGROUP_SIZES = (2, 4, 8, 16)


@base.torch_reference
def _naive_dequant_mm(A, mat2, qGroupSize, qScale, qZeros):
    """Baseline: naive dequantize then matmul in PyTorch."""
    M, K = A.shape
    N = mat2.shape[0]

    # Build dequantized weight matrix
    W_f32 = torch.empty((K, N), dtype=torch.float32, device=A.device)
    for k in range(K):
        byte_idx = k // 2
        group = k // qGroupSize
        bytes_val = mat2[:, byte_idx].to(torch.int32)
        if k % 2 == 0:
            int4_vals = bytes_val & 0xF
        else:
            int4_vals = (bytes_val >> 4) & 0xF
        scales = qScale[group, :]
        zeros = qZeros[group, :]
        w_k = (int4_vals.to(torch.float32) - zeros) * scales
        W_f32[k, :] = w_k

    return torch.mm(A.to(torch.float32), W_f32).to(A.dtype)


def _gems_op(A, mat2, qGroupSize, qScale, qZeros):
    """Call the GEMS registered operator within use_gems context."""
    with flag_gems.use_gems():
        return torch.ops.aten._weight_int4pack_mm_with_scales_and_zeros(
            A, mat2, qGroupSize, qScale, qZeros
        )


class WeightInt4packMmWithScalesAndZerosBenchmark(base.Benchmark):
    """Benchmark for _weight_int4pack_mm_with_scales_and_zeros."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.gems_op = _gems_op

    def set_shapes(self, shape_file_path=None):
        self.shapes = MM_SHAPES

    def get_input_iter(self, cur_dtype):
        for shape in self.shapes:
            yield from _input_fn(shape, self.device, cur_dtype)


def _input_fn(shape, device, dtype):
    """Yield inputs for the benchmark from a valid random test case."""
    M, K, N = shape
    K2 = K // 2

    for qGroupSize in QGROUP_SIZES:
        if K % qGroupSize != 0:
            continue

        A = torch.randn((M, K), dtype=dtype, device=device) * 0.1

        W_int32 = torch.randint(0, 16, (K, N), dtype=torch.int32, device=device)
        mat2 = torch.empty((N, K2), dtype=torch.uint8, device=device)
        for k in range(K):
            byte_idx = k // 2
            if k % 2 == 0:
                mat2[:, byte_idx] = (W_int32[k, :].to(torch.uint8) & 0xF).to(
                    torch.uint8
                )
            else:
                mat2[:, byte_idx] = (
                    mat2[:, byte_idx].to(torch.int32)
                    | ((W_int32[k, :].to(torch.uint8) & 0xF).to(torch.int32) << 4)
                ).to(torch.uint8)

        G = K // qGroupSize
        qScale = torch.randn((G, N), dtype=dtype, device=device).abs() + 0.01
        qZeros = torch.randn((G, N), dtype=dtype, device=device) * 2.0

        yield A, mat2, qGroupSize, qScale, qZeros


@pytest.mark.weight_int4pack_mm_with_scales_and_zeros
def test_weight_int4pack_mm_with_scales_and_zeros():
    bench = WeightInt4packMmWithScalesAndZerosBenchmark(
        op_name="weight_int4pack_mm_with_scales_and_zeros",
        torch_op=_naive_dequant_mm,
        dtypes=consts.FLOAT_DTYPES,
    )
    bench.run()
