import pytest
import torch

import flag_gems

from . import base

# (M, N, K) with K % GROUP_SIZE == 0 and N % 8 == 0
AWQ_SHAPES = [
    (1, 4096, 11008),  # decode
    (1, 11008, 4096),
    (16, 4096, 11008),
    (64, 4096, 11008),
    (256, 4096, 11008),
    (2048, 4096, 11008),
    (64, 11008, 4096),
]
GROUP_SIZE = 128


def pack_awq_weight(
    w: torch.Tensor,
    group_size: int,
    dtype: torch.dtype = torch.float16,
) -> tuple:
    """Quantize a full-precision weight into the AWQ INT4 packed format.

    Args:
        w: (K, N) weight (in_features, out_features) in fp16 / bf16 / fp32.
        group_size: quantization group size (must divide K).
        dtype: dtype of the returned `scales` (typically fp16 / bf16).

    Returns:
        (qweight, scales, qzeros) matching the layout consumed by `awq_gemm`.
        Asymmetric per-group quantization:
            scale[g] = (max - min) / 15, zero[g] = round(-min / scale[g]),
            code = clamp(round(w / scale + zero), 0, 15)
            w ~= (code - zero) * scale
    """
    assert w.ndim == 2, "w must be 2D (K, N)"
    K, N = w.shape
    assert K % group_size == 0, "group_size must divide K"
    assert N % 8 == 0, "N must be a multiple of 8 for zero-point packing"

    wf = w.to(torch.float32)
    G = K // group_size
    wg = wf.reshape(G, group_size, N)

    wmin = wg.amin(dim=1, keepdim=True)
    wmax = wg.amax(dim=1, keepdim=True)
    scale = (wmax - wmin).clamp(min=1e-8) / 15.0
    z_code = torch.clamp(torch.round(-wmin / scale), 0, 15)
    w_code = torch.clamp(torch.round(wg / scale + z_code), 0, 15)

    w_code = w_code.reshape(K, N).to(torch.int32)
    z_code = z_code.reshape(G, N).to(torch.int32)

    # Pack 8 consecutive K codes into one int32 (nibble k % 8).
    w_code8 = w_code.view(K // 8, 8, N)
    qweight = torch.zeros(K // 8, N, dtype=torch.int32, device=w.device)
    for i in range(8):
        qweight |= w_code8[:, i, :] << (4 * i)

    # Pack 8 consecutive N zero codes into one int32 (nibble n % 8).
    z_code8 = z_code.view(G, N // 8, 8)
    qzeros = torch.zeros(G, N // 8, dtype=torch.int32, device=w.device)
    for j in range(8):
        qzeros |= z_code8[:, :, j] << (4 * j)

    scales = scale.squeeze(1).to(dtype)
    return qweight, scales, qzeros


def torch_awq_gemm(x, qweight, qzeros, scales, group_size):
    """Naive baseline: dequantize the packed INT4 weight then torch matmul."""
    K = x.shape[1]
    N = qweight.shape[1]
    G = K // group_size
    w_code = torch.zeros(K, N, dtype=torch.int32, device=x.device)
    for i in range(8):
        w_code[i::8, :] = (qweight >> (4 * i)) & 0xF
    z_n = torch.zeros(G, N, dtype=torch.int32, device=x.device)
    for j in range(8):
        z_n[:, j::8] = (qzeros >> (4 * j)) & 0xF
    w = w_code - z_n.repeat_interleave(group_size, dim=0)
    w = w.to(x.dtype) * scales.repeat_interleave(group_size, dim=0)
    return x @ w


class AWQGemmBenchmark(base.GenericBenchmark):
    def set_more_shapes(self):
        self.shapes = AWQ_SHAPES
        return []


@pytest.mark.awq_gemm
def test_awq_gemm_perf():
    def input_fn(shape, dtype, device):
        M, N, K = shape
        x = torch.randn(M, K, dtype=dtype, device=device)
        w = torch.randn(K, N, dtype=dtype, device=device) * 0.1
        qweight, scales, qzeros = pack_awq_weight(w, GROUP_SIZE, dtype=dtype)
        yield x, qweight, qzeros, scales, GROUP_SIZE

    bench = AWQGemmBenchmark(
        op_name="awq_gemm",
        torch_op=torch_awq_gemm,
        input_fn=input_fn,
        gems_op=flag_gems.awq_gemm,
        dtypes=[torch.float16],
    )
    bench.run()
