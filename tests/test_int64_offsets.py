import pytest
import torch
import triton

from flag_gems.ops.hardsigmoid import hardsigmoid_kernel
from flag_gems.ops.hardswish import hardswish_kernel
from flag_gems.ops.selu import selu_kernel
from flag_gems.ops.squeeze_copy import _squeeze_copy_kernel
from flag_gems.ops.t_copy import copy_1d_strided_kernel
from flag_gems.ops.view_copy import _view_copy_kernel

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.mem_get_info()[0] < 6 * 2**30,
    reason="needs CUDA with >6 GiB free for >2**31-element tensors",
)


@pytest.mark.parametrize(
    "kernel",
    [
        hardswish_kernel,
        hardsigmoid_kernel,
        selu_kernel,
        _view_copy_kernel,
        _squeeze_copy_kernel,
    ],
)
def test_elementwise_kernels_int64_offsets(kernel):
    n = 2**31 + 1024
    x = torch.full((n,), 3, dtype=torch.uint8, device="cuda")
    out = torch.empty_like(x)
    kernel[(triton.cdiv(n, 1024),)](x, out, n, BLOCK_SIZE=1024)
    torch.cuda.synchronize()
    assert out[-1].item() != 0


def test_t_copy_1d_int64_offsets():
    n = 2**31 + 1024
    x = torch.full((n,), 3, dtype=torch.uint8, device="cuda")
    out = torch.empty_like(x)
    copy_1d_strided_kernel[(triton.cdiv(n, 1024),)](
        x, out, 1, 1, n, BLOCK_SIZE=1024
    )
    torch.cuda.synchronize()
    assert out[-1].item() == 3
