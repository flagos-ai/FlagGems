import logging

from ..utils.readonly_data import prepare_shared_readonly, preserve_readonly_contiguous
from .addmm import _alloc_2d_output, _evas_addmm_launch
from .mm import evas_general_mm

logger = logging.getLogger(__name__)


def linear(input, weight, bias=None):
    """y = x @ W^T + b using EVAS affine GEMM/AddMM without transposing W."""
    logger.debug("GEMS_EVAS LINEAR")
    single_1d = input.dim() == 1
    if single_1d:
        input = input.unsqueeze(0)

    batch_dims = input.shape[:-1]
    M = 1
    for dim in batch_dims:
        M *= dim
    K = input.shape[-1]
    N = weight.shape[0]

    input_flat = input.reshape(M, K)
    if input_flat.stride(0) == 0 or input_flat.stride(1) == 0:
        input_flat = input_flat.contiguous()
    else:
        input_flat = preserve_readonly_contiguous(input_flat)

    if weight.stride(0) == 0 or weight.stride(1) == 0:
        weight = weight.contiguous()
    elif M <= 16:
        weight = prepare_shared_readonly(weight, name="weight")
    else:
        weight = preserve_readonly_contiguous(weight)
    weight_t = weight.t()

    output = _alloc_2d_output(M, N, input.dtype, input.device)
    if bias is not None:
        _evas_addmm_launch(bias, input_flat, weight_t, output, beta=1.0, alpha=1.0)
    else:
        evas_general_mm(input_flat, weight_t, output, M, N, K)

    output = output.reshape(*batch_dims, N)
    return output.squeeze(0) if single_1d else output
