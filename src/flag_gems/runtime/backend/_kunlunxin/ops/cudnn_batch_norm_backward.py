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

import logging

import torch

from .batch_norm import batch_norm_backward

logger = logging.getLogger(__name__)


def cudnn_batch_norm_backward(
    input,
    grad_output,
    weight,
    running_mean=None,
    running_var=None,
    save_mean=None,
    save_var=None,
    epsilon=1e-5,
    reserveSpace=None,
):
    """CUDNN batch-norm backward using saved training statistics on XPU.

    The third saved output of ``aten::cudnn_batch_norm`` is cuDNN's inverse
    standard deviation (the ATen parameter is named ``save_var`` but all
    callers pass ``1/sqrt(var + eps)``), so it is forwarded to
    ``batch_norm_backward`` unchanged.

    cuDNN accumulates and returns the weight/bias gradients in the parameter
    dtype, while the shared Kunlunxin ``batch_norm_backward`` operates in the
    input element dtype and selects fast paths typed to it.  For half and
    bfloat16 operands the reduction is therefore evaluated in float32 (and in
    float64 for float64 operands), and the input and parameter gradients are
    cast back to their owning dtypes.  This preserves the parameter-gradient
    dtype contract and avoids the input-dtype fast paths that mishandle
    mixed-precision or low-precision operands.
    """
    logger.debug("GEMS_KUNLUNXIN CUDNN_BATCH_NORM_BACKWARD")
    if save_mean is None or save_var is None:
        raise ValueError(
            "cudnn_batch_norm_backward requires the saved mean and inverse std"
        )
    if weight is None:
        raise ValueError("cudnn_batch_norm_backward requires an affine weight tensor")

    param_dtype = weight.dtype
    if input.dtype == torch.float64 or param_dtype == torch.float64:
        compute_dtype = torch.float64
    else:
        compute_dtype = torch.float32

    backward_input = input if input.dtype == compute_dtype else input.to(compute_dtype)
    backward_grad_output = (
        grad_output
        if grad_output.dtype == compute_dtype
        else grad_output.to(compute_dtype)
    )
    backward_weight = (
        weight if weight.dtype == compute_dtype else weight.to(compute_dtype)
    )
    backward_save_mean = (
        save_mean if save_mean.dtype == compute_dtype else save_mean.to(compute_dtype)
    )
    backward_save_var = (
        save_var if save_var.dtype == compute_dtype else save_var.to(compute_dtype)
    )

    input_grad, weight_grad, bias_grad = batch_norm_backward(
        backward_grad_output,
        backward_input,
        backward_weight,
        running_mean,
        running_var,
        backward_save_mean,
        backward_save_var,
        train=True,
        eps=epsilon,
        output_mask=(True, True, True),
    )
    if input_grad is not None and input_grad.dtype != input.dtype:
        input_grad = input_grad.to(input.dtype)
    if weight_grad is not None and weight_grad.dtype != param_dtype:
        weight_grad = weight_grad.to(param_dtype)
    if bias_grad is not None and bias_grad.dtype != param_dtype:
        bias_grad = bias_grad.to(param_dtype)
    return input_grad, weight_grad, bias_grad
