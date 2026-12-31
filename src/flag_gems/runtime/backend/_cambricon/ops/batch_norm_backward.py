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

logger = logging.getLogger(__name__)


def batch_norm_backward(
    grad_out,
    input,
    weight=None,
    running_mean=None,
    running_var=None,
    save_mean=None,
    save_invstd=None,
    train=False,
    eps=1e-5,
    output_mask=None,
):
    from flag_gems.ops.batch_norm import native_batch_norm_backward

    logger.debug("GEMS_CAMBRICON BATCH_NORM_BACKWARD")
    # On MLU the forward call may return non-empty placeholders during
    # evaluation. The backward pass must use the running statistics.
    if not train and running_mean is not None and running_var is not None:
        save_mean = save_invstd = None
    # Parameter gradients have the statistics dtype on MLU. Accumulate
    # in that dtype before storing, rather than widening a rounded result.
    wide = (
        train
        and save_mean is not None
        and save_mean.dtype == torch.float32
        and input.dtype in (torch.float16, torch.bfloat16)
    )
    dx, dw, db = native_batch_norm_backward(
        grad_out.float() if wide else grad_out,
        input.float() if wide else input,
        weight.float() if wide and weight is not None else weight,
        running_mean,
        running_var,
        save_mean,
        save_invstd,
        train,
        eps,
        output_mask,
    )
    if wide and dx is not None:
        dx = dx.to(input.dtype)
    return dx, dw, db
