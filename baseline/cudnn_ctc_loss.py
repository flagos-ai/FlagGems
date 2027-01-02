# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import torch

OP_NAME = "cudnn_ctc_loss"
DTYPES = [torch.float32]
IS_INPLACE = False
NATIVE_UNAVAILABLE_REASON = None


def native():
    return getattr(torch.ops.aten._cudnn_ctc_loss, "default", None)


def grid():
    return [(64, 4, 32, 16), (256, 16, 64, 48), (512, 32, 64, 48), (1024, 32, 128, 96)]


def key_shape(binding):
    return list(binding[:3])


def build_inputs(binding, dtype, device):
    t, batch, classes, target_length = binding
    probs = torch.randn((t, batch, classes), dtype=dtype, device=device).log_softmax(-1)
    targets = torch.randint(
        1, classes, (batch * target_length,), device="cpu", dtype=torch.int32
    )
    return (probs, targets, [t] * batch, [target_length] * batch, 0, False, False), {}
