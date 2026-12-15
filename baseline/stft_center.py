# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import _stft_cases
import torch

OP_NAME = "stft_center"
DTYPES = [
    torch.float32,
    torch.complex64,
    torch.float16,
    torch.float64,
    torch.complex128,
]
IS_INPLACE = False
NATIVE_UNAVAILABLE_REASON = None


def native():
    return torch.ops.aten.stft.center


grid = _stft_cases.grid
key_shape = _stft_cases.key_shape


def build_inputs(binding, dtype, device):
    return _stft_cases.build(binding, dtype, device, center=True)
