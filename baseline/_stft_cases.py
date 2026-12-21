# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import torch


def grid():
    return [256, 512, 1024]


def key_shape(n_fft):
    return [2, 4096, n_fft]


def build(n_fft, dtype, device, center):
    shape = (2, 4096)
    part = (
        torch.float64
        if dtype in (torch.float64, torch.complex128)
        else (
            torch.float16
            if dtype in (torch.float16, torch.complex32)
            else torch.float32
        )
    )
    if dtype.is_complex:
        component = torch.float64 if dtype == torch.complex128 else torch.float32
        inp = torch.complex(
            torch.randn(shape, dtype=component, device=device),
            torch.randn(shape, dtype=component, device=device),
        ).to(dtype)
    else:
        inp = torch.randn(shape, dtype=dtype, device=device)
    win = min(n_fft, 512)
    kwargs = dict(
        hop_length=n_fft // 4,
        win_length=win,
        window=(
            None if n_fft == 256 else torch.hann_window(win, dtype=part, device=device)
        ),
        normalized=n_fft == 1024,
        onesided=not dtype.is_complex and n_fft != 512,
        return_complex=True,
        align_to_window=None if center or n_fft == 256 else n_fft == 1024,
    )
    if center:
        kwargs.update(center=True, pad_mode="reflect")
    return (inp, n_fft), kwargs
