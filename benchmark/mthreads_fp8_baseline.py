# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Complete vendor FP8 baseline, selected explicitly by acceptance runs."""

import sys


def make_vendor_bmm_baseline():
    # Initialization must precede FlagGems registration. Do not silently change
    # the dispatch table after candidate import or fall back to a different op.
    runtime = sys.modules.get("flaggems_mthreads_fp8_acceptance")
    if runtime is None:
        raise RuntimeError(
            "Use tools/mthreads_fp8_entry.py to initialize vLLM-MUSA before pytest"
        )
    vendor_apply = runtime.vendor_apply
    torch = runtime.torch

    def vendor_channel_fp8_bmm(
        A, B, A_fp8, B_fp8, A_scale, B_scale, out, block_m, block_n, block_k
    ):
        outputs = [
            vendor_apply(
                None,
                A=A_fp8[index],
                B=B_fp8[index],
                As=A_scale[index],
                Bs=B_scale[index].t(),
                out_dtype=out.dtype,
                bias=None,
                output_shape=list(out.shape[1:]),
            )
            for index in range(A_fp8.shape[0])
        ]
        return outputs[0].unsqueeze(0) if len(outputs) == 1 else torch.stack(outputs)

    return (
        vendor_channel_fp8_bmm,
        vendor_apply.__module__ + "." + vendor_apply.__qualname__,
    )
