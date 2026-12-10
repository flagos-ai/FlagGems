# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Baseline for flash_attn_varlen_opt_func - UNSUPPORTED

Reason: benchmark/test_flash_attn_varlen_opt_init_func.py: nested external import: from vllm.vllm_flash_attn.flash_attn_interface import flash_attn_varlen_func
"""

OP_NAME = "flash_attn_varlen_opt_func"
DTYPES = []
IS_INPLACE = False
NATIVE_UNAVAILABLE_REASON = "benchmark/test_flash_attn_varlen_opt_init_func.py: nested external import: from vllm.vllm_flash_attn.flash_attn_interface import flash_attn_varlen_func"
BASELINE_STATUS = "UNSUPPORTED"

def native():
    return None

def grid():
    return []

def build_inputs(binding, dtype, device):
    raise RuntimeError("Unsupported")

def key_shape(binding):
    return str(binding)

def config(binding, dtype):
    return {"unsupported": True}
