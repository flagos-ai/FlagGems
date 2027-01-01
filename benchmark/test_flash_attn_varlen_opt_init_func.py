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

from typing import Any, List, Optional

import pytest
import torch

import flag_gems

from . import base, utils

vendor_name = flag_gems.vendor_name

# vLLM's Python package can be importable while its compiled flash-attention
# kernels are not registered; the benchmark baseline then fails inside
# torch.ops._vllm_fa2_C with `_OpNamespace has no attribute 'varlen_fwd'`.
HAS_VLLM_FA2 = hasattr(torch.ops._vllm_fa2_C, "varlen_fwd")


class FlashAttnVarlenOptInitBenchmark(base.Benchmark):
    """
    benchmark for flash_attn_varlen_lse_func
    """

    def set_shapes(self, shape_file_path: Optional[List[Any]] = None):
        # Collecting from qwen/Qwen3-1.7B --random-input 512 --random-output 2048 --num-prompts 200 --request-rate inf
        # Format: (cu_seq_lens_q, seqused_k, num_heads, head_size, block_size, num_blocks, alibi, soft_cap)

        all_cu_seq_lens_q = [
            tuple(range(0, 45))
            + (
                105,
                121,
                137,
                153,
                169,
                185,
                201,
                217,
                233,
                249,
                265,
            ),
            tuple(range(0, 196))
            + (
                211,
                226,
                240,
                253,
                265,
            ),
            (
                0,
                1,
                2,
                72,
            ),
            (
                0,
                512,
            ),
        ]
        all_seqused_k = [
            (515,) + (514,) * 20 + (513,) * 20 + (512,) * 14,
            (2333,)
            + (2331,) * 20
            + (2330,) * 20
            + (2329,) * 14
            + (2328,) * 18
            + (2327,) * 15
            + (2326,) * 17
            + (2325,) * 18
            + (2324,) * 21
            + (2323,) * 22
            + (2322,) * 24
            + (2321,) * 5
            + (
                2320,
                2319,
                2318,
                2317,
                2316,
            ),
            (
                1,
                1,
                70,
            ),
            (512,),
        ]

        num_heads = 16
        num_heads_k = 8
        head_dim = 128
        # DTK paged attention on gfx936 requires a multiple of 64 tokens
        # per block. Keep the cache capacity at 32,000 tokens on all backends.
        block_size = 64 if vendor_name == "hygon" else 16
        num_blocks = 32000 // block_size
        alibi = False
        soft_cap = None

        # cu_seq_lens_q = all_cu_seq_lens_q[1]
        # seqused_k = all_seqused_k[1]
        all_configs = [
            (
                cu_seq_lens_q,
                seqused_k,
                num_heads,
                num_heads_k,
                head_dim,
                block_size,
                num_blocks,
                alibi,
                soft_cap,
            )
            for cu_seq_lens_q, seqused_k in zip(all_cu_seq_lens_q, all_seqused_k)
        ]

        self.shapes = all_configs

    def get_input_iter(self, dtype):
        for config in self.shapes:
            yield self.flash_attn_varlen_input_fn(config, dtype, self.device)

    def flash_attn_varlen_input_fn(self, config, dtype, device):
        """Input function for flash attention varlen benchmark"""
        (
            cu_query_lens,
            seqused_k,
            num_query_heads,
            num_kv_heads,
            head_size,
            block_size,
            num_blocks,
            alibi,
            soft_cap,
        ) = config

        if alibi is True and soft_cap is not None:
            return

        num_seqs = len(cu_query_lens) - 1
        max_query_len = max(
            map(lambda x, y: x - y, cu_query_lens[1:], cu_query_lens[:-1])
        )
        max_kv_len = max(seqused_k)
        window_size = (-1, -1)
        scale = head_size**-0.5

        assert num_seqs == len(seqused_k)

        with torch.device(device):
            query = torch.randn(
                cu_query_lens[-1],
                num_query_heads,
                head_size,
                dtype=dtype,
                device=device,
            )
            out = torch.empty_like(query)
            lse = torch.empty(
                (num_query_heads, cu_query_lens[-1]), dtype=torch.float, device=device
            )
            # lse = None
            key_cache = torch.randn(
                num_blocks,
                block_size,
                num_kv_heads,
                head_size,
                dtype=dtype,
                device=device,
            )
            value_cache = torch.randn_like(key_cache)
            cu_query_lens = torch.tensor(
                cu_query_lens, dtype=torch.int32, device=device
            )
            seqused_k = torch.tensor(seqused_k, dtype=torch.int32, device=device)

            max_num_blocks_per_seq = (max_kv_len + block_size - 1) // block_size
            block_tables = torch.randint(
                0,
                num_blocks,
                (num_seqs, max_num_blocks_per_seq),
                dtype=torch.int32,
                device=device,
            )

            causal = True

            if alibi:
                alibi_slopes = (
                    torch.ones(
                        num_seqs, num_query_heads, device=device, dtype=torch.float32
                    )
                    * 0.3
                )
            else:
                alibi_slopes = None

        return (
            query,
            key_cache,
            value_cache,
            max_query_len,
            cu_query_lens,
            max_kv_len,
            None,
            seqused_k,
            None,
            0.0,
            scale,
            causal,
            window_size,
            soft_cap if soft_cap is not None else 0,
            alibi_slopes,
            False,
            False,
            block_tables,
            False,
            out,
            lse,
            None,
            None,
            None,
            None,
            None,
            0,
            1,
            0,
            None,
            2,
        )


def flash_attn_varlen_func_ref(*args, **kwargs):
    (
        q,
        k,
        v,
        max_seqlen_q,
        cu_seqlens_q,
        max_seqlen_k,
        cu_seqlens_k,  # only used for non-paged prefill
        seqused_k,
        q_v,
        dropout_p,
        softmax_scale,
        causal,
        window_size,
        softcap,  # 0.0 means deactivated
        alibi_slopes,
        deterministic,
        return_attn_probs,
        block_table,
        return_softmax_lse,
        out,
        lse,
        # Dummy FA3 arguments
        scheduler_metadata,
        q_descale,
        k_descale,
        v_descale,
        s_aux,
        num_splits,
        cp_world_size,
        cp_rank,
        cp_tot_seqused_k,
        fa_version,
    ) = args

    if vendor_name == "hygon":
        # DTK provides paged attention through flash_attn, without vLLM's CUDA extension.
        from flash_attn import flash_attn_varlen_func
    else:
        from vllm.vllm_flash_attn.flash_attn_interface import flash_attn_varlen_func

    # Keyword arguments: the vLLM signature orders the FA3 tail parameters
    # (num_splits / fa_version / s_aux / cp_*) differently across releases,
    # so positional passing would bind fa_version into num_splits.
    result = flash_attn_varlen_func(
        q=q,
        k=k,
        v=v,
        max_seqlen_q=max_seqlen_q,
        cu_seqlens_q=cu_seqlens_q,
        max_seqlen_k=max_seqlen_k,
        cu_seqlens_k=cu_seqlens_k,  # only used for non-paged prefill
        seqused_k=seqused_k,
        q_v=q_v,
        dropout_p=dropout_p,
        softmax_scale=softmax_scale,
        causal=causal,
        window_size=window_size,
        softcap=softcap,  # 0.0 means deactivated
        alibi_slopes=alibi_slopes,
        deterministic=deterministic,
        return_attn_probs=return_attn_probs,
        block_table=block_table,
        return_softmax_lse=return_softmax_lse,
        out=out,
        # Dummy FA3 arguments
        scheduler_metadata=scheduler_metadata,
        q_descale=q_descale,
        k_descale=k_descale,
        v_descale=v_descale,
        fa_version=fa_version,
    )
    return result


@pytest.mark.flash_attn_varlen_opt_func
@pytest.mark.skipif(
    vendor_name != "hygon" and utils.SkipVersion("vllm", "<0.9"),
    reason="vLLM version prior to 0.9 does not include the flash_attn_varlen_func API.",
)
@pytest.mark.skipif(
    utils.SkipVersion("torch", "<2.7"),
    reason="Torch version prior to 2.7 is not compatible with VLLM.",
)
@pytest.mark.skipif(vendor_name == "kunlunxin", reason="#2887: Not working")
@pytest.mark.skipif(flag_gems.vendor_name == "cambricon", reason="#2889: TypeError")
@pytest.mark.skip_native(
    vendors=["enflame"],
    reason=(
        "vllm.vllm_flash_attn requires the CUDA flash attention extensions "
        "(_vllm_fa2_C / _vllm_fa3_C), which the enflame GCU backend does not "
        "provide, so the native flash attention baseline cannot be executed"
    ),
)
@pytest.mark.skipif(
    vendor_name != "hygon" and not HAS_VLLM_FA2,
    reason="vllm flash-attn kernels are not registered (torch.ops._vllm_fa2_C.varlen_fwd)",
)
def test_flash_attn_varlen_opt_func(monkeypatch):
    monkeypatch.setenv("VLLM_CONFIGURE_LOGGING", "0")

    bench = FlashAttnVarlenOptInitBenchmark(
        op_name="flash_attn_varlen_opt_func",
        torch_op=flash_attn_varlen_func_ref,
        dtypes=[torch.float16, torch.bfloat16],
    )
    bench.set_gems(flag_gems.flash_attn_varlen_opt_func)
    bench.run()
