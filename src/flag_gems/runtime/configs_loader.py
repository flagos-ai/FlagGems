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

import copy
import inspect
import os
import warnings
from itertools import product

import triton

from . import backend, common
from .backend.device_finder import DeviceDetector

_HYGON_BLAS_META_FIELDS = {
    "small_splitk_hygon": {"TM": "M", "TN": "N", "TK": "K"},
    "mm_hygon": {"BLOCK_M": "BM", "BLOCK_N": "BN", "BLOCK_K": "BK", "GROUP_M": "GM"},
    "compact_gemm_hygon": {
        "BLOCK_M": "BM",
        "BLOCK_N": "BN",
        "BLOCK_K": "BK",
        "GROUP_M": "GM",
    },
    "addmm_hygon_short_k": {"BN": "BN"},
    "addmm_hygon_tiled": {
        "BLOCK_SIZE_M": "BM",
        "BLOCK_SIZE_N": "BN",
        "BLOCK_SIZE_K": "BK",
        "GROUP_SIZE_M": "GM",
    },
    "addmm_hygon": {
        "BLOCK_SIZE_M": "BLOCK_M",
        "BLOCK_SIZE_N": "BLOCK_N",
        "BLOCK_SIZE_K": "BLOCK_K",
        "GROUP_SIZE_M": "GROUP_M",
    },
    "bmm_hygon": {
        "FAMILY": "FAMILY",
        "TM": "M",
        "TN": "N",
        "TK": "K",
        "GROUP": "GROUP",
        "SPLITS": "SPLITS",
        "PACK": "PACK",
    },
    "baddbmm_hygon": {
        "BLOCK_M": "BLOCK_M",
        "BLOCK_N": "BLOCK_N",
        "BLOCK_K": "BLOCK_K",
        "GROUP_M": "GROUP_M",
        "UNROLL": "UNROLL",
        "STAGE_SHARED": "STAGE_SHARED",
    },
    "baddbmm_packed": {
        "BLOCK_M": "BLOCK_M",
        "BLOCK_N": "BLOCK_N",
        "BLOCK_K": "BLOCK_K",
        "GROUP_M": "GROUP_M",
        "SPLIT_ROWS": "SPLIT_ROWS",
    },
    "router_gemm_hygon_matrix": {
        "BLOCK_M": "BLOCK_M",
        "BLOCK_N": "BLOCK_N",
        "BLOCK_K": "BLOCK_K",
        "GROUP_M": "GROUP_M",
    },
    "router_gemm_hygon_split": {"BM": "BM", "BN": "BN", "BK": "BK", "SK": "SK"},
    "router_gemm_hygon_aligned_split": {
        "BM": "BM",
        "BN": "BN",
        "BK": "BK",
        "SK": "SK",
        "GROUP_M": "GROUP_M",
        "matrix_instr_nonkdim": "MATRIX_INSTR_NONKDIM",
        "kpack": "KPACK",
    },
    "router_gemm_hygon_vector": {"BN": "BN", "BK": "BK"},
    "router_gemm_hygon_shared_vector": {"BM": "BM", "BN": "BN", "BK": "BK"},
    "router_gemm_hygon_narrow_matrix": {"BM": "BM", "BN": "BN", "BK": "BK"},
}


class TunedConfigLoader(object):
    _instance = None

    def __new__(cls, *args, **kargs):
        if cls._instance is None:
            cls._instance = super(TunedConfigLoader, cls).__new__(cls)
        return cls._instance

    def __init__(self):
        if not hasattr(self, "initialized"):
            self.initialized = True
            self.device = DeviceDetector()
            # primitive_yaml_config is simply the dictionary returned by yaml
            # and is reserved from being an attr for vendor customizability
            self.arch_specialized_yaml_config = None
            self.arch_heuristics_config = None
            self.vendor_primitive_yaml_config = self.get_vendor_tune_config()
            self.default_primitive_yaml_config = self.get_default_tune_config()
            # Heuristics configs are loaded lazily on first use (see
            # get_heuristics_config) to avoid importing all vendor op modules
            # at startup.  Set sentinels here so the lazy-load path can tell
            # whether loading has been attempted yet.
            self.vendor_heuristics_config = None
            self.default_heuristics_config = None
            self._heuristics_loaded = False
            self.update_config_from_arch()

            # gen_key is an identifier that indicates whether the current config needs to be generated automatically
            self.gen_key = "gen"
            # loaded_triton_config is wrapped in triton.Config according to primitive_yaml_config
            # and populated lazily by get_tuned_config on first access per op.
            self.loaded_triton_config = {}
            self.triton_config_default = {
                "num_stages": 2,
                "num_warps": 4,
                "num_ctas": 1,
                "maxnreg": None,
            }
            if self.device.vendor_name == "hygon":
                self.triton_config_default["num_ldmatrixes"] = 0
            self.expand_config_registry = self._build_expand_registry()

    def update_config_from_arch(self):
        try:
            archEvent = backend.BackendArchEvent()
            if archEvent.has_arch:
                self.arch_specialized_yaml_config = archEvent.autotune_configs
                self.arch_heuristics_config = archEvent.heuristics_configs
        except Exception as err:
            print(f"[INFO] : {err}")

    def _get_op_configs(self, op_name):
        """Get config for op_name from available config sources."""
        for config in (
            self.arch_specialized_yaml_config,
            self.vendor_primitive_yaml_config,
            self.default_primitive_yaml_config,
        ):
            if config and op_name in config:
                return config[op_name]
        return []

    def _create_triton_config(self, single_config, current_config):
        """Create a triton.Config with appropriate parameters."""
        kwargs = {
            "num_warps": current_config["num_warps"],
            "num_stages": current_config["num_stages"],
            "num_ctas": current_config["num_ctas"],
            "maxnreg": current_config["maxnreg"],
        }
        if (
            self.device.vendor_name == "hygon"
            and "num_ldmatrixes" in inspect.signature(triton.Config).parameters
        ):
            kwargs["num_ldmatrixes"] = current_config["num_ldmatrixes"]
        return triton.Config(single_config["META"], **kwargs)

    def _build_configs_by_op(self, op_name, ranges, pre_hook=None):
        if op_name == "mm_hygon_splitk":
            from flag_gems.runtime.backend._hygon.ops.gemm_config_profiles import (
                build_split_configs,
            )

            return build_split_configs(ranges, pre_hook=pre_hook)

        if op_name == "mm_hygon_splitk_post":
            return [
                triton.Config(
                    dict(BLOCK=block),
                    num_stages=stages,
                    num_warps=warps,
                    pre_hook=pre_hook,
                )
                for block in ranges["BLOCK"]
                for stages in ranges["s"]
                for warps in ranges["w"]
            ]

        fields = _HYGON_BLAS_META_FIELDS.get(op_name)
        if fields is not None:
            meta_ranges = [ranges[name] for name in fields.values()]
            return [
                triton.Config(
                    dict(zip(fields, values)),
                    num_stages=stages,
                    num_warps=warps,
                    pre_hook=pre_hook,
                )
                for *values, stages, warps in product(
                    *meta_ranges, ranges["s"], ranges["w"]
                )
            ]

        if op_name in (
            "mm_gemm",
            "mm_dense",
            "mm_nt_rows",
            "mm_wide",
            "bmm_gemm",
            "bmm_wide",
        ):
            fields = (
                "BM",
                "BN",
                "BK",
                "GROUP_M",
                "TRANSPOSE",
                "STATIC_K",
                "pipeline",
                "scenario",
            )
        else:
            fields = {
                "addmm_mthreads_small_m_ws": ("BLOCK_K", "NUM_SLOTS"),
                "mm_syrk": ("BT", "BK", "pipeline", "scenario"),
                "mm_pack": ("BR", "BC"),
                "mm_reduce": ("BLOCK",),
                "mm_simt_row": ("BN", "BK"),
                "mm_simt_column": ("BM", "BK"),
                "bmm_vector": ("BR", "BK"),
                "narrow_gemv_ascend": ("BM", "BK"),
                "column_gemv_ascend": ("BM", "BK"),
                "mv_column_ascend": ("BLOCK_N", "BLOCK_K", "CHUNK_K"),
                "mm_narrow_gemv_ascend": ("BLOCK_OUT", "BLOCK_K"),
                "nt_split_ascend": ("BLOCK_M", "BLOCK_N", "BLOCK_K", "SPLITS"),
                "split_k_ascend": ("BM", "BN", "BK", "SPLIT"),
                "mm_rectangular_ascend": ("BLOCK_M", "BLOCK_N", "BLOCK_K"),
                "mm_packed_narrow_ascend": ("BM", "BK"),
                "panel_gemm_ascend": ("BM", "BK"),
                "router_gemm_ascend": ("BM", "BN", "BK"),
            }.get(op_name)
        if fields is not None:
            return [
                triton.Config(
                    dict(zip(fields, values)),
                    num_stages=stages,
                    num_warps=warps,
                    pre_hook=pre_hook,
                )
                for values in product(*(ranges[field.upper()] for field in fields))
                for stages in ranges["s"]
                for warps in ranges["w"]
            ]

        if op_name == "mm_hygon":
            from flag_gems.runtime.backend._hygon.ops.gemm_config_profiles import (
                build_mm_configs,
            )

            return build_mm_configs(ranges, pre_hook=pre_hook)
        if op_name == "tiled_gemm_ascend":
            return [
                triton.Config(
                    dict(BM=bm, BN=bn, BK=bk),
                    num_stages=stages,
                    num_warps=warps,
                    pre_hook=pre_hook,
                )
                for bm, bn, bk in product(ranges["BM"], ranges["BN"], ranges["BK"])
                for stages in ranges["s"]
                for warps in ranges["w"]
            ]

        if op_name in ("bmm_ascend", "baddbmm_ascend"):
            return [
                triton.Config(
                    {
                        "TILE_M": tile_m,
                        "TILE_N": tile_n,
                        "TILE_K": tile_k,
                        "GROUP_M": group_m,
                    },
                    num_stages=stages,
                    num_warps=warps,
                    pre_hook=pre_hook,
                )
                for tile_m in ranges["TILE_M"]
                for tile_n in ranges["TILE_N"]
                for tile_k in ranges["TILE_K"]
                for group_m in ranges["GROUP_M"]
                for stages in ranges["s"]
                for warps in ranges["w"]
            ]

        if op_name in ("bmm", "bmm_mthreads_fma"):
            return [
                triton.Config(
                    {
                        "TILE_M": block_m,
                        "TILE_N": block_n,
                        "TILE_K": block_k,
                        "GROUP_M": 1 if block_m == 32 else 2,
                    },
                    num_stages=s,
                    num_warps=w,
                    pre_hook=pre_hook,
                )
                for block_m in ranges["BLOCK_M"]
                for block_n in ranges["BLOCK_N"]
                for block_k in ranges["BLOCK_K"]
                for s in ranges["s"]
                for w in ranges["w"]
            ]

        if op_name == "mv_reduce":
            return [
                triton.Config(
                    {"BLOCK": block},
                    num_stages=s,
                    num_warps=w,
                    pre_hook=pre_hook,
                )
                for block in ranges["BLOCK"]
                for s in ranges["s"]
                for w in ranges["w"]
            ]

        ws_fields = ("block_m", "block_n", "block_k", "panel_width", "pipeline_stages")
        fields = {
            "mm_mthreads_tme": (
                "ALGORITHM",
                "BLOCK_M",
                "BLOCK_N",
                "BLOCK_TAIL",
                "BLOCK_K",
                "STAGES",
                "CACHE_A",
                "LEADER_ONLY",
                "ROTATE_K",
                "CONSUMER_WARPS",
            ),
            "mm_mthreads_stream": (
                "BLOCK_M",
                "BLOCK_N",
                "BLOCK_K",
                "STAGES",
                "LEADER_ONLY",
                "INNER_CACHE",
                "OUTER_CACHE",
            ),
            "mthreads_small_m_gemv": ("BLOCK_N", "BLOCK_K"),
            "bmm_mthreads_ws": ws_fields,
            "mm_mthreads_narrow_stream": (
                "BLOCK_M",
                "BLOCK_N",
                "BLOCK_K",
                "STAGES",
                "INNER_CACHE",
                "OUTER_CACHE",
            ),
            "mm_mthreads_wide_tle": ("BLOCK_K", "BLOCK_TAIL", "STAGES", "GROUP_M"),
            "baddbmm_mthreads_ws": ws_fields,
            "baddbmm_mthreads_strided_b": ("BLOCK_M", "BLOCK_N", "BLOCK_K"),
            "router_gemm_mthreads_stream": (
                "STAGES",
                "INNER_CACHE",
                "OUTER_CACHE",
                "LEADER_ONLY",
            ),
            "router_gemm_mthreads_pipe": (
                "pipeline_stages",
                "UNROLL_K",
                "PRODUCER_REGS",
                "COMBINED_PIPE",
            ),
            "mm_mthreads_splitk": ("BLOCK_M", "BLOCK_N", "BLOCK_K"),
            "addmm_mthreads_ws": ws_fields,
            "mm_mthreads_ws": (*ws_fields, "UNROLL_K"),
            "addmm_gemm": (
                "BM",
                "BN",
                "BK",
                "GROUP_M",
                "TRANSPOSE",
                "STATIC_K",
                "FLAT_EPILOGUE",
                "SPLIT_K",
                "pipeline",
                "scenario",
            ),
            "addmm_vector": ("BN", "BK", "SPLIT_K"),
            "baddbmm_gemm": (
                "BM",
                "BN",
                "BK",
                "GROUP_M",
                "TRANSPOSE",
                "STATIC_K",
                "FLAT_EPILOGUE",
                "SPLIT_K",
                "pipeline",
                "scenario",
            ),
            "baddbmm_vector": ("BN", "BK", "SPLIT_K"),
            "router_gemm": (
                "BM",
                "BN",
                "BK",
                "GROUP_M",
                "SIMT",
                "SPLIT_K",
                "pipeline",
                "scenario",
            ),
        }.get(op_name)
        if fields is not None:
            return [
                triton.Config(
                    dict(zip(fields, values)),
                    num_stages=stages,
                    num_warps=warps,
                    pre_hook=pre_hook,
                )
                for values in product(*(ranges[field.upper()] for field in fields))
                for stages in ranges["s"]
                for warps in ranges["w"]
            ]

        if op_name in ("addmm", "addmm_mthreads_fma"):
            return [
                triton.Config(
                    {
                        "BLOCK_SIZE_M": block_m,
                        "BLOCK_SIZE_N": block_n,
                        "BLOCK_SIZE_K": block_k,
                    },
                    num_stages=s,
                    num_warps=w,
                    pre_hook=pre_hook,
                )
                for block_m in ranges["BLOCK_M"]
                for block_n in ranges["BLOCK_N"]
                for block_k in ranges["BLOCK_K"]
                for s in ranges["s"]
                for w in ranges["w"]
            ]

        if op_name in ("baddbmm", "baddbmm_mthreads_fma"):
            return [
                triton.Config(
                    {
                        "TILE_M": block_m,
                        "TILE_N": block_n,
                        "TILE_K": block_k,
                        "GROUP_M": 1 if block_m <= 32 else 2,
                    },
                    num_stages=s,
                    num_warps=w,
                    pre_hook=pre_hook,
                )
                for block_m in ranges["BLOCK_M"]
                for block_n in ranges["BLOCK_N"]
                for block_k in ranges["BLOCK_K"]
                for s in ranges["s"]
                for w in ranges["w"]
            ]

        if op_name == "mv_hygon":
            # gfx936 uses lane-first wave64 tiles. Keep the minimum owner
            # waves and one replicated tier: workgroup occupancy can matter
            # even when the extra waves do not own independent elements.
            # Leave register space for loads and addresses alongside the FP32
            # accumulation tile. The power-of-two geometry jumps from 128 to
            # 256 values/thread, consuming the whole VGPR budget at that tier.
            return [
                triton.Config(
                    {
                        "BLOCK_N": block_n,
                        "BLOCK_M": block_m,
                        "LOOP_STAGES": loop_stages,
                    },
                    num_stages=s,
                    num_warps=w,
                    pre_hook=pre_hook,
                )
                for block_n in ranges["BLOCK_N"]
                for block_m in ranges["BLOCK_M"]
                for loop_stages in ranges["LOOP_STAGES"]
                for s in ranges["s"]
                for w in ranges["w"]
                if w <= 2 * max(1, block_m * block_n // 64)
                and block_m * block_n <= 128 * 64 * w
            ]

        if op_name in ("mv", "mv_row", "mv_column", "mv_ascend", "mv_mthreads"):
            return [
                triton.Config(
                    {
                        "BLOCK_N": block_n,
                        "BLOCK_M": block_m,
                    },
                    num_stages=s,
                    num_warps=w,
                    pre_hook=pre_hook,
                )
                for block_n in ranges["BLOCK_N"]
                for block_m in ranges["BLOCK_M"]
                for s in ranges["s"]
                for w in ranges["w"]
            ]

        if op_name in ("mm_general_tma", "mm_sqmma"):
            group_m_values = ranges.get("GROUP_M", [8])
            return [
                triton.Config(
                    {
                        "BLOCK_M": block_m,
                        "BLOCK_N": block_n,
                        "BLOCK_K": block_k,
                        "GROUP_M": group_m,
                    },
                    num_stages=s,
                    num_warps=w,
                    pre_hook=pre_hook,
                )
                for block_m in ranges["BLOCK_M"]
                for block_n in ranges["BLOCK_N"]
                for block_k in ranges["BLOCK_K"]
                for group_m in group_m_values
                for s in ranges["s"]
                for w in ranges["w"]
            ]

        if op_name == "mm_tma_transposed_direct":
            shared_mem_limit = 220 * 1024
            return [
                triton.Config(
                    {
                        "BLOCK_M": block_m,
                        "BLOCK_N": block_n,
                        "BLOCK_K": block_k,
                        "N_MAJOR": n_major,
                    },
                    num_stages=s,
                    num_warps=w,
                    pre_hook=pre_hook,
                )
                for block_m in ranges["BLOCK_M"]
                for block_n in ranges["BLOCK_N"]
                for block_k in ranges["BLOCK_K"]
                for n_major in ranges["N_MAJOR"]
                for s in ranges["s"]
                for w in ranges["w"]
                if (block_m * block_k + block_k * block_n) * 2 * s + 1024
                <= shared_mem_limit
            ]

        if op_name == "mm_warp_specialized_tma":
            shared_mem_limit = 220 * 1024
            return [
                triton.Config(
                    {
                        "BLOCK_M": block_m,
                        "BLOCK_N": block_n,
                        "BLOCK_K": block_k,
                    },
                    num_stages=s,
                    num_warps=w,
                    pre_hook=pre_hook,
                )
                for block_m in ranges["BLOCK_M"]
                for block_n in ranges["BLOCK_N"]
                for block_k in ranges["BLOCK_K"]
                for s in ranges["s"]
                for w in ranges["w"]
                if (block_m * block_k + block_k * block_n) * 2 * s + 8192
                <= shared_mem_limit
            ]

        if op_name in ("mm", "mm_w8a8_fp8_skinny"):
            has_pipeline = "PIPELINE" in ranges
            has_scenario = "SCENARIO" in ranges
            pipelines = ranges.get("PIPELINE", [None])
            scenarios = ranges.get("SCENARIO", [None])
            return [
                triton.Config(
                    {
                        "BLOCK_M": block_m,
                        "BLOCK_N": block_n,
                        "BLOCK_K": block_k,
                        **({"pipeline": pipeline} if has_pipeline else {}),
                        **({"scenario": scenario} if has_scenario else {}),
                    },
                    num_stages=s,
                    num_warps=w,
                    pre_hook=pre_hook,
                )
                for block_m in ranges["BLOCK_M"]
                for block_n in ranges["BLOCK_N"]
                for block_k in ranges["BLOCK_K"]
                for pipeline in pipelines
                for scenario in scenarios
                for s in ranges["s"]
                for w in ranges["w"]
            ]

        if op_name in ("mm_ppu", "bmm_ppu", "bmm_ppu_narrow_n"):
            # PPU num_stages controls both Triton's software-pipeline option
            # and the explicit tl.range PIPE_STAGES constexpr.  Generate them
            # from the same loop variable instead of taking an accidental
            # Cartesian product of two nominally identical stage axes.
            configs = []
            element_bytes = 2  # PPU mm accepts FP16/BF16 only.
            shared_memory_budget = 240 * 1024
            max_accumulators_per_thread = 128
            for block_m in ranges["BLOCK_M"]:
                for block_n in ranges["BLOCK_N"]:
                    for block_k in ranges["BLOCK_K"]:
                        for group_m in ranges["GROUP_M"]:
                            for load_mode in ranges["LOAD_MODE"]:
                                for stages in ranges["s"]:
                                    pipeline_buffers = max(stages - 1, 1)
                                    shared_memory = (
                                        (block_m + block_n)
                                        * block_k
                                        * element_bytes
                                        * pipeline_buffers
                                    )
                                    if shared_memory > shared_memory_budget:
                                        continue
                                    for warps in ranges["w"]:
                                        accumulators_per_thread = (
                                            block_m * block_n // (warps * 32)
                                        )
                                        if (
                                            accumulators_per_thread
                                            > max_accumulators_per_thread
                                        ):
                                            continue
                                        configs.append(
                                            triton.Config(
                                                {
                                                    "BLOCK_M": block_m,
                                                    "BLOCK_N": block_n,
                                                    "BLOCK_K": block_k,
                                                    "GROUP_M": group_m,
                                                    "LOAD_MODE": load_mode,
                                                    "PIPE_STAGES": stages,
                                                },
                                                num_stages=stages,
                                                num_warps=warps,
                                                pre_hook=pre_hook,
                                            )
                                        )
            return configs

        if op_name == "mm_ppu_narrow_n":
            return [
                triton.Config(
                    {
                        "BLOCK_M": block_m,
                        "BLOCK_N": block_n,
                        "BLOCK_K": block_k,
                        "LOAD_MODE": load_mode,
                        "PIPE_STAGES": stages,
                    },
                    num_stages=stages,
                    num_warps=warps,
                    pre_hook=pre_hook,
                )
                for block_m in ranges["BLOCK_M"]
                for block_n in ranges["BLOCK_N"]
                for block_k in ranges["BLOCK_K"]
                for load_mode in ranges["LOAD_MODE"]
                for stages in ranges["s"]
                for warps in ranges["w"]
            ]

        if op_name == "mm_ppu_grouped_row_gemv":
            return [
                triton.Config(
                    {
                        "BLOCK_M": block_m,
                        "BLOCK_K": block_k,
                        "ROWS_PER_PROGRAM": rows_per_program,
                        "PIPE_STAGES": stages,
                    },
                    num_stages=stages,
                    num_warps=warps,
                    pre_hook=pre_hook,
                )
                for block_m in ranges["BLOCK_M"]
                for block_k in ranges["BLOCK_K"]
                for rows_per_program in ranges["ROWS_PER_PROGRAM"]
                for stages in ranges["s"]
                for warps in ranges["w"]
            ]

        if op_name == "bmm_gemv_ppu":
            return [
                triton.Config(
                    {"BLOCK_M": block_m, "BLOCK_K": block_k},
                    num_stages=stages,
                    num_warps=warps,
                    pre_hook=pre_hook,
                )
                for block_m in ranges["BLOCK_M"]
                for block_k in ranges["BLOCK_K"]
                for stages in ranges["s"]
                for warps in ranges["w"]
            ]

        if op_name in ("mm_ppu_small_m", "mm_ppu_mid_m", "bmm_ppu_small_m"):
            configs = []
            element_bytes = 2
            shared_memory_budget = 240 * 1024
            fixed_block_m = 16
            include_block_m = op_name == "mm_ppu_mid_m"
            if include_block_m:
                fixed_block_m = 32
            for block_n in ranges["BLOCK_N"]:
                for block_k in ranges["BLOCK_K"]:
                    for load_mode in ranges["LOAD_MODE"]:
                        for stages in ranges["s"]:
                            pipeline_buffers = max(stages - 1, 1)
                            shared_memory = (
                                (fixed_block_m + block_n)
                                * block_k
                                * element_bytes
                                * pipeline_buffers
                            )
                            if shared_memory > shared_memory_budget:
                                continue
                            for warps in ranges["w"]:
                                configs.append(
                                    triton.Config(
                                        {
                                            **(
                                                {"BLOCK_M": fixed_block_m}
                                                if include_block_m
                                                else {}
                                            ),
                                            "BLOCK_N": block_n,
                                            "BLOCK_K": block_k,
                                            "LOAD_MODE": load_mode,
                                            "PIPE_STAGES": stages,
                                        },
                                        num_stages=stages,
                                        num_warps=warps,
                                        pre_hook=pre_hook,
                                    )
                                )
            return configs

        if op_name in ("mm_ppu_split_k", "bmm_ppu_split_k"):
            return [
                triton.Config(
                    {
                        "BLOCK_M": block_m,
                        "BLOCK_N": block_n,
                        "BLOCK_K": block_k,
                        "SPLIT_K": split_k,
                        "LOAD_MODE": load_mode,
                        "INTERLEAVED": interleaved,
                        "PIPE_STAGES": stages,
                    },
                    num_stages=stages,
                    num_warps=warps,
                    pre_hook=pre_hook,
                )
                for block_m in ranges["BLOCK_M"]
                for block_n in ranges["BLOCK_N"]
                for block_k in ranges["BLOCK_K"]
                for split_k in ranges["SPLIT_K"]
                for load_mode in ranges["LOAD_MODE"]
                for interleaved in ranges["INTERLEAVED"]
                for stages in ranges["s"]
                for warps in ranges["w"]
                if split_k > 0
            ]

        if op_name in ("mm_ppu_split_k_reduce", "bmm_ppu_split_k_reduce"):
            return [
                triton.Config(
                    {"BLOCK": block, "VEC": vec},
                    num_stages=stages,
                    num_warps=warps,
                    pre_hook=pre_hook,
                )
                for block in ranges["BLOCK"]
                for vec in ranges["VEC"]
                for stages in ranges["s"]
                for warps in ranges["w"]
            ]

        if op_name in (
            "bmm_sqmma",
            "addmm_sqmma",
            "bmm_mthreads_sqmma",
            "addmm_mthreads_sqmma",
        ):
            return [
                triton.Config(
                    {
                        "BLOCK_SIZE_M": block_m,
                        "BLOCK_SIZE_N": block_n,
                        "BLOCK_SIZE_K": block_k,
                        **({"GROUP_M": group_m} if group_m is not None else {}),
                    },
                    num_stages=s,
                    num_warps=w,
                    pre_hook=pre_hook,
                )
                for block_m in ranges["BLOCK_M"]
                for block_n in ranges["BLOCK_N"]
                for block_k in ranges["BLOCK_K"]
                for group_m in ranges.get("GROUP_M", [None])
                for s in ranges["s"]
                for w in ranges["w"]
            ]

        if op_name in (
            "gemv",
            "gemv_ppu",
            "mm_ppu_multi_row_gemv",
            "mm_ppu_narrow_columns",
            "bmm_ppu_multi_row_gemv",
            "bmm_ppu_narrow_columns",
            "gemv_k_parallel",
            "mm_w8a8_fp8_gemv",
        ):
            ppu_gemv = op_name in (
                "gemv_ppu",
                "mm_ppu_multi_row_gemv",
                "mm_ppu_narrow_columns",
                "bmm_ppu_multi_row_gemv",
                "bmm_ppu_narrow_columns",
            )
            return [
                triton.Config(
                    {
                        "BLOCK_M": block_m,
                        "BLOCK_K": block_k,
                        **({"PIPE_STAGES": s} if ppu_gemv else {}),
                    },
                    num_stages=s,
                    num_warps=w,
                    pre_hook=pre_hook,
                )
                for block_m in ranges["BLOCK_M"]
                for block_k in ranges["BLOCK_K"]
                for s in ranges["s"]
                for w in ranges["w"]
            ]

        if op_name == "mm_splitk_two_step":
            has_pipeline = "PIPELINE" in ranges
            pipelines = ranges.get("PIPELINE", [None])
            return [
                triton.Config(
                    {
                        "BLOCK_M": block_m,
                        "BLOCK_N": block_n,
                        "BLOCK_K": block_k,
                        **({"pipeline": pipeline} if has_pipeline else {}),
                    },
                    num_stages=s,
                    num_warps=w,
                    pre_hook=pre_hook,
                )
                for block_m in ranges["BLOCK_M"]
                for block_n in ranges["BLOCK_N"]
                for block_k in ranges["BLOCK_K"]
                for pipeline in pipelines
                for s in ranges["s"]
                for w in ranges["w"]
            ]

        if op_name == "sparse_attention":
            return [
                triton.Config(
                    {"BLOCK": block},
                    num_stages=s,
                    num_warps=w,
                    pre_hook=pre_hook,
                )
                for block in ranges["BLOCK"]
                for s in ranges["s"]
                for w in ranges["w"]
            ]

        if op_name in (
            "fused_marlin_moe_w4a16_int4",
            "fused_marlin_moe_w4a16_int4_gemm_silu",
            "fused_marlin_moe_w4a16_mxfp4",
            "fused_marlin_moe_w4a16_mxfp4_gemm_silu",
        ):
            maxnreg_values = ranges.get("maxnreg", [None])
            return [
                triton.Config(
                    {
                        "BLOCK_SIZE_N": block_size_n,
                        "GROUP_SIZE_M": group_size_m,
                    },
                    num_stages=s,
                    num_warps=w,
                    maxnreg=maxnreg,
                    pre_hook=pre_hook,
                )
                for block_size_n in ranges["BLOCK_SIZE_N"]
                for group_size_m in ranges["GROUP_SIZE_M"]
                for s in ranges["s"]
                for w in ranges["w"]
                for maxnreg in maxnreg_values
            ]

        if op_name == "w8a8_block_fp8_bmm":
            return [
                triton.Config(
                    {"TILE_ORDER": tile_order},
                    num_stages=s,
                    num_warps=w,
                    pre_hook=pre_hook,
                )
                for tile_order in ranges["TILE_ORDER"]
                for s in ranges["s"]
                for w in ranges["w"]
            ]

        if op_name == "compute_global_topk_indices_and_lens":
            return [
                triton.Config(
                    {
                        "BLOCK": block,
                        "TPP": tpp,
                    },
                    num_stages=s,
                    num_warps=w,
                    pre_hook=pre_hook,
                )
                for block in ranges["BLOCK"]
                for tpp in ranges["TPP"]
                for s in ranges["s"]
                for w in ranges["w"]
                if block * tpp <= 1024
            ]

        if op_name in (
            "w8a8_block_fp8_general",
            "w8a8_block_fp8_bmm_general",
            "mm_w8a8_fp8_block_scaled",
        ):
            return [
                triton.Config(
                    {
                        "BLOCK_M": block_m,
                        "BLOCK_N": block_n,
                        "BLOCK_K": block_k,
                        "GROUP_M": group_m,
                    },
                    num_stages=s,
                    num_warps=w,
                    pre_hook=pre_hook,
                )
                for block_m in ranges["BLOCK_M"]
                for block_n in ranges["BLOCK_N"]
                for block_k in ranges["BLOCK_K"]
                for group_m in ranges["GROUP_M"]
                for s in ranges["s"]
                for w in ranges["w"]
            ]

        if op_name in (
            "mm_w8a8_fp8_musa_ws",
            "mm_w8a8_fp8_musa_ws_default",
            "mm_w8a8_fp8_musa_ws_fragmented",
            "mm_w8a8_fp8_musa_ws_fragmented_default",
        ):
            return [
                triton.Config(
                    dict(
                        BM=bm,
                        BN=bn,
                        BK=bk,
                        NC=nc,
                        CW=cw,
                        PW=pw,
                        STAGES=stages,
                        GM=gm,
                        **(
                            {"FRAGMENTED": fragmented} if fragmented is not None else {}
                        ),
                    ),
                    num_warps=cw,
                    num_stages=1,
                    pre_hook=pre_hook,
                )
                for bm in ranges["BM"]
                for bn in ranges["BN"]
                for bk in ranges["BK"]
                for nc in ranges["NC"]
                for cw in ranges["CW"]
                for pw in ranges["PW"]
                for stages in ranges["STAGES"]
                for gm in ranges["GM"]
                for fragmented in ranges.get("FRAGMENTED", [None])
                if nc * cw + pw <= 32
                and (not fragmented or nc == 2)
                and (bm + (bn + bn // 4 if fragmented else nc * bn)) * bk * stages
                <= 192 * 1024
                and 16 <= bm * bn // (cw * 32) <= 128
            ]

        if op_name in ("mm_w8a8_fp8_musa", "mm_w8a8_fp8_musa_default"):
            return [
                triton.Config(
                    {
                        "BLOCK_M": bm,
                        "BLOCK_N": bn,
                        "BLOCK_K": bk,
                        "GROUP_M": gm,
                        "PERSISTENT": persistent,
                    },
                    num_stages=stages,
                    num_warps=warps,
                    pre_hook=pre_hook,
                )
                for bm in ranges["BLOCK_M"]
                for bn in ranges["BLOCK_N"]
                for bk in ranges["BLOCK_K"]
                for gm in ranges["GROUP_M"]
                for persistent in ranges["PERSISTENT"]
                for stages in ranges["s"]
                for warps in ranges["w"]
                if (bm + bn) * bk * stages <= 192 * 1024 and bm * bn <= 128 * warps * 32
            ]

        if op_name in ("w8a8_block_fp8_general_tma", "mm_w8a8_fp8_general_tma"):
            group_m_values = ranges.get("GROUP_M", [None])
            return [
                triton.Config(
                    dict(
                        {
                            "BLOCK_M": block_m,
                            "BLOCK_N": block_n,
                            "BLOCK_K": block_k,
                        },
                        **({} if group_m is None else {"GROUP_M": group_m}),
                    ),
                    num_stages=s,
                    num_warps=w,
                    pre_hook=pre_hook,
                )
                for block_m in ranges["BLOCK_M"]
                for block_n in ranges["BLOCK_N"]
                for block_k in ranges["BLOCK_K"]
                for group_m in group_m_values
                for s in ranges["s"]
                for w in ranges["w"]
            ]

        if op_name == "mul_broadcast_tiled":
            return [
                triton.Config(
                    {"BLOCK_M": block_m, "BLOCK_N": block_n},
                    num_stages=stages,
                    num_warps=warps,
                    pre_hook=pre_hook,
                )
                for block_m in ranges["BLOCK_M"]
                for block_n in ranges["BLOCK_N"]
                for stages in ranges["s"]
                for warps in ranges["w"]
            ]

        if op_name in (
            "mul",
            "mul_broadcast_2d",
            "mul_broadcast_2d_dense_row",
            "mul_broadcast_2d_metax",
        ):
            return [
                triton.Config(
                    {"BLOCK_SIZE": block_size},
                    num_stages=s,
                    num_warps=w,
                    pre_hook=pre_hook,
                )
                for block_size in ranges["BLOCK_SIZE"]
                for s in ranges["s"]
                for w in ranges["w"]
            ]

        if op_name in (
            "w8a8_block_fp8_general_splitk",
            "w8a8_block_fp8_bmm_splitk",
            "mm_w8a8_fp8_block_scaled_splitk",
        ):
            return [
                triton.Config(
                    {
                        "BLOCK_M": block_m,
                        "BLOCK_N": block_n,
                        "BLOCK_K": block_k,
                        "SPLIT_K": split_k,
                    },
                    num_stages=s,
                    num_warps=w,
                    pre_hook=pre_hook,
                )
                for block_m in ranges["BLOCK_M"]
                for block_n in ranges["BLOCK_N"]
                for block_k in ranges["BLOCK_K"]
                for split_k in ranges["SPLIT_K"]
                for s in ranges["s"]
                for w in ranges["w"]
            ]

        if op_name in ("mm_splitk", "mm_w8a8_fp8_splitk", "addmm_ascend", "mm_ascend"):
            has_pipeline = "PIPELINE" in ranges
            pipelines = ranges.get("PIPELINE", [None])
            return [
                triton.Config(
                    {
                        "BLOCK_M": block_m,
                        "BLOCK_N": block_n,
                        "BLOCK_K": block_k,
                        "SPLIT_K": split_k,
                        **({"pipeline": pipeline} if has_pipeline else {}),
                    },
                    num_stages=s,
                    num_warps=w,
                    pre_hook=pre_hook,
                )
                for block_m in ranges["BLOCK_M"]
                for block_n in ranges["BLOCK_N"]
                for block_k in ranges["BLOCK_K"]
                for split_k in ranges["SPLIT_K"]
                for pipeline in pipelines
                for s in ranges["s"]
                for w in ranges["w"]
            ]

        return []

    def _build_single_expand_spec(
        self,
        op_name,
        expand_yaml_path=None,
        yaml_op_name=None,
    ):
        return {
            "yaml_op_name": yaml_op_name or op_name,
            "key": common.OP_KEY_ORDERS[op_name],
            "default_strategy": common.DEFAULT_STRATEGIES[op_name],
            "expand_yaml_path": expand_yaml_path,
        }

    def _iter_expand_config_candidates(self, op_name):
        vendor_name = self.device.vendor_name
        contexts = []
        try:
            arch_event = backend.BackendArchEvent()
            current_arch_path = getattr(arch_event, "current_arch_path", None)
            arch_name = getattr(arch_event, "arch", None)
            if arch_event.has_arch and current_arch_path:
                contexts.append((current_arch_path, arch_name))
        except Exception:
            pass

        backend_dir = os.path.join(os.path.dirname(__file__), "backend")
        contexts.append((os.path.join(backend_dir, f"_{vendor_name}"), vendor_name))

        seen = set()
        for base_dir, backend_name in contexts:
            filenames = []
            if op_name:
                filenames.extend(
                    (
                        f"{op_name}_{backend_name}_expand.yaml",
                        f"{op_name}_{vendor_name}_expand.yaml",
                        f"{op_name}_expand.yaml",
                    )
                )
            filenames.extend(
                (
                    f"general_ops_{backend_name}_expand.yaml",
                    f"general_ops_{vendor_name}_expand.yaml",
                    "general_ops_expand.yaml",
                )
            )

            for filename in filenames:
                path = os.path.normpath(os.path.join(base_dir, filename))
                if path in seen:
                    continue
                seen.add(path)
                yield path

    def _get_expand_config_path(self, op_name):
        for path in self._iter_expand_config_candidates(op_name):
            if os.path.exists(path):
                return path
        return None

    def _build_expand_registry(self):
        mm_expand_yaml_path = self._get_expand_config_path("mm")
        hygon_mm_expand_yaml_path = (
            mm_expand_yaml_path if self.device.vendor_name == "hygon" else None
        )
        mv_expand_yaml_path = hygon_mm_expand_yaml_path or self._get_expand_config_path(
            "mv"
        )

        musa_yaml = os.path.join(
            os.path.dirname(__file__), "backend", "_mthreads", "tune_configs.yaml"
        )
        return {
            "addmm_mthreads_ws": {
                "yaml_op_name": "addmm_mthreads_ws",
                "key": [
                    "M",
                    "N",
                    "K",
                    "stride_im",
                    "stride_in",
                    "BIAS_IS_VECTOR",
                    "BIAS_IS_SCALAR",
                    "BETA_ZERO",
                ],
                "default_strategy": ["default"] * 8,
            },
            "addmm_mthreads_sqmma": {
                "yaml_op_name": "addmm_sqmma",
                "key": ["M", "N", "K", "stride_im", "stride_in", "BETA_ZERO"],
                "default_strategy": ["default"] * 6,
            },
            "bmm_mthreads_ws": {
                "key": ["batch", "M", "N", "K", "wide_output_offsets"],
                "default_strategy": ["default"] * 5,
            },
            "mm_mthreads_narrow_stream": {
                "key": ["M", "N", "K", "TRANS_B"],
                "default_strategy": ["default"] * 4,
            },
            "mm_mthreads_wide_tle": {
                "key": ["M", "N", "K", "TRANS_B", "DTYPE"],
                "default_strategy": ["default"] * 5,
            },
            "bmm_mthreads_sqmma": {
                "yaml_op_name": "bmm_sqmma",
                "key": ["batch", "M", "N", "K"],
                "default_strategy": ["default", "align32", "align32", "align32"],
            },
            "addmm_mthreads_small_m_ws": {
                "yaml_op_name": "addmm_mthreads_small_m_ws",
                "key": [
                    "M",
                    "N",
                    "K",
                    "TRANS_B",
                    "BIAS_IS_VECTOR",
                    "BIAS_IS_SCALAR",
                    "BETA_ZERO",
                ],
                "default_strategy": ["default"] * 7,
            },
            "addmm_mthreads_fma": {
                "yaml_op_name": "addmm_mthreads_fma",
                "key": [
                    "M",
                    "N",
                    "K",
                    "stride_am",
                    "stride_ak",
                    "stride_bk",
                    "stride_bn",
                    "stride_im",
                    "stride_in",
                    "stride_cm",
                    "stride_cn",
                    "BETA_ZERO",
                ],
                "default_strategy": ["default"] * 12,
            },
            "baddbmm_mthreads_fma": {
                "yaml_op_name": "baddbmm",
                "key": [
                    "batch",
                    "M",
                    "N",
                    "K",
                    "bias_batch_stride",
                    "bias_M_stride",
                    "bias_N_stride",
                    "BETA_ZERO",
                ],
                "default_strategy": ["default"] * 8,
            },
            "mthreads_small_m_gemv": {
                "yaml_op_name": "mthreads_small_m_gemv",
                "key": [
                    "BATCH",
                    "LOGICAL_M",
                    "M",
                    "N",
                    "K",
                    "stride_bk",
                    "stride_bn",
                    "stride_bias_m",
                    "stride_bias_n",
                    "FUSE_BIAS",
                    "BETA_ZERO",
                ],
                "default_strategy": ["default"] * 11,
            },
            "baddbmm_mthreads_ws": {
                "yaml_op_name": "baddbmm_mthreads_ws",
                "key": [
                    "batch",
                    "M",
                    "N",
                    "K",
                    "stride_ib",
                    "stride_im",
                    "stride_in",
                    "BETA_ZERO",
                ],
                "default_strategy": ["default"] * 8,
            },
            "baddbmm_mthreads_strided_b": {
                "yaml_op_name": "baddbmm_mthreads_strided_b",
                "key": ["BATCH", "M", "N", "K", "stride_bk", "stride_bn"],
                "default_strategy": ["default"] * 6,
            },
            "bmm_mthreads_fma": {
                "yaml_op_name": "bmm_mthreads_fma",
                "key": ["batch", "M", "N", "K"],
                "default_strategy": ["default"] * 4,
            },
            "mm_mthreads_tme": {
                "yaml_op_name": "mm_mthreads_tme",
                "key": [
                    "N",
                    "S5000_BF16",
                    "K",
                    "M",
                    "TRANS_B",
                    "DTYPE",
                    "SPLIT_K",
                    "NUM_SMS",
                ],
                "default_strategy": ["default"] * 8,
            },
            "mm_mthreads_stream": {
                "yaml_op_name": "mm_mthreads_stream",
                "key": ["N", "M", "S5000_BF16", "K", "TRANS_B", "DTYPE", "SPLIT_K"],
                "default_strategy": ["default"] * 7,
            },
            "router_gemm_mthreads_stream": {
                "key": ["M", "N", "K", "TRANS_B", "DTYPE"],
                "default_strategy": ["default"] * 5,
            },
            "router_gemm_mthreads_pipe": {
                "key": ["M", "N", "K", "TRANS_B", "block_m"],
                "default_strategy": ["default"] * 5,
            },
            "mm_mthreads_splitk": {
                "yaml_op_name": "mm_mthreads_splitk",
                "key": [
                    "M",
                    "N",
                    "K",
                    "stride_am",
                    "stride_ak",
                    "stride_bk",
                    "stride_bn",
                ],
                "default_strategy": ["default"] * 7,
            },
            "mm_mthreads_ws": {
                "yaml_op_name": "mm_mthreads_ws",
                "key": ["M", "N", "S5000_BF16", "K"],
                "default_strategy": ["default"] * 4,
            },
            "addmm_gemm": self._build_single_expand_spec("addmm_gemm"),
            "addmm_vector": self._build_single_expand_spec("addmm_vector"),
            "baddbmm_gemm": self._build_single_expand_spec("baddbmm_gemm"),
            "baddbmm_vector": self._build_single_expand_spec("baddbmm_vector"),
            "narrow_gemv_ascend": {
                "key": ["M", "K", "WITH_BIAS", "BATCH", "a_batch_stride"],
                "default_strategy": ["default"] * 5,
            },
            "column_gemv_ascend": {
                "key": ["M", "K", "WITH_BIAS", "BATCH"],
                "default_strategy": ["default"] * 4,
            },
            "mm_narrow_gemv_ascend": {
                "key": ["M", "K"],
                "default_strategy": ["default"] * 2,
            },
            **{
                name: {"key": ["M", "N", "K"], "default_strategy": ["default"] * 3}
                for name in (
                    "mm_rectangular_ascend",
                    "panel_gemm_ascend",
                    "nt_split_ascend",
                )
            },
            "mm_packed_narrow_ascend": {
                "key": ["M", "N", "K", "rhs_stride_k", "rhs_stride_n"],
                "default_strategy": ["default"] * 5,
            },
            **{
                name: {
                    "key": [
                        "BATCH",
                        "M",
                        "N",
                        "K",
                        "TRANSPOSED",
                        "WITH_BIAS",
                        "HINT",
                        "a_batch_stride",
                    ],
                    "default_strategy": ["default"] * 8,
                }
                for name in ("tiled_gemm_ascend", "split_k_ascend")
            },
            "router_gemm_ascend": {
                "key": ["M", "N", "K", "XM", "XK", "WN", "WK", "SPLIT"],
                "default_strategy": ["default"] * 8,
                "expand_yaml_path": self._get_expand_config_path("router_gemm"),
            },
            "bmm_ascend": {
                "yaml_op_name": "bmm_ascend",
                "key": ["M", "N", "K", "BATCH", "DOT_PAD_ONLY_K"],
                "default_strategy": ["default"] * 5,
                "default_op_name": "bmm",
                "expand_yaml_path": self._get_expand_config_path("bmm"),
            },
            "mv_ascend": {
                "yaml_op_name": "mv_ascend",
                "key": ["M", "N", "stride_an", "stride_am", "stride_bm", "stride_cn"],
                "default_strategy": [
                    "align32",
                    "align32",
                    "default",
                    "default",
                    "default",
                    "default",
                ],
                "default_op_name": "mv",
                "expand_yaml_path": self._get_expand_config_path("mv"),
            },
            "mv_column_ascend": {
                "key": ["N", "K", "STRIDE_K", "STRIDE_X", "SPLIT"],
                "default_strategy": ["default"] * 5,
                "expand_yaml_path": self._get_expand_config_path("mv"),
            },
            "baddbmm_ascend": {
                "yaml_op_name": "baddbmm_ascend",
                "key": [
                    "M",
                    "N",
                    "K",
                    "BATCH",
                    "DOT_PAD_ONLY_K",
                    "BIAS_IS_VECTOR",
                    "bias_batch_stride",
                    "bias_M_stride",
                    "bias_N_stride",
                ],
                "default_strategy": ["default"] * 9,
                "default_op_name": "baddbmm",
                "expand_yaml_path": self._get_expand_config_path("baddbmm"),
            },
            "mm_ascend": {
                "yaml_op_name": "mm_ascend",
                "key": ["M", "N", "K"],
                "default_strategy": ["default"] * 3,
                "default_op_name": "mm",
                "expand_yaml_path": self._get_expand_config_path("mm_ascend"),
            },
            "addmm_ascend": {
                "yaml_op_name": "addmm_ascend",
                "key": [
                    "M",
                    "N",
                    "K",
                    "stride_am",
                    "stride_ak",
                    "stride_bk",
                    "stride_bn",
                    "stride_im",
                    "stride_in",
                    "stride_cm",
                    "stride_cn",
                    "BIAS_IS_VECTOR",
                    "BIAS_IS_SCALAR",
                    "BETA_IS_ZERO",
                    "DOT_PAD_ONLY_K",
                ],
                "default_strategy": ["default"] * 15,
                "expand_yaml_path": self._get_expand_config_path("addmm"),
            },
            "router_gemm": self._build_single_expand_spec("router_gemm"),
            **{
                name: self._build_single_expand_spec(
                    name, expand_yaml_path=self._get_expand_config_path("router_gemm")
                )
                for name in _HYGON_BLAS_META_FIELDS
                if name.startswith("router_gemm_hygon_")
            },
            **{
                name: {
                    "yaml_op_name": name,
                    "key": [
                        "M",
                        "N",
                        "K",
                        "AM",
                        "AK",
                        "BK_STRIDE",
                        "BN_STRIDE",
                        "DESCRIPTOR",
                        "SPLIT_K",
                    ],
                    "default_strategy": ["default"] * 9,
                    "expand_yaml_path": musa_yaml,
                }
                for name in ("mm_w8a8_fp8_musa", "mm_w8a8_fp8_musa_default")
            },
            **{
                name: {
                    "key": ["M", "N", "K"],
                    "default_strategy": ["default"] * 3,
                    "expand_yaml_path": musa_yaml,
                }
                for name in (
                    "mm_w8a8_fp8_musa_ws",
                    "mm_w8a8_fp8_musa_ws_default",
                    "mm_w8a8_fp8_musa_ws_fragmented",
                    "mm_w8a8_fp8_musa_ws_fragmented_default",
                )
            },
            "addmm": self._build_single_expand_spec(
                "addmm", expand_yaml_path=self._get_expand_config_path("addmm")
            ),
            **{
                name: self._build_single_expand_spec(
                    name, expand_yaml_path=self._get_expand_config_path(source)
                )
                for name, source in (
                    # Legacy callers without a public op use the BMM copy.
                    # Shared tuners supply their own operator's YAML path.
                    ("small_splitk_hygon", "bmm"),
                    ("compact_gemm_hygon", "bmm"),
                    ("mm_hygon", "mm"),
                    ("addmm_hygon_short_k", "addmm"),
                    ("addmm_hygon_tiled", "addmm"),
                )
            },
            "addmm_hygon": self._build_single_expand_spec(
                "addmm_hygon",
                expand_yaml_path=self._get_expand_config_path("addmm"),
                yaml_op_name="addmm",
            ),
            "bmm_hygon": self._build_single_expand_spec(
                "bmm_hygon",
                expand_yaml_path=self._get_expand_config_path("bmm"),
                yaml_op_name="bmm",
            ),
            "baddbmm_hygon": self._build_single_expand_spec(
                "baddbmm_hygon",
                expand_yaml_path=self._get_expand_config_path("baddbmm"),
                yaml_op_name="baddbmm",
            ),
            "baddbmm_packed": self._build_single_expand_spec(
                "baddbmm_packed",
                expand_yaml_path=self._get_expand_config_path("baddbmm"),
                yaml_op_name="baddbmm_packed",
            ),
            "addmm_sqmma": self._build_single_expand_spec("addmm_sqmma"),
            "baddbmm": self._build_single_expand_spec(
                "baddbmm", expand_yaml_path=self._get_expand_config_path("baddbmm")
            ),
            "bmm_gemm": self._build_single_expand_spec("bmm_gemm"),
            "bmm_wide": self._build_single_expand_spec("bmm_wide"),
            "bmm_vector": self._build_single_expand_spec("bmm_vector"),
            "mm_dense": self._build_single_expand_spec("mm_dense"),
            "mm_gemm": self._build_single_expand_spec("mm_gemm"),
            "mm_nt_rows": self._build_single_expand_spec("mm_nt_rows"),
            "mm_wide": self._build_single_expand_spec("mm_wide"),
            "mm_simt_row": self._build_single_expand_spec("mm_simt_row"),
            "mm_simt_column": self._build_single_expand_spec("mm_simt_column"),
            "mm_syrk": self._build_single_expand_spec("mm_syrk"),
            "mm_pack": self._build_single_expand_spec("mm_pack"),
            "mm_reduce": self._build_single_expand_spec("mm_reduce"),
            "bmm": self._build_single_expand_spec(
                "bmm", expand_yaml_path=self._get_expand_config_path("bmm")
            ),
            "bmm_ppu": {
                "yaml_op_name": "bmm_ppu",
                "key": [
                    "FUSE_BIAS",
                    "READ_BIAS",
                    "B_TRANSPOSED",
                    "aiu_load_mask",
                    "batch",
                    "M",
                    "N",
                    "K",
                ],
                "default_strategy": ["default"] * 8,
                "expand_yaml_path": None,
            },
            "bmm_ppu_narrow_n": {
                "yaml_op_name": "bmm_ppu_narrow_n",
                "key": [
                    "FUSE_BIAS",
                    "READ_BIAS",
                    "B_TRANSPOSED",
                    "aiu_load_mask",
                    "batch",
                    "M",
                    "N",
                    "K",
                ],
                "default_strategy": ["default"] * 8,
                "expand_yaml_path": None,
            },
            "bmm_ppu_multi_row_gemv": {
                "yaml_op_name": "bmm_ppu_multi_row_gemv",
                "key": [
                    "FUSE_BIAS",
                    "READ_BIAS",
                    "B_TRANSPOSED",
                    "batch",
                    "M",
                    "N",
                    "K",
                ],
                "default_strategy": ["default"] * 7,
                "expand_yaml_path": None,
            },
            "bmm_ppu_narrow_columns": {
                "yaml_op_name": "bmm_ppu_narrow_columns",
                "key": [
                    "FUSE_BIAS",
                    "READ_BIAS",
                    "B_TRANSPOSED",
                    "batch",
                    "M",
                    "N",
                    "K",
                ],
                "default_strategy": ["default"] * 7,
                "expand_yaml_path": None,
            },
            "bmm_ppu_split_k": {
                "yaml_op_name": "bmm_ppu_split_k",
                "key": ["B_TRANSPOSED", "aiu_load_mask", "batch", "M", "N", "K"],
                "default_strategy": ["default"] * 6,
                "expand_yaml_path": None,
            },
            "bmm_ppu_small_m": {
                "yaml_op_name": "bmm_ppu_small_m",
                "key": [
                    "FUSE_BIAS",
                    "READ_BIAS",
                    "B_TRANSPOSED",
                    "aiu_load_mask",
                    "batch",
                    "M",
                    "N",
                    "K",
                ],
                "default_strategy": ["default"] * 8,
                "expand_yaml_path": None,
            },
            "bmm_gemv_ppu": {
                "yaml_op_name": "bmm_gemv_ppu",
                "key": [
                    "FUSE_BIAS",
                    "READ_BIAS",
                    "B_TRANSPOSED",
                    "ROW_VECTOR",
                    "batch",
                    "OUT_SIZE",
                    "K",
                ],
                "default_strategy": ["default"] * 7,
                "expand_yaml_path": None,
            },
            "bmm_ppu_split_k_reduce": {
                "yaml_op_name": "bmm_ppu_split_k_reduce",
                "key": [
                    "FUSE_BIAS",
                    "READ_BIAS",
                    "M",
                    "N",
                    "total_elements",
                    "SPLIT_K",
                ],
                "default_strategy": ["default"] * 6,
                "expand_yaml_path": None,
            },
            "bmm_sqmma": self._build_single_expand_spec("bmm_sqmma"),
            "fused_marlin_moe_w4a16_int4": self._build_single_expand_spec(
                "fused_marlin_moe_w4a16_int4",
                expand_yaml_path=self._get_expand_config_path(
                    "fused_marlin_moe_w4a16_int4"
                ),
            ),
            "fused_marlin_moe_w4a16_int4_gemm_silu": self._build_single_expand_spec(
                "fused_marlin_moe_w4a16_int4_gemm_silu",
                expand_yaml_path=self._get_expand_config_path(
                    "fused_marlin_moe_w4a16_int4_gemm_silu"
                ),
            ),
            "fused_marlin_moe_w4a16_mxfp4": self._build_single_expand_spec(
                "fused_marlin_moe_w4a16_mxfp4",
                expand_yaml_path=self._get_expand_config_path(
                    "fused_marlin_moe_w4a16_mxfp4"
                ),
            ),
            "fused_marlin_moe_w4a16_mxfp4_gemm_silu": self._build_single_expand_spec(
                "fused_marlin_moe_w4a16_mxfp4_gemm_silu",
                expand_yaml_path=self._get_expand_config_path(
                    "fused_marlin_moe_w4a16_mxfp4_gemm_silu"
                ),
            ),
            "gemv": self._build_single_expand_spec("gemv"),
            "gemv_ppu": {
                "yaml_op_name": "gemv_ppu",
                "key": [
                    "FUSE_ADDMM",
                    "READ_BIAS",
                    "TRANSPOSED",
                    "B_TRANSPOSED",
                    "M",
                    "K",
                ],
                "default_strategy": ["default"] * 6,
                "expand_yaml_path": None,
            },
            "mm_ppu_multi_row_gemv": {
                "yaml_op_name": "mm_ppu_multi_row_gemv",
                "key": ["FUSE_ADDMM", "READ_BIAS", "B_TRANSPOSED", "M", "N", "K"],
                "default_strategy": ["default"] * 6,
                "expand_yaml_path": None,
            },
            "mm_ppu_narrow_columns": {
                "yaml_op_name": "mm_ppu_narrow_columns",
                "key": ["FUSE_ADDMM", "READ_BIAS", "B_TRANSPOSED", "M", "N", "K"],
                "default_strategy": ["default"] * 6,
                "expand_yaml_path": None,
            },
            "mm": self._build_single_expand_spec(
                "mm", expand_yaml_path=mm_expand_yaml_path
            ),
            "mm_hygon_splitk": {
                "yaml_op_name": "mm_hygon_splitk",
                "key": [
                    "M",
                    "N",
                    "K",
                    "stride_bk",
                    "stride_bn",
                    "B_K_CONTIGUOUS",
                    "ASYNC_LOAD_MASK",
                    "WAVE_PRIVATE_SYNC_SUPPORTED",
                    "M_ALIGNMENT",
                    "N_ALIGNMENT",
                ],
                "default_strategy": ["default"] * 10,
                "expand_yaml_path": hygon_mm_expand_yaml_path,
            },
            "mm_hygon_splitk_post": {
                "yaml_op_name": "mm_hygon_splitk_post",
                "key": ["MN", "SPLITS"],
                "default_strategy": ["default"] * 2,
                "expand_yaml_path": hygon_mm_expand_yaml_path,
            },
            "mm_hygon": {
                "yaml_op_name": "mm",
                "key": [
                    "M",
                    "N",
                    "K",
                    "stride_am",
                    "stride_bk",
                    "LARGE_TILE_CONFIGS",
                    "ASYNC_LOAD_MASK",
                    "K_DIVISIBLE_BY_16",
                    "B_K_CONTIGUOUS",
                ],
                "default_strategy": ["default"] * 9,
                "expand_yaml_path": mm_expand_yaml_path,
            },
            "mm_ppu": {
                "yaml_op_name": "mm_ppu",
                "key": [
                    "FUSE_ADDMM",
                    "READ_BIAS",
                    "B_TRANSPOSED",
                    "aiu_load_mask",
                    "M",
                    "N",
                    "K",
                ],
                "default_strategy": ["default"] * 7,
                "expand_yaml_path": None,
            },
            "mm_ppu_narrow_n": {
                "yaml_op_name": "mm_ppu_narrow_n",
                "key": [
                    "FUSE_ADDMM",
                    "READ_BIAS",
                    "B_TRANSPOSED",
                    "aiu_load_mask",
                    "M",
                    "N",
                    "K",
                ],
                "default_strategy": ["default"] * 7,
                "expand_yaml_path": None,
            },
            "mm_ppu_small_m": {
                "yaml_op_name": "mm_ppu_small_m",
                "key": [
                    "FUSE_ADDMM",
                    "READ_BIAS",
                    "B_TRANSPOSED",
                    "aiu_load_mask",
                    "M",
                    "N",
                    "K",
                ],
                "default_strategy": ["default"] * 7,
                "expand_yaml_path": None,
            },
            "mm_ppu_grouped_row_gemv": {
                "yaml_op_name": "mm_ppu_grouped_row_gemv",
                "key": ["FUSE_ADDMM", "READ_BIAS", "B_TRANSPOSED", "M", "N", "K"],
                "default_strategy": ["default"] * 6,
                "expand_yaml_path": None,
            },
            "mm_ppu_mid_m": {
                "yaml_op_name": "mm_ppu_mid_m",
                "key": [
                    "FUSE_ADDMM",
                    "READ_BIAS",
                    "B_TRANSPOSED",
                    "GROUPED_ROWS",
                    "aiu_load_mask",
                    "M",
                    "N",
                    "K",
                ],
                "default_strategy": ["default"] * 8,
                "expand_yaml_path": None,
            },
            "mm_ppu_split_k": {
                "yaml_op_name": "mm_ppu_split_k",
                "key": ["B_TRANSPOSED", "aiu_load_mask", "M", "N", "K"],
                "default_strategy": ["default"] * 5,
                "expand_yaml_path": None,
            },
            "mm_ppu_split_k_reduce": {
                "yaml_op_name": "mm_ppu_split_k_reduce",
                "key": ["FUSE_ADDMM", "READ_BIAS", "n_elements", "SPLIT_K"],
                "default_strategy": ["default"] * 4,
                "expand_yaml_path": None,
            },
            "mm_splitk_two_step": self._build_single_expand_spec(
                "mm", yaml_op_name="mm_splitk_two_step"
            ),
            "mm_sqmma": self._build_single_expand_spec(
                "mm_sqmma", yaml_op_name="mm_general_tma"
            ),
            "mm_general_tma": self._build_single_expand_spec("mm_general_tma"),
            "mm_tma_transposed_direct": self._build_single_expand_spec(
                "mm_tma_transposed_direct"
            ),
            "mm_warp_specialized_tma": self._build_single_expand_spec(
                "mm_warp_specialized_tma"
            ),
            "mv": self._build_single_expand_spec(
                "mv", expand_yaml_path=mv_expand_yaml_path
            ),
            "mv_row": self._build_single_expand_spec("mv_row"),
            "mv_column": self._build_single_expand_spec("mv_column"),
            "mv_mthreads": {
                "key": ["N", "M", "stride_an", "stride_am", "stride_bm", "stride_cn"],
                "default_strategy": ["default"] * 6,
            },
            "mv_reduce": self._build_single_expand_spec("mv_reduce"),
            # Hygon's MV tuner includes the three input strides in its cache
            # key. Use a separate expand contract so generic MV backends keep
            # their existing two-key FlagTune schema.
            "mv_hygon": self._build_single_expand_spec(
                "mv_hygon",
                yaml_op_name="mv",
                expand_yaml_path=mv_expand_yaml_path,
            ),
            "mul": self._build_single_expand_spec(
                "mul", expand_yaml_path=self._get_expand_config_path("mul")
            ),
            "mul_broadcast_tiled": self._build_single_expand_spec(
                "mul_broadcast_tiled"
            ),
            "mul_broadcast_2d": self._build_single_expand_spec(
                "mul_broadcast_2d",
                expand_yaml_path=self._get_expand_config_path("mul"),
                yaml_op_name="mul",
            ),
            "mul_broadcast_2d_dense_row": self._build_single_expand_spec(
                "mul_broadcast_2d_dense_row",
                expand_yaml_path=self._get_expand_config_path("mul"),
                yaml_op_name="mul",
            ),
            "mul_broadcast_2d_metax": self._build_single_expand_spec(
                "mul_broadcast_2d_metax",
                expand_yaml_path=self._get_expand_config_path("mul"),
                yaml_op_name="mul",
            ),
            "w8a8_block_fp8_general": self._build_single_expand_spec(
                "w8a8_block_fp8_general"
            ),
            "w8a8_block_fp8_general_splitk": self._build_single_expand_spec(
                "w8a8_block_fp8_general_splitk"
            ),
            "w8a8_block_fp8_general_tma": self._build_single_expand_spec(
                "w8a8_block_fp8_general_tma"
            ),
            "w8a8_block_fp8_bmm": self._build_single_expand_spec(
                "w8a8_block_fp8_bmm",
                expand_yaml_path=self._get_expand_config_path("w8a8_block_fp8_bmm"),
            ),
            "w8a8_block_fp8_bmm_general": self._build_single_expand_spec(
                "w8a8_block_fp8_bmm_general",
                expand_yaml_path=self._get_expand_config_path(
                    "w8a8_block_fp8_bmm_general"
                ),
            ),
            "w8a8_block_fp8_bmm_splitk": self._build_single_expand_spec(
                "w8a8_block_fp8_bmm_splitk",
                expand_yaml_path=self._get_expand_config_path(
                    "w8a8_block_fp8_bmm_splitk"
                ),
            ),
            "mm_splitk": self._build_single_expand_spec("mm_splitk"),
            "mm_w8a8_fp8_general_tma": self._build_single_expand_spec(
                "mm_w8a8_fp8_general_tma"
            ),
            "mm_w8a8_fp8_splitk": self._build_single_expand_spec("mm_w8a8_fp8_splitk"),
            "mm_w8a8_fp8_block_scaled": self._build_single_expand_spec(
                "mm_w8a8_fp8_block_scaled"
            ),
            "mm_w8a8_fp8_block_scaled_splitk": self._build_single_expand_spec(
                "mm_w8a8_fp8_block_scaled_splitk"
            ),
            "mm_w8a8_fp8_gemv": self._build_single_expand_spec("mm_w8a8_fp8_gemv"),
            "mm_w8a8_fp8_skinny": self._build_single_expand_spec("mm_w8a8_fp8_skinny"),
            "sparse_attention": self._build_single_expand_spec("sparse_attention"),
            "compute_global_topk_indices_and_lens": self._build_single_expand_spec(
                "compute_global_topk_indices_and_lens",
                expand_yaml_path=self._get_expand_config_path(
                    "compute_global_topk_indices_and_lens"
                ),
            ),
        }

    def load_all(self):
        for key in self.vendor_primitive_yaml_config:
            self.loaded_triton_config[key] = self.get_tuned_config(key)

    def get_vendor_heuristics_config(self):
        return backend.get_heuristic_config(self.device.vendor_name)

    def get_default_heuristics_config(self):
        return backend.get_heuristic_config("nvidia")

    def get_default_tune_config(self):
        return backend.get_tune_config("nvidia")

    def get_vendor_tune_config(self):
        return backend.get_tune_config(self.device.vendor_name)

    def _ensure_heuristics_loaded(self):
        """Load vendor and default heuristics configs on first use.

        Deferred from __init__ to avoid importing all vendor op modules at
        startup, which on slow CI file systems accounts for the majority of
        the ~125 s import cost per pytest process invocation.
        """
        if self._heuristics_loaded:
            return
        self._heuristics_loaded = True
        self.vendor_heuristics_config = self.get_vendor_heuristics_config()
        self.default_heuristics_config = self.get_default_heuristics_config()
        if self.vendor_heuristics_config is None:
            vendorname = self.device.vendor_name
            warnings.warn(
                f"The {vendorname} configuration of heuristics_config is None"
            )

    def get_heuristics_config(self, op_name):
        self._ensure_heuristics_loaded()
        if self.arch_heuristics_config and op_name in self.arch_heuristics_config:
            return self.arch_heuristics_config[op_name]
        elif self.vendor_heuristics_config and op_name in self.vendor_heuristics_config:
            return self.vendor_heuristics_config[op_name]
        elif (
            self.default_heuristics_config and op_name in self.default_heuristics_config
        ):
            return self.default_heuristics_config[op_name]
        else:
            warnings.warn(f"No heuristics config found for {op_name}")
            return None

    def _resolve_iteration_values(self, gen_config, config_var_key):
        if isinstance(config_var_key, (list, tuple)):
            return config_var_key
        if isinstance(config_var_key, int):
            return [config_var_key]
        return gen_config[config_var_key]

    def _gen_impl(
        self,
        gen_config,
        iteration_plan,
        std_config,
    ):
        all_configs = []
        final_step = len(iteration_plan)
        stack = [{"cur_config": std_config, "current_step": 0}]

        while stack:
            cur_state = stack[-1]
            stack.pop()
            cur_config = cur_state.get("cur_config")
            current_step = cur_state.get("current_step")

            if current_step == final_step:
                all_configs.append(
                    triton.Config(
                        cur_config["META"],
                        num_warps=cur_config["num_warps"],
                        num_stages=cur_config["num_stages"],
                        num_ctas=cur_config["num_ctas"],
                        maxnreg=cur_config["maxnreg"],
                    )
                )
            else:
                cur_entry = iteration_plan[current_step]
                cur_key = cur_entry["key"]
                key_config = self._resolve_iteration_values(
                    gen_config, cur_entry["source"]
                )
                for single_value in key_config:
                    new_config = copy.deepcopy(cur_config)
                    if cur_entry["kind"] == "meta_field":
                        new_config["META"][cur_key] = single_value
                    elif cur_entry["kind"] == "meta_block":
                        new_config["META"] = copy.deepcopy(single_value)
                    else:
                        new_config[cur_key] = single_value
                    stack.append(
                        {
                            "cur_config": new_config,
                            "current_step": current_step + 1,
                        }
                    )
        return all_configs

    def to_gen_config(self, gen_config):
        param_config = gen_config["param_map"]
        meta_config = param_config["META"]
        iteration_plan = []

        if isinstance(meta_config, dict):
            for meta_key, source in meta_config.items():
                iteration_plan.append(
                    {"key": meta_key, "source": source, "kind": "meta_field"}
                )
        else:
            iteration_plan.append(
                {"key": "META", "source": meta_config, "kind": "meta_block"}
            )

        for key, source in param_config.items():
            if key == "META":
                continue
            iteration_plan.append(
                {"key": key, "source": source, "kind": "config_field"}
            )

        current_config = {"META": {}}
        current_config.update(self.triton_config_default)
        return self._gen_impl(
            gen_config,
            iteration_plan,
            current_config,
        )

    def get_expand_config(self, op_name, yaml_path=None):
        op_spec = self.expand_config_registry.get(op_name)
        if op_spec is None:
            return -1

        key = op_spec.get("key", [])
        default_strategy = op_spec.get("default_strategy")
        expand_yaml_path = yaml_path or op_spec.get("expand_yaml_path")
        yaml_op_name = op_spec.get("yaml_op_name", op_name)
        if not expand_yaml_path:
            return -1

        try:
            expand_configs = backend.get_expand_config(
                op_name=yaml_op_name,
                file_path=expand_yaml_path,
            )
            if not isinstance(expand_configs, list):
                return -1

            gen_configs = []
            strategy_config = None
            for single_config in expand_configs:
                if isinstance(single_config, dict) and "param_map" in single_config:
                    gen_configs.append(single_config)

                if isinstance(single_config, dict) and "strategy" in single_config:
                    strategy_config = single_config.get("strategy")

            if not gen_configs:
                return -1

            strategy = default_strategy
            if isinstance(strategy_config, dict):
                strategy = [
                    strategy_config.get(k, default_strategy[idx])
                    for idx, k in enumerate(key)
                ]

            config_spaces = []
            for gen_config in gen_configs:
                param_map = gen_config.get("param_map")
                meta_map = param_map.get("META")
                ranges = {}
                for mapped_key in meta_map.values():
                    ranges[mapped_key.upper()] = gen_config[mapped_key]
                ranges["s"] = gen_config[param_map.get("num_stages")]
                ranges["w"] = gen_config[param_map.get("num_warps")]
                if "maxnreg" in param_map:
                    ranges["maxnreg"] = gen_config[param_map["maxnreg"]]
                config_spaces.append(ranges)

            return {
                "ranges": config_spaces[0],
                "config_spaces": config_spaces,
                "strategy": strategy,
                "include_default_configs": any(
                    bool(config.get("include_default_configs", False))
                    for config in gen_configs
                ),
            }
        except Exception:
            return -1

    def ops_get_configs(self, op_name, yaml_path=None, pre_hook=None):
        expand_config = self.get_expand_config(op_name, yaml_path=yaml_path)
        if expand_config == -1:
            return []

        def config_key(config):
            return (
                tuple(
                    sorted((key, repr(value)) for key, value in config.kwargs.items())
                ),
                getattr(config, "num_warps", None),
                getattr(config, "num_ctas", None),
                getattr(config, "num_stages", None),
                getattr(config, "maxnreg", None),
                repr(getattr(config, "ir_override", None)),
            )

        configs = []
        seen = set()
        for ranges in expand_config.get("config_spaces", [expand_config["ranges"]]):
            for config in self._build_configs_by_op(op_name, ranges, pre_hook=pre_hook):
                key = config_key(config)
                if key in seen:
                    continue
                configs.append(config)
                seen.add(key)
        if not expand_config["include_default_configs"]:
            return configs

        default_op_name = self.expand_config_registry[op_name].get(
            "default_op_name", op_name
        )
        for default_config in self.get_tuned_config(default_op_name):
            key = config_key(default_config)
            if key in seen:
                continue
            config = copy.deepcopy(default_config)
            config.pre_hook = pre_hook
            configs.append(config)
            seen.add(key)
        return configs

    def get_tuned_config(self, op_name):
        if op_name in self.loaded_triton_config:
            return self.loaded_triton_config[op_name]

        current_op_configs = self._get_op_configs(op_name)
        if not current_op_configs:
            return []

        if self.device.vendor_name == "mthreads" and op_name in (
            "mm_w8a8_fp8_musa",
            "mm_w8a8_fp8_musa_default",
            "mm_w8a8_fp8_musa_ws",
            "mm_w8a8_fp8_musa_ws_default",
            "mm_w8a8_fp8_musa_ws_fragmented",
            "mm_w8a8_fp8_musa_ws_fragmented_default",
        ):
            # These spaces share tune_configs.yaml but require the resource
            # pruning in their builders, not an unbounded Cartesian product.
            return self.ops_get_configs(op_name)

        configs = []

        for single_config in current_op_configs:
            if self.gen_key in single_config:
                configs.extend(self.to_gen_config(single_config))
                continue

            current_config = copy.deepcopy(self.triton_config_default)
            for default_param in current_config:
                if default_param in single_config:
                    current_config[default_param] = single_config[default_param]

            configs.append(self._create_triton_config(single_config, current_config))
        return configs
