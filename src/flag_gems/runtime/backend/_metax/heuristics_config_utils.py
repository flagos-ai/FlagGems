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

import math

import torch
import triton


def _metax_max_num_warps():
    """Return the maximum number of warps safe on the current device.

    MetaX C550 has warp_size=64 and max 512 threads per block, so
    max safe num_warps is 8 (64*8=512).  For standard warp_size=32
    devices this returns 16, preserving existing behavior.
    """
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    return 512 // props.warp_size


def simple_elementwise_blocksize_heur(args):
    return 512


def addmm_heur_upgrade(args):
    num_tiles = math.ceil(
        (args["M"] * args["N"]) / (args["BLOCK_SIZE_M"] * args["BLOCK_SIZE_N"])
    )
    return num_tiles.bit_length() > 31


def addmm_heur_upgrade_a_offs(args):
    return math.ceil(args["M"] * args["K"]).bit_length() > 31


def addmm_heur_upgrade_b_offs(args):
    return math.ceil(args["K"] * args["N"]).bit_length() > 31


def addmm_heur_upgrade_c_offs(args):
    return math.ceil(args["M"] * args["N"]).bit_length() > 31


def argmax_heur_block_m(args):
    return 4 if args["M"] < 4096 else 8


def argmax_heur_block_n(args):
    return min(4096, triton.next_power_of_2(args["N"]))


def argmax_heur_tile_k(args):
    MAX_TILE_K = 512
    NUM_SMS = torch.cuda.get_device_properties(
        torch.cuda.current_device()
    ).multi_processor_count

    K = args["K"]
    M = args["M"]

    if K <= 128:
        return 1 << (K.bit_length() - 1) if K > 0 else 1

    tile_k = 64
    upper_bound = min(K, MAX_TILE_K)

    while tile_k <= upper_bound:
        num_blocks = M * triton.cdiv(K, tile_k)
        num_waves = num_blocks / NUM_SMS
        if num_waves > 1 and (tile_k * 2 <= upper_bound):
            tile_k *= 2
        else:
            break

    return tile_k


def argmax_heur_tile_n_non_inner(args):
    n = args["N"]
    tile_k = args["TILE_K"]

    if n <= 128:
        # tl.arange needs a power of two. The kernel masks padded lanes.
        return triton.next_power_of_2(n)

    target_tile = min(8192, n)
    tile_n = triton.next_power_of_2(target_tile)
    tile_n = max(64, min(tile_n, 4096))

    if tile_n * tile_k > 32768:
        tile_n = max(64, 32768 // tile_k)

    return tile_n


def argmax_heur_tile_n_inner(args):
    if args["N"] <= (32 * 1024):
        return triton.next_power_of_2(args["N"])
    else:
        return 4096


def argmax_heur_one_tile_per_cta(args):
    return args["TILE_N"] >= args["N"]


def argmax_heur_num_warps_non_inner(args):
    tile_n = args["TILE_N"]
    if tile_n <= 64:
        return 4
    else:
        return 8  # MetaX C550: max 512 threads = 8 warps × 64


def argmax_heur_num_warps_inner(args):
    tile_size = args["TILE_N"]
    if tile_size < 2048:
        return 4
    else:
        return 8  # MetaX C550: max 512 threads = 8 warps × 64


def mean_heur_tile_k(args):
    MAX_TILE_K = 512
    NUM_SMS = torch.cuda.get_device_properties(
        torch.cuda.current_device()
    ).multi_processor_count
    tile_k = 1
    upper_bound = min(args["K"], MAX_TILE_K)
    while tile_k <= upper_bound:
        num_blocks = args["M"] * triton.cdiv(args["K"], tile_k)
        num_waves = num_blocks / NUM_SMS
        if (num_waves > 1) and (tile_k * 2 <= upper_bound):
            tile_k *= 2
        else:
            break
    return tile_k


def mean_heur_tile_n_non_inner(args):
    tile_k = args.get("TILE_K", 1)
    n = args["N"]
    if n <= 128:
        return n
    target_tile = min(8192, n)
    tile_n = triton.next_power_of_2(target_tile)
    tile_n = max(64, min(tile_n, 4096))
    if tile_n * tile_k > 32768:
        tile_n = max(64, 32768 // tile_k)
    return tile_n


def mean_heur_one_tile_per_cta(args):
    return args["TILE_N"] >= args["N"]


def bmm_heur_divisible_m(args):
    return args["M"] % args["TILE_M"] == 0


def bmm_heur_divisible_n(args):
    return args["N"] % args["TILE_N"] == 0


def bmm_heur_divisible_k(args):
    return args["K"] % args["TILE_K"] == 0


def argmin_heur_block_m(args):
    return 4 if args["M"] < 4096 else 8


def argmin_heur_block_n(args):
    return min(4096, triton.next_power_of_2(args["N"]))


def dropout_heur_block(args):
    if args["N"] <= 512:
        return 512
    else:
        return 1024


def dropout_heur_num_warps(args):
    if args["N"] <= 512:
        return 4
    else:
        return _metax_max_num_warps()


def exponential_heur_block(args):
    if args["N"] <= 512:
        return 512
    else:
        return 1024


def exponential_heur_num_warps(args):
    if args["N"] <= 512:
        return 4
    else:
        return _metax_max_num_warps()


def gather_heur_block_m(args):
    return min(4, triton.next_power_of_2(triton.cdiv(args["N"], 2048)))


def gather_heur_block_n(args):
    return min(2048, triton.next_power_of_2(args["N"]))


def index_heur_block_0(args):
    return 2


def index_heur_block_1(args):
    return 1024


def index_select_heur_block_m(args):
    return min(4, triton.next_power_of_2(triton.cdiv(256, args["N"])))


def index_select_heur_block_n(args):
    m = min(triton.next_power_of_2(triton.cdiv(args["N"], 16)), 512)
    return max(m, 16)


def mm_heur_even_k(args):
    return args["K"] % args["BLOCK_K"] == 0


def ones_heur_block_size(args):
    if args["N"] <= 1024:
        return 1024
    elif args["N"] <= 2048:
        return 2048
    else:
        return 4096


def ones_heur_num_warps(args):
    if (
        args["output_ptr"].dtype == torch.float16
        or args["output_ptr"].dtype == torch.bfloat16
    ):
        return 2
    else:
        return 4


def rand_heur_block(args):
    if args["N"] <= 512:
        return 512
    else:
        return 1024


def rand_heur_num_warps(args):
    if args["N"] <= 512:
        return 4
    else:
        return _metax_max_num_warps()


def randn_heur_block(args):
    if args["N"] <= 512:
        return 512
    else:
        return 1024


def randn_heur_num_warps(args):
    if args["N"] <= 512:
        return 4
    else:
        return _metax_max_num_warps()


def softmax_heur_tile_k(args):
    MAX_TILE_K = 8192
    NUM_SMS = torch.cuda.get_device_properties(
        torch.cuda.current_device()
    ).multi_processor_count
    tile_k = 1
    upper_bound = min(args["K"], MAX_TILE_K)
    while tile_k <= upper_bound:
        num_blocks = args["M"] * triton.cdiv(args["K"], tile_k)
        num_waves = num_blocks / NUM_SMS
        if (num_waves > 1) and (tile_k * 2 <= upper_bound):
            tile_k *= 2
        else:
            break
    return tile_k


def softmax_heur_tile_n_non_inner(args):
    upper_bound = triton.next_power_of_2(args["N"])
    return min(upper_bound, triton.cdiv(8192, args["TILE_K"]))


def softmax_heur_one_tile_per_cta(args):
    return args["TILE_N"] >= args["N"]


def softmax_heur_num_warps_non_inner(args):
    tile_size = args["TILE_N"] * args["TILE_K"]
    if tile_size < 512:
        return 1
    elif tile_size < 2048:
        return 4
    else:
        return _metax_max_num_warps()


def softmax_heur_tile_n_inner(args):
    if args["N"] <= (32 * 1024):
        return triton.next_power_of_2(args["N"])
    else:
        return 4096


def softmax_heur_num_warps_inner(args):
    tile_size = args["TILE_N"]
    if tile_size < 2048:
        return 4
    else:
        return _metax_max_num_warps()


def softmax_heur_tile_n_bwd_non_inner(args):
    return max(1, 1024 // args["TILE_K"])


def softmax_heur_tile_m(args):
    return max(1, 1024 // args["TILE_N"])


def uniform_heur_block(args):
    if args["N"] <= 512:
        return 512
    else:
        return 1024


def uniform_heur_num_warps(args):
    if args["N"] <= 512:
        return 4
    else:
        return _metax_max_num_warps()


def var_mean_heur_block_n(args):
    return triton.next_power_of_2(args["BLOCK_NUM"])


def upsample_nearest2d_SAME_H(args):
    return args["OH"] == args["IH"]


def upsample_nearest2d_SAME_W(args):
    return args["OW"] == args["IW"]


def upsample_nearest2d_USE_INT32_IDX(args):
    return args["N"] * args["C"] * args["OH"] * args["OW"] <= (2**31 - 1)  # INT32 MAX


def batch_norm_heur_block_m(args):
    return min(512, triton.next_power_of_2(args["batch_dim"]))


def batch_norm_heur_block_n(args):
    # Cap total tile elements to 4096 to stay within MetaX C550 4KB/thread
    # private memory limit. The kernel holds 3 float32 accumulators (mean, var,
    # cnt) of shape (BLOCK_M, BLOCK_N) plus temporaries; 4096 elements keeps
    # register spill well under 4KB.
    BLOCK_M = batch_norm_heur_block_m(args)
    BLOCK_N = triton.next_power_of_2(args["spatial_dim"])
    return min(BLOCK_N, max(1, 2**12 // BLOCK_M))


def vdot_heur_block_size(args):
    n = args["n_elements"]
    if n < 1024:
        return 32
    elif n < 8192:
        return 256
    else:
        return 1024


def zeros_heur_block_size(args):
    if args["N"] <= 1024:
        return 1024
    elif args["N"] <= 2048:
        return 2048
    else:
        return 4096


def zeros_heur_num_warps(args):
    if (
        args["output_ptr"].dtype == torch.float16
        or args["output_ptr"].dtype == torch.bfloat16
    ):
        return 2
    else:
        return 4


HEURISTICS_CONFIGS = {
    "addmm": {
        "UPGRADE": addmm_heur_upgrade,
        "UPGRADE_A_OFFS": addmm_heur_upgrade_a_offs,
        "UPGRADE_B_OFFS": addmm_heur_upgrade_b_offs,
        "UPGRADE_C_OFFS": addmm_heur_upgrade_c_offs,
    },
    "amax": {
        "BLOCK_M": lambda args: 4,
        "BLOCK_N": lambda args: 1024,
    },
    "argmax_non_inner": {
        "TILE_K": argmax_heur_tile_k,
        "TILE_N": argmax_heur_tile_n_non_inner,
        "ONE_TILE_PER_CTA": argmax_heur_one_tile_per_cta,
        "num_warps": argmax_heur_num_warps_non_inner,
    },
    "argmax_inner": {
        "TILE_N": argmax_heur_tile_n_inner,
        "ONE_TILE_PER_CTA": argmax_heur_one_tile_per_cta,
        "num_warps": argmax_heur_num_warps_inner,
    },
    "argmin": {
        "BLOCK_M": argmin_heur_block_m,
        "BLOCK_N": argmin_heur_block_n,
    },
    "bmm": {
        "DIVISIBLE_M": bmm_heur_divisible_m,
        "DIVISIBLE_N": bmm_heur_divisible_n,
        "DIVISIBLE_K": bmm_heur_divisible_k,
    },
    "dropout": {
        "BLOCK": dropout_heur_block,
        "num_warps": dropout_heur_num_warps,
    },
    "exponential_": {
        "BLOCK": exponential_heur_block,
        "num_warps": exponential_heur_num_warps,
    },
    "gather": {
        "BLOCK_M": gather_heur_block_m,
        "BLOCK_N": gather_heur_block_n,
    },
    "index": {
        "BLOCK_SIZE0": index_heur_block_0,
        "BLOCK_SIZE1": index_heur_block_1,
    },
    "index_select": {
        "BLOCK_M": index_select_heur_block_m,
        "BLOCK_N": index_select_heur_block_n,
    },
    "layer_norm_backward_fused": {
        "MIN_ELEMENTS": lambda _args: 1024 * 1024,
        "MAX_RESIDENT_N": lambda _args: 512,
        "TILE_ELEMENTS": lambda args: (512 if args["IS_LOW_PRECISION"] else 4096),
        "MAX_BLOCK_M": lambda _args: 256,
        "PROGRAM_WAVES": lambda args: 8 if args["IS_LOW_PRECISION"] else 1,
        "DIRECT_LOWP_ATOMIC": lambda _args: False,
    },
    "mm": {
        "EVEN_K": mm_heur_even_k,
    },
    "nonzero": {
        "BLOCK_SIZE": lambda args: 2048,
    },
    "ones": {
        "BLOCK_SIZE": ones_heur_block_size,
        "num_warps": ones_heur_num_warps,
    },
    "rand": {
        "BLOCK": rand_heur_block,
        "num_warps": rand_heur_num_warps,
    },
    "randn": {
        "BLOCK": randn_heur_block,
        "num_warps": randn_heur_num_warps,
    },
    "softmax_non_inner": {
        "TILE_K": softmax_heur_tile_k,
        "TILE_N": softmax_heur_tile_n_non_inner,
        "ONE_TILE_PER_CTA": softmax_heur_one_tile_per_cta,
        "num_warps": softmax_heur_num_warps_non_inner,
    },
    "softmax_inner": {
        "TILE_N": softmax_heur_tile_n_inner,
        "ONE_TILE_PER_CTA": softmax_heur_one_tile_per_cta,
        "num_warps": softmax_heur_num_warps_inner,
    },
    "mean_non_inner": {
        "TILE_K": mean_heur_tile_k,
        "TILE_N": mean_heur_tile_n_non_inner,
        "ONE_TILE_PER_CTA": mean_heur_one_tile_per_cta,
        "num_warps": softmax_heur_num_warps_non_inner,
    },
    "softmax_backward_non_inner": {
        "TILE_N": softmax_heur_tile_n_bwd_non_inner,
        "ONE_TILE_PER_CTA": softmax_heur_one_tile_per_cta,
    },
    "softmax_backward_inner": {
        "TILE_M": softmax_heur_tile_m,
        "ONE_TILE_PER_CTA": softmax_heur_one_tile_per_cta,
    },
    "uniform": {
        "BLOCK": uniform_heur_block,
        "num_warps": uniform_heur_num_warps,
    },
    "upsample_nearest2d": {
        "SAME_H": upsample_nearest2d_SAME_H,
        "SAME_W": upsample_nearest2d_SAME_W,
        "USE_INT32_IDX": upsample_nearest2d_USE_INT32_IDX,
    },
    "var_mean": {
        "BLOCK_N": var_mean_heur_block_n,
    },
    "batch_norm": {
        "BLOCK_M": batch_norm_heur_block_m,
        "BLOCK_N": batch_norm_heur_block_n,
    },
    "vdot": {
        "BLOCK_SIZE": vdot_heur_block_size,
    },
    "zeros": {
        "BLOCK_SIZE": zeros_heur_block_size,
        "num_warps": zeros_heur_num_warps,
    },
    "mha_block_128": {
        "BLOCK_M": lambda args: 128,
        "BLOCK_N": lambda args: 32,
        "num_warps": lambda args: 4,
        "num_stages": lambda args: 3,
    },
    "mha_block_64": {
        "BLOCK_M": lambda args: 64,
        "BLOCK_N": lambda args: 32,
        "num_warps": lambda args: 4,
        "num_stages": lambda args: 3,
    },
    "mha_block_32": {
        "BLOCK_M": lambda args: 32,
        "BLOCK_N": lambda args: 16,
        "num_warps": lambda args: 4,
        "num_stages": lambda args: 3,
    },
    "mha_block_16": {
        "BLOCK_M": lambda args: 16,
        "BLOCK_N": lambda args: 16,
        "num_warps": lambda args: 4,
        "num_stages": lambda args: 3,
    },
    "elementwise_generic": {
        "BLOCK_SIZE": simple_elementwise_blocksize_heur,
        "num_warps": lambda args: 8,
    },
}
