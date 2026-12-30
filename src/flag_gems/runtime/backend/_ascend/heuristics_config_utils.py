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

import triton


def argmax_heur_block_m(args):
    return 16


def argmax_heur_block_n(args):
    return 100


def argmin_heur_block_m(args):
    return 16


def argmin_heur_block_n(args):
    return 100


def bmm_heur_divisible_m(args):
    return args["M"] % args["TILE_M"] == 0


def bmm_heur_divisible_n(args):
    return args["N"] % args["TILE_N"] == 0


def bmm_heur_divisible_k(args):
    return args["K"] % args["TILE_K"] == 0


def rrelu_with_noise_heur_block(args):
    if args["N"] <= 512:
        return 512
    elif args["N"] <= 4096:
        return 1024
    else:
        # Large tiles pipeline GM<->UB transfers best; 8192 overflows the
        # 192 KB UB for the fp32 eval kernel (in+out tiles with buffering).
        return 4096


def rrelu_with_noise_eval_heur_block(args):
    if args["N"] <= 512:
        return 512
    elif args["N"] <= 4096:
        return 1024
    elif args["N"] < (1 << 20):
        return 4096
    else:
        # 8192-element tiles pipeline GM<->UB transfers best for every dtype
        # (in+out tiles still fit the 192 KB UB for fp32).
        return 8192


def rrelu_with_noise_eval_heur_unroll(args):
    # Tiles per program; every program pays a fixed setup cost on this
    # backend, so larger inputs benefit from fewer, fatter programs. Fewer
    # buckets also means fewer kernel variants: benchmark sweeps and real
    # workloads with mixed shapes then reuse one compiled binary per bucket
    # instead of paying a fresh compile for every size class.
    if args["N"] <= 4096:
        return 1
    elif args["N"] < (1 << 20):
        return 2
    else:
        return 8


def rrelu_with_noise_heur_num_warps(args):
    # Keep the small-input tiers aligned with the BLOCK tiers so nearby sizes
    # compile to the same kernel variant (see eval_heur_unroll's comment).
    if args["N"] <= 512:
        return 4
    else:
        return 16


def dropout_heur_block(args):
    if args["N"] <= 512:
        return 512
    else:
        return 4096


def dropout_heur_num_warps(args):
    if args["N"] <= 512:
        return 4
    elif args["N"] <= 1024:
        return 8
    else:
        return 16


def exponential_heur_block(args):
    if args["N"] <= 512:
        return 512
    else:
        return 1024


def exponential_heur_num_warps(args):
    if args["N"] <= 512:
        return 4
    elif args["N"] <= 1024:
        return 8
    else:
        return 16


def gather_heur_block_m(args):
    return min(4, triton.next_power_of_2(triton.cdiv(args["N"], 2048)))


def gather_heur_block_n(args):
    return min(2048, triton.next_power_of_2(args["N"]))


def index_select_heur_block_m(args):
    return min(4, triton.next_power_of_2(triton.cdiv(256, args["N"])))


def index_select_heur_block_n(args):
    m = min(triton.next_power_of_2(triton.cdiv(args["N"], 16)), 512)
    return max(m, 16)


def log_normal_heur_block(args):
    if args["N"] <= 512:
        return 512
    else:
        return 1024


def log_normal_heur_num_warps(args):
    if args["N"] <= 512:
        return 4
    elif args["N"] <= 1024:
        return 8
    else:
        return 16


def rand_heur_block(args):
    if args["N"] <= 512:
        return 512
    else:
        return 1024


def rand_heur_num_warps(args):
    if args["N"] <= 512:
        return 4
    elif args["N"] <= 1024:
        return 8
    else:
        return 16


def randn_heur_block(args):
    if args["N"] <= 512:
        return 512
    else:
        return 1024


def randn_heur_num_warps(args):
    if args["N"] <= 512:
        return 4
    elif args["N"] <= 1024:
        return 8
    else:
        return 16


def softmax_heur_tile_k(args):
    MAX_TILE_K = 4096
    # FIXME:
    # NUM_SMS should be obtained by API.
    # It is actually the number of AIV cores which depends on the Ascend version.
    NUM_SMS = 40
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
    return triton.cdiv(1024, args["TILE_K"])


def softmax_heur_one_tile_per_cta(args):
    return args["TILE_N"] >= args["N"]


def softmax_heur_num_warps_non_inner(args):
    tile_size = args["TILE_N"] * args["TILE_K"]
    if tile_size < 2048:
        return 4
    elif tile_size < 4096:
        return 8
    else:
        return 16


def softmax_heur_tile_n_inner(args):
    # `one_tile_per_cta` is `TILE_N >= N`, and that branch keeps the loaded row
    # plus its fp32 exp() result live at the same time. Ascend's unified buffer
    # is 192 KiB, so a 32768-wide tile needs 196640 B with 16-bit inputs and
    # 262176 B in fp32 -- both over budget, and the compiler aborts with
    # "ub overflow ... while 1572864 bits available" (BiShengHIR pipeline).
    # 16384 is the largest tile that fits in every supported dtype
    # (16384*4 + 16384*4 = 131072 B), so only single-tile shapes up to that
    # width may use next_power_of_2; wider rows fall back to the tiled path.
    if args["N"] <= (16 * 1024):
        return triton.next_power_of_2(args["N"])
    else:
        return 4096


def softmax_heur_num_warps_inner(args):
    tile_size = args["TILE_N"]
    if tile_size < 2048:
        return 4
    elif tile_size < 4096:
        return 8
    else:
        return 16


def softmax_heur_tile_n_bwd_non_inner(args):
    return max(1, 1024 // args["TILE_K"])


def softmax_heur_tile_m(args):
    return max(1, 1024 // args["TILE_N"])


def uniform_heur_block(args):
    if args["N"] <= 512:
        return 512
    elif args["N"] >= 1073741824:
        return 4096
    else:
        return 1024


def uniform_heur_num_warps(args):
    if args["N"] <= 512:
        return 4
    elif args["N"] <= 1024:
        return 8
    else:
        return 16


def var_mean_heur_block_n(args):
    return triton.next_power_of_2(args["BLOCK_NUM"])


def upsample_nearest2d_SAME_H(args):
    return args["OH"] == args["IH"]


def upsample_nearest2d_SAME_W(args):
    return args["OW"] == args["IW"]


def batch_norm_heur_block_m(args):
    return min(64, triton.next_power_of_2(args["batch_dim"]))


def batch_norm_heur_block_n(args):
    BLOCK_M = batch_norm_heur_block_m(args)
    BLOCK_N = triton.next_power_of_2(args["spatial_dim"])
    return min(BLOCK_N, max(1, 2**10 // BLOCK_M))


def vdot_heur_block_size(args):
    n = args["n_elements"]
    if n < 1024:
        return 32
    elif n < 8192:
        return 256
    else:
        return 1024


def mm_heur_even_k(args):
    return args["K"] % (args["BLOCK_K"] * args["SPLIT_K"]) == 0


def post_layer_norm_residual_heur_tile_n(args):
    return triton.next_power_of_2(args["N"])


def post_layer_norm_residual_heur_tile_m(args):
    tile_n = triton.next_power_of_2(args["N"])
    # Eight resident rows are beneficial through 1K columns on Ascend.
    if tile_n <= 1024:
        return 8
    # Keep larger tiles within the one-pass kernel's original element budget.
    return max(1, min(8, 4096 // tile_n))


HEURISTICS_CONFIGS = {
    "argmax": {
        "BLOCK_M": argmax_heur_block_m,
        "BLOCK_N": argmax_heur_block_n,
    },
    "argmin": {
        "BLOCK_M": argmin_heur_block_m,
        "BLOCK_N": argmin_heur_block_n,
    },
    "baddbmm": {
        "DIVISIBLE_M": bmm_heur_divisible_m,
        "DIVISIBLE_N": bmm_heur_divisible_n,
        "DIVISIBLE_K": bmm_heur_divisible_k,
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
    "index_select": {
        "BLOCK_M": index_select_heur_block_m,
        "BLOCK_N": index_select_heur_block_n,
    },
    "log_normal": {
        "BLOCK": log_normal_heur_block,
        "num_warps": log_normal_heur_num_warps,
    },
    "mm": {
        "EVEN_K": mm_heur_even_k,
    },
    "rand": {
        "BLOCK": rand_heur_block,
        "num_warps": rand_heur_num_warps,
    },
    "randn": {
        "BLOCK": randn_heur_block,
        "num_warps": randn_heur_num_warps,
    },
    "rrelu_with_noise_train": {
        "BLOCK": rrelu_with_noise_heur_block,
        "num_warps": rrelu_with_noise_heur_num_warps,
    },
    "rrelu_with_noise_eval": {
        "BLOCK": rrelu_with_noise_eval_heur_block,
        "num_warps": rrelu_with_noise_heur_num_warps,
        "UNROLL": rrelu_with_noise_eval_heur_unroll,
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
    "softmax_backward_non_inner": {
        "TILE_N": softmax_heur_tile_n_bwd_non_inner,
        "ONE_TILE_PER_CTA": softmax_heur_one_tile_per_cta,
    },
    "softmax_backward_inner": {
        "TILE_M": softmax_heur_tile_m,
        "ONE_TILE_PER_CTA": softmax_heur_one_tile_per_cta,
    },
    "layer_norm_backward_fused": {
        "MIN_ELEMENTS": lambda _args: 1024 * 1024,
        "MAX_RESIDENT_N": lambda _args: 512,
        # Bound BLOCK_M * TILE_N to a stable two-dimensional reduction tile.
        "TILE_ELEMENTS": lambda _args: 2048,
        "MAX_BLOCK_M": lambda _args: 256,
        "PROGRAM_WAVES": lambda _args: 1,
        "DIRECT_LOWP_ATOMIC": lambda _args: False,
    },
    "post_layer_norm_residual": {
        "TILE_M": post_layer_norm_residual_heur_tile_m,
        "TILE_N": post_layer_norm_residual_heur_tile_n,
    },
    "uniform": {
        "BLOCK": uniform_heur_block,
        "num_warps": uniform_heur_num_warps,
    },
    "upsample_nearest2d": {
        "SAME_H": upsample_nearest2d_SAME_H,
        "SAME_W": upsample_nearest2d_SAME_W,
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
    "mha_block_16": {
        "BLOCK_M": lambda args: 16,
        "BLOCK_N": lambda args: 16,
        "num_warps": lambda args: 4,
        "num_stages": lambda args: 1,
    },
    # args[33] is the head size in fwd_params.__slots__. For large heads,
    # bound the paged K/V offset tiles to fit in the Ascend UB.
    "mha_block_128": {
        "BLOCK_M": lambda args: 128 if args[33] <= 128 else 32,
        "BLOCK_N": lambda args: 32 if args[33] <= 128 else 16,
        "num_warps": lambda args: 4,
        "num_stages": lambda args: 1,
    },
    "mha_block_64": {
        "BLOCK_M": lambda args: 32 if args[33] > 128 else 64,
        "BLOCK_N": lambda args: 16 if args[33] > 128 else 32,
        "num_warps": lambda args: 4,
        "num_stages": lambda args: 1,
    },
    "mha_block_32": {
        "BLOCK_M": lambda args: 32,
        "BLOCK_N": lambda args: 16 if args[33] > 128 else 32,
        "num_warps": lambda args: 4,
        "num_stages": lambda args: 1,
    },
}
