_MM_BYTES = 3 * 512 * 1024
_DIM_MAX = 32768
_TILE_K_MIN = 64


def _next_pow2(n):
    n = max(int(n), 1)
    return 1 << (n - 1).bit_length()


def _floor_pow2(n):
    n = max(int(n), 1)
    return 1 << (n.bit_length() - 1)


def _tile(n, other, args):
    cap = max(
        _MM_BYTES // (2 * 4 + args["input_ptr"].dtype.itemsize) // max(int(other), 1), 1
    )
    return min(_next_pow2(n), _floor_pow2(min(cap, _DIM_MAX)))


def softmax_heur_tile_k(args):
    return min(max(_next_pow2(args["K"]), _TILE_K_MIN), _DIM_MAX)


def softmax_heur_tile_n(args):
    return _tile(args["N"], args.get("TILE_K", 1), args)


def softmax_heur_one_tile_per_cta(args):
    return args["TILE_N"] >= args["N"]


HEURISTICS_CONFIGS = {
    "softmax_non_inner": {
        "TILE_K": softmax_heur_tile_k,
        "TILE_N": softmax_heur_tile_n,
        "ONE_TILE_PER_CTA": softmax_heur_one_tile_per_cta,
    },
    "mean_non_inner": {
        "TILE_K": softmax_heur_tile_k,
        "TILE_N": softmax_heur_tile_n,
        "ONE_TILE_PER_CTA": softmax_heur_one_tile_per_cta,
    },
    "softmax_inner": {
        "TILE_N": softmax_heur_tile_n,
        "ONE_TILE_PER_CTA": softmax_heur_one_tile_per_cta,
    },
}
