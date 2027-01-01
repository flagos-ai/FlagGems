import contextlib
import functools

import pytest
import torch

import flag_gems

from . import accuracy_utils as utils
from .conftest import QUICK_MODE, TO_CPU

# The primary reference is the device-agnostic pure-PyTorch 2:4 implementation
# (``_pytorch_ref``). It folds the 2:4 select-position mask into the weight and
# runs a plain fp32-accumulated matmul, which mirrors the gems kernel's own fp32
# accumulation. Because it has no device or shape constraints, the gems kernel is
# exercised on every platform FlagGems supports (NVIDIA SM8.x/SM9.x and newer,
# non-NVIDIA accelerators, and CPU under ``--ref=cpu``).
#
# The native ``torch._sparse_semi_structured_linear`` (CUTLASS backend) is used
# only as an EXTRA hardware cross-check, and only where it actually runs: NVIDIA
# GPUs with compute capability 8.x. On SM9.x (e.g. H20/H100) the CUTLASS backend
# raises ("Supported only on GPUs with compute capability 8.x") and the default
# cuSPARSELt backend does not expose the explicit ``meta`` this op needs, so the
# native cross-check is simply skipped there. The op is also deprecated upstream.
# Crucially, the native op never gates whether the test runs.


def _probe_native_cutlass():
    """Probe whether the native CUTLASS 2:4 op can run on this device.

    ``torch._sparse_semi_structured_linear`` (CUTLASS backend) only runs on
    NVIDIA GPUs with compute capability 8.x. We probe by forcing the CUTLASS
    backend and invoking the op on a small input that meets its minimum shape
    constraint (fp16: N>=32, K>=64), recording any failure reason.

    Returns ``(available, reason)``.
    """
    # Only probe on a real NVIDIA device. Out-of-tree backends redirect
    # torch.cuda.* to their own runtime (torch_gcu's transfer_to_gcu makes
    # torch.cuda.is_available() return True and sends device="cuda" to the
    # accelerator), and the probe below then runs on hardware the CUTLASS path
    # was never meant for. On enflame gcu300 to_sparse_semi_structured aborts
    # the process inside topsatenLShift (int64 shift,
    # TOPSATEN_STATUS_NOT_SUPPORT) rather than raising, so the try/except cannot
    # contain it and the whole collection phase dies.
    if flag_gems.vendor_name != "nvidia" or not torch.cuda.is_available():
        return False, "native CUTLASS 2:4 op only probed on NVIDIA CUDA devices"
    try:
        with contextlib.ExitStack() as stk:
            stk.callback(
                setattr,
                torch.sparse.SparseSemiStructuredTensor,
                "_FORCE_CUTLASS",
                torch.sparse.SparseSemiStructuredTensor._FORCE_CUTLASS,
            )
            torch.sparse.SparseSemiStructuredTensor._FORCE_CUTLASS = True
            w = torch.randn(32, 64, dtype=torch.float16, device="cuda")
            w[:, 2::4] = 0
            w[:, 3::4] = 0
            s = torch.sparse.to_sparse_semi_structured(w)
            torch._sparse_semi_structured_linear(
                torch.randn(8, 64, dtype=torch.float16, device="cuda"),
                s.packed,
                s.meta,
            )
        return True, ""
    except Exception as e:  # noqa: BLE001 - any failure means "unavailable here"
        return False, f"{type(e).__name__}: {e}"


# Whether the native CUTLASS op is available for the optional cross-check. This
# does NOT gate the test module; the gems kernel is always compared against
# ``_pytorch_ref``.
@functools.lru_cache(maxsize=1)
def _native_available():
    return _probe_native_cutlass()[0]


# The gems kernel supports fp16 / bf16 on all backends, and fp32 as well: the
# generic op accumulates in fp32 and the kunlunxin override drives fp32 through
# its 4-itemsize word gate plus an ieee-precision dot. The pure-PyTorch
# reference is dtype-agnostic, so all three run everywhere.
FLOAT_DTYPES = [torch.float16, torch.bfloat16, torch.float32]

if QUICK_MODE:
    SPARSE_LINEAR_SHAPES = [(16, 32)]
else:
    # K must be a multiple of 4. Representative shapes from small to medium.
    SPARSE_LINEAR_SHAPES = [
        (16, 32),
        (32, 64),
        (64, 128),
        (128, 256),
    ]

# CUTLASS backend minimum sparse shape for fp16/bf16: N >= 32, K >= 64 (and
# multiples thereof). Shapes below this cannot run on the native op, so the
# optional native cross-check is skipped for them (``_pytorch_ref`` still runs).
_NATIVE_MIN_ROWS = 32
_NATIVE_MIN_COLS = 64


def _build_2_4_weight(N, K, dtype, device, *, choice=None):
    """Build a dense weight with a valid 2:4 pattern and its bool meta.

    Each group of 4 consecutive K elements keeps exactly 2. ``choice[n, k]`` True
    keeps positions 0,1; False keeps positions 2,3. Different rows use
    independent patterns, exercising per-row 2:4 selection.

    Returns (dense_weight (N,K), choice_bool (N, K//4)).
    """
    K4 = K // 4
    base = torch.randn(N, K, dtype=dtype, device=device)
    if choice is None:
        choice = torch.randint(0, 2, (N, K4), device=device).bool()
    w = torch.zeros(N, K, dtype=dtype, device=device)
    for g in range(K4):
        keep = choice[:, g]
        w[:, 4 * g] = torch.where(
            keep, base[:, 4 * g], torch.zeros_like(keep, dtype=dtype)
        )
        w[:, 4 * g + 1] = torch.where(
            keep, base[:, 4 * g + 1], torch.zeros_like(keep, dtype=dtype)
        )
        w[:, 4 * g + 2] = torch.where(
            ~keep, base[:, 4 * g + 2], torch.zeros_like(keep, dtype=dtype)
        )
        w[:, 4 * g + 3] = torch.where(
            ~keep, base[:, 4 * g + 3], torch.zeros_like(keep, dtype=dtype)
        )
    return w, choice


def _pytorch_ref(input, weight, choice, bias=None, activation=None, out_dtype=None):
    """Pure-PyTorch 2:4 reference (device-agnostic, primary reference).

    Folds the select-position mask into the weight and applies the
    post-processing (bias / activation / out_dtype) with plain PyTorch. The
    matmul accumulates in high precision (fp64 where the device supports it, else
    fp32) so the reference is not degraded by TF32, which some GPUs enable for
    fp32 matmuls. The gems kernel does true-fp32 scalar accumulation (TF32 never
    applies), so it must be validated against a clean reference.
    """
    acc_dtype = torch.float64 if utils.fp64_is_supported else torch.float32
    if flag_gems.vendor_name == "ascend" and acc_dtype == torch.float32:
        # Ascend has no fp64, and the device fp32 matmul (aclnn) runs with HF32
        # enabled, deviating ~5e-4 from the true fp32 result while the gemm
        # kernel is exact fp32; run the reference on the CPU in fp64 instead.
        acc_dtype = torch.float64
        input = input.cpu()
        weight = weight.cpu()
        choice = choice.cpu()
        if bias is not None:
            bias = bias.cpu()
    N, K = weight.shape
    K4 = K // 4
    wr = weight.view(N, K4, 4)
    keep = torch.cat(
        [
            choice.unsqueeze(2),
            choice.unsqueeze(2),
            (~choice).unsqueeze(2),
            (~choice).unsqueeze(2),
        ],
        dim=2,
    )
    masked = torch.where(keep, wr, torch.zeros_like(wr)).reshape(N, K)
    out = input.to(acc_dtype) @ masked.t().to(acc_dtype)
    if bias is not None:
        out = out + bias.to(acc_dtype)
    out = out.to(out_dtype if out_dtype is not None else input.dtype)
    if activation == "relu":
        out = torch.relu(out)
    elif activation in ("silu", "swish"):
        out = torch.nn.functional.silu(out)
    elif activation == "gelu":
        out = torch.nn.functional.gelu(out)
    return out


def _native_ref(input, weight, choice, bias=None, activation=None):
    """Reference via the native op, forcing the CUTLASS backend.

    Sets ``_FORCE_CUTLASS`` for this call and restores it afterwards.
    ``activation`` (when given) is forwarded to the native op, which fuses it
    into the sparse matmul. Only valid where ``NATIVE_AVAILABLE`` is True.
    """
    saved = torch.sparse.SparseSemiStructuredTensor._FORCE_CUTLASS
    torch.sparse.SparseSemiStructuredTensor._FORCE_CUTLASS = True
    try:
        s = torch.sparse.to_sparse_semi_structured(weight)
        out = torch._sparse_semi_structured_linear(
            input, s.packed, s.meta, bias=bias, activation=activation
        )
        return out
    finally:
        torch.sparse.SparseSemiStructuredTensor._FORCE_CUTLASS = saved


def _native_can_serve(weight, *, dtype=None, activation=None, out_dtype=None):
    """Whether the native CUTLASS op can serve this case for a cross-check.

    The native ``torch._sparse_semi_structured_linear`` (CUTLASS backend) only
    supports fp16/bf16, shapes with N>=32 and K>=64 (each a multiple thereof),
    the fused activations {None, 'relu', 'silu'} plus a 'gelu' handled by the
    caller as (native matmul + aten gelu), and no float out_dtype. Anything else
    returns False so only ``_pytorch_ref`` is used.
    """
    if not _native_available():
        return False
    if out_dtype is not None:
        return False
    if dtype is not None and dtype not in (torch.float16, torch.bfloat16):
        return False
    n, k = weight.shape
    if not (
        n >= _NATIVE_MIN_ROWS
        and k >= _NATIVE_MIN_COLS
        and n % _NATIVE_MIN_ROWS == 0
        and k % _NATIVE_MIN_COLS == 0
    ):
        return False
    if activation is not None and activation not in (
        "relu",
        "silu",
        "swish",
        "gelu",
    ):
        return False
    return True


def _atol_for(dtype):
    # Measured max deviation vs fp32-accumulated reference on H20 (SM90):
    # fp16 ~1.0e-2, bf16 ~7.9e-2, fp32 ~4.7e-6; ~2x headroom.
    if dtype == torch.bfloat16:
        return 0.16
    elif dtype == torch.float16:
        return 0.025
    return 1e-5


def _assert_close(res, ref, dtype, atol):
    """Compare against a reference while preserving the KG output contract."""
    assert res.shape == ref.shape
    assert res.dtype == dtype
    ref = utils.to_reference(ref, True)
    if TO_CPU:
        res = res.to("cpu")
    utils.gems_assert_close(res, ref, dtype, atol=atol)


def _maybe_cross_check_native(
    res, input, weight, choice, *, dtype, bias=None, activation=None, out_dtype=None
):
    """Extra hardware cross-check against the native CUTLASS op.

    Runs only where the native op is available (NVIDIA SM8.x) and can serve the
    case; otherwise it is a no-op. This is purely additive on top of the
    device-agnostic ``_pytorch_ref`` comparison the caller already performed.
    """
    if not _native_can_serve(
        weight, dtype=dtype, activation=activation, out_dtype=out_dtype
    ):
        return
    if activation == "gelu":
        # The native op has no fused 'gelu'; run the sparse matmul natively
        # (activation=None, supported) then apply aten gelu on the output.
        nat = _native_ref(input, weight, choice, bias=bias)
        nat = torch.nn.functional.gelu(nat)
    else:
        # None / relu / silu are fused by the native op; forward the activation.
        nat = _native_ref(input, weight, choice, bias=bias, activation=activation)
    _assert_close(res, nat, dtype, atol=_atol_for(dtype))


@pytest.mark.sparse_semi_structured_linear
@pytest.mark.parametrize("M, K", SPARSE_LINEAR_SHAPES)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_sparse_semi_structured_linear(M, K, dtype):
    """Compare the gems kernel against the 2:4 reference with per-row patterns."""
    N = K

    torch.manual_seed(12345)
    input = torch.randn(M, K, dtype=dtype, device=flag_gems.device)
    weight, choice = _build_2_4_weight(N, K, dtype, flag_gems.device)
    meta = choice.to(torch.int8)

    ref_out = _pytorch_ref(input, weight, choice)
    res_out = flag_gems._sparse_semi_structured_linear(input, weight, meta)

    _assert_close(res_out, ref_out, dtype, atol=_atol_for(dtype))
    _maybe_cross_check_native(res_out, input, weight, choice, dtype=dtype)


@pytest.mark.sparse_semi_structured_linear
@pytest.mark.parametrize("M, K", [(32, 64)])
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_sparse_semi_structured_linear_with_bias(M, K, dtype):
    """Test sparse semi-structured linear with bias."""
    N = K

    torch.manual_seed(12345)
    input = torch.randn(M, K, dtype=dtype, device=flag_gems.device)
    weight, choice = _build_2_4_weight(N, K, dtype, flag_gems.device)
    bias = torch.randn(N, dtype=dtype, device=flag_gems.device)
    meta = choice.to(torch.int8)

    ref_out = _pytorch_ref(input, weight, choice, bias=bias)
    res_out = flag_gems._sparse_semi_structured_linear(input, weight, meta, bias=bias)

    _assert_close(res_out, ref_out, dtype, atol=_atol_for(dtype))
    _maybe_cross_check_native(res_out, input, weight, choice, dtype=dtype, bias=bias)


@pytest.mark.sparse_semi_structured_linear
@pytest.mark.parametrize("M, K, N", [(16, 64, 48), (32, 128, 96)])
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_sparse_semi_structured_linear_n_ne_k(M, K, N, dtype):
    """N and K are independent dimensions; exercise N != K."""
    torch.manual_seed(12345)
    input = torch.randn(M, K, dtype=dtype, device=flag_gems.device)
    weight, choice = _build_2_4_weight(N, K, dtype, flag_gems.device)
    meta = choice.to(torch.int8)

    ref_out = _pytorch_ref(input, weight, choice)
    res_out = flag_gems._sparse_semi_structured_linear(input, weight, meta)

    _assert_close(res_out, ref_out, dtype, atol=_atol_for(dtype))
    _maybe_cross_check_native(res_out, input, weight, choice, dtype=dtype)


@pytest.mark.sparse_semi_structured_linear
@pytest.mark.parametrize("activation", ["relu", "gelu", "silu"])
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_sparse_semi_structured_linear_activation(activation, dtype):
    """The activation post-processing folds onto the sparse matmul output."""
    M, K, N = 16, 64, 64
    torch.manual_seed(12345)
    input = torch.randn(M, K, dtype=dtype, device=flag_gems.device)
    weight, choice = _build_2_4_weight(N, K, dtype, flag_gems.device)
    meta = choice.to(torch.int8)

    ref_out = _pytorch_ref(input, weight, choice, activation=activation)
    res_out = flag_gems._sparse_semi_structured_linear(
        input, weight, meta, activation=activation
    )

    _assert_close(res_out, ref_out, dtype, atol=_atol_for(dtype))
    _maybe_cross_check_native(
        res_out, input, weight, choice, dtype=dtype, activation=activation
    )


@pytest.mark.sparse_semi_structured_linear
@pytest.mark.parametrize("M, K", [(64, 128), (128, 256)])
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_sparse_semi_structured_linear_with_bias_shapes(M, K, dtype):
    """Bias path across larger shapes (N == K here)."""
    N = K
    torch.manual_seed(12345)
    input = torch.randn(M, K, dtype=dtype, device=flag_gems.device)
    weight, choice = _build_2_4_weight(N, K, dtype, flag_gems.device)
    bias = torch.randn(N, dtype=dtype, device=flag_gems.device)
    meta = choice.to(torch.int8)

    ref_out = _pytorch_ref(input, weight, choice, bias=bias)
    res_out = flag_gems._sparse_semi_structured_linear(input, weight, meta, bias=bias)

    _assert_close(res_out, ref_out, dtype, atol=_atol_for(dtype))
    _maybe_cross_check_native(res_out, input, weight, choice, dtype=dtype, bias=bias)


@pytest.mark.sparse_semi_structured_linear
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_sparse_semi_structured_linear_non_contiguous_weight(dtype):
    """The kernel indexes weight by explicit strides, so a non-contiguous
    (transposed) weight must produce the same result as its contiguous copy."""
    M, K, N = 16, 64, 64
    torch.manual_seed(12345)
    input = torch.randn(M, K, dtype=dtype, device=flag_gems.device)

    # Build the 2:4 weight as a contiguous (N, K) tensor, then derive a
    # non-contiguous (N, K) view by transposing an (K, N) base and re-applying
    # the pattern so both carry identical values.
    w_contig, choice = _build_2_4_weight(N, K, dtype, flag_gems.device)
    base = w_contig.t().contiguous()
    w_nc = base.t()
    for g in range(K // 4):
        keep = choice[:, g]
        z = torch.zeros(N, dtype=dtype, device=flag_gems.device)
        w_nc[:, 4 * g] = torch.where(keep, w_nc[:, 4 * g], z)
        w_nc[:, 4 * g + 1] = torch.where(keep, w_nc[:, 4 * g + 1], z)
        w_nc[:, 4 * g + 2] = torch.where(~keep, w_nc[:, 4 * g + 2], z)
        w_nc[:, 4 * g + 3] = torch.where(~keep, w_nc[:, 4 * g + 3], z)
    assert not w_nc.is_contiguous()
    meta = choice.to(torch.int8)

    ref_out = _pytorch_ref(input, w_contig, choice)
    res_nc = flag_gems._sparse_semi_structured_linear(input, w_nc, meta)

    _assert_close(res_nc, ref_out, dtype, atol=_atol_for(dtype))
    _maybe_cross_check_native(res_nc, input, w_contig, choice, dtype=dtype)


@pytest.mark.sparse_semi_structured_linear
@pytest.mark.parametrize("M", [8, 32])  # 8 -> tiles None -> _finish; 32 -> fast path
@pytest.mark.parametrize(
    "dtype, out_dtype",
    [(torch.float16, torch.float32), (torch.bfloat16, torch.float16)],
)
def test_sparse_semi_structured_linear_out_dtype(M, dtype, out_dtype):
    """out_dtype casts the fp32-accumulated result to the requested dtype.

    ``M`` selects the two out-dtype cast sites: ``M=32`` runs the fast
    NT-GEMM path whose output is allocated at ``output_dtype``, while ``M=8``
    has no >=16 power-of-two tile so it falls through to the backend ``mm``
    kernel and ``_finish``'s cast branch.
    """
    K = N = 64
    torch.manual_seed(12345)
    input = torch.randn(M, K, dtype=dtype, device=flag_gems.device)
    weight, choice = _build_2_4_weight(N, K, dtype, flag_gems.device)
    meta = choice.to(torch.int8)

    ref_out = _pytorch_ref(input, weight, choice, out_dtype=out_dtype)
    res_out = flag_gems._sparse_semi_structured_linear(
        input, weight, meta, out_dtype=out_dtype
    )

    # assert_close requires the comparison dtype to match res.dtype, i.e. the
    # output dtype; tolerance is governed by the coarser input dtype.
    _assert_close(res_out, ref_out, out_dtype, atol=_atol_for(dtype))


@pytest.mark.sparse_semi_structured_linear
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_sparse_semi_structured_linear_strided_weight(dtype):
    """A genuinely strided weight (transpose also non-contiguous) reaches the
    arbitrary-strided fallback kernel and must match the contiguous result."""
    M, K, N = 16, 64, 64
    torch.manual_seed(12345)
    input = torch.randn(M, K, dtype=dtype, device=flag_gems.device)
    w_contig, choice = _build_2_4_weight(N, K, dtype, flag_gems.device)

    # Embed the contiguous weight into a doubled buffer and take a step-2 column
    # slice: a non-contiguous (N, K) view whose transpose is also non-contiguous,
    # so it takes the arbitrary-strided fallback (not the transposed-storage
    # path exercised by test_sparse_semi_structured_linear_non_contiguous_weight).
    buf = torch.zeros(N, 2 * K, dtype=dtype, device=flag_gems.device)
    buf[:, ::2] = w_contig
    w_strided = buf[:, ::2]
    assert not w_strided.is_contiguous()
    assert not w_strided.t().is_contiguous()
    meta = choice.to(torch.int8)

    ref_out = _pytorch_ref(input, w_contig, choice)
    res_out = flag_gems._sparse_semi_structured_linear(input, w_strided, meta)

    _assert_close(res_out, ref_out, dtype, atol=_atol_for(dtype))
