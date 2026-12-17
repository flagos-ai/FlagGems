# Copyright 2026, The FlagOS Contributors.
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
import logging

import torch
import triton
import triton.language as tl

import flag_gems
from flag_gems.utils import libentry, tl_extra_shim  # noqa: F401

logger = logging.getLogger(__name__)

# Number of k/n terms kept from the 25x25 DLMF 8.12.4 coefficient table in the
# asymptotic expansion. For the activation region (a > 20, |(x-a)/a| < 0.3)
# higher-order terms contribute less than 1e-13 and truncating keeps the
# float32 accumulation noise below 1e-6.
_ASYM_K = 8
_ASYM_N = 8

_SUPPORTED_DTYPES = (torch.float32, torch.float64)

# Fixed launch configuration (replacing the original 10-config autotune search).
# GCU measurements show a very narrow safe range; only the BLOCK_SIZE=256 / num_warps=4 combination produces correct
# results:
# with BLOCK_SIZE>=512 or num_warps<4 (reproduced with 512/2, 512/4, 1024/4, 256/1), the compiler
# produces wrong values (fp32 max error ~9, i.e. the whole result degenerates to invalid values), yet measured latency
# is lower,
# a "fast but wrong" trap — never relax this based on benchmark numbers alone.
_IGAMMAC_BLOCK_SIZE = 256
_IGAMMAC_NUM_WARPS = 4
_IGAMMAC_MAX_GRID = 65535
# Series term term_n ≈ x^n / (a (a+1) ... (a+n)). The series is only used within its convergence domain x < a+1,
# and for large a the asymptotic expansion is taken, so the effective range is a < 20; in this range x/(a+n) at n≈24
# has already fallen below 0.99 and then decays exponentially, with fp32 truncation error < 1e-9.
# On GCU this loop is pure vector ALU, so fewer terms save time almost proportionally (50→24 measured 1.36x).
# Note: the series term count cannot be lowered any further. Going 24->16
# worsens the 1M mixed-sample relative error from 4.3e-5 to 1.5e-4 (absolute error
# 4.2e-6 -> 5.1e-5), which breaks the test_igammac atol=1e-5 gate.
_IGAMMAC_SERIES_ITERS = 24
# The continued fraction converges quickly, so 32 terms are far oversized. Measured
# (a,x ~ U[0.1,10.1], 16.7M elements): CF_ITERS=32 -> 69.8 ms, while 24/20/16 all
# match the accuracy of 32 (abs 4.16e-6, rel 4.26e-5 against a CPU fp64 reference
# over 1M elements) and 16 terms drop to 52.4 ms (-25%).
# The extra terms of 32 are just idle spinning and add no useful convergence.
_IGAMMAC_CF_ITERS = 16


@triton.jit
def _igammac_asym(a_f, x_f, d_ptr, ASYM_K: tl.constexpr, ASYM_N: tl.constexpr):
    """DLMF 8.12.4 asymptotic expansion for large a with x close to a (Path 3)."""
    sigma = (x_f - a_f) / a_f
    lam = x_f / a_f
    # log(1+s)-s = sum_{n>=2} (-1)^(n+1) s^n / n
    # This term also suffers catastrophic cancellation in fp32: in the asym activation domain |s| can be as small as
    # 1e-3,
    # log1p(s)-s is about -5e-7; subtracting two values of order 1e-3 leaves only about 4 significant digits,
    # which biases eta. Therefore both precisions use a Taylor expansion to avoid cancellation
    # (32 terms suffice when |s| < 0.33, with the last term about 1e-16).
    sigma_pow = sigma * sigma
    log1p_minus_sigma = sigma * 0.0
    for n in range(2, 32):
        if n % 2 == 0:
            log1p_minus_sigma = log1p_minus_sigma - sigma_pow / n
        else:
            log1p_minus_sigma = log1p_minus_sigma + sigma_pow / n
        sigma_pow = sigma_pow * sigma
    eta2 = -2.0 * log1p_minus_sigma
    eta = tl.where(
        lam > 1.0,
        tl.sqrt(eta2),
        tl.where(lam < 1.0, -tl.sqrt(eta2), 0.0),
    )

    q_asym = 0.5 * (1.0 - tl.math.erf(eta * tl.sqrt(a_f * 0.5)))
    poly_sum = 0.0
    afac = 1.0
    a_inv = 1.0 / a_f
    for k in tl.static_range(ASYM_K):
        ck = 0.0
        eta_n = 1.0
        for n in tl.static_range(ASYM_N):
            ck = ck + eta_n * tl.load(d_ptr + k * 25 + n)
            eta_n = eta_n * eta
        poly_sum = poly_sum + ck * afac
        afac = afac * a_inv
    q_asym = q_asym + tl.exp(-0.5 * a_f * eta * eta) * poly_sum / tl.sqrt(
        2.0 * 3.141592653589793 * a_f
    )
    return tl.where(q_asym > 1.0, 1.0, tl.where(q_asym < 0.0, 0.0, q_asym))


@triton.jit
def _log_gamma_lanczos(a):
    """logΓ(a) by the Lanczos approximation (pure ALU, no extern calls).

    For a < 0.5 it uses the reflection logΓ(a) = log(π) - log|sin(πa)| - logΓ(1-a).
    """
    # Lanczos g=7, n=9 coefficients (consistent with the igamma_ backend implementation)
    reflect = a < 0.5
    ar = tl.where(reflect, 1.0 - a, a)
    z = ar - 1.0
    p = (
        0.99999999999980993
        + 676.5203681218851 / (z + 1.0)
        + -1259.1392167224028 / (z + 2.0)
        + 771.32342877765313 / (z + 3.0)
        + -176.61502916214059 / (z + 4.0)
        + 12.507343278686905 / (z + 5.0)
        + -0.13857109526572012 / (z + 6.0)
        + 9.9843695780195716e-6 / (z + 7.0)
        + 1.5056327351493116e-7 / (z + 8.0)
    )
    t = z + 7.5
    lg = (z + 0.5) * tl.log(t) - t + 0.91893853320467274178032973640562 + tl.log(p)
    return tl.where(
        reflect,
        1.1447298858494001741434273513531
        - tl.log(tl.abs(tl.sin(3.14159265358979323846 * a)))
        - lg,
        lg,
    )


@libentry()
@triton.jit
def igammac_kernel(
    a_ptr,
    x_ptr,
    out_ptr,
    d_ptr,
    n_elements,
    COMPUTE_DTYPE: tl.constexpr,
    SERIES_ITERS: tl.constexpr,
    CF_ITERS: tl.constexpr,
    ASYM_K: tl.constexpr,
    ASYM_N: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    # 2D grid expansion: the GCU 1D grid limit is 65535, and 2**24 elements / BLOCK_SIZE=256 needs exactly
    # 65536 programs, which would OutOfResources in one dimension; the excess is tiled along the y dimension.
    # Programs beyond n_elements are entirely masked out and produce no side effects.
    pid = tl.program_id(axis=0) + tl.program_id(axis=1) * tl.num_programs(axis=0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask_offs = offsets < n_elements

    a = tl.load(a_ptr + offsets, mask=mask_offs, other=1.0)
    x = tl.load(x_ptr + offsets, mask=mask_offs, other=0.0)

    a_f = a.to(COMPUTE_DTYPE)
    x_f = x.to(COMPUTE_DTYPE)

    # Detect inf and NaN
    is_nan_x = x_f != x_f
    is_nan_a = a_f != a_f
    is_inf_or_nan_x = (x_f * 0.0) != 0.0
    is_inf_or_nan_a = (a_f * 0.0) != 0.0
    is_inf_x = is_inf_or_nan_x & ~is_nan_x
    is_inf_a = is_inf_or_nan_a & ~is_nan_a
    is_finite = ~is_inf_or_nan_x & ~is_inf_or_nan_a & ~is_nan_x & ~is_nan_a
    in_domain = (a_f > 0.0) & (x_f >= 0.0)

    # Pre-compute once - used by both series and CF paths
    # logΓ(a) is computed on the ALU with a Lanczos expansion instead of libdevice extern (extern calls on GCU have
    # a high unit cost; the errf doc measured the extern body at about 19x the copy floor). a < 0.5 uses the reflection
    # formula.
    log_gamma_a = _log_gamma_lanczos(a_f)
    log_x_term = a_f * tl.log(x_f) - x_f - log_gamma_a

    # Early region decision: when a whole tile falls on a single path, skip the other path, saving a full set of
    # 50 series iterations or 50 continued-fraction iterations (this kernel is measured to be purely ALU-bound, so
    # halving the iterations
    # nearly halves the time). Masked-out tail elements are excluded from the decision.
    use_series = x_f < (a_f + 1.0)
    active = mask_offs & is_finite & in_domain
    needs_series = tl.max(tl.where(active & use_series, 1, 0), axis=0)
    needs_cf = tl.max(tl.where(active & ~use_series, 1, 0), axis=0)

    # Path 1: power series for P(a, x) = e^{-x} x^a sum x^n / Gamma(a+n+1),
    # then Q = 1 - P. Converges for x < a + 1.
    # Initialize with a tensor of zeros to keep both scf.if branches type-consistent (fp32[] vs fp32[BLOCK] is rejected)
    q_series = x_f * 0.0
    if needs_series == 1:
        term = 1.0 / a_f
        series_sum = term
        # Note: the denominator must be computed exactly as a_f + i. Switching to recursive accumulation introduces
        # about 6e-6 of
        # relative error accumulation, causing test_igammac_boundary_* to fail the atol=1e-5 gate.
        for i in range(1, SERIES_ITERS):
            term = term * x_f / (a_f + tl.cast(i, COMPUTE_DTYPE))
            series_sum = series_sum + term
        q_series = 1.0 - tl.exp(log_x_term) * series_sum

    # Path 2: Lentz's continued fraction for Q(a, x) directly.
    # Converges rapidly for x >= a + 1.
    q_cf = x_f * 0.0
    if needs_cf == 1:
        tiny = 1e-30
        b0 = x_f + 1.0 - a_f
        f_val = b0
        C_val = b0
        D_val = tl.zeros_like(x_f)
        # The iteration index likewise uses an exact cast to avoid precision loss from recursive accumulation
        for i in range(1, CF_ITERS):
            i_f = tl.cast(i, COMPUTE_DTYPE)
            an = i_f * (a_f - i_f)
            bn = x_f + 2.0 * i_f + 1.0 - a_f

            D_val = bn + an * D_val
            D_val = tl.where(tl.abs(D_val) < tiny, tiny, D_val)
            C_val = bn + an / C_val
            C_val = tl.where(tl.abs(C_val) < tiny, tiny, C_val)

            D_val = 1.0 / D_val
            delta = C_val * D_val
            f_val = f_val * delta

        q_cf = tl.exp(log_x_term - tl.log(f_val))
        q_cf = tl.where(q_cf > 1.0, 1.0, tl.where(q_cf < 0.0, 0.0, q_cf))

    # Path 3: DLMF 8.12.4 asymptotic expansion for large a with x ~ a:
    #   Q(a,x) ~ 1/2 erfc(eta sqrt(a/2)) + e^{-a eta^2 / 2} / sqrt(2 pi a)
    #            * sum_{k=0}^{ASYM_K-1} c_k(eta) / a^k,
    # with sigma = (x-a)/a, eta = sgn(x-a) sqrt(-2(log(1+sigma)-sigma)).
    # Per-element path selection (use_series was determined above; reused here to save one comparison)
    use_asym = (a_f > 20.0) & (tl.abs(x_f - a_f) / a_f < 0.3)
    use_asym = use_asym | (
        (a_f > 200.0) & (tl.abs(x_f - a_f) / a_f < 4.5 / tl.sqrt(a_f))
    )
    # The asym expansion (erf extern + 8x8 polynomial) can only be selected when a > 20; when a whole tile
    # never uses it, skip it directly, avoiding needless erf/exp/sqrt and 64 coefficient loads.
    needs_asym = tl.max(tl.where(active & use_asym, 1, 0), axis=0)
    if needs_asym == 1:
        q_asym = _igammac_asym(a_f, x_f, d_ptr, ASYM_K=ASYM_K, ASYM_N=ASYM_N)
        computed = tl.where(use_asym, q_asym, tl.where(use_series, q_series, q_cf))
    else:
        computed = tl.where(use_series, q_series, q_cf)

    # Boundary and infinity handling:
    # Q(a, 0) = 1, Q(inf, x) = 1, Q(a, inf) = 0, Q(inf, inf) = NaN,
    # out-of-domain (a <= 0 or x < 0) gives NaN.
    inf_result = tl.where(
        is_inf_x & is_inf_a,
        float("nan"),
        tl.where(is_inf_x, 0.0, tl.where(is_inf_a, 1.0, float("nan"))),
    )
    result = tl.where(
        is_finite,
        tl.where(in_domain, computed, float("nan")),
        inf_result,
    )

    tl.store(out_ptr + offsets, result, mask=mask_offs)


def _build_d_coeffs(dtype=torch.float32):
    """DLMF 8.12.4 asymptotic expansion coefficients c_k(eta) = sum_n d[k,n] eta^n.

    Table 8.12.1 of https://dlmf.nist.gov/8.12 (25x25, row-major).
    Only the first _ASYM_K x _ASYM_N entries are consumed by the kernel.
    """
    d = [
        [
            -0.3333333333333333,
            0.08333333333333333,
            -0.014814814814814815,
            0.0011574074074074073,
            0.0003527336860670194,
            -0.0001787551440329218,
            3.919263178522438e-05,
            -2.185448510679992e-06,
            -1.85406221071516e-06,
            8.296711340953086e-07,
            -1.766595273682608e-07,
            6.707853543401499e-09,
            1.026180978424031e-08,
            -4.382036018453353e-09,
            9.14769958223679e-10,
            -2.551419399494625e-11,
            -5.830772132550425e-11,
            2.436194802066742e-11,
            -5.027669280114176e-12,
            1.1004392031956135e-13,
            3.371763262400985e-13,
            -1.392388722418162e-13,
            2.853489380704744e-14,
            -5.139111834242573e-16,
            -1.975228829434944e-15,
        ],
        [
            -0.001851851851851852,
            -0.003472222222222222,
            0.0026455026455026455,
            -0.0009902263374485597,
            0.00020576131687242798,
            -4.018775720164609e-07,
            -1.809855033448998e-05,
            7.64916091608111e-06,
            -1.6120900894563446e-06,
            4.647127802807434e-09,
            1.378633446915721e-07,
            -5.752545603517705e-08,
            1.195162859977815e-08,
            -1.754324171974765e-11,
            -1.009154371060041e-09,
            4.162792991842583e-10,
            -8.56390702649298e-11,
            6.067215101604759e-14,
            7.162498964811485e-12,
            -2.933186643771437e-12,
            5.996696365683689e-13,
            -2.167178652732331e-16,
            -4.978339972369262e-14,
            2.029162882371342e-14,
            -4.13125571381061e-15,
        ],
        [
            0.004133597883597884,
            -0.002681327160493827,
            0.0007716049382716049,
            2.0093878600823045e-06,
            -0.0001073665322636516,
            5.292344882912012e-05,
            -1.276063518861873e-05,
            3.423578734096138e-08,
            1.372195730906293e-06,
            -6.298992138380055e-07,
            1.428061420606424e-07,
            -2.047709842199087e-10,
            -1.409252991086752e-08,
            6.228974084922022e-09,
            -1.367048839661711e-09,
            9.428356159014679e-13,
            1.287225240008932e-10,
            -5.564595613436332e-11,
            1.197593554636698e-11,
            -4.168978225183864e-15,
            -1.094064042788459e-12,
            4.662239946390136e-13,
            -9.905105763906906e-14,
            1.893187676837352e-17,
            8.859221872591127e-15,
        ],
        [
            0.0006494341563786008,
            0.00022947209362139918,
            -0.0004691894943952557,
            0.00026772063206283885,
            -7.561801671883976e-05,
            -2.396505113867297e-07,
            1.10826541153473e-05,
            -5.674952826991597e-06,
            1.423090073243588e-06,
            -2.786108029152814e-11,
            -1.695840409193028e-07,
            8.099464905388082e-08,
            -1.911116848597365e-08,
            2.392862043980812e-12,
            2.06201318154888e-09,
            -9.460496661855132e-10,
            2.154104977577491e-10,
            -1.388823336813903e-14,
            -2.189476168196394e-11,
            9.790998951171685e-12,
            -2.178219188018096e-12,
            6.208819573407902e-17,
            2.126978363279737e-13,
            -9.344688791517434e-14,
            2.045367122678285e-14,
        ],
        [
            -0.0008618882909167117,
            0.0007840392217200666,
            -0.0002990724803031902,
            -1.463845257884342e-06,
            6.641498215465122e-05,
            -3.968365047179435e-05,
            1.137572697067842e-05,
            2.507497226237533e-10,
            -1.695414953655831e-06,
            8.90750753220531e-07,
            -2.292934834000805e-07,
            2.956794137544049e-11,
            2.886582974270878e-08,
            -1.418973943780322e-08,
            3.44635804994649e-09,
            -2.302451717452807e-13,
            -3.940923302804641e-10,
            1.86023389685045e-10,
            -4.356323005056618e-11,
            1.278600101629623e-15,
            4.67927502665792e-12,
            -2.149246470613483e-12,
            4.908815614809652e-13,
            -6.33859148489156e-18,
            -5.045332069080094e-14,
        ],
        [
            -0.00033679855336635815,
            -6.972813758365858e-05,
            0.0002772753244959392,
            -0.00019932570516188848,
            6.797780477937208e-05,
            1.419062920643967e-07,
            -1.359404818976869e-05,
            8.018470256334202e-06,
            -2.291481176508095e-06,
            -3.252473551298454e-10,
            3.465284649108527e-07,
            -1.844718719117134e-07,
            4.824096703789418e-08,
            -1.798946672174352e-14,
            -6.306194500013523e-09,
            3.162417628774568e-09,
            -7.84092425369743e-10,
            5.192679165254041e-15,
            9.358944242306784e-11,
            -4.513426216163278e-11,
            1.079912999311683e-11,
            -3.661886712685252e-17,
            -1.210902069055155e-12,
            5.680743584990564e-13,
            -1.324965991634083e-13,
        ],
        [
            0.0005313079364639922,
            -0.0005921664373536939,
            0.0002708782096718045,
            7.902353232660328e-07,
            -8.153969367561969e-05,
            5.61168275310625e-05,
            -1.832911658284338e-05,
            -3.079613450603305e-09,
            3.465155368803609e-06,
            -2.02913273960586e-06,
            5.788792863149004e-07,
            2.338630673826657e-13,
            -8.828600746330484e-08,
            4.743595888040813e-08,
            -1.254541502071038e-08,
            8.649648858010293e-14,
            1.684605897926406e-09,
            -8.575492823577595e-10,
            2.159822492923213e-10,
            -7.613230520476154e-16,
            -2.663982200853614e-11,
            1.306570053661106e-11,
            -3.179916390236798e-12,
            4.710976121367431e-18,
            3.690280084276347e-13,
        ],
        [
            0.00034436760689237767,
            5.171790908260592e-05,
            -0.00033493161081142236,
            0.0002812695154763237,
            -0.00010976582244684731,
            -1.274100909548549e-07,
            2.774445151156364e-05,
            -1.826348880571133e-05,
            5.787694949735052e-06,
            4.93875893393627e-10,
            -1.059536701402604e-06,
            6.166714376110408e-07,
            -1.756297335906046e-07,
            -1.297447328701544e-12,
            2.695423606288966e-08,
            -1.457835290873127e-08,
            3.887645959386175e-09,
            -3.881002251019412e-17,
            -5.327994173877287e-10,
            2.743797764331484e-10,
            -6.995796092070568e-11,
            2.589986387486848e-17,
            8.856689099669638e-12,
            -4.403168815871311e-12,
            1.086556194709165e-12,
        ],
        [
            -0.0006526239185953094,
            0.000839498720687208,
            -0.000438297098541721,
            -6.969091458420552e-07,
            0.00016644846642067548,
            -0.0001278351767976922,
            4.629953263691304e-05,
            4.557909867922708e-09,
            -1.05952711258052e-05,
            6.783342904865167e-06,
            -2.10754766662588e-06,
            -1.721373143281715e-11,
            3.773587741611098e-07,
            -2.186750670012287e-07,
            6.220228804018927e-08,
            6.597703826733001e-16,
            -9.590386497425686e-09,
            5.213214492280808e-09,
            -1.399158958393571e-09,
            5.382058999060575e-16,
            1.948471427546775e-10,
            -1.012728755638968e-10,
            2.607734719725493e-11,
            -5.090418699993299e-18,
            -3.372146447485459e-12,
        ],
        [
            -0.0005967612901927463,
            -7.204895416020011e-05,
            0.0006782308837667328,
            -0.0006401475260262759,
            0.00027750107634328704,
            1.819700838046515e-07,
            -8.479507117068503e-05,
            6.105192082501531e-05,
            -2.107392018340486e-05,
            -8.858589014125599e-10,
            4.528453595380538e-06,
            -2.842781502250441e-06,
            8.708234177864641e-07,
            3.688610187170697e-12,
            -1.534469519070206e-07,
            8.862466778790695e-08,
            -2.518481230182682e-08,
            -1.022591209821509e-14,
            3.896947075815478e-09,
            -2.126730479223564e-09,
            5.737013552805139e-10,
            -1.887749850169741e-19,
            -8.093153869465787e-11,
            4.23827232834492e-11,
            -1.100222453420773e-11,
        ],
        [
            0.0013324454494800656,
            -0.0019144384985654775,
            0.0011089369134596637,
            9.932404122642299e-07,
            -0.0005087450129309319,
            0.00042735056665392884,
            -0.000168588537679108,
            -8.1301893922785e-09,
            4.528440237056215e-05,
            -3.127053674781734e-05,
            1.044986828530338e-05,
            4.843522626568093e-11,
            -2.148256587345626e-06,
            1.329369701097492e-06,
            -4.029569309210103e-07,
            -1.756787766632329e-13,
            7.014504316366826e-08,
            -4.040787734999483e-08,
            1.147402674337196e-08,
            3.964274685356333e-18,
            -1.780493826989271e-09,
            9.748026254873165e-10,
            -2.640533867650762e-10,
            5.794875163403742e-18,
            3.764774955354384e-11,
        ],
        [
            0.001579727660730835,
            0.00016251626278391582,
            -0.0020633421035543276,
            0.0021389686185689098,
            -0.0010108559391263003,
            -3.99127055299192e-07,
            0.0003623502508476469,
            -0.00028143901463712154,
            0.00010449513336495887,
            2.12114184918303e-09,
            -2.577941725194784e-05,
            1.728181895604046e-05,
            -5.641377387290428e-06,
            -1.102432010577617e-11,
            1.122322441889518e-06,
            -6.869339637952674e-07,
            2.065323697541489e-07,
            4.671477240983851e-14,
            -3.560988616494906e-08,
            2.047085534590596e-08,
            -5.809173863328336e-09,
            -1.332821287582869e-16,
            9.035460439133513e-10,
            -4.959878251733083e-10,
            1.348160712939975e-10,
        ],
        [
            -0.004072512119514017,
            0.00640336283380807,
            -0.004041016108167662,
            -2.183732802866233e-06,
            0.002174044180125464,
            -0.001970044051841889,
            0.0008359546974796246,
            1.944544756710966e-08,
            -0.00025779387120421696,
            0.00019009987368139304,
            -6.769649993743897e-05,
            -1.444062966642657e-10,
            1.571251251874227e-05,
            -1.030400874477689e-05,
            3.304517767401387e-06,
            7.982976024232571e-13,
            -6.4097794149313e-07,
            3.889462476130006e-07,
            -1.161834764494887e-07,
            -2.816808630596451e-15,
            1.987801291129709e-08,
            -1.140771995635751e-08,
            3.235585706418556e-09,
            4.175946829345595e-20,
            -5.042311271810582e-10,
        ],
        [
            -0.0059475779383993,
            -0.0005401647678926045,
            0.00879104135507679,
            -0.009857631558785613,
            0.005013469503102154,
            1.280752178622188e-06,
            -0.002062601934275468,
            0.001710912857352306,
            -0.000676953127141338,
            -6.901154567656213e-09,
            0.00018855128143995902,
            -0.0001339521566349197,
            4.626318303352804e-05,
            4.003423061332135e-11,
            -1.025565292149403e-05,
            6.612086372797651e-06,
            -2.091302202725301e-06,
            -2.095177564960384e-13,
            3.975602904199325e-07,
            -2.395621197881589e-07,
            7.118288338214586e-08,
            8.925574873053455e-16,
            -1.210154723506468e-08,
            6.935061824833439e-09,
            -1.96614644538561e-09,
        ],
        [
            0.01740202778752271,
            -0.02952788094569912,
            0.0200458755714028,
            7.028951596690341e-06,
            -0.012375421071343148,
            0.011976293444235254,
            -0.005415603846651853,
            -6.329089339641862e-08,
            0.001885511812900507,
            -0.001473473274825001,
            0.0005551581009770839,
            5.240683441255066e-10,
            -0.00014357913535784836,
            9.91812932249433e-05,
            -3.346083474947831e-05,
            -3.575583729109899e-12,
            7.156085196063008e-06,
            -4.551680262815553e-06,
            1.423657664927148e-06,
            1.880314908208966e-14,
            -2.662340389892921e-07,
            1.595064218959572e-07,
            -4.71875146738411e-08,
            -6.510787295875518e-17,
            7.979509102674624e-09,
        ],
        [
            0.03024912416090589,
            0.0024817436002649977,
            -0.04993913437345702,
            0.05991564300930787,
            -0.03248320760162339,
            -5.721296865210344e-06,
            0.015085251778569354,
            -0.013261324005088445,
            0.005551526263242615,
            3.026318225703002e-08,
            -0.001722954840675672,
            0.001289357009992964,
            -0.00046845138338319876,
            -1.830259937893045e-10,
            0.00011449739014822654,
            -7.737856522124448e-05,
            2.56258362469852e-05,
            1.076616533319281e-12,
            -5.324680928242262e-06,
            3.349634863064464e-06,
            -1.038125312868402e-06,
            -5.608909920621128e-15,
            1.915082193067659e-07,
            -1.141836580020349e-07,
            3.365442520917179e-08,
        ],
        [
            -0.09905102088015905,
            0.17954017061234867,
            -0.12989606383463778,
            -3.147887275228436e-05,
            0.09051063527684813,
            -0.0928288244111844,
            0.04441211283987781,
            2.777923631683589e-07,
            -0.0172295438054497,
            0.014182925050891573,
            -0.005621416163374734,
            -2.39598509186381e-09,
            0.001602963436607991,
            -0.001160678467443577,
            0.00041001337768153874,
            1.836580075409066e-11,
            -9.584425656365591e-05,
            6.364306233776471e-05,
            -2.076250624489065e-05,
            -1.180602091280448e-13,
            4.213180823912065e-06,
            -2.626224133701247e-06,
            8.077062049493066e-07,
            6.012591212363273e-16,
            -1.472973737401884e-07,
        ],
        [
            -0.19994542198219728,
            -0.015056113040026424,
            0.3647023946934849,
            -0.46435192311733545,
            0.26640934719197893,
            3.403826602714719e-05,
            -0.13784338709329624,
            0.1276467178337056,
            -0.056213828755200985,
            -1.753150885483011e-07,
            0.019235592956768113,
            -0.015088821281095315,
            0.005740185445135012,
            1.062238271031023e-09,
            -0.0015335082692564,
            0.001081932064322821,
            -0.0003737251019394566,
            -6.617090972903199e-12,
            8.426361738090963e-05,
            -5.515070682748348e-05,
            1.776953644834807e-05,
            3.882792321020553e-14,
            -3.53513697488768e-06,
            2.186583213004527e-06,
            -6.681284944762559e-07,
        ],
        [
            0.7243860850402943,
            -1.3918010932653375,
            1.0654143352413968,
            0.0001876173868950258,
            -0.827055011761527,
            0.8935243342782841,
            -0.4497100399529134,
            -1.610740156754665e-06,
            0.1923559016527109,
            -0.1659770216004261,
            0.06888222268181433,
            1.391009172460869e-08,
            -0.02146911561508663,
            0.016228980898865893,
            -0.005979601617258426,
            -1.128746911282675e-10,
            0.001516745111978486,
            -0.00104786342935539,
            0.0003553907288912642,
            8.170432211180152e-13,
            -7.77730134424524e-05,
            5.029141389700772e-05,
            -1.603508386700052e-05,
            1.246935431548761e-14,
            3.136910624451762e-06,
        ],
        [
            1.6668949727276811,
            0.1165462764994632,
            -3.3288393225018906,
            4.469232548286404,
            -2.697769304587581,
            -0.0002600667859891061,
            1.538901761569454,
            -1.4937962361134612,
            0.6888196463323315,
            1.307748200455239e-06,
            -0.2576296332559629,
            0.2109767610212545,
            -0.08371440835921988,
            -7.792042888135476e-09,
            0.0242679230648336,
            -0.01781367833455231,
            0.006397033038890006,
            4.943080709048052e-11,
            -0.001555460275846564,
            0.001056119691990321,
            -0.000352771844604729,
            9.300233464502246e-14,
            7.528585502655717e-05,
            -4.818651556915635e-05,
            1.522727150559761e-05,
        ],
        [
            -6.618829886137294,
            13.397985455142589,
            -10.789350606845146,
            -0.001435225453787502,
            9.23336945961898,
            -10.456552819547769,
            5.510552602903347,
            1.202443969071674e-05,
            -2.576296116475582,
            2.320744274538718,
            -1.004572879721628,
            -1.020783329002191e-07,
            0.33975092171169466,
            -0.2672051745075747,
            0.10235252851562706,
            8.432973048487163e-10,
            -0.027998284958442593,
            0.020066274144976813,
            -0.007055436891508624,
            1.940223818369819e-12,
            0.001656288810544961,
            -0.001108289858074368,
            0.0003654545161310169,
            -5.129003202697179e-11,
            -7.634010369686904e-05,
        ],
        [
            -17.11270606197596,
            -1.1208044642899116,
            37.13196651188544,
            -52.29827102534896,
            33.05858969662462,
            0.002479129897620022,
            -20.61089403411526,
            20.88672775145582,
            -10.045703956517752,
            -1.223878344906301e-05,
            4.077013427422114,
            -3.473667358470195,
            1.4329352617312006,
            7.135991441187971e-08,
            -0.4479725715911561,
            0.3411266608064446,
            -0.12699786326594924,
            -2.895367726908153e-10,
            0.03312577627825986,
            -0.0232740870210361,
            0.008039999350364888,
            -1.177805216235265e-09,
            -0.001832162489107167,
            0.001210828293358866,
            -0.00039479941246822517,
        ],
        [
            73.89033153567425,
            -156.80141270402273,
            132.2177542759164,
            0.013692876877324546,
            -123.6649688592015,
            146.2068939106273,
            -80.36558772486535,
            -0.00011259851148881298,
            40.77013219617994,
            -38.21034001327303,
            17.19522294277362,
            9.351970795516836e-07,
            -6.271615990774704,
            5.116899907185264,
            -2.0319658112299095,
            -4.950721558276154e-09,
            0.5962639729433259,
            -0.44220765337238094,
            0.16079998700166273,
            -2.47337862032234e-08,
            -0.04030757475997976,
            0.02784905074709787,
            -0.009475185899205422,
            6.419922235909132e-06,
            0.002125018077469946,
        ],
        [
            212.16837098382522,
            13.107863022633868,
            -496.9828593287175,
            731.215952669692,
            -482.13821720890847,
            -0.02881724869289489,
            326.167203029471,
            -343.8934028008712,
            171.95193870816232,
            0.00014038077378096158,
            -75.2594195897599,
            66.51969984520934,
            -28.447519748152462,
            -7.613702615875391e-07,
            9.540223710530437,
            -7.517530111331138,
            2.894399756887196,
            -4.66121949995382e-07,
            -0.8061514959879409,
            0.5848300657063103,
            -0.20845408972964957,
            0.00014765818959305817,
            0.05100043386375302,
            -0.033066252141883665,
            0.015109265210467774,
        ],
        [
            -989.5964309832237,
            2192.5555360905233,
            -1928.3586782723356,
            -0.15925738122215253,
            1956.9985945919857,
            -2407.2514765081556,
            1375.6149959336496,
            0.0012920735237496668,
            -752.5941715948055,
            731.7166874220872,
            -341.37023462220065,
            -9.985739026060804e-06,
            133.56313181291573,
            -112.76295161252793,
            46.31039609820446,
            -7.923738713361476e-06,
            -14.510726927018646,
            11.111771248100563,
            -4.169081794527089,
            0.003100821980011781,
            1.122009544998147,
            -0.7605237992614992,
            0.36262236505085254,
            0.2216867741940747,
            0.4868344369293051,
        ],
    ]
    flat = [float(v) for row in d for v in row]
    return torch.tensor(flat, dtype=dtype, device=flag_gems.device)


D_COEFFS = {}


def _get_d(dtype):
    if dtype not in D_COEFFS:
        D_COEFFS[dtype] = _build_d_coeffs(dtype)
    return D_COEFFS[dtype]


def _launch_igammac(out: torch.Tensor, a: torch.Tensor, x: torch.Tensor):
    if not a.is_floating_point():
        a = a.to(torch.get_default_dtype())
    if not x.is_floating_point():
        x = x.to(torch.get_default_dtype())

    if a.dtype != out.dtype:
        a = a.to(out.dtype)
    if x.dtype != out.dtype:
        x = x.to(out.dtype)

    compute_dtype = tl.float64 if out.dtype == torch.float64 else tl.float32

    a_contig = a.contiguous()
    x_contig = x.contiguous()
    out_was_noncontig = not out.is_contiguous()
    out_contig = out.contiguous() if out_was_noncontig else out

    n_elements = out_contig.numel()
    if n_elements > 0:
        # Fixed BLOCK_SIZE / num_warps: the GCU backend has no autotune pre-tuning cache,
        # so multiple configurations incur multiplied cold-compile overhead; a single fixed config is more stable
        block_size = _IGAMMAC_BLOCK_SIZE
        num_warps = _IGAMMAC_NUM_WARPS
        num_blocks = triton.cdiv(n_elements, block_size)
        grid = (
            min(num_blocks, _IGAMMAC_MAX_GRID),
            triton.cdiv(num_blocks, _IGAMMAC_MAX_GRID),
        )
        igammac_kernel[grid](
            a_contig,
            x_contig,
            out_contig,
            _get_d(out.dtype),
            n_elements,
            COMPUTE_DTYPE=compute_dtype,
            SERIES_ITERS=_IGAMMAC_SERIES_ITERS,
            CF_ITERS=_IGAMMAC_CF_ITERS,
            ASYM_K=_ASYM_K,
            ASYM_N=_ASYM_N,
            BLOCK_SIZE=block_size,
            num_warps=num_warps,
        )

    if out_was_noncontig:
        out.copy_(out_contig)
    return out


@triton.jit
def _igammac_backward_kernel(
    grad_ptr,
    a_ptr,
    x_ptr,
    out_ptr,
    n_elements,
    IS_FP64: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    # 2D grid keeps large tensors within the GCU 1D grid limit; extra programs are masked out.
    pid = tl.program_id(axis=0) + tl.program_id(axis=1) * tl.num_programs(axis=0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    grad = tl.load(grad_ptr + offsets, mask=mask, other=0.0)
    a = tl.load(a_ptr + offsets, mask=mask, other=1.0)
    x = tl.load(x_ptr + offsets, mask=mask, other=0.0)

    if IS_FP64:
        grad_c = grad.to(tl.float64)
        a_c = a.to(tl.float64)
        x_c = x.to(tl.float64)
    else:
        grad_c = grad.to(tl.float32)
        a_c = a.to(tl.float32)
        x_c = x.to(tl.float32)

    # d/dx Q(a, x) = -x^(a-1) e^(-x) / Gamma(a). At x == 0 the power is +inf
    # for a < 1, 1 for a == 1 and 0 for a > 1, so handle that boundary
    # explicitly instead of clamping x (which would change the derivative).
    log_gamma_a = _log_gamma_lanczos(a_c)
    log_x = tl.log(tl.where(x_c > 0.0, x_c, 1.0))
    log_pdf = (a_c - 1.0) * log_x - x_c - log_gamma_a
    dx = -grad_c * tl.exp(log_pdf)
    at_zero = -grad_c * tl.where(
        a_c < 1.0, float("inf"), tl.where(a_c == 1.0, 1.0, 0.0)
    )
    dx = tl.where(x_c == 0.0, at_zero, dx)

    tl.store(out_ptr + offsets, dx, mask=mask)


def igammac_backward(grad_out: torch.Tensor, a: torch.Tensor, x: torch.Tensor):
    """Backward of ``igammac`` with respect to ``x``.

    ``d/dx Q(a, x) = -x^(a-1) e^(-x) / Gamma(a)``. ``aten`` registers no
    gradient for ``igammac``, so this is the public backward primitive used by
    the autograd wrapper. The gradient with respect to ``a`` has no elementary
    closed form and is not implemented (returns None).
    """
    logger.debug("GEMS_ENFLAME_GCU400 IGAMMAC_BACKWARD")
    if a.device.type != flag_gems.device or x.device.type != flag_gems.device:
        raise ValueError(
            f"igammac_backward: inputs must be on {flag_gems.device} device"
        )
    if grad_out.device.type != flag_gems.device:
        raise ValueError(
            f"igammac_backward: grad_out must be on {flag_gems.device} device"
        )
    if a.shape != x.shape:
        raise ValueError("igammac_backward: a and x must have the same shape")
    if grad_out.numel() != x.numel():
        raise ValueError("igammac_backward: grad_out and x must have the same numel")

    a_c = a.contiguous()
    x_c = x.contiguous()
    grad_c = grad_out.contiguous()
    out = torch.empty_like(x_c)
    n_elements = x_c.numel()
    if n_elements == 0:
        return out

    block_size = 512
    num_blocks = triton.cdiv(n_elements, block_size)
    grid = (
        min(num_blocks, _IGAMMAC_MAX_GRID),
        triton.cdiv(num_blocks, _IGAMMAC_MAX_GRID),
    )
    _igammac_backward_kernel[grid](
        grad_c,
        a_c,
        x_c,
        out,
        n_elements,
        IS_FP64=x_c.dtype == torch.float64,
        BLOCK_SIZE=block_size,
        num_warps=4,
    )
    return out


class IgammacFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a, x):
        ctx.save_for_backward(a, x)
        return _igammac_forward(a, x)

    @staticmethod
    def backward(ctx, grad_output):
        a, x = ctx.saved_tensors
        return None, igammac_backward(grad_output, a, x)


def igammac(a: torch.Tensor, x: torch.Tensor, *, out: torch.Tensor = None):
    logger.debug("GEMS_ENFLAME_GCU400 IGAMMAC")
    if out is not None:
        return _igammac_forward(a, x, out=out)
    return IgammacFunction.apply(a, x)


def _igammac_forward(a: torch.Tensor, x: torch.Tensor, *, out: torch.Tensor = None):
    if a.device.type != flag_gems.device:
        raise ValueError(
            f"igammac: first input tensor must be on {flag_gems.device} device"
        )
    if x.device.type != flag_gems.device:
        raise ValueError(
            f"igammac: second input tensor must be on {flag_gems.device} device"
        )

    if not a.is_floating_point():
        a = a.to(torch.get_default_dtype())
    if not x.is_floating_point():
        x = x.to(torch.get_default_dtype())
    if a.dtype not in _SUPPORTED_DTYPES or x.dtype not in _SUPPORTED_DTYPES:
        raise RuntimeError(
            f"igammac Triton kernel supports dtypes {_SUPPORTED_DTYPES}, "
            f"but got a.dtype={a.dtype}, x.dtype={x.dtype}"
        )

    if out is None:
        out_dtype = torch.promote_types(a.dtype, x.dtype)
        out = torch.empty_like(a, dtype=out_dtype, device=a.device)
    else:
        if out.device.type != flag_gems.device:
            raise ValueError(
                f"igammac_out: output tensor must be on {flag_gems.device} device"
            )
        if not out.is_floating_point():
            raise TypeError("igammac_out: output tensor must be a floating point type")
        if out.dtype not in _SUPPORTED_DTYPES:
            raise RuntimeError(
                f"igammac_out Triton kernel supports dtypes {_SUPPORTED_DTYPES}, "
                f"but got out.dtype={out.dtype}"
            )
        if a.numel() != x.numel() or a.numel() != out.numel():
            raise ValueError(
                "igammac_out: input and output must have the same number of elements"
            )
    _launch_igammac(out, a, x)
    return out


def igammac_out(a: torch.Tensor, x: torch.Tensor, out: torch.Tensor):
    logger.debug("GEMS_ENFLAME_GCU400 IGAMMAC_OUT")
    return igammac(a, x, out=out)
