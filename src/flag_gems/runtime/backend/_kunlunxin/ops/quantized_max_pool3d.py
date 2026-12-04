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

import logging

import torch
import triton
import triton.language as tl

from flag_gems import runtime
from flag_gems.ops.quantized_max_pool3d import (
    _aten_dtype_name,
    _check_quantized_input,
    _int_view,
    _parse_pool3d_params,
    _quantized_max_pool3d_output_shape,
    _resize_quantized_out,
)
from flag_gems.utils import libentry
from flag_gems.utils.limits import get_dtype_min

logger = logging.getLogger(__name__)

# Quantized integer dtypes natively accepted by ``aten::quantized_max_pool3d``,
# mapped to the dtype of their ``int_repr()``.
_QINT_TO_INT = {
    torch.quint8: torch.uint8,
    torch.qint8: torch.int8,
    torch.qint32: torch.int32,
}
_QMP3D_RAW_COMMON = r"""
#include <xpu/kernel/xtdk.h>
#include <xpu/kernel/xtdk_simd.h>
#include <stdint.h>

template <int IS_SIGNED>
__device__ static __attribute__((always_inline)) inline void bytes_to_fp16(const void* src, half* dst, int n) {
    const int8_t* sp = (const int8_t*)src;
    for (int i = 0; i < n; i += 64) {
        int8x64_t a = vload_lm_int8x64_mz(sp + i);
        float32x16_t f0, f1, f2, f3;
        if (IS_SIGNED) {
            f0 = vfix82float_ll(a);
            f1 = vfix82float_lh(a);
            f2 = vfix82float_hl(a);
            f3 = vfix82float_hh(a);
        } else {
            uint8x64_t ua = (uint8x64_t)a;
            f0 = vufix82float_ll(ua);
            f1 = vufix82float_lh(ua);
            f2 = vufix82float_hl(ua);
            f3 = vufix82float_hh(ua);
        }
        float16x32_t h0 = vfloat2fp16_lh(f0, f1);
        float16x32_t h1 = vfloat2fp16_lh(f2, f3);
        vstore_lm_int16x32(dst + i, *(int16x32_t*)&h0);
        vstore_lm_int16x32(dst + i + 32, *(int16x32_t*)&h1);
    }
}

template <int IS_SIGNED>
__device__ static __attribute__((always_inline)) inline void dreduce_to_fp16(
    const void* s0, const void* s1, const void* s2,
    half* dst, int n, int dc
) {
    const int8_t* p0 = (const int8_t*)s0;
    const int8_t* p1 = (const int8_t*)s1;
    const int8_t* p2 = (const int8_t*)s2;
    for (int i = 0; i < n; i += 64) {
        int8x64_t a = vload_lm_int8x64_mz(p0 + i);
        float32x16_t m0, m1, m2, m3;
        if (IS_SIGNED) {
            m0 = vfix82float_ll(a);
            m1 = vfix82float_lh(a);
            m2 = vfix82float_hl(a);
            m3 = vfix82float_hh(a);
        } else {
            uint8x64_t ua = (uint8x64_t)a;
            m0 = vufix82float_ll(ua);
            m1 = vufix82float_lh(ua);
            m2 = vufix82float_hl(ua);
            m3 = vufix82float_hh(ua);
        }
        if (dc >= 2) {
            int8x64_t b = vload_lm_int8x64_mz(p1 + i);
            if (IS_SIGNED) {
                m0 = vvmax_float32x16(m0, vfix82float_ll(b));
                m1 = vvmax_float32x16(m1, vfix82float_lh(b));
                m2 = vvmax_float32x16(m2, vfix82float_hl(b));
                m3 = vvmax_float32x16(m3, vfix82float_hh(b));
            } else {
                uint8x64_t ub = (uint8x64_t)b;
                m0 = vvmax_float32x16(m0, vufix82float_ll(ub));
                m1 = vvmax_float32x16(m1, vufix82float_lh(ub));
                m2 = vvmax_float32x16(m2, vufix82float_hl(ub));
                m3 = vvmax_float32x16(m3, vufix82float_hh(ub));
            }
        }
        if (dc == 3) {
            int8x64_t c = vload_lm_int8x64_mz(p2 + i);
            if (IS_SIGNED) {
                m0 = vvmax_float32x16(m0, vfix82float_ll(c));
                m1 = vvmax_float32x16(m1, vfix82float_lh(c));
                m2 = vvmax_float32x16(m2, vfix82float_hl(c));
                m3 = vvmax_float32x16(m3, vfix82float_hh(c));
            } else {
                uint8x64_t uc = (uint8x64_t)c;
                m0 = vvmax_float32x16(m0, vufix82float_ll(uc));
                m1 = vvmax_float32x16(m1, vufix82float_lh(uc));
                m2 = vvmax_float32x16(m2, vufix82float_hl(uc));
                m3 = vvmax_float32x16(m3, vufix82float_hh(uc));
            }
        }
        float16x32_t h0 = vfloat2fp16_lh(m0, m1);
        float16x32_t h1 = vfloat2fp16_lh(m2, m3);
        vstore_lm_int16x32(dst + i, *(int16x32_t*)&h0);
        vstore_lm_int16x32(dst + i + 32, *(int16x32_t*)&h1);
    }
}

template <int IS_SIGNED>
__device__ static __attribute__((always_inline)) inline void fp16_pair_to_bytes(
    void* dst, float16x32_t h0, float16x32_t h1
) {
    if (IS_SIGNED) {
        int8x64_t r = {};
        r = vfloat2fix8_ll(r, vfp162float_l(h0));
        r = vfloat2fix8_lh(r, vfp162float_h(h0));
        r = vfloat2fix8_hl(r, vfp162float_l(h1));
        r = vfloat2fix8_hh(r, vfp162float_h(h1));
        vstore_lm_int8x64_mz(dst, r);
    } else {
        uint8x64_t r = {};
        r = vfloat2ufix8_ll(r, vfp162float_l(h0));
        r = vfloat2ufix8_lh(r, vfp162float_h(h0));
        r = vfloat2ufix8_hl(r, vfp162float_l(h1));
        r = vfloat2ufix8_hh(r, vfp162float_h(h1));
        vstore_lm_int8x64_mz(dst, (int8x64_t)r);
    }
}

__device__ static __attribute__((always_inline)) inline float16x32_t gather9_max_fp16(
    const half* base,
    int16x32_t o0, int16x32_t o1, int16x32_t o2,
    int16x32_t o3, int16x32_t o4, int16x32_t o5,
    int16x32_t o6, int16x32_t o7, int16x32_t o8
) {
    float16x32_t m0 = vvmax_float16x32(
        vvmax_float16x32(vgather_lm_float16x32(base, o0), vgather_lm_float16x32(base, o1)),
        vgather_lm_float16x32(base, o2)
    );
    float16x32_t m1 = vvmax_float16x32(
        vvmax_float16x32(vgather_lm_float16x32(base, o3), vgather_lm_float16x32(base, o4)),
        vgather_lm_float16x32(base, o5)
    );
    float16x32_t m2 = vvmax_float16x32(
        vvmax_float16x32(vgather_lm_float16x32(base, o6), vgather_lm_float16x32(base, o7)),
        vgather_lm_float16x32(base, o8)
    );
    return vvmax_float16x32(vvmax_float16x32(m0, m1), m2);
}

__device__ static __attribute__((always_inline)) inline void build_hw3x3_offsets_128(
    int16_t off[9][128], int H, int W, int oh0, int oh1, int OW, int h_lo_all
) {
    int p = 0;
    for (int oh = oh0; oh < oh1; ++oh) {
        int hc = oh * 2;
        int h_lo = hc > 0 ? hc - 1 : 0;
        int h_hi = hc + 1 < H ? hc + 1 : H - 1;
        int r0 = h_lo - h_lo_all;
        int r1 = (hc <= h_hi ? hc : h_hi) - h_lo_all;
        int r2 = h_hi - h_lo_all;
        int b0 = r0 * W;
        int b1 = r1 * W;
        int b2 = r2 * W;
        for (int ow = 0; ow < OW; ++ow) {
            int wc = ow * 2;
            int w_lo = wc > 0 ? wc - 1 : 0;
            int w_hi = wc + 1 < W ? wc + 1 : W - 1;
            int c0 = w_lo;
            int c1 = wc <= w_hi ? wc : w_hi;
            int c2 = w_hi;
            off[0][p] = (int16_t)((b0 + c0) * 2);
            off[1][p] = (int16_t)((b0 + c1) * 2);
            off[2][p] = (int16_t)((b0 + c2) * 2);
            off[3][p] = (int16_t)((b1 + c0) * 2);
            off[4][p] = (int16_t)((b1 + c1) * 2);
            off[5][p] = (int16_t)((b1 + c2) * 2);
            off[6][p] = (int16_t)((b2 + c0) * 2);
            off[7][p] = (int16_t)((b2 + c1) * 2);
            off[8][p] = (int16_t)((b2 + c2) * 2);
            ++p;
        }
    }
    int p_pad = (p + 31) & ~31;
    if (p_pad > 128) p_pad = 128;
    for (; p < p_pad; ++p) {
        for (int k = 0; k < 9; ++k) off[k][p] = 0;
    }
}

__device__ static __attribute__((always_inline)) inline float16x32_t load_fp16x32_unaligned(
    const half* base, int elem_off
) {
    int a = elem_off & ~31;
    int r = elem_off & 31;
    float16x32_t v0 = vload_lm_float16x32(base + a);
    if (r == 0) return v0;
    float16x32_t v1 = vload_lm_float16x32(base + a + 32);
    return vvor_float16x32(
        vsrlp_float16x32(r * 16, v0),
        vsllp_float16x32((32 - r) * 16, v1)
    );
}

template <typename T>
__device__ static __attribute__((always_inline)) inline void copy_bytes_fast(T* dst, const T* src, int cnt) {
    int j = 0;
    if ((((uintptr_t)dst | (uintptr_t)src) & 3u) == 0u) {
        uint32_t* d4 = (uint32_t*)dst;
        const uint32_t* s4 = (const uint32_t*)src;
        int n4 = cnt >> 2;
        for (int k = 0; k < n4; ++k) d4[k] = s4[k];
        j = n4 << 2;
    }
    for (; j < cnt; ++j) dst[j] = src[j];
}
"""

_QMP3D_RAW_TINY7_SRC = r"""
#include <xpu/kernel/xtdk.h>
#include <stdint.h>

// Dedicated 7x7 -> 4x4 separable D->W->H byte kernel (kh=kw=3, sh=sw=2, ph=pw=1, dh=dw=1).
// Stack: 1280B lm_in + 512B lm_out + 28B rw = ~1820 B.
template <typename T>
__device__ static __attribute__((always_inline)) inline void qmp3d_sep_tiny7_impl(
    __global_ptr__ const T* x, __global_ptr__ T* y,
    int NC, int D, int OD, int kd, int sd, int pd
) {
    int gid = cluster_id() * core_num() + core_id();
    int gstride = cluster_num() * core_num();
    int DHW = D * 49;
    int ODHW = OD * 16;

    T lm_in[1280] __attribute__((aligned(64)));
    T lm_out[512] __attribute__((aligned(64)));
    int B = (NC + gstride - 1) / gstride;
    int maxB = 1280 / DHW;
    int maxB_o = 512 / ODHW;
    if (maxB > maxB_o) maxB = maxB_o;
    if (B > maxB) B = maxB;
    if (B < 1) B = 1;
    int nbatches = (NC + B - 1) / B;

    for (int bi = gid; bi < nbatches; bi += gstride) {
        int nc0 = bi * B;
        int cnt = NC - nc0;
        if (cnt > B) cnt = B;
        GM2LM(x + (long long)nc0 * DHW, lm_in, cnt * DHW);
        for (int b = 0; b < cnt; ++b) {
            const T* xv = lm_in + b * DHW;
            for (int od = 0; od < OD; ++od) {
                int d_base = od * sd - pd;
                int d_lo = d_base < 0 ? 0 : d_base;
                if (d_lo >= D) d_lo = D - 1;
                int d_hi = d_base + kd - 1;
                if (d_hi >= D) d_hi = D - 1;
                int dc = d_hi - d_lo + 1;
                const T* p0 = xv + d_lo * 49;
                T rw[7][4];
                if (dc == 1) {
                    for (int h = 0; h < 7; ++h) {
                        const T* r0 = p0 + h * 7;
                        T d0 = r0[0], d1 = r0[1], d2 = r0[2], d3 = r0[3];
                        T d4 = r0[4], d5 = r0[5], d6 = r0[6];
                        rw[h][0] = d0 > d1 ? d0 : d1;
                        T m1 = d1 > d2 ? d1 : d2; rw[h][1] = m1 > d3 ? m1 : d3;
                        T m2 = d3 > d4 ? d3 : d4; rw[h][2] = m2 > d5 ? m2 : d5;
                        rw[h][3] = d5 > d6 ? d5 : d6;
                    }
                } else if (dc == 2) {
                    const T* p1 = p0 + 49;
                    for (int h = 0; h < 7; ++h) {
                        const T* r0 = p0 + h * 7;
                        const T* r1 = p1 + h * 7;
                        T d0 = r0[0] > r1[0] ? r0[0] : r1[0];
                        T d1 = r0[1] > r1[1] ? r0[1] : r1[1];
                        T d2 = r0[2] > r1[2] ? r0[2] : r1[2];
                        T d3 = r0[3] > r1[3] ? r0[3] : r1[3];
                        T d4 = r0[4] > r1[4] ? r0[4] : r1[4];
                        T d5 = r0[5] > r1[5] ? r0[5] : r1[5];
                        T d6 = r0[6] > r1[6] ? r0[6] : r1[6];
                        rw[h][0] = d0 > d1 ? d0 : d1;
                        T m1 = d1 > d2 ? d1 : d2; rw[h][1] = m1 > d3 ? m1 : d3;
                        T m2 = d3 > d4 ? d3 : d4; rw[h][2] = m2 > d5 ? m2 : d5;
                        rw[h][3] = d5 > d6 ? d5 : d6;
                    }
                } else {
                    const T* p1 = p0 + 49;
                    const T* p2 = p1 + 49;
                    for (int h = 0; h < 7; ++h) {
                        const T* r0 = p0 + h * 7;
                        const T* r1 = p1 + h * 7;
                        const T* r2 = p2 + h * 7;
                        T d0 = r0[0] > r1[0] ? r0[0] : r1[0]; if (r2[0] > d0) d0 = r2[0];
                        T d1 = r0[1] > r1[1] ? r0[1] : r1[1]; if (r2[1] > d1) d1 = r2[1];
                        T d2 = r0[2] > r1[2] ? r0[2] : r1[2]; if (r2[2] > d2) d2 = r2[2];
                        T d3 = r0[3] > r1[3] ? r0[3] : r1[3]; if (r2[3] > d3) d3 = r2[3];
                        T d4 = r0[4] > r1[4] ? r0[4] : r1[4]; if (r2[4] > d4) d4 = r2[4];
                        T d5 = r0[5] > r1[5] ? r0[5] : r1[5]; if (r2[5] > d5) d5 = r2[5];
                        T d6 = r0[6] > r1[6] ? r0[6] : r1[6]; if (r2[6] > d6) d6 = r2[6];
                        rw[h][0] = d0 > d1 ? d0 : d1;
                        T m1 = d1 > d2 ? d1 : d2; rw[h][1] = m1 > d3 ? m1 : d3;
                        T m2 = d3 > d4 ? d3 : d4; rw[h][2] = m2 > d5 ? m2 : d5;
                        rw[h][3] = d5 > d6 ? d5 : d6;
                    }
                }
                T* yo = lm_out + b * ODHW + od * 16;
                for (int ow = 0; ow < 4; ++ow) {
                    T a0 = rw[0][ow], a1 = rw[1][ow], a2 = rw[2][ow], a3 = rw[3][ow];
                    T a4 = rw[4][ow], a5 = rw[5][ow], a6 = rw[6][ow];
                    yo[0 + ow] = a0 > a1 ? a0 : a1;
                    T m1 = a1 > a2 ? a1 : a2; yo[4 + ow] = m1 > a3 ? m1 : a3;
                    T m2 = a3 > a4 ? a3 : a4; yo[8 + ow] = m2 > a5 ? m2 : a5;
                    yo[12 + ow] = a5 > a6 ? a5 : a6;
                }
            }
        }
        LM2GM(lm_out, y + (long long)nc0 * ODHW, cnt * ODHW);
    }
}

extern "C" __device__ void qmp3d_sep_tiny7_u8(
    __global_ptr__ const uint8_t* x, __global_ptr__ uint8_t* y,
    int NC, int D, int OD, int kd, int sd, int pd
) { qmp3d_sep_tiny7_impl<uint8_t>(x, y, NC, D, OD, kd, sd, pd); }

extern "C" __device__ void qmp3d_sep_tiny7_i8(
    __global_ptr__ const int8_t* x, __global_ptr__ int8_t* y,
    int NC, int D, int OD, int kd, int sd, int pd
) { qmp3d_sep_tiny7_impl<int8_t>(x, y, NC, D, OD, kd, sd, pd); }
"""

_QMP3D_RAW_VOL_SRC = _QMP3D_RAW_COMMON + r"""
// Whole-volume double-buffered separable D->H->W kernel:
// DHW <= 1024, HW <= 384, W <= 32, OW <= 16, ODHW <= 256.
// Stack: lm_in[2][1024]=2048 + lm_out[2][256]=512 + h_vol[1088]=2176
//      + hbuf[448]=896 + wtmp[128]=256 + even_off[32]=64 = 5952 B.
template <typename T, int IS_SIGNED>
__device__ static __attribute__((always_inline)) inline void qmp3d_sep_vol_impl(
    __global_ptr__ const T* x, __global_ptr__ T* y,
    int NC, int D, int H, int W, int OD, int OH, int OW, int kd, int sd, int pd
) {
    int gid = cluster_id() * core_num() + core_id();
    int gstride = cluster_num() * core_num();
    int HW = H * W;
    int DHW = D * HW;
    int OHW = OH * OW;
    int ODHW = OD * OHW;

    T lm_in[2][1024] __attribute__((aligned(64)));
    T lm_out[2][256] __attribute__((aligned(64)));
    half h_vol[1088] __attribute__((aligned(64)));
    half hbuf[448] __attribute__((aligned(64)));
    half wtmp[128] __attribute__((aligned(64)));
    int16_t even_off_arr[32] __attribute__((aligned(64)));

    for (int i = 0; i < OW; ++i) {
        even_off_arr[i] = (int16_t)(i * 4);
        even_off_arr[OW + i] = (int16_t)((32 + i * 2) * 2);
    }
    for (int i = 2 * OW; i < 32; ++i) even_off_arr[i] = 0;
    mfence_lm();
    int16x32_t even_off = vload_lm_int16x32(even_off_arr);
    const float16x32_t v_ninf = svadd_float16x32((half)(-256.0f), (float16x32_t){});
    unsigned int wmask0 = (W >= 32) ? 0xFFFFFFFFu : ((1u << W) - 1u);

    int B = (NC + gstride - 1) / gstride;
    int maxB = 1024 / DHW;
    int maxB_o = 256 / ODHW;
    if (maxB > maxB_o) maxB = maxB_o;
    if (B > maxB) B = maxB;
    if (B < 1) B = 1;
    int nbatches = (NC + B - 1) / B;
    if (gid >= nbatches) return;

    int cur = 0;
    int bi = gid;
    int nc0 = bi * B;
    int cnt = NC - nc0;
    if (cnt > B) cnt = B;
    GM2LM_ASYNC(x + (long long)nc0 * DHW, lm_in[0], cnt * DHW);
    int has_store = 0;

    while (bi < nbatches) {
        int next_bi = bi + gstride;
        int next_nc0 = next_bi * B;
        int next_cnt = 0;
        mfence_lm_gm();
        has_store = 0;
        if (next_bi < nbatches) {
            next_cnt = NC - next_nc0;
            if (next_cnt > B) next_cnt = B;
            GM2LM_ASYNC(x + (long long)next_nc0 * DHW, lm_in[cur ^ 1], next_cnt * DHW);
        }

        bytes_to_fp16<IS_SIGNED>(lm_in[cur], h_vol, cnt * DHW);
        mfence_lm();

        T* yout_batch = lm_out[cur];
        for (int b = 0; b < cnt; ++b) {
            for (int od = 0; od < OD; ++od) {
                int d_base = od * sd - pd;
                int d_lo = d_base < 0 ? 0 : d_base;
                if (d_lo >= D) d_lo = D - 1;
                int d_hi = d_base + kd - 1;
                if (d_hi >= D) d_hi = D - 1;
                int dc = d_hi - d_lo + 1;
                int p0_off = b * DHW + d_lo * HW;

                for (int off = 0; off < HW; off += 32) {
                    float16x32_t v = load_fp16x32_unaligned(h_vol, p0_off + off);
                    if (dc >= 2) v = vvmax_float16x32(v, load_fp16x32_unaligned(h_vol, p0_off + HW + off));
                    if (dc == 3) v = vvmax_float16x32(v, load_fp16x32_unaligned(h_vol, p0_off + 2 * HW + off));
                    vstore_lm_float16x32(hbuf + off, v);
                }
                mfence_lm();

                T* yo = yout_batch + b * ODHW + od * OHW;
                int prev_r = -1;
                float16x32_t prev_v = v_ninf;
                int out_pos = 0;
                for (int i = 0; i < OH; i += 4) {
                    float16x32_t g[2];
                    for (int pair = 0; pair < 2; ++pair) {
                        int i0 = i + pair * 2;
                        if (i0 >= OH) { g[pair] = g[0]; continue; }
                        for (int k = 0; k < 2; ++k) {
                            int oh = i0 + k;
                            if (oh >= OH) break;
                            int r0 = 2 * oh - 1; if (r0 < 0) r0 = 0; if (r0 >= H) r0 = H - 1;
                            int r2 = 2 * oh + 1; if (r2 >= H) r2 = H - 1;
                            float16x32_t hm = (r0 == prev_r) ? prev_v : load_fp16x32_unaligned(hbuf, r0 * W);
                            if (r0 + 1 <= r2) {
                                float16x32_t vm = load_fp16x32_unaligned(hbuf, (r0 + 1) * W);
                                hm = vvmax_float16x32(hm, vm);
                                if (r0 + 2 <= r2) {
                                    prev_v = load_fp16x32_unaligned(hbuf, (r0 + 2) * W);
                                    prev_r = r0 + 2;
                                    hm = vvmax_float16x32(hm, prev_v);
                                } else {
                                    prev_v = vm; prev_r = r0 + 1;
                                }
                            } else {
                                prev_v = hm; prev_r = r0;
                            }
                            hm = vvmax_float16x32_mh(hm, hm, v_ninf, (int)wmask0);
                            float16x32_t m01 = vvmax_float16x32(hm, vshuffle2_float16x32(hm));
                            float16x32_t left = vsllp_float16x32(16, hm);
                            float16x32_t wm = vvmax_float16x32_mh(m01, left, m01, (int)0xFFFFFFFEu);
                            vstore_lm_float16x32(wtmp + k * 32, wm);
                        }
                        mfence_lm();
                        g[pair] = vgather_lm_float16x32(wtmp, even_off);
                    }
                    int cnt0 = (OH - i >= 2) ? (2 * OW) : OW;
                    int cnt1 = (OH - i >= 4) ? (2 * OW) : ((OH - i == 3) ? OW : 0);
                    T* tmpb = (T*)wtmp;
                    fp16_pair_to_bytes<IS_SIGNED>(tmpb, g[0], g[1]);
                    mfence_lm();
                    copy_bytes_fast(yo + out_pos, tmpb, cnt0);
                    out_pos += cnt0;
                    if (cnt1 > 0) {
                        copy_bytes_fast(yo + out_pos, tmpb + 32, cnt1);
                        out_pos += cnt1;
                    }
                }
            }
        }
        LM2GM_ASYNC(yout_batch, y + (long long)nc0 * ODHW, cnt * ODHW);
        has_store = 1;
        bi = next_bi; nc0 = next_nc0; cnt = next_cnt; cur ^= 1;
    }
    if (has_store) mfence_lm_gm();
}

extern "C" __device__ void qmp3d_sep_vol_u8(
    __global_ptr__ const uint8_t* x, __global_ptr__ uint8_t* y,
    int NC, int D, int H, int W, int OD, int OH, int OW, int kd, int sd, int pd
) { qmp3d_sep_vol_impl<uint8_t, 0>(x, y, NC, D, H, W, OD, OH, OW, kd, sd, pd); }

extern "C" __device__ void qmp3d_sep_vol_i8(
    __global_ptr__ const int8_t* x, __global_ptr__ int8_t* y,
    int NC, int D, int H, int W, int OD, int OH, int OW, int kd, int sd, int pd
) { qmp3d_sep_vol_impl<int8_t, 1>(x, y, NC, D, H, W, OD, OH, OW, kd, sd, pd); }
"""

_QMP3D_RAW_SEP_PLANE_SRC = _QMP3D_RAW_COMMON + r"""
// Separable D->H->W plane kernel for W <= 64, OW <= 32.
// Stack: lm0[896] + lm1[896] + lm_out[2][448] + hbuf[960] (upper aliases lm2)
//      + wtmp[128] + even_off[32] = 4928 B.
template <typename T, int IS_SIGNED>
__device__ static __attribute__((always_inline)) inline void qmp3d_sep_plane_impl(
    __global_ptr__ const T* x, __global_ptr__ T* y,
    int NC, int D, int H, int W, int OD, int OH, int OW, int kd, int sd, int pd
) {
    int gid = cluster_id() * core_num() + core_id();
    int gstride = cluster_num() * core_num();
    long long HW = (long long)H * W;
    long long DHW = (long long)D * HW;
    long long OHW = (long long)OH * OW;
    long long ODHW = (long long)OD * OHW;

    int r_in = (896 / W - 1) / 2;
    int r_out = 448 / OW;
    int R = r_in < r_out ? r_in : r_out;
    if (R < 1) R = 1;
    if (R > OH) R = OH;
    int n_oh_blks = (OH + R - 1) / R;
    long long total = (long long)NC * OD * n_oh_blks;

    T lm0[896] __attribute__((aligned(64)));
    T lm1[896] __attribute__((aligned(64)));
    T lm_out[2][448] __attribute__((aligned(64)));
    // hbuf[960] = 1920 B; lm2 at byte offset 960 (64B aligned, bytes 960..1855).
    // For in_n <= 896, dreduce_to_fp16 writes bytes <= 2*832+127 = 1791 while reading
    // lm2 bytes >= 960+i, so the last iteration reads 1792..1855 with zero overlap.
    half hbuf[960] __attribute__((aligned(64)));
    T* lm2 = (T*)hbuf + 960;
    half wtmp[128] __attribute__((aligned(64)));
    int16_t even_off_arr[32] __attribute__((aligned(64)));

    int wide = (W > 32 || OW > 16) ? 1 : 0;
    if (!wide) {
        for (int i = 0; i < OW; ++i) {
            even_off_arr[i] = (int16_t)(i * 4);
            even_off_arr[OW + i] = (int16_t)((32 + i * 2) * 2);
        }
        for (int i = 2 * OW; i < 32; ++i) even_off_arr[i] = 0;
    } else {
        for (int i = 0; i < 16; ++i) even_off_arr[i] = (int16_t)(i * 4);
        for (int i = 16; i < OW; ++i) even_off_arr[i] = (int16_t)((32 + (i - 16) * 2) * 2);
        for (int i = OW; i < 32; ++i) even_off_arr[i] = 0;
    }
    mfence_lm();
    int16x32_t even_off = vload_lm_int16x32(even_off_arr);
    const float16x32_t v_ninf = svadd_float16x32((half)(-256.0f), (float16x32_t){});
    unsigned int wmask0 = (W >= 32) ? 0xFFFFFFFFu : ((1u << W) - 1u);
    unsigned int wmask1 = (W >= 64) ? 0xFFFFFFFFu : ((W > 32) ? ((1u << (W - 32)) - 1u) : 0u);

    int cur_o = 0;
    int has_store = 0;

    for (long long idx = gid; idx < total; idx += gstride) {
        long long t = idx;
        int oh_b = (int)(t % n_oh_blks); t /= n_oh_blks;
        int od = (int)(t % OD); t /= OD;
        int nc = (int)t;

        int oh0 = oh_b * R;
        int n_oh = OH - oh0;
        if (n_oh > R) n_oh = R;
        int ih_lo = 2 * oh0 - 1; if (ih_lo < 0) ih_lo = 0; if (ih_lo >= H) ih_lo = H - 1;
        int ih_hi = 2 * (oh0 + n_oh - 1) + 1; if (ih_hi >= H) ih_hi = H - 1;
        int n_ih = ih_hi - ih_lo + 1;
        int in_n = n_ih * W;

        int d_base = od * sd - pd;
        int d_lo = d_base < 0 ? 0 : d_base;
        if (d_lo >= D) d_lo = D - 1;
        int d_hi = d_base + kd - 1;
        if (d_hi >= D) d_hi = D - 1;
        int dc = d_hi - d_lo + 1;

        long long base_x = (long long)nc * DHW + (long long)d_lo * HW + (long long)ih_lo * W;
        GM2LM_ASYNC(x + base_x, lm0, in_n);
        if (dc >= 2) GM2LM_ASYNC(x + base_x + HW, lm1, in_n);
        if (dc == 3) GM2LM_ASYNC(x + base_x + 2 * HW, lm2, in_n);
        mfence_lm_gm();
        has_store = 0;

        dreduce_to_fp16<IS_SIGNED>(lm0, lm1, lm2, hbuf, in_n, dc);
        mfence_lm();

        T* yo = lm_out[cur_o];
        if (!wide) {
            int prev_r = -1;
            float16x32_t prev_v = v_ninf;
            int out_pos = 0;
            for (int i = 0; i < n_oh; i += 4) {
                float16x32_t g[2];
                for (int pair = 0; pair < 2; ++pair) {
                    int i0 = i + pair * 2;
                    if (i0 >= n_oh) { g[pair] = g[0]; continue; }
                    for (int k = 0; k < 2; ++k) {
                        int ii = i0 + k;
                        if (ii >= n_oh) break;
                        int oh = oh0 + ii;
                        int r0 = 2 * oh - 1; if (r0 < 0) r0 = 0; if (r0 >= H) r0 = H - 1;
                        int r2 = 2 * oh + 1; if (r2 >= H) r2 = H - 1;
                        int lr0 = r0 - ih_lo;
                        int lr2 = r2 - ih_lo;
                        float16x32_t hm = (lr0 == prev_r) ? prev_v : load_fp16x32_unaligned(hbuf, lr0 * W);
                        if (lr0 + 1 <= lr2) {
                            float16x32_t vm = load_fp16x32_unaligned(hbuf, (lr0 + 1) * W);
                            hm = vvmax_float16x32(hm, vm);
                            if (lr0 + 2 <= lr2) {
                                prev_v = load_fp16x32_unaligned(hbuf, (lr0 + 2) * W);
                                prev_r = lr0 + 2;
                                hm = vvmax_float16x32(hm, prev_v);
                            } else {
                                prev_v = vm; prev_r = lr0 + 1;
                            }
                        } else {
                            prev_v = hm; prev_r = lr0;
                        }
                        hm = vvmax_float16x32_mh(hm, hm, v_ninf, (int)wmask0);
                        float16x32_t m01 = vvmax_float16x32(hm, vshuffle2_float16x32(hm));
                        float16x32_t left = vsllp_float16x32(16, hm);
                        float16x32_t wm = vvmax_float16x32_mh(m01, left, m01, (int)0xFFFFFFFEu);
                        vstore_lm_float16x32(wtmp + k * 32, wm);
                    }
                    mfence_lm();
                    g[pair] = vgather_lm_float16x32(wtmp, even_off);
                }
                int cnt0 = (n_oh - i >= 2) ? (2 * OW) : OW;
                int cnt1 = (n_oh - i >= 4) ? (2 * OW) : ((n_oh - i == 3) ? OW : 0);
                T* tmpb = (T*)wtmp;
                fp16_pair_to_bytes<IS_SIGNED>(tmpb, g[0], g[1]);
                mfence_lm();
                copy_bytes_fast(yo + out_pos, tmpb, cnt0);
                out_pos += cnt0;
                if (cnt1 > 0) {
                    copy_bytes_fast(yo + out_pos, tmpb + 32, cnt1);
                    out_pos += cnt1;
                }
            }
        } else {
            int prev_r = -1;
            float16x32_t prev_lo = v_ninf, prev_hi = v_ninf;
            int out_pos = 0;
            for (int i = 0; i < n_oh; i += 2) {
                float16x32_t g[2];
                for (int pair = 0; pair < 2; ++pair) {
                    int ii = i + pair;
                    if (ii >= n_oh) { g[pair] = g[0]; continue; }
                    int oh = oh0 + ii;
                    int r0 = 2 * oh - 1; if (r0 < 0) r0 = 0; if (r0 >= H) r0 = H - 1;
                    int r2 = 2 * oh + 1; if (r2 >= H) r2 = H - 1;
                    int lr0 = r0 - ih_lo;
                    int lr2 = r2 - ih_lo;
                    float16x32_t hlo, hhi;
                    if (lr0 == prev_r) {
                        hlo = prev_lo; hhi = prev_hi;
                    } else {
                        hlo = load_fp16x32_unaligned(hbuf, lr0 * W);
                        hhi = load_fp16x32_unaligned(hbuf, lr0 * W + 32);
                    }
                    if (lr0 + 1 <= lr2) {
                        float16x32_t mlo = load_fp16x32_unaligned(hbuf, (lr0 + 1) * W);
                        float16x32_t mhi = load_fp16x32_unaligned(hbuf, (lr0 + 1) * W + 32);
                        hlo = vvmax_float16x32(hlo, mlo);
                        hhi = vvmax_float16x32(hhi, mhi);
                        if (lr0 + 2 <= lr2) {
                            prev_lo = load_fp16x32_unaligned(hbuf, (lr0 + 2) * W);
                            prev_hi = load_fp16x32_unaligned(hbuf, (lr0 + 2) * W + 32);
                            prev_r = lr0 + 2;
                            hlo = vvmax_float16x32(hlo, prev_lo);
                            hhi = vvmax_float16x32(hhi, prev_hi);
                        } else {
                            prev_lo = mlo; prev_hi = mhi; prev_r = lr0 + 1;
                        }
                    } else {
                        prev_lo = hlo; prev_hi = hhi; prev_r = lr0;
                    }
                    hhi = vvmax_float16x32_mh(hhi, hhi, v_ninf, (int)wmask1);
                    float16x32_t m01_lo = vvmax_float16x32(hlo, vshuffle2_float16x32(hlo));
                    float16x32_t left_lo = vsllp_float16x32(16, hlo);
                    float16x32_t wm_lo = vvmax_float16x32_mh(m01_lo, left_lo, m01_lo, (int)0xFFFFFFFEu);

                    float16x32_t m01_hi = vvmax_float16x32(hhi, vshuffle2_float16x32(hhi));
                    float16x32_t left_hi = vvor_float16x32(
                        vsllp_float16x32(16, hhi), vsrlp_float16x32(31 * 16, hlo)
                    );
                    float16x32_t wm_hi = vvmax_float16x32(m01_hi, left_hi);

                    vstore_lm_float16x32(wtmp, wm_lo);
                    vstore_lm_float16x32(wtmp + 32, wm_hi);
                    mfence_lm();
                    g[pair] = vgather_lm_float16x32(wtmp, even_off);
                }
                T* tmpb = (T*)wtmp;
                fp16_pair_to_bytes<IS_SIGNED>(tmpb, g[0], g[1]);
                mfence_lm();
                copy_bytes_fast(yo + out_pos, tmpb, OW);
                out_pos += OW;
                if (i + 1 < n_oh) {
                    copy_bytes_fast(yo + out_pos, tmpb + 32, OW);
                    out_pos += OW;
                }
            }
        }
        LM2GM_ASYNC(yo, y + (long long)nc * ODHW + (long long)od * OHW + (long long)oh0 * OW, n_oh * OW);
        has_store = 1;
        cur_o ^= 1;
    }
    if (has_store) mfence_lm_gm();
}

extern "C" __device__ void qmp3d_sep_plane_u8(
    __global_ptr__ const uint8_t* x, __global_ptr__ uint8_t* y,
    int NC, int D, int H, int W, int OD, int OH, int OW, int kd, int sd, int pd
) { qmp3d_sep_plane_impl<uint8_t, 0>(x, y, NC, D, H, W, OD, OH, OW, kd, sd, pd); }

extern "C" __device__ void qmp3d_sep_plane_i8(
    __global_ptr__ const int8_t* x, __global_ptr__ int8_t* y,
    int NC, int D, int H, int W, int OD, int OH, int OW, int kd, int sd, int pd
) { qmp3d_sep_plane_impl<int8_t, 1>(x, y, NC, D, H, W, OD, OH, OW, kd, sd, pd); }
"""

_QMP3D_RAW_PLANE_SRC = _QMP3D_RAW_COMMON + r"""
template <typename T, int IS_SIGNED>
__device__ static __attribute__((always_inline)) inline void qmp3d_k3s2p1_plane_impl(
    __global_ptr__ const T* x,
    __global_ptr__ T* y,
    int NC, int D, int H, int W,
    int OD, int OH, int OW,
    int kd, int sd, int pd
) {
    int tid = core_id();
    int ncores = core_num();
    int cid = cluster_id();
    int nclusters = cluster_num();
    int gid = cid * ncores + tid;
    int gstride = nclusters * ncores;

    int HW = H * W;
    int OHW = OH * OW;

    int r_in = (640 / W - 1) / 2;
    int r_out = 128 / OW;
    int R = r_in < r_out ? r_in : r_out;
    if (R > OH) R = OH;
    if (R < 1) R = 1;
    if ((long long)NC * OD * ((OH + R - 1) / R) < gstride && R > 4) {
        R = 4;
    }
    int n_oh_blks = (OH + R - 1) / R;
    long long n_nc_od = (long long)NC * OD;
    long long total = n_nc_od * n_oh_blks;

    // 640B lm0 + 640B lm1 + 1408B hbuf (upper 640B aliases lm2) + 256B lm_out + 2304B off = 5248B.
    T lm0[640] __attribute__((aligned(64)));
    T lm1[640] __attribute__((aligned(64)));
    half hbuf[704] __attribute__((aligned(64)));
    T* lm2 = (T*)hbuf + 768;
    T lm_out[2][128] __attribute__((aligned(64)));
    int16_t off[9][128] __attribute__((aligned(64)));

    int cached_blk = -1;
    int cur_o = 0;
    int has_store = 0;
    for (long long idx = gid; idx < total; idx += gstride) {
        int blk = (int)(idx / n_nc_od);
        long long t = idx - (long long)blk * n_nc_od;
        int od = (int)(t % OD);
        int nc = (int)(t / OD);

        int oh0 = blk * R;
        int oh1 = oh0 + R;
        if (oh1 > OH) oh1 = OH;
        int h_lo_all = oh0 * 2 > 0 ? oh0 * 2 - 1 : 0;
        if (h_lo_all >= H) h_lo_all = H - 1;
        int h_hi_all = (oh1 - 1) * 2 + 1;
        if (h_hi_all >= H) h_hi_all = H - 1;
        int nrows = h_hi_all - h_lo_all + 1;
        int nbytes = nrows * W;
        int out_cnt = (oh1 - oh0) * OW;

        if (blk != cached_blk) {
            build_hw3x3_offsets_128(off, H, W, oh0, oh1, OW, h_lo_all);
            mfence_lm();
            cached_blk = blk;
        }

        int d_base = od * sd - pd;
        int d_lo = d_base < 0 ? 0 : d_base;
        int d_hi = d_base + kd - 1;
        if (d_hi >= D) d_hi = D - 1;
        int dc = d_hi - d_lo + 1;
        long long base_off = (long long)h_lo_all * W;
        GM2LM_ASYNC(x + ((long long)nc * D + d_lo) * HW + base_off, lm0, nbytes);
        if (dc >= 2) {
            GM2LM_ASYNC(x + ((long long)nc * D + d_lo + 1) * HW + base_off, lm1, nbytes);
        }
        if (dc == 3) {
            GM2LM_ASYNC(x + ((long long)nc * D + d_lo + 2) * HW + base_off, lm2, nbytes);
        }
        mfence_lm_gm();
        has_store = 0;

        dreduce_to_fp16<IS_SIGNED>(lm0, lm1, lm2, hbuf, nbytes, dc);
        mfence_lm();

        T* yo_blk = lm_out[cur_o];
        for (int p = 0; p < out_cnt; p += 64) {
            float16x32_t r0 = gather9_max_fp16(
                hbuf,
                vload_lm_int16x32(off[0] + p),
                vload_lm_int16x32(off[1] + p),
                vload_lm_int16x32(off[2] + p),
                vload_lm_int16x32(off[3] + p),
                vload_lm_int16x32(off[4] + p),
                vload_lm_int16x32(off[5] + p),
                vload_lm_int16x32(off[6] + p),
                vload_lm_int16x32(off[7] + p),
                vload_lm_int16x32(off[8] + p)
            );
            float16x32_t r1 = r0;
            if (p + 32 < out_cnt) {
                int q = p + 32;
                r1 = gather9_max_fp16(
                    hbuf,
                    vload_lm_int16x32(off[0] + q),
                    vload_lm_int16x32(off[1] + q),
                    vload_lm_int16x32(off[2] + q),
                    vload_lm_int16x32(off[3] + q),
                    vload_lm_int16x32(off[4] + q),
                    vload_lm_int16x32(off[5] + q),
                    vload_lm_int16x32(off[6] + q),
                    vload_lm_int16x32(off[7] + q),
                    vload_lm_int16x32(off[8] + q)
                );
            }
            fp16_pair_to_bytes<IS_SIGNED>(yo_blk + p, r0, r1);
        }
        mfence_lm();
        LM2GM_ASYNC(yo_blk, y + ((long long)nc * OD + od) * OHW + (long long)oh0 * OW, out_cnt);
        has_store = 1;
        cur_o ^= 1;
    }
    if (has_store) mfence_lm_gm();
}

extern "C" __device__ void qmp3d_k3s2p1_plane_u8(
    __global_ptr__ const uint8_t* x, __global_ptr__ uint8_t* y,
    int NC, int D, int H, int W, int OD, int OH, int OW,
    int kd, int sd, int pd
) { qmp3d_k3s2p1_plane_impl<uint8_t, 0>(x, y, NC, D, H, W, OD, OH, OW, kd, sd, pd); }

extern "C" __device__ void qmp3d_k3s2p1_plane_i8(
    __global_ptr__ const int8_t* x, __global_ptr__ int8_t* y,
    int NC, int D, int H, int W, int OD, int OH, int OW,
    int kd, int sd, int pd
) { qmp3d_k3s2p1_plane_impl<int8_t, 1>(x, y, NC, D, H, W, OD, OH, OW, kd, sd, pd); }
"""

_QMP3D_RAW_GEN_SRC = r"""
#include <xpu/kernel/xtdk.h>
#include <stdint.h>

template <typename T, int IS_SIGNED>
__device__ static __attribute__((always_inline)) inline void qmp3d_gen_impl(
    __global_ptr__ const T* x,
    __global_ptr__ T* y,
    int NC, int D, int H, int W,
    int OD, int OH, int OW,
    int kd, int kh, int kw,
    int sd, int sh, int sw,
    int pd, int ph, int pw,
    int dd, int dh, int dw
) {
    int tid = core_id();
    int ncores = core_num();
    int cid = cluster_id();
    int nclusters = cluster_num();
    int gid = cid * ncores + tid;
    int gstride = nclusters * ncores;

    long long HW = (long long)H * W;
    long long OHW = (long long)OH * OW;
    const T min_val = IS_SIGNED ? (T)(-128) : (T)0;

    const int OW_T = 128;
    int n_ow = (OW + OW_T - 1) / OW_T;
    long long total = (long long)NC * OD * OH * n_ow;

    T x_row[1024];
    T o_row[OW_T];

    for (long long idx = gid; idx < total; idx += gstride) {
        long long t = idx;
        int ow_b = (int)(t % n_ow); t /= n_ow;
        int oh = (int)(t % OH); t /= OH;
        int od = (int)(t % OD); t /= OD;
        int nc = (int)t;

        int ow0 = ow_b * OW_T;
        int ow_cnt = OW - ow0;
        if (ow_cnt > OW_T) ow_cnt = OW_T;

        for (int j = 0; j < ow_cnt; ++j) o_row[j] = min_val;

        int iw_min = ow0 * sw - pw;
        int iw_max = (ow0 + ow_cnt - 1) * sw - pw + (kw - 1) * dw;
        int c_lo = iw_min < 0 ? 0 : iw_min;
        int c_hi = iw_max >= W ? W - 1 : iw_max;
        int span = c_hi - c_lo + 1;

        for (int id = 0; id < kd; ++id) {
            int d_in = od * sd - pd + id * dd;
            if (d_in < 0 || d_in >= D) continue;
            long long d_base = ((long long)nc * D + d_in) * HW;
            for (int ih = 0; ih < kh; ++ih) {
                int h_in = oh * sh - ph + ih * dh;
                if (h_in < 0 || h_in >= H) continue;
                long long row_base = d_base + (long long)h_in * W;
                if (span > 0 && span <= 1024) {
                    GM2LM(x + row_base + c_lo, x_row, span);
                    for (int j = 0; j < ow_cnt; ++j) {
                        int w_base = (ow0 + j) * sw - pw;
                        T mv = o_row[j];
                        for (int iw = 0; iw < kw; ++iw) {
                            int w_in = w_base + iw * dw;
                            if (w_in >= 0 && w_in < W) {
                                T v = x_row[w_in - c_lo];
                                if (v > mv) mv = v;
                            }
                        }
                        o_row[j] = mv;
                    }
                } else {
                    for (int j = 0; j < ow_cnt; ++j) {
                        int w_base = (ow0 + j) * sw - pw;
                        T mv = o_row[j];
                        for (int iw = 0; iw < kw; ++iw) {
                            int w_in = w_base + iw * dw;
                            if (w_in >= 0 && w_in < W) {
                                T v;
                                GM2LM(x + row_base + w_in, &v, 1);
                                if (v > mv) mv = v;
                            }
                        }
                        o_row[j] = mv;
                    }
                }
            }
        }
        LM2GM(o_row, y + ((long long)nc * OD + od) * OHW + (long long)oh * OW + ow0, ow_cnt);
    }
}

extern "C" __device__ void qmp3d_gen_u8(
    __global_ptr__ const uint8_t* x, __global_ptr__ uint8_t* y,
    int NC, int D, int H, int W, int OD, int OH, int OW,
    int kd, int kh, int kw, int sd, int sh, int sw,
    int pd, int ph, int pw, int dd, int dh, int dw
) { qmp3d_gen_impl<uint8_t, 0>(x, y, NC, D, H, W, OD, OH, OW, kd, kh, kw, sd, sh, sw, pd, ph, pw, dd, dh, dw); }

extern "C" __device__ void qmp3d_gen_i8(
    __global_ptr__ const int8_t* x, __global_ptr__ int8_t* y,
    int NC, int D, int H, int W, int OD, int OH, int OW,
    int kd, int kh, int kw, int sd, int sh, int sw,
    int pd, int ph, int pw, int dd, int dh, int dw
) { qmp3d_gen_impl<int8_t, 1>(x, y, NC, D, H, W, OD, OH, OW, kd, kh, kw, sd, sh, sw, pd, ph, pw, dd, dh, dw); }
"""

_HAS_RAW_QMP3D = False
try:
    import triton.experimental.tle as _tle

    @_tle.raw.dialect("xpu3", source=_QMP3D_RAW_TINY7_SRC, arch=3)
    def qmp3d_sep_tiny7_u8(x, y, NC, D, OD, kd, sd, pd): ...

    @_tle.raw.dialect("xpu3", source=_QMP3D_RAW_TINY7_SRC, arch=3)
    def qmp3d_sep_tiny7_i8(x, y, NC, D, OD, kd, sd, pd): ...

    @_tle.raw.dialect("xpu3", source=_QMP3D_RAW_VOL_SRC, arch=3)
    def qmp3d_sep_vol_u8(x, y, NC, D, H, W, OD, OH, OW, kd, sd, pd): ...

    @_tle.raw.dialect("xpu3", source=_QMP3D_RAW_VOL_SRC, arch=3)
    def qmp3d_sep_vol_i8(x, y, NC, D, H, W, OD, OH, OW, kd, sd, pd): ...

    @_tle.raw.dialect("xpu3", source=_QMP3D_RAW_SEP_PLANE_SRC, arch=3)
    def qmp3d_sep_plane_u8(x, y, NC, D, H, W, OD, OH, OW, kd, sd, pd): ...

    @_tle.raw.dialect("xpu3", source=_QMP3D_RAW_SEP_PLANE_SRC, arch=3)
    def qmp3d_sep_plane_i8(x, y, NC, D, H, W, OD, OH, OW, kd, sd, pd): ...

    @_tle.raw.dialect("xpu3", source=_QMP3D_RAW_PLANE_SRC, arch=3)
    def qmp3d_k3s2p1_plane_u8(x, y, NC, D, H, W, OD, OH, OW, kd, sd, pd): ...

    @_tle.raw.dialect("xpu3", source=_QMP3D_RAW_PLANE_SRC, arch=3)
    def qmp3d_k3s2p1_plane_i8(x, y, NC, D, H, W, OD, OH, OW, kd, sd, pd): ...

    @_tle.raw.dialect("xpu3", source=_QMP3D_RAW_GEN_SRC, arch=3)
    def qmp3d_gen_u8(
        x, y, NC, D, H, W, OD, OH, OW, kd, kh, kw, sd, sh, sw, pd, ph, pw, dd, dh, dw
    ): ...

    @_tle.raw.dialect("xpu3", source=_QMP3D_RAW_GEN_SRC, arch=3)
    def qmp3d_gen_i8(
        x, y, NC, D, H, W, OD, OH, OW, kd, kh, kw, sd, sh, sw, pd, ph, pw, dd, dh, dw
    ): ...

    @triton.jit(do_not_specialize=["NC", "D", "OD", "kd", "sd", "pd"])
    def _qmp3d_raw_sep_tiny7_u8_kernel(x, y, NC, D, OD, kd, sd, pd):
        _tle.raw.call(qmp3d_sep_tiny7_u8, (x, y, NC, D, OD, kd, sd, pd))

    @triton.jit(do_not_specialize=["NC", "D", "OD", "kd", "sd", "pd"])
    def _qmp3d_raw_sep_tiny7_i8_kernel(x, y, NC, D, OD, kd, sd, pd):
        _tle.raw.call(qmp3d_sep_tiny7_i8, (x, y, NC, D, OD, kd, sd, pd))

    @triton.jit(
        do_not_specialize=["NC", "D", "H", "W", "OD", "OH", "OW", "kd", "sd", "pd"]
    )
    def _qmp3d_raw_sep_vol_u8_kernel(x, y, NC, D, H, W, OD, OH, OW, kd, sd, pd):
        _tle.raw.call(qmp3d_sep_vol_u8, (x, y, NC, D, H, W, OD, OH, OW, kd, sd, pd))

    @triton.jit(
        do_not_specialize=["NC", "D", "H", "W", "OD", "OH", "OW", "kd", "sd", "pd"]
    )
    def _qmp3d_raw_sep_vol_i8_kernel(x, y, NC, D, H, W, OD, OH, OW, kd, sd, pd):
        _tle.raw.call(qmp3d_sep_vol_i8, (x, y, NC, D, H, W, OD, OH, OW, kd, sd, pd))

    @triton.jit(
        do_not_specialize=["NC", "D", "H", "W", "OD", "OH", "OW", "kd", "sd", "pd"]
    )
    def _qmp3d_raw_sep_plane_u8_kernel(x, y, NC, D, H, W, OD, OH, OW, kd, sd, pd):
        _tle.raw.call(qmp3d_sep_plane_u8, (x, y, NC, D, H, W, OD, OH, OW, kd, sd, pd))

    @triton.jit(
        do_not_specialize=["NC", "D", "H", "W", "OD", "OH", "OW", "kd", "sd", "pd"]
    )
    def _qmp3d_raw_sep_plane_i8_kernel(x, y, NC, D, H, W, OD, OH, OW, kd, sd, pd):
        _tle.raw.call(qmp3d_sep_plane_i8, (x, y, NC, D, H, W, OD, OH, OW, kd, sd, pd))

    @triton.jit(
        do_not_specialize=["NC", "D", "H", "W", "OD", "OH", "OW", "kd", "sd", "pd"]
    )
    def _qmp3d_raw_k3s2p1_plane_u8_kernel(x, y, NC, D, H, W, OD, OH, OW, kd, sd, pd):
        _tle.raw.call(
            qmp3d_k3s2p1_plane_u8, (x, y, NC, D, H, W, OD, OH, OW, kd, sd, pd)
        )

    @triton.jit(
        do_not_specialize=["NC", "D", "H", "W", "OD", "OH", "OW", "kd", "sd", "pd"]
    )
    def _qmp3d_raw_k3s2p1_plane_i8_kernel(x, y, NC, D, H, W, OD, OH, OW, kd, sd, pd):
        _tle.raw.call(
            qmp3d_k3s2p1_plane_i8, (x, y, NC, D, H, W, OD, OH, OW, kd, sd, pd)
        )

    @triton.jit(
        do_not_specialize=[
            "NC",
            "D",
            "H",
            "W",
            "OD",
            "OH",
            "OW",
            "kd",
            "kh",
            "kw",
            "sd",
            "sh",
            "sw",
            "pd",
            "ph",
            "pw",
            "dd",
            "dh",
            "dw",
        ]
    )
    def _qmp3d_raw_gen_u8_kernel(
        x, y, NC, D, H, W, OD, OH, OW, kd, kh, kw, sd, sh, sw, pd, ph, pw, dd, dh, dw
    ):
        _tle.raw.call(
            qmp3d_gen_u8,
            (
                x,
                y,
                NC,
                D,
                H,
                W,
                OD,
                OH,
                OW,
                kd,
                kh,
                kw,
                sd,
                sh,
                sw,
                pd,
                ph,
                pw,
                dd,
                dh,
                dw,
            ),
        )

    @triton.jit(
        do_not_specialize=[
            "NC",
            "D",
            "H",
            "W",
            "OD",
            "OH",
            "OW",
            "kd",
            "kh",
            "kw",
            "sd",
            "sh",
            "sw",
            "pd",
            "ph",
            "pw",
            "dd",
            "dh",
            "dw",
        ]
    )
    def _qmp3d_raw_gen_i8_kernel(
        x, y, NC, D, H, W, OD, OH, OW, kd, kh, kw, sd, sh, sw, pd, ph, pw, dd, dh, dw
    ):
        _tle.raw.call(
            qmp3d_gen_i8,
            (
                x,
                y,
                NC,
                D,
                H,
                W,
                OD,
                OH,
                OW,
                kd,
                kh,
                kw,
                sd,
                sh,
                sw,
                pd,
                ph,
                pw,
                dd,
                dh,
                dw,
            ),
        )

    _HAS_RAW_QMP3D = True
except Exception:
    _HAS_RAW_QMP3D = False


_FAST_KD, _FAST_KH, _FAST_KW = 3, 3, 3
_FAST_SD, _FAST_SH, _FAST_SW = 2, 2, 2
_FAST_PD, _FAST_PH, _FAST_PW = 1, 1, 1


@triton.jit
def _qmp3d_tap5(a0, a1, a2, a3, a4, w0, w1, m, lmask, BIAS: tl.constexpr):
    """Fold one tap row (word L-1 = w0, word L = w1) into five byte accumulators.

    Bytes are kept biased (MIN = 0): ``m`` is an all-zero/all-one mask for the
    tap validity, ``lmask`` zeroes the left byte for L == 0 (padding).
    """
    w0 = ((w0 ^ BIAS) >> 24) & lmask & m
    w1 = w1 ^ BIAS
    a0 = tl.maximum(a0, w0)
    a1 = tl.maximum(a1, (w1 & 0xFF) & m)
    a2 = tl.maximum(a2, ((w1 >> 8) & 0xFF) & m)
    a3 = tl.maximum(a3, ((w1 >> 16) & 0xFF) & m)
    a4 = tl.maximum(a4, (w1 >> 24) & m)
    return a0, a1, a2, a3, a4


@triton.jit
def _qmp3d_plane_decode(
    d,
    dd,
    e,
    IN_D: tl.constexpr,
    IN_H: tl.constexpr,
    WPR: tl.constexpr,
    PS: tl.constexpr,
):
    """Per-lane decode for lanes ``e`` (word index) of plane ``d`` (scalar)."""
    kd0_ok = dd >= 1
    kd2_ok = (dd + 1) < IN_D
    i = e - d * PS
    h = i // WPR
    L = i - h * WPR
    KH2_ALWAYS: tl.constexpr = (IN_H % 2) == 0
    KD2_ALWAYS: tl.constexpr = (IN_D % 2) == 0
    mkh0 = 0 - (h >= 1).to(tl.uint32)
    mkh2 = (0 - ((h + 1) < IN_H).to(tl.uint32)) if not KH2_ALWAYS else 0xFFFFFFFF
    mkd0 = 0 - kd0_ok.to(tl.uint32)
    mkd2 = (0 - kd2_ok.to(tl.uint32)) if not KD2_ALWAYS else 0xFFFFFFFF
    lmask = 0 - (L >= 1).to(tl.uint32)
    return mkd0, mkd2, mkh0, mkh2, lmask


@triton.jit
def _qmp3d_finish_store(a0, a1, a2, a3, a4, s, e, store_mask, BIAS: tl.constexpr):
    A = tl.maximum(tl.maximum(a0, a1), a2) ^ (BIAS >> 24)
    B = tl.maximum(tl.maximum(a2, a3), a4) ^ (BIAS >> 24)
    tl.store(s + e, ((A & 0xFF) | ((B & 0xFF) << 8)).to(tl.uint16), mask=store_mask)


@triton.jit
def _qmp3d_main_kernel(
    in_ptr,
    scratch_ptr,
    IN_D: tl.constexpr,
    OUT_D: tl.constexpr,
    IN_H: tl.constexpr,
    WPR: tl.constexpr,
    PS: tl.constexpr,
    E: tl.constexpr,
    SIGNED: tl.constexpr,
):
    """One program per even plane (pid -> (nc, od) -> plane nc*IN_D + 2*od).

    pid 0 serves volume 0 / plane 0 rows >= 1 (the kd=-1 loads are redirected
    to plane 0; that tap is invalid there). All loads are in-bounds by
    construction: the host only enumerates planes whose whole tile stays
    inside the tensor.
    """
    pid = tl.program_id(0)
    p = in_ptr.to(tl.pointer_type(tl.uint32))
    s = scratch_ptr.to(tl.pointer_type(tl.uint16))
    BIAS: tl.constexpr = 0x80808080 if SIGNED else 0

    nc = pid // OUT_D
    od = pid - nc * OUT_D
    dd = 2 * od
    d = nc * IN_D + dd
    plane0 = pid == 0
    lane_base = tl.where(plane0, WPR + 1, d * PS)
    sh_m1 = tl.where(plane0, PS, 0)

    e = lane_base + tl.arange(0, E)
    mkd0, mkd2, mkh0, mkh2, lmask = _qmp3d_plane_decode(d, dd, e, IN_D, IN_H, WPR, PS)

    a0 = tl.zeros((E,), dtype=tl.uint32)
    a1 = tl.zeros((E,), dtype=tl.uint32)
    a2 = tl.zeros((E,), dtype=tl.uint32)
    a3 = tl.zeros((E,), dtype=tl.uint32)
    a4 = tl.zeros((E,), dtype=tl.uint32)
    pm1 = p + sh_m1

    v00 = tl.load(pm1 + e - PS - WPR - 1)
    v01 = tl.load(pm1 + e - PS - WPR)
    v10 = tl.load(pm1 + e - PS - 1)
    v11 = tl.load(pm1 + e - PS)
    v20 = tl.load(pm1 + e - PS + WPR - 1)
    v21 = tl.load(pm1 + e - PS + WPR)
    v30 = tl.load(p + e - WPR - 1)
    v31 = tl.load(p + e - WPR)
    v40 = tl.load(p + e - 1)
    v41 = tl.load(p + e)
    v50 = tl.load(p + e + WPR - 1)
    v51 = tl.load(p + e + WPR)
    v60 = tl.load(p + e + PS - WPR - 1)
    v61 = tl.load(p + e + PS - WPR)
    v70 = tl.load(p + e + PS - 1)
    v71 = tl.load(p + e + PS)
    v80 = tl.load(p + e + PS + WPR - 1)
    v81 = tl.load(p + e + PS + WPR)

    a0, a1, a2, a3, a4 = _qmp3d_tap5(
        a0, a1, a2, a3, a4, v00, v01, mkd0 & mkh0, lmask, BIAS
    )
    a0, a1, a2, a3, a4 = _qmp3d_tap5(a0, a1, a2, a3, a4, v10, v11, mkd0, lmask, BIAS)
    a0, a1, a2, a3, a4 = _qmp3d_tap5(
        a0, a1, a2, a3, a4, v20, v21, mkd0 & mkh2, lmask, BIAS
    )
    a0, a1, a2, a3, a4 = _qmp3d_tap5(a0, a1, a2, a3, a4, v30, v31, mkh0, lmask, BIAS)
    a0, a1, a2, a3, a4 = _qmp3d_tap5(
        a0, a1, a2, a3, a4, v40, v41, 0xFFFFFFFF, lmask, BIAS
    )
    a0, a1, a2, a3, a4 = _qmp3d_tap5(a0, a1, a2, a3, a4, v50, v51, mkh2, lmask, BIAS)
    a0, a1, a2, a3, a4 = _qmp3d_tap5(
        a0, a1, a2, a3, a4, v60, v61, mkd2 & mkh0, lmask, BIAS
    )
    a0, a1, a2, a3, a4 = _qmp3d_tap5(a0, a1, a2, a3, a4, v70, v71, mkd2, lmask, BIAS)
    a0, a1, a2, a3, a4 = _qmp3d_tap5(
        a0, a1, a2, a3, a4, v80, v81, mkd2 & mkh2, lmask, BIAS
    )
    _qmp3d_finish_store(a0, a1, a2, a3, a4, s, e, e < (d + 1) * PS, BIAS)


@triton.jit
def _qmp3d_tail_kernel(
    in_ptr,
    scratch_ptr,
    n_full,
    p_full0,
    total_words,
    IN_D: tl.constexpr,
    OUT_D: tl.constexpr,
    IN_H: tl.constexpr,
    WPR: tl.constexpr,
    PS: tl.constexpr,
    E: tl.constexpr,
    SIGNED: tl.constexpr,
):
    """Tensor-edge programs (masked loads, bound = total_words).

    pids < n_full: the remaining even planes whose tile overruns the tensor.
    Then (j = pid - n_full):
      j=0  the 64 words before the last row of the second-to-last plane
      j=1  the last row of the second-to-last plane (kd=+1,kh=+1 redirected)
      j=2  the last plane (kd=+1 redirected: beyond the tensor, invalid)
      j=3  its last row (also kh=+1 redirected)
      j=4  output row 0 of volume 0 / plane 0 (kd=-1, kh=-1 redirected) plus
           the scalar pair (oh=0, L=0).
    Redirected taps are always invalid for the lanes served, so their values
    are discarded by the validity masks.
    """
    pid = tl.program_id(0)
    p = in_ptr.to(tl.pointer_type(tl.uint32))
    s = scratch_ptr.to(tl.pointer_type(tl.uint16))
    BIAS: tl.constexpr = 0x80808080 if SIGNED else 0

    is_full = pid < n_full
    j = pid - n_full
    pf = p_full0 + pid
    ncf = pf // OUT_D
    odf = pf - ncf * OUT_D
    d_full = ncf * IN_D + 2 * odf
    lane_base = tl.where(
        is_full,
        d_full * PS,
        tl.where(
            j == 0,
            total_words - PS - WPR - 64,
            tl.where(
                j == 1,
                total_words - PS - WPR,
                tl.where(
                    j == 2, total_words - PS, tl.where(j == 3, total_words - WPR, 1)
                ),
            ),
        ),
    )
    d = lane_base // PS
    region_end = tl.where(j == 4, WPR, (d + 1) * PS)
    sh_m1 = tl.where(j == 4, PS, 0)
    sh_hm1 = tl.where(j == 4, WPR, 0)
    sh_p1 = tl.where((j == 2) | (j == 3), -PS, 0)
    sh_h2 = tl.where(j == 3, -WPR, 0)
    sh_p1h2 = tl.where(j == 1, -(PS + WPR), sh_p1 + sh_h2)
    nc = d // IN_D
    dd = d - nc * IN_D

    e = lane_base + tl.arange(0, E)
    mkd0, mkd2, mkh0, mkh2, lmask = _qmp3d_plane_decode(d, dd, e, IN_D, IN_H, WPR, PS)
    m = e < total_words

    a0 = tl.zeros((E,), dtype=tl.uint32)
    a1 = tl.zeros((E,), dtype=tl.uint32)
    a2 = tl.zeros((E,), dtype=tl.uint32)
    a3 = tl.zeros((E,), dtype=tl.uint32)
    a4 = tl.zeros((E,), dtype=tl.uint32)
    pa = p + sh_m1 + sh_hm1
    pb = p + sh_m1
    pc = p + sh_m1 + sh_h2
    pd = p + sh_hm1
    pe = p + sh_h2
    pf_ = p + sh_p1 + sh_hm1
    pg = p + sh_p1
    ph = p + sh_p1h2

    v00 = tl.load(pa + e - PS - WPR - 1, mask=m, other=0)
    v01 = tl.load(pa + e - PS - WPR, mask=m, other=0)
    v10 = tl.load(pb + e - PS - 1, mask=m, other=0)
    v11 = tl.load(pb + e - PS, mask=m, other=0)
    v20 = tl.load(pc + e - PS + WPR - 1, mask=m, other=0)
    v21 = tl.load(pc + e - PS + WPR, mask=m, other=0)
    v30 = tl.load(pd + e - WPR - 1, mask=m, other=0)
    v31 = tl.load(pd + e - WPR, mask=m, other=0)
    v40 = tl.load(p + e - 1, mask=m, other=0)
    v41 = tl.load(p + e, mask=m, other=0)
    v50 = tl.load(pe + e + WPR - 1, mask=m, other=0)
    v51 = tl.load(pe + e + WPR, mask=m, other=0)
    v60 = tl.load(pf_ + e + PS - WPR - 1, mask=m, other=0)
    v61 = tl.load(pf_ + e + PS - WPR, mask=m, other=0)
    v70 = tl.load(pg + e + PS - 1, mask=m, other=0)
    v71 = tl.load(pg + e + PS, mask=m, other=0)
    v80 = tl.load(ph + e + PS + WPR - 1, mask=m, other=0)
    v81 = tl.load(ph + e + PS + WPR, mask=m, other=0)

    a0, a1, a2, a3, a4 = _qmp3d_tap5(
        a0, a1, a2, a3, a4, v00, v01, mkd0 & mkh0, lmask, BIAS
    )
    a0, a1, a2, a3, a4 = _qmp3d_tap5(a0, a1, a2, a3, a4, v10, v11, mkd0, lmask, BIAS)
    a0, a1, a2, a3, a4 = _qmp3d_tap5(
        a0, a1, a2, a3, a4, v20, v21, mkd0 & mkh2, lmask, BIAS
    )
    a0, a1, a2, a3, a4 = _qmp3d_tap5(a0, a1, a2, a3, a4, v30, v31, mkh0, lmask, BIAS)
    a0, a1, a2, a3, a4 = _qmp3d_tap5(
        a0, a1, a2, a3, a4, v40, v41, 0xFFFFFFFF, lmask, BIAS
    )
    a0, a1, a2, a3, a4 = _qmp3d_tap5(a0, a1, a2, a3, a4, v50, v51, mkh2, lmask, BIAS)
    a0, a1, a2, a3, a4 = _qmp3d_tap5(
        a0, a1, a2, a3, a4, v60, v61, mkd2 & mkh0, lmask, BIAS
    )
    a0, a1, a2, a3, a4 = _qmp3d_tap5(a0, a1, a2, a3, a4, v70, v71, mkd2, lmask, BIAS)
    a0, a1, a2, a3, a4 = _qmp3d_tap5(
        a0, a1, a2, a3, a4, v80, v81, mkd2 & mkh2, lmask, BIAS
    )
    _qmp3d_finish_store(a0, a1, a2, a3, a4, s, e, e < region_end, BIAS)

    if j == 4:
        # pair (oh=0, L=0): words 0, WPR, PS, PS+WPR (the left byte is padding)
        c0 = tl.load(p + 0) ^ BIAS
        c1 = tl.load(p + WPR) ^ BIAS
        c2 = tl.load(p + PS) ^ BIAS
        c3 = tl.load(p + PS + WPR) ^ BIAS
        H_GT1: tl.constexpr = IN_H > 1
        D_GT1: tl.constexpr = IN_D > 1
        sa = tl.maximum(c0 & 0xFF, (c0 >> 8) & 0xFF)
        sb = tl.maximum(tl.maximum((c0 >> 8) & 0xFF, (c0 >> 16) & 0xFF), c0 >> 24)
        if H_GT1:
            sa = tl.maximum(sa, tl.maximum(c1 & 0xFF, (c1 >> 8) & 0xFF))
            sb = tl.maximum(
                sb,
                tl.maximum(tl.maximum((c1 >> 8) & 0xFF, (c1 >> 16) & 0xFF), c1 >> 24),
            )
        if D_GT1:
            sa = tl.maximum(sa, tl.maximum(c2 & 0xFF, (c2 >> 8) & 0xFF))
            sb = tl.maximum(
                sb,
                tl.maximum(tl.maximum((c2 >> 8) & 0xFF, (c2 >> 16) & 0xFF), c2 >> 24),
            )
            if H_GT1:
                sa = tl.maximum(sa, tl.maximum(c3 & 0xFF, (c3 >> 8) & 0xFF))
                sb = tl.maximum(
                    sb,
                    tl.maximum(
                        tl.maximum((c3 >> 8) & 0xFF, (c3 >> 16) & 0xFF), c3 >> 24
                    ),
                )
        sa = (sa ^ (BIAS >> 24)) & 0xFF
        sb = (sb ^ (BIAS >> 24)) & 0xFF
        tl.store(s, (sa | (sb << 8)).to(tl.uint16))


@triton.jit
def _qmp3d_gather_kernel(
    scratch_ptr,
    out_ptr,
    num_pairs,
    IN_D: tl.constexpr,
    OUT_D: tl.constexpr,
    OUT_H: tl.constexpr,
    WPR: tl.constexpr,
    PS: tl.constexpr,
    E: tl.constexpr,
):
    """out16[k] = scratch16[word of pair k] for every output pair k."""
    pid = tl.program_id(0)
    k = pid * E + tl.arange(0, E)
    m = k < num_pairs
    PER_NC: tl.constexpr = OUT_D * OUT_H * WPR
    PER_OD: tl.constexpr = OUT_H * WPR
    nc = k // PER_NC
    k1 = k - nc * PER_NC
    od = k1 // PER_OD
    k2 = k1 - od * PER_OD
    oh = k2 // WPR
    L = k2 - oh * WPR
    e = nc * IN_D * PS + 2 * od * PS + 2 * oh * WPR + L
    v = tl.load(scratch_ptr.to(tl.pointer_type(tl.uint16)) + e, mask=m, other=0)
    tl.store(out_ptr.to(tl.pointer_type(tl.uint16)) + k, v, mask=m)


def _next_pow2(n):
    p = 1
    while p < n:
        p *= 2
    return p


def _fast_pool_plan(shape, params, out_shape):
    """Return the fast-path launch plan, or None if the fast path does not apply.

    Capability gate (never keyed on test names): k=3, s=2, p=1, dilation 1,
    floor-mode output sizes, contiguous NCDHW input/output, in_w % 4 == 0,
    and a plane large enough that the edge programs' fixed 64-word margins
    are valid.
    """
    kd, kh, kw, sd, sh, sw, pd, ph, pw, dd, dh, dw = params
    if (kd, kh, kw, sd, sh, sw, pd, ph, pw, dd, dh, dw) != (
        _FAST_KD,
        _FAST_KH,
        _FAST_KW,
        _FAST_SD,
        _FAST_SH,
        _FAST_SW,
        _FAST_PD,
        _FAST_PH,
        _FAST_PW,
        1,
        1,
        1,
    ):
        return None
    in_n, in_c, in_d, in_h, in_w = shape
    _, _, out_d, out_h, out_w = out_shape
    if (out_d, out_h, out_w) != (
        (in_d - 1) // 2 + 1,
        (in_h - 1) // 2 + 1,
        (in_w - 1) // 2 + 1,
    ):
        return None  # ceil_mode
    if in_w % 4 != 0:
        return None
    wpr = in_w // 4
    ps = in_h * wpr
    e = _next_pow2(ps)
    d_total = in_n * in_c * in_d
    total = d_total * ps
    if wpr < 2 or ps < wpr + 64 or d_total < 3 or e + ps + wpr > total:
        return None
    # Even planes are enumerated as p = nc * out_d + od -> plane nc * in_d + 2 * od
    # (monotonic in p). The main kernel takes the prefix whose whole tile stays inside
    # (plane <= d_max); the tail kernel takes the rest, except the global last plane,
    # which its edge programs (j = 2, 3) cover entirely.
    d_max = (total - e - ps - wpr) // ps
    n_cov = 0
    for nc in range(in_n * in_c):
        d0 = nc * in_d
        if d0 > d_max:
            break
        n_cov += min(max((d_max - d0) // 2 + 1, 0), out_d)
    n_planes = in_n * in_c * out_d
    return dict(
        wpr=wpr,
        ps=ps,
        e=e,
        total=total,
        n_m=n_cov - 1,
        n_full=n_planes - n_cov - (in_d % 2),
        p_full0=n_cov,
    )


def _launch_quantized_max_pool3d_fast(input, out_int, plan):
    """Run the three fast-path kernels (main, tail, gather)."""
    in_n, in_c, in_d, in_h, _ = input.shape
    _, _, out_d, out_h, _ = out_int.shape
    wpr, ps, e, total = plan["wpr"], plan["ps"], plan["e"], plan["total"]
    int_repr = _int_view(input)
    scratch = torch.empty(total + 64, dtype=torch.int16, device=input.device)
    signed = input.dtype == torch.qint8

    _qmp3d_main_kernel[(plan["n_m"] + 1,)](
        int_repr, scratch, in_d, out_d, in_h, wpr, ps, e, signed
    )
    _qmp3d_tail_kernel[(plan["n_full"] + 5,)](
        int_repr,
        scratch,
        plan["n_full"],
        plan["p_full0"],
        total,
        in_d,
        out_d,
        in_h,
        wpr,
        ps,
        e,
        signed,
    )
    num_pairs = in_n * in_c * out_d * out_h * wpr
    ec = 4096
    _qmp3d_gather_kernel[(triton.cdiv(num_pairs, ec),)](
        scratch, out_int, num_pairs, in_d, out_d, out_h, wpr, ps, ec
    )


def _fast_path_applies(input, params, out_shape, out_int):
    """Capability check for the word-load fast path (layout + parameters)."""
    if input.dtype not in (torch.quint8, torch.qint8):
        return None
    _, in_c, in_d, in_h, in_w = input.shape
    if tuple(input.stride()) != (
        in_c * in_d * in_h * in_w,
        in_d * in_h * in_w,
        in_h * in_w,
        in_w,
        1,
    ):
        return None
    if input.storage_offset() % 4 != 0:
        return None  # word loads need a 4-byte aligned base
    if not out_int.is_contiguous() or out_int.storage_offset() % 2 != 0:
        return None  # uint16 stores
    return _fast_pool_plan(input.shape, params, out_shape)


@libentry()
@triton.autotune(
    configs=runtime.get_tuned_config("quantized_max_pool3d"),
    key=[
        "out_d",
        "out_h",
        "out_w",
        "kernel_d",
        "kernel_h",
        "kernel_w",
        "stride_d",
        "stride_h",
        "stride_w",
    ],
)
@triton.jit
def quantized_max_pool3d_forward_kernel(
    input_ptr,
    output_ptr,
    # Input tensor strides
    in_stride_n,
    in_stride_c,
    in_stride_d,
    in_stride_h,
    in_stride_w,
    # Output tensor strides
    out_stride_n,
    out_stride_c,
    out_stride_d,
    out_stride_h,
    out_stride_w,
    # Input/Output shapes
    in_c,
    in_d,
    in_h,
    in_w,
    out_d,
    out_h,
    out_w,
    # Pooling parameters
    kernel_d: tl.constexpr,
    kernel_h: tl.constexpr,
    kernel_w: tl.constexpr,
    stride_d: tl.constexpr,
    stride_h: tl.constexpr,
    stride_w: tl.constexpr,
    padding_d: tl.constexpr,
    padding_h: tl.constexpr,
    padding_w: tl.constexpr,
    dilation_d: tl.constexpr,
    dilation_h: tl.constexpr,
    dilation_w: tl.constexpr,
    # Meta-parameters for tiling
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    """Forward kernel for quantized 3-D max pooling (XPU-safe variant).

    Same tiling as the general kernel, but no ``tl.load(..., other=)``:
    out-of-bounds indices are clamped to a valid address and the value mask is
    applied with ``tl.where`` after the (unconditional) load. Masked stores
    for the tile tail are kept.
    """
    pid_nc = tl.program_id(0)
    pid_dhw = tl.program_id(1)

    num_h_blocks = tl.cdiv(out_h, BLOCK_H)
    num_w_blocks = tl.cdiv(out_w, BLOCK_W)

    d_block_idx = pid_dhw // (num_h_blocks * num_w_blocks)
    hw_remainder = pid_dhw % (num_h_blocks * num_w_blocks)
    h_block_idx = hw_remainder // num_w_blocks
    w_block_idx = hw_remainder % num_w_blocks

    n_idx = pid_nc // in_c
    c_idx = pid_nc % in_c

    d_out = d_block_idx

    h_out_offsets = h_block_idx * BLOCK_H + tl.arange(0, BLOCK_H)
    w_out_offsets = w_block_idx * BLOCK_W + tl.arange(0, BLOCK_W)

    dtype = input_ptr.type.element_ty
    min_val = get_dtype_min(dtype)
    max_val_acc = tl.full((BLOCK_H, BLOCK_W), min_val, dtype=dtype)

    input_base_ptr = input_ptr + n_idx * in_stride_n + c_idx * in_stride_c

    for kd in tl.static_range(0, kernel_d):
        d_in = d_out * stride_d - padding_d + kd * dilation_d
        d_ok = (d_in >= 0) & (d_in < in_d)
        d_safe = tl.where(d_ok, d_in, 0)
        for kh in tl.static_range(0, kernel_h):
            h_in = h_out_offsets[:, None] * stride_h - padding_h + kh * dilation_h
            h_ok = (h_in >= 0) & (h_in < in_h)
            h_safe = tl.where(h_ok, h_in, 0)
            for kw in tl.static_range(0, kernel_w):
                w_in = w_out_offsets[None, :] * stride_w - padding_w + kw * dilation_w
                w_ok = (w_in >= 0) & (w_in < in_w)
                w_safe = tl.where(w_ok, w_in, 0)
                valid = d_ok & h_ok & w_ok
                input_offset = (
                    d_safe * in_stride_d + h_safe * in_stride_h + w_safe * in_stride_w
                )
                current_val = tl.load(input_base_ptr + input_offset)
                max_val_acc = tl.maximum(
                    max_val_acc, tl.where(valid, current_val, min_val)
                )

    out_base_ptr = (
        output_ptr + n_idx * out_stride_n + c_idx * out_stride_c + d_out * out_stride_d
    )
    output_block_ptr = (
        out_base_ptr
        + h_out_offsets[:, None] * out_stride_h
        + w_out_offsets[None, :] * out_stride_w
    )

    out_mask = (h_out_offsets[:, None] < out_h) & (w_out_offsets[None, :] < out_w)
    tl.store(output_block_ptr, max_val_acc, mask=out_mask)


def _launch_quantized_max_pool3d(input, params, out_shape, out_int):
    """Run the pooling kernel over ``input``'s integer representation."""
    kd, kh, kw, sd, sh, sw, pd, ph, pw, dd, dh, dw = params
    in_n, in_c, in_d, in_h, in_w = input.shape
    _, _, out_d, out_h, out_w = out_shape

    int_repr = _int_view(input)
    if (
        _HAS_RAW_QMP3D
        and input.dtype in (torch.quint8, torch.qint8)
        and int_repr.is_contiguous()
        and out_int.is_contiguous()
    ):
        nc = in_n * in_c
        is_signed = input.dtype == torch.qint8
        if (
            kd <= 3
            and pd <= 1
            and (kh, kw) == (3, 3)
            and (sh, sw) == (2, 2)
            and (ph, pw) == (1, 1)
            and (dd, dh, dw) == (1, 1, 1)
            and in_w <= 192
            and out_w <= 128
        ):
            hw = in_h * in_w
            dhw = in_d * hw
            ohw = out_h * out_w
            odhw = out_d * ohw
            if (
                in_h == 7
                and in_w == 7
                and out_h == 4
                and out_w == 4
                and dhw <= 1280
                and odhw <= 512
            ):
                k = (
                    _qmp3d_raw_sep_tiny7_i8_kernel
                    if is_signed
                    else _qmp3d_raw_sep_tiny7_u8_kernel
                )
                k[(12,)](int_repr, out_int, nc, in_d, out_d, kd, sd, pd)
                return out_int
            if dhw <= 1024 and hw <= 384 and in_w <= 32 and out_w <= 16 and odhw <= 256:
                k = (
                    _qmp3d_raw_sep_vol_i8_kernel
                    if is_signed
                    else _qmp3d_raw_sep_vol_u8_kernel
                )
            elif in_w <= 64 and out_w <= 32:
                k = (
                    _qmp3d_raw_sep_plane_i8_kernel
                    if is_signed
                    else _qmp3d_raw_sep_plane_u8_kernel
                )
            else:
                k = (
                    _qmp3d_raw_k3s2p1_plane_i8_kernel
                    if is_signed
                    else _qmp3d_raw_k3s2p1_plane_u8_kernel
                )
            k[(12,)](
                int_repr, out_int, nc, in_d, in_h, in_w, out_d, out_h, out_w, kd, sd, pd
            )
            return out_int
        k = _qmp3d_raw_gen_i8_kernel if is_signed else _qmp3d_raw_gen_u8_kernel
        k[(12,)](
            int_repr,
            out_int,
            nc,
            in_d,
            in_h,
            in_w,
            out_d,
            out_h,
            out_w,
            kd,
            kh,
            kw,
            sd,
            sh,
            sw,
            pd,
            ph,
            pw,
            dd,
            dh,
            dw,
        )
        return out_int

    plan = _fast_path_applies(input, params, out_shape, out_int)
    if plan is not None:
        _launch_quantized_max_pool3d_fast(input, out_int, plan)
        return out_int

    grid = lambda meta: (
        in_n * in_c,
        out_d
        * triton.cdiv(out_h, meta["BLOCK_H"])
        * triton.cdiv(out_w, meta["BLOCK_W"]),
    )

    quantized_max_pool3d_forward_kernel[grid](
        int_repr,
        out_int,
        *int_repr.stride(),
        *out_int.stride(),
        in_c,
        in_d,
        in_h,
        in_w,
        out_d,
        out_h,
        out_w,
        kd,
        kh,
        kw,
        sd,
        sh,
        sw,
        pd,
        ph,
        pw,
        dd,
        dh,
        dw,
    )
    return out_int


def _alloc_quantized(out_shape, input, memory_format):
    """Allocate a per-tensor quantized output with the input's qparams."""
    return torch._empty_affine_quantized(
        tuple(out_shape),
        scale=float(input.q_scale()),
        zero_point=int(input.q_zero_point()),
        dtype=input.dtype,
        device=input.device,
        memory_format=memory_format,
    )


def _output_memory_format(input):
    """Match ATen: channels-last in, channels-last out; else contiguous."""
    if input.is_contiguous(memory_format=torch.channels_last_3d) and not (
        input.is_contiguous()
    ):
        return torch.channels_last_3d
    return torch.contiguous_format


def quantized_max_pool3d(
    input: torch.Tensor,
    kernel_size,
    stride=(),
    padding=0,
    dilation=1,
    ceil_mode=False,
):
    """Apply 3-D max pooling to a per-tensor quantized tensor (XPU-safe)."""
    logger.debug("GEMS_KUNLUNXIN QUANTIZED_MAX_POOL3D")

    params = _parse_pool3d_params(kernel_size, stride, padding, dilation)
    _check_quantized_input(input)
    out_shape = _quantized_max_pool3d_output_shape(input, params, ceil_mode)

    out = _alloc_quantized(out_shape, input, _output_memory_format(input))

    if out.numel() != 0:
        _launch_quantized_max_pool3d(input, params, out_shape, _int_view(out))

    return out


def quantized_max_pool3d_out(
    input: torch.Tensor,
    kernel_size,
    stride=(),
    padding=0,
    dilation=1,
    ceil_mode=False,
    *,
    out: torch.Tensor,
):
    """``out`` variant of :func:`quantized_max_pool3d` (XPU-safe).

    Follows the same validation order as the autogenerated
    ``quantized_max_pool3d.out`` kernel. XDNN's quantized ``copy_`` neither
    adopts the source's scale/zero_point (ATen does) nor supports as-strided
    destinations, so:

    * when ``out`` already carries the input's quantization parameters, the
      pooled values are written straight through ``out``'s integer view --
      this keeps the alias contract (``res is out``) and preserves a strided
      destination's strides;
    * otherwise a freshly allocated result with the input's parameters is
      returned, mirroring what ATen leaves behind (``res is out`` does not
      hold in that case, but ``out`` is never partially overwritten).
    """
    logger.debug("GEMS_KUNLUNXIN QUANTIZED_MAX_POOL3D_OUT")

    params = _parse_pool3d_params(kernel_size, stride, padding, dilation)
    _check_quantized_input(input)
    out_shape = _quantized_max_pool3d_output_shape(input, params, ceil_mode)

    # ATen's generated ``resize_out`` checks dtype before device.
    if out.dtype != input.dtype:
        raise RuntimeError(
            f"Expected out tensor to have dtype {_aten_dtype_name(input.dtype)}, "
            f"but got {_aten_dtype_name(out.dtype)} instead"
        )
    if out.device != input.device:
        raise RuntimeError(
            f"Expected out tensor to have device {input.device}, "
            f"but got {out.device} instead"
        )

    if tuple(out.shape) != tuple(out_shape):
        _resize_quantized_out(out, out_shape)

    match_qparams = abs(float(out.q_scale()) - float(input.q_scale())) < 1e-9 and int(
        out.q_zero_point()
    ) == int(input.q_zero_point())

    if match_qparams:
        if out.numel() != 0:
            _launch_quantized_max_pool3d(input, params, out_shape, _int_view(out))
        return out

    return quantized_max_pool3d(
        input,
        kernel_size=kernel_size,
        stride=stride,
        padding=padding,
        dilation=dilation,
        ceil_mode=ceil_mode,
    )


def _int_repr_impl(t):
    """Replacement for XDNN's broken ``aten::int_repr`` on ``QuantizedCUDA``.

    Returns an *aliasing* view of the quantized tensor's storage with the
    corresponding plain integer dtype and the tensor's own sizes/strides --
    the semantics of ATen's ``int_repr`` (the integer representation shares
    the quantized storage). XDNN's kernel raises
    ``cudaErrorInvalidDeviceFunction`` for every quantized tensor, which also
    poisons the device context, so ``tensor.int_repr()`` is unusable as a
    reference on this stack without the override.
    """
    if not t.is_quantized:
        raise RuntimeError("int_repr expects a quantized tensor")
    int_dtype = _QINT_TO_INT.get(t.dtype)
    if int_dtype is None:
        raise RuntimeError(
            f"int_repr not implemented for '{t.dtype}' on kunlunxin; "
            "expected one of torch.quint8, torch.qint8, torch.qint32"
        )
    return torch.empty(0, dtype=int_dtype, device=t.device).set_(
        t.untyped_storage(), t.storage_offset(), tuple(t.shape), t.stride()
    )


# Quantized tensors carry ``DispatchKeySet(QuantizedCUDA, ...)``, so a ``CUDA``
# registration is silently ignored; ``QuantizedCUDA`` is the key that is hit.
_int_repr_lib = torch.library.Library("aten", "IMPL")
_int_repr_lib.impl("int_repr", _int_repr_impl, "QuantizedCUDA", allow_override=True)
