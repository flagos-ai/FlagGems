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
"""Kunlunxin override of :func:`flag_gems.masked_select_backward`.

The public KernelGen implementation is numerically correct on CUDA but its
kernels read the *tail* of the final (partial) tile with a masked load and
rely on ``other=0`` to neutralise the out-of-bounds lanes.  On this XPU stack
a ``tl.load(..., mask=valid, other=0)`` does **not** apply ``other`` -- the
out-of-bounds lanes read whatever lives past the allocation -- so any
reduction that consumes the loaded tile (``tl.sum`` for the total mask count)
is poisoned by garbage.  In the test suite that surfaces as a spurious
``RuntimeError: Number of elements of source < number of ones in mask`` for
shapes whose last tile is partial (32769, 65537, 262145, ...) even though the
gradient really is long enough.

The fix applied here is to keep every load inside the allocation:
``tl.minimum(offsets, n - 1)`` clamps the address (``n >= 1`` is guaranteed by
the host early return) and the lanes past ``n`` are zeroed with ``tl.where``
before any reduction.  The grad gather is clamped the same way, so no kernel
ever touches OOB memory.  ``tl.cumsum`` itself is verified correct on this
stack for every tile width used here.

The host wrapper also returns a *contiguous* output: ATen's
``masked_select_backward`` materialises a dense result (verified for
transposed and channels-last inputs), while ``torch.empty_like(...,
preserve_format)`` on this backend produces an F-contiguous / mis-strided
buffer for such inputs, failing the layout assertion of the test suite.
"""

import ctypes
import logging

import torch
import triton
import triton.language as tl

from flag_gems.ops.contiguous import contiguous
from flag_gems.ops.copy import copy_
from flag_gems.ops.masked_select_backward import _broadcast_views
from flag_gems.ops.neg import neg
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry
from flag_gems.utils.shape_utils import bracket_next_power_of_2

logger = logging.getLogger(__name__)

_MSB_RAW_SRC = r"""
#include <xpu/kernel/xtdk.h>
#include <xpu/kernel/xtdk_simd.h>
#include <stdint.h>

__device__ static inline int32x16_t prefix16_bytes(
    int bm16, int32x16_t zero, int stride, int& gi
) {
    int32x16_t step = svadd_int32x16_mz(stride, zero, bm16);
    int32x16_t s = step;
    s = vvadd_int32x16(s, vsllp_int32x16(32, s));
    s = vvadd_int32x16(s, vsllp_int32x16(64, s));
    s = vvadd_int32x16(s, vsllp_int32x16(128, s));
    s = vvadd_int32x16(s, vsllp_int32x16(256, s));
    int32x16_t excl = vvsub_int32x16(s, step);
    int32x16_t off = svadd_int32x16(gi, excl);
    gi += vextract_int32x16(s, 1 << 15);
    return off;
}

__device__ static inline int32x16_t pack_u16_from_i32(int32x16_t a, int32x16_t b) {
    int32x16_t X = vvor_int32x16(a, svsll_int32x16(16, vsrlp_int32x16(32, a)));
    int32x16_t Y = vvor_int32x16(b, svsll_int32x16(16, vsrlp_int32x16(32, b)));
    int32x16_t A0 = vvmerge_l_int32x16(X, Y);
    int32x16_t A1 = vvmerge_h_int32x16(X, Y);
    int32x16_t B0 = vvmerge_l_int32x16(A0, A1);
    int32x16_t B1 = vvmerge_h_int32x16(A0, A1);
    int32x16_t C0 = vvmerge_l_int32x16(B0, B1);
    int32x16_t C1 = vvmerge_h_int32x16(B0, B1);
    return vvmerge_l_int32x16(C0, C1);
}

template <typename T>
__device__ static inline void msb_zero_simd(T* o, int len, int32x16_t zero) {
    int bytes = len * (int)sizeof(T);
    int full_b = bytes & ~63;
    uint8_t* ob = (uint8_t*)o;
    for (int b = 0; b < full_b; b += 64) {
        vstore_lm_int32x16(ob + b, zero);
    }
    mfence_lm();
    for (int i = full_b / (int)sizeof(T); i < len; ++i) {
        o[i] = (T)0;
    }
}

__device__ static inline void msb_scatter_simd(
    const uint8_t* m, const uint8_t* g_lm, uint8_t* o, int len, int32x16_t zero
) {
    int full = len & ~63;
    int gi = 0;
    mfence_lm();
    for (int i = 0; i < full; i += 64) {
        int8x64_t m64 = vload_lm_int8x64_mz(m + i, -1);
        int bm0 = svneq_int32x16(0, vfloat2fix(vfix82float_ll(m64))) & 0xFFFF;
        int bm1 = svneq_int32x16(0, vfloat2fix(vfix82float_lh(m64))) & 0xFFFF;
        int bm2 = svneq_int32x16(0, vfloat2fix(vfix82float_hl(m64))) & 0xFFFF;
        int bm3 = svneq_int32x16(0, vfloat2fix(vfix82float_hh(m64))) & 0xFFFF;

        int32x16_t off0 = prefix16_bytes(bm0, zero, 1, gi);
        int32x16_t off1 = prefix16_bytes(bm1, zero, 1, gi);
        int32x16_t off2 = prefix16_bytes(bm2, zero, 1, gi);
        int32x16_t off3 = prefix16_bytes(bm3, zero, 1, gi);

        int32x16_t v0 = svand_int32x16(0xFF, vgather_lm_int32x16_mz(g_lm, off0, bm0));
        int32x16_t v1 = svand_int32x16(0xFF, vgather_lm_int32x16_mz(g_lm, off1, bm1));
        int32x16_t v2 = svand_int32x16(0xFF, vgather_lm_int32x16_mz(g_lm, off2, bm2));
        int32x16_t v3 = svand_int32x16(0xFF, vgather_lm_int32x16_mz(g_lm, off3, bm3));

        uint8x64_t out64 = *(uint8x64_t*)&zero;
        out64 = vfloat2ufix8_ll(out64, vfix2float(v0));
        out64 = vfloat2ufix8_lh(out64, vfix2float(v1));
        out64 = vfloat2ufix8_hl(out64, vfix2float(v2));
        out64 = vfloat2ufix8_hh(out64, vfix2float(v3));
        vstore_lm_int32x16(o + i, *(int32x16_t*)&out64);
    }
    mfence_lm();
    for (int i = full; i < len; ++i) {
        uint8_t mi = m[i];
        o[i] = mi ? g_lm[gi] : (uint8_t)0;
        gi += (mi != 0);
    }
}

__device__ static inline void msb_scatter_simd(
    const uint8_t* m, const uint16_t* g_lm, uint16_t* o, int len, int32x16_t zero
) {
    int full = len & ~63;
    int gi_bytes = 0;
    mfence_lm();
    for (int i = 0; i < full; i += 64) {
        int8x64_t m64 = vload_lm_int8x64_mz(m + i, -1);
        int bm0 = svneq_int32x16(0, vfloat2fix(vfix82float_ll(m64))) & 0xFFFF;
        int bm1 = svneq_int32x16(0, vfloat2fix(vfix82float_lh(m64))) & 0xFFFF;
        int bm2 = svneq_int32x16(0, vfloat2fix(vfix82float_hl(m64))) & 0xFFFF;
        int bm3 = svneq_int32x16(0, vfloat2fix(vfix82float_hh(m64))) & 0xFFFF;

        int32x16_t off0 = prefix16_bytes(bm0, zero, 2, gi_bytes);
        int32x16_t off1 = prefix16_bytes(bm1, zero, 2, gi_bytes);
        int32x16_t off2 = prefix16_bytes(bm2, zero, 2, gi_bytes);
        int32x16_t off3 = prefix16_bytes(bm3, zero, 2, gi_bytes);

        int32x16_t pk_lo = pack_u16_from_i32(off0, off1);
        int32x16_t pk_hi = pack_u16_from_i32(off2, off3);

        int16x32_t v_lo = vgather_lm_int16x32_mz(g_lm, *(int16x32_t*)&pk_lo, bm0 | (bm1 << 16));
        int16x32_t v_hi = vgather_lm_int16x32_mz(g_lm, *(int16x32_t*)&pk_hi, bm2 | (bm3 << 16));
        vstore_lm_int16x32(o + i,      v_lo);
        vstore_lm_int16x32(o + i + 32, v_hi);
    }
    mfence_lm();
    int gi = gi_bytes >> 1;
    for (int i = full; i < len; ++i) {
        uint8_t mi = m[i];
        o[i] = mi ? g_lm[gi] : (uint16_t)0;
        gi += (mi != 0);
    }
}

__device__ static inline void msb_scatter_simd(
    const uint8_t* m, const uint32_t* g_lm, uint32_t* o, int len, int32x16_t zero
) {
    int full = len & ~63;
    int gi_bytes = 0;
    mfence_lm();
    for (int i = 0; i < full; i += 64) {
        int8x64_t m64 = vload_lm_int8x64_mz(m + i, -1);
        int bm0 = svneq_int32x16(0, vfloat2fix(vfix82float_ll(m64))) & 0xFFFF;
        int bm1 = svneq_int32x16(0, vfloat2fix(vfix82float_lh(m64))) & 0xFFFF;
        int bm2 = svneq_int32x16(0, vfloat2fix(vfix82float_hl(m64))) & 0xFFFF;
        int bm3 = svneq_int32x16(0, vfloat2fix(vfix82float_hh(m64))) & 0xFFFF;

        int32x16_t off0 = prefix16_bytes(bm0, zero, 4, gi_bytes);
        int32x16_t off1 = prefix16_bytes(bm1, zero, 4, gi_bytes);
        int32x16_t off2 = prefix16_bytes(bm2, zero, 4, gi_bytes);
        int32x16_t off3 = prefix16_bytes(bm3, zero, 4, gi_bytes);

        vstore_lm_int32x16(o + i,      vgather_lm_int32x16_mz(g_lm, off0, bm0));
        vstore_lm_int32x16(o + i + 16, vgather_lm_int32x16_mz(g_lm, off1, bm1));
        vstore_lm_int32x16(o + i + 32, vgather_lm_int32x16_mz(g_lm, off2, bm2));
        vstore_lm_int32x16(o + i + 48, vgather_lm_int32x16_mz(g_lm, off3, bm3));
    }
    mfence_lm();
    int gi = gi_bytes >> 2;
    for (int i = full; i < len; ++i) {
        uint8_t mi = m[i];
        o[i] = mi ? g_lm[gi] : (uint32_t)0;
        gi += (mi != 0);
    }
}

__device__ static inline void msb_scatter_simd(
    const uint8_t* m, const uint64_t* g_lm, uint64_t* o, int len, int32x16_t zero
) {
    int full = len & ~63;
    int gi_bytes = 0;
    mfence_lm();
    for (int i = 0; i < full; i += 64) {
        int8x64_t m64 = vload_lm_int8x64_mz(m + i, -1);
        int bm0 = svneq_int32x16(0, vfloat2fix(vfix82float_ll(m64))) & 0xFFFF;
        int bm1 = svneq_int32x16(0, vfloat2fix(vfix82float_lh(m64))) & 0xFFFF;
        int bm2 = svneq_int32x16(0, vfloat2fix(vfix82float_hl(m64))) & 0xFFFF;
        int bm3 = svneq_int32x16(0, vfloat2fix(vfix82float_hh(m64))) & 0xFFFF;

        int bms[4] = {bm0, bm1, bm2, bm3};
        for (int g = 0; g < 4; ++g) {
            int bm = bms[g];
            int32x16_t off_lo = prefix16_bytes(bm, zero, 8, gi_bytes);
            int32x16_t off_hi = svadd_int32x16(4, off_lo);
            int32x16_t lo = vgather_lm_int32x16_mz(g_lm, off_lo, bm);
            int32x16_t hi = vgather_lm_int32x16_mz(g_lm, off_hi, bm);
            vstore_lm_int32x16(o + i + g * 16,     vvmerge_l_int32x16(lo, hi));
            vstore_lm_int32x16(o + i + g * 16 + 8, vvmerge_h_int32x16(lo, hi));
        }
    }
    mfence_lm();
    int gi = gi_bytes >> 3;
    for (int i = full; i < len; ++i) {
        uint8_t mi = m[i];
        o[i] = mi ? g_lm[gi] : (uint64_t)0;
        gi += (mi != 0);
    }
}

template <typename T, int MAX_PER_CORE>
__device__ static void msb_fused_small_impl(
    __global_ptr__ const uint8_t* mask,
    __global_ptr__ const T* grad,
    __global_ptr__ T* out,
    __global_ptr__ int* d_total,
    int n,
    long long src_len
) {
    if (cluster_id() != 0) return;
    int tid = core_id();
    int ncores = core_num();

    int chunk = (n + ncores - 1) / ncores;
    chunk = (chunk + 63) & ~63;
    if (chunk > MAX_PER_CORE) chunk = MAX_PER_CORE;
    int start = tid * chunk;
    int end = start + chunk;
    if (start > n) start = n;
    if (end > n) end = n;
    int len = end - start;

    uint8_t m_lm[MAX_PER_CORE] __attribute__((aligned(64)));
    int my_cnt = 0;
    if (len > 0) {
        GM2LM(mask + start, m_lm, len);
        int full = len & ~63;
        for (int i = 0; i < full; i += 64) {
            int32x16_t v = vload_lm_int32x16(m_lm + i);
            my_cnt += vpopcnt512(v);
        }
        for (int i = full; i < len; ++i) my_cnt += (m_lm[i] != 0);
    }

    __shared__ int s_cnt[64];
    __shared__ int s_off[64];
    __shared__ int s_tot;
    s_cnt[tid] = my_cnt;
    sync_cluster();

    if (tid == 0) {
        int acc = 0;
        for (int i = 0; i < 64; ++i) {
            s_off[i] = acc;
            acc += s_cnt[i];
        }
        s_tot = acc;
        LM2GM(&acc, d_total, (int)sizeof(int));
    }
    sync_cluster();

    if (len <= 0 || (long long)s_tot > src_len) return;

    int32x16_t zero = vload_lm_int32x16(m_lm);
    zero = vvxor_int32x16(zero, zero);

    constexpr int G_PAD = 64 / (int)sizeof(T);
    int base_rank = s_off[tid];
    T o_lm[MAX_PER_CORE] __attribute__((aligned(64)));
    if (my_cnt == 0) {
        msb_zero_simd(o_lm, len, zero);
    } else if (my_cnt == len) {
        GM2LM(grad + base_rank, o_lm, len * (int)sizeof(T));
    } else {
        T g_lm[MAX_PER_CORE + G_PAD] __attribute__((aligned(64)));
        GM2LM(grad + base_rank, g_lm, my_cnt * (int)sizeof(T));
        msb_scatter_simd(m_lm, g_lm, o_lm, len, zero);
    }
    LM2GM(o_lm, out + start, len * (int)sizeof(T));
}

extern "C" __device__ void msb_s1_fast(
    __global_ptr__ const uint8_t* mask,
    __global_ptr__ int* t_off,
    __global_ptr__ int* c_tot,
    long long n
) {
    int tid = core_id();
    int ncores = core_num();
    int cid = cluster_id();
    int nclusters = cluster_num();
    int gid = cid * ncores + tid;
    int total_cores = nclusters * ncores;

    long long chunk = (n + total_cores - 1) / total_cores;
    chunk = (chunk + 63) & ~63LL;
    long long start = (long long)gid * chunk;
    long long end = start + chunk;
    if (start > n) start = n;
    if (end > n) end = n;

    uint8_t buf0[2048] __attribute__((aligned(64)));
    uint8_t buf1[2048] __attribute__((aligned(64)));

    int my_cnt = 0;
    if (start < end) {
        long long p = start;
        int len = (int)(end - p);
        if (len > 2048) len = 2048;
        GM2LM(mask + p, buf0, len);
        int cur = 0;
        while (p < end) {
            long long next_p = p + len;
            int next_len = 0;
            if (next_p < end) {
                next_len = (int)(end - next_p);
                if (next_len > 2048) next_len = 2048;
                GM2LM_ASYNC(mask + next_p, cur == 0 ? buf1 : buf0, next_len);
            }
            const uint8_t* b = (cur == 0) ? buf0 : buf1;
            int full = len & ~63;
            for (int i = 0; i < full; i += 64) {
                int32x16_t v = vload_lm_int32x16(b + i);
                my_cnt += vpopcnt512(v);
            }
            for (int i = full; i < len; ++i) my_cnt += (b[i] != 0);
            if (next_len > 0) mfence_lm_gm();
            p = next_p;
            len = next_len;
            cur ^= 1;
        }
    }

    __shared__ int s_cnt[64];
    s_cnt[tid] = my_cnt;
    sync_cluster();

    if (tid == 0) {
        int lm_off[64];
        int acc = 0;
        for (int i = 0; i < 64; ++i) {
            lm_off[i] = acc;
            acc += s_cnt[i];
        }
        LM2GM(lm_off, t_off + cid * 64, 64 * (int)sizeof(int));
        LM2GM(&acc, c_tot + cid, (int)sizeof(int));
    }
}

template <typename T, int TILE>
__device__ static void msb_fused12_impl(
    __global_ptr__ const uint8_t* mask,
    __global_ptr__ const T* grad,
    __global_ptr__ T* out,
    __global_ptr__ int* c_tot,
    __global_ptr__ int* c_flag,
    __global_ptr__ int* d_total,
    int gen,
    int n,
    long long src_len
) {
    int tid = core_id();
    int ncores = core_num();
    int cid = cluster_id();
    int nclusters = cluster_num();
    int gid = cid * ncores + tid;
    int total_cores = nclusters * ncores;

    int chunk = (n + total_cores - 1) / total_cores;
    chunk = (chunk + 63) & ~63;
    if (chunk > 2048) chunk = 2048;
    int start = gid * chunk;
    int end = start + chunk;
    if (start > n) start = n;
    if (end > n) end = n;
    int len = end - start;

    uint8_t m_lm[2048] __attribute__((aligned(64)));
    int my_cnt = 0;
    if (len > 0) {
        GM2LM(mask + start, m_lm, len);
        int full = len & ~63;
        for (int i = 0; i < full; i += 64) {
            int32x16_t v = vload_lm_int32x16(m_lm + i);
            my_cnt += vpopcnt512(v);
        }
        for (int i = full; i < len; ++i) my_cnt += (m_lm[i] != 0);
    }

    __shared__ int s_cnt[64];
    __shared__ int s_off[64];
    __shared__ int s_cbase;
    __shared__ int s_gtot;
    s_cnt[tid] = my_cnt;
    sync_cluster();

    if (tid == 0) {
        int acc = 0;
        for (int i = 0; i < 64; ++i) {
            s_off[i] = acc;
            acc += s_cnt[i];
        }
        LM2GM(&acc, c_tot + cid, (int)sizeof(int));
        mfence_gm();
        LM2GM(&gen, c_flag + cid, (int)sizeof(int));
        mfence_gm();

        int flags[16];
        for (;;) {
            GM2LM(c_flag, flags, nclusters * (int)sizeof(int));
            int ready = 1;
            for (int c = 0; c < nclusters; ++c) {
                if (flags[c] != gen) {
                    ready = 0;
                    break;
                }
            }
            if (ready) break;
        }
        int ctots[16];
        GM2LM(c_tot, ctots, nclusters * (int)sizeof(int));
        int cb = 0;
        int gt = 0;
        for (int c = 0; c < nclusters; ++c) {
            if (c == cid) cb = gt;
            gt += ctots[c];
        }
        s_cbase = cb;
        s_gtot = gt;
        if (cid == 0) LM2GM(&gt, d_total, (int)sizeof(int));
    }
    sync_cluster();

    if (len <= 0 || (long long)s_gtot > src_len) return;

    int32x16_t zero = vload_lm_int32x16(m_lm);
    zero = vvxor_int32x16(zero, zero);

    constexpr int G_PAD = 64 / (int)sizeof(T);
    int base_rank = s_cbase + s_off[tid];
    T g_lm[TILE + G_PAD] __attribute__((aligned(64)));
    T o_lm[2][TILE] __attribute__((aligned(64)));
    int cur = 0;
    int async_pending = 0;
    for (int off = 0; off < len; off += TILE) {
        int tlen = len - off;
        if (tlen > TILE) tlen = TILE;
        const uint8_t* m = m_lm + off;
        int k = 0;
        int full = tlen & ~63;
        for (int i = 0; i < full; i += 64) {
            int32x16_t v = vload_lm_int32x16(m + i);
            k += vpopcnt512(v);
        }
        for (int i = full; i < tlen; ++i) k += (m[i] != 0);

        T* o = o_lm[cur];
        if (k == 0) {
            msb_zero_simd(o, tlen, zero);
        } else if (k == tlen) {
            GM2LM(grad + base_rank, o, tlen * (int)sizeof(T));
        } else {
            GM2LM(grad + base_rank, g_lm, k * (int)sizeof(T));
            msb_scatter_simd(m, g_lm, o, tlen, zero);
        }
        if (async_pending) {
            mfence_lm_gm();
            async_pending = 0;
        }
        LM2GM_ASYNC(o, out + start + off, tlen * (int)sizeof(T));
        async_pending = 1;
        base_rank += k;
        cur ^= 1;
    }
    if (async_pending) mfence_lm_gm();
}

template <typename T, int TILE>
__device__ static void msb_s2_fast_impl(
    __global_ptr__ const uint8_t* mask,
    __global_ptr__ const T* grad,
    __global_ptr__ T* out,
    __global_ptr__ const int* t_off,
    __global_ptr__ const int* c_tot,
    __global_ptr__ int* d_total,
    long long n,
    long long src_len
) {
    int tid = core_id();
    int ncores = core_num();
    int cid = cluster_id();
    int nclusters = cluster_num();
    int gid = cid * ncores + tid;
    int total_cores = nclusters * ncores;

    __shared__ int s_cbase;
    __shared__ int s_toff[64];
    __shared__ int s_gtot;
    if (tid == 0) {
        int lm_ctot[16];
        GM2LM(c_tot, lm_ctot, nclusters * (int)sizeof(int));
        int cb = 0, gt = 0;
        for (int c = 0; c < nclusters; ++c) {
            if (c == cid) cb = gt;
            gt += lm_ctot[c];
        }
        s_cbase = cb;
        s_gtot = gt;
        if (cid == 0) LM2GM(&gt, d_total, (int)sizeof(int));
        int lm_to[64];
        GM2LM(t_off + cid * 64, lm_to, 64 * (int)sizeof(int));
        for (int i = 0; i < 64; ++i) s_toff[i] = lm_to[i];
    }
    sync_cluster();
    if ((long long)s_gtot > src_len) return;

    long long base_rank = (long long)s_cbase + (long long)s_toff[tid];
    long long chunk = (n + total_cores - 1) / total_cores;
    chunk = (chunk + 63) & ~63LL;
    long long start = (long long)gid * chunk;
    long long end = start + chunk;
    if (start > n) start = n;
    if (end > n) end = n;
    if (start >= end) return;

    constexpr int G_PAD = 64 / (int)sizeof(T);
    uint8_t m_lm[2][TILE] __attribute__((aligned(64)));
    T g_lm[TILE + G_PAD] __attribute__((aligned(64)));
    T o_lm[2][TILE] __attribute__((aligned(64)));

    long long p = start;
    int len = (int)(end - p);
    if (len > TILE) len = TILE;
    GM2LM(mask + p, m_lm[0], len);
    int32x16_t zero = vload_lm_int32x16(m_lm[0]);
    zero = vvxor_int32x16(zero, zero);

    int cur = 0;
    int async_pending = 0;

    while (p < end) {
        int nxt = cur ^ 1;
        long long next_p = p + len;
        int next_len = 0;
        if (next_p < end) {
            next_len = (int)(end - next_p);
            if (next_len > TILE) next_len = TILE;
            GM2LM_ASYNC(mask + next_p, m_lm[nxt], next_len);
            async_pending = 1;
        }

        const uint8_t* m = m_lm[cur];
        int k = 0;
        int full = len & ~63;
        for (int i = 0; i < full; i += 64) {
            int32x16_t v = vload_lm_int32x16(m + i);
            k += vpopcnt512(v);
        }
        for (int i = full; i < len; ++i) k += (m[i] != 0);

        T* o = o_lm[cur];
        if (k == 0) {
            msb_zero_simd(o, len, zero);
        } else if (k == len) {
            GM2LM(grad + base_rank, o, len * (int)sizeof(T));
        } else {
            GM2LM(grad + base_rank, g_lm, k * (int)sizeof(T));
            msb_scatter_simd(m, g_lm, o, len, zero);
        }
        if (async_pending) {
            mfence_lm_gm();
            async_pending = 0;
        }
        LM2GM_ASYNC(o, out + p, len * (int)sizeof(T));
        async_pending = 1;
        base_rank += k;
        p = next_p;
        len = next_len;
        cur = nxt;
    }
    if (async_pending) mfence_lm_gm();
}

extern "C" __device__ void msb_fused_1b(
    __global_ptr__ const uint8_t* mask, __global_ptr__ const uint8_t* grad,
    __global_ptr__ uint8_t* out, __global_ptr__ int* d_total, int n, long long src_len
) { msb_fused_small_impl<uint8_t, 512>(mask, grad, out, d_total, n, src_len); }

extern "C" __device__ void msb_fused_2b(
    __global_ptr__ const uint8_t* mask, __global_ptr__ const uint16_t* grad,
    __global_ptr__ uint16_t* out, __global_ptr__ int* d_total, int n, long long src_len
) { msb_fused_small_impl<uint16_t, 512>(mask, grad, out, d_total, n, src_len); }

extern "C" __device__ void msb_fused_4b(
    __global_ptr__ const uint8_t* mask, __global_ptr__ const uint32_t* grad,
    __global_ptr__ uint32_t* out, __global_ptr__ int* d_total, int n, long long src_len
) { msb_fused_small_impl<uint32_t, 512>(mask, grad, out, d_total, n, src_len); }

extern "C" __device__ void msb_fused_8b(
    __global_ptr__ const uint8_t* mask, __global_ptr__ const uint64_t* grad,
    __global_ptr__ uint64_t* out, __global_ptr__ int* d_total, int n, long long src_len
) { msb_fused_small_impl<uint64_t, 256>(mask, grad, out, d_total, n, src_len); }

extern "C" __device__ void msb_fused12_1b(
    __global_ptr__ const uint8_t* mask, __global_ptr__ const uint8_t* grad,
    __global_ptr__ uint8_t* out, __global_ptr__ int* c_tot, __global_ptr__ int* c_flag,
    __global_ptr__ int* d_total, int gen, int n, long long src_len
) { msb_fused12_impl<uint8_t, 512>(mask, grad, out, c_tot, c_flag, d_total, gen, n, src_len); }

extern "C" __device__ void msb_fused12_2b(
    __global_ptr__ const uint8_t* mask, __global_ptr__ const uint16_t* grad,
    __global_ptr__ uint16_t* out, __global_ptr__ int* c_tot, __global_ptr__ int* c_flag,
    __global_ptr__ int* d_total, int gen, int n, long long src_len
) { msb_fused12_impl<uint16_t, 512>(mask, grad, out, c_tot, c_flag, d_total, gen, n, src_len); }

extern "C" __device__ void msb_fused12_4b(
    __global_ptr__ const uint8_t* mask, __global_ptr__ const uint32_t* grad,
    __global_ptr__ uint32_t* out, __global_ptr__ int* c_tot, __global_ptr__ int* c_flag,
    __global_ptr__ int* d_total, int gen, int n, long long src_len
) { msb_fused12_impl<uint32_t, 256>(mask, grad, out, c_tot, c_flag, d_total, gen, n, src_len); }

extern "C" __device__ void msb_fused12_8b(
    __global_ptr__ const uint8_t* mask, __global_ptr__ const uint64_t* grad,
    __global_ptr__ uint64_t* out, __global_ptr__ int* c_tot, __global_ptr__ int* c_flag,
    __global_ptr__ int* d_total, int gen, int n, long long src_len
) { msb_fused12_impl<uint64_t, 128>(mask, grad, out, c_tot, c_flag, d_total, gen, n, src_len); }

extern "C" __device__ void msb_s2_1b(
    __global_ptr__ const uint8_t* mask, __global_ptr__ const uint8_t* grad,
    __global_ptr__ uint8_t* out, __global_ptr__ const int* t_off,
    __global_ptr__ const int* c_tot, __global_ptr__ int* d_total,
    long long n, long long src_len
) { msb_s2_fast_impl<uint8_t, 1024>(mask, grad, out, t_off, c_tot, d_total, n, src_len); }

extern "C" __device__ void msb_s2_2b(
    __global_ptr__ const uint8_t* mask, __global_ptr__ const uint16_t* grad,
    __global_ptr__ uint16_t* out, __global_ptr__ const int* t_off,
    __global_ptr__ const int* c_tot, __global_ptr__ int* d_total,
    long long n, long long src_len
) { msb_s2_fast_impl<uint16_t, 768>(mask, grad, out, t_off, c_tot, d_total, n, src_len); }

extern "C" __device__ void msb_s2_4b(
    __global_ptr__ const uint8_t* mask, __global_ptr__ const uint32_t* grad,
    __global_ptr__ uint32_t* out, __global_ptr__ const int* t_off,
    __global_ptr__ const int* c_tot, __global_ptr__ int* d_total,
    long long n, long long src_len
) { msb_s2_fast_impl<uint32_t, 512>(mask, grad, out, t_off, c_tot, d_total, n, src_len); }

extern "C" __device__ void msb_s2_8b(
    __global_ptr__ const uint8_t* mask, __global_ptr__ const uint64_t* grad,
    __global_ptr__ uint64_t* out, __global_ptr__ const int* t_off,
    __global_ptr__ const int* c_tot, __global_ptr__ int* d_total,
    long long n, long long src_len
) { msb_s2_fast_impl<uint64_t, 256>(mask, grad, out, t_off, c_tot, d_total, n, src_len); }
"""

_HAS_RAW_MSB = False
_MSB_RAW_STATE = {}
_ES_TO_VIEW = {
    1: torch.uint8,
    2: torch.int16,
    4: torch.int32,
    8: torch.int64,
}
try:
    import triton.experimental.tle as _tle

    @_tle.raw.dialect("xpu3", source=_MSB_RAW_SRC, arch=3)
    def msb_s1_fast(mask, t_off, c_tot, n): ...

    @_tle.raw.dialect("xpu3", source=_MSB_RAW_SRC, arch=3)
    def msb_fused_1b(mask, grad, out, d_total, n, src_len): ...

    @_tle.raw.dialect("xpu3", source=_MSB_RAW_SRC, arch=3)
    def msb_fused_2b(mask, grad, out, d_total, n, src_len): ...

    @_tle.raw.dialect("xpu3", source=_MSB_RAW_SRC, arch=3)
    def msb_fused_4b(mask, grad, out, d_total, n, src_len): ...

    @_tle.raw.dialect("xpu3", source=_MSB_RAW_SRC, arch=3)
    def msb_fused_8b(mask, grad, out, d_total, n, src_len): ...

    @_tle.raw.dialect("xpu3", source=_MSB_RAW_SRC, arch=3)
    def msb_fused12_1b(mask, grad, out, c_tot, c_flag, d_total, gen, n, src_len): ...

    @_tle.raw.dialect("xpu3", source=_MSB_RAW_SRC, arch=3)
    def msb_fused12_2b(mask, grad, out, c_tot, c_flag, d_total, gen, n, src_len): ...

    @_tle.raw.dialect("xpu3", source=_MSB_RAW_SRC, arch=3)
    def msb_fused12_4b(mask, grad, out, c_tot, c_flag, d_total, gen, n, src_len): ...

    @_tle.raw.dialect("xpu3", source=_MSB_RAW_SRC, arch=3)
    def msb_fused12_8b(mask, grad, out, c_tot, c_flag, d_total, gen, n, src_len): ...

    @_tle.raw.dialect("xpu3", source=_MSB_RAW_SRC, arch=3)
    def msb_s2_1b(mask, grad, out, t_off, c_tot, d_total, n, src_len): ...

    @_tle.raw.dialect("xpu3", source=_MSB_RAW_SRC, arch=3)
    def msb_s2_2b(mask, grad, out, t_off, c_tot, d_total, n, src_len): ...

    @_tle.raw.dialect("xpu3", source=_MSB_RAW_SRC, arch=3)
    def msb_s2_4b(mask, grad, out, t_off, c_tot, d_total, n, src_len): ...

    @_tle.raw.dialect("xpu3", source=_MSB_RAW_SRC, arch=3)
    def msb_s2_8b(mask, grad, out, t_off, c_tot, d_total, n, src_len): ...

    @triton.jit(do_not_specialize=["n"])
    def _msb_s1_kernel(mask, t_off, c_tot, n):
        _tle.raw.call(msb_s1_fast, (mask, t_off, c_tot, n.to(tl.int64)))

    @triton.jit(do_not_specialize=["n", "src_len"])
    def _msb_fused_1b_kernel(mask, grad, out, d_total, n, src_len):
        _tle.raw.call(msb_fused_1b, (mask, grad, out, d_total, n, src_len.to(tl.int64)))

    @triton.jit(do_not_specialize=["n", "src_len"])
    def _msb_fused_2b_kernel(mask, grad, out, d_total, n, src_len):
        _tle.raw.call(msb_fused_2b, (mask, grad, out, d_total, n, src_len.to(tl.int64)))

    @triton.jit(do_not_specialize=["n", "src_len"])
    def _msb_fused_4b_kernel(mask, grad, out, d_total, n, src_len):
        _tle.raw.call(msb_fused_4b, (mask, grad, out, d_total, n, src_len.to(tl.int64)))

    @triton.jit(do_not_specialize=["n", "src_len"])
    def _msb_fused_8b_kernel(mask, grad, out, d_total, n, src_len):
        _tle.raw.call(msb_fused_8b, (mask, grad, out, d_total, n, src_len.to(tl.int64)))

    @triton.jit(do_not_specialize=["gen", "n", "src_len"])
    def _msb_fused12_1b_kernel(
        mask, grad, out, c_tot, c_flag, d_total, gen, n, src_len
    ):
        _tle.raw.call(
            msb_fused12_1b,
            (mask, grad, out, c_tot, c_flag, d_total, gen, n, src_len.to(tl.int64)),
        )

    @triton.jit(do_not_specialize=["gen", "n", "src_len"])
    def _msb_fused12_2b_kernel(
        mask, grad, out, c_tot, c_flag, d_total, gen, n, src_len
    ):
        _tle.raw.call(
            msb_fused12_2b,
            (mask, grad, out, c_tot, c_flag, d_total, gen, n, src_len.to(tl.int64)),
        )

    @triton.jit(do_not_specialize=["gen", "n", "src_len"])
    def _msb_fused12_4b_kernel(
        mask, grad, out, c_tot, c_flag, d_total, gen, n, src_len
    ):
        _tle.raw.call(
            msb_fused12_4b,
            (mask, grad, out, c_tot, c_flag, d_total, gen, n, src_len.to(tl.int64)),
        )

    @triton.jit(do_not_specialize=["gen", "n", "src_len"])
    def _msb_fused12_8b_kernel(
        mask, grad, out, c_tot, c_flag, d_total, gen, n, src_len
    ):
        _tle.raw.call(
            msb_fused12_8b,
            (mask, grad, out, c_tot, c_flag, d_total, gen, n, src_len.to(tl.int64)),
        )

    @triton.jit(do_not_specialize=["n", "src_len"])
    def _msb_s2_1b_kernel(mask, grad, out, t_off, c_tot, d_total, n, src_len):
        _tle.raw.call(
            msb_s2_1b,
            (
                mask,
                grad,
                out,
                t_off,
                c_tot,
                d_total,
                n.to(tl.int64),
                src_len.to(tl.int64),
            ),
        )

    @triton.jit(do_not_specialize=["n", "src_len"])
    def _msb_s2_2b_kernel(mask, grad, out, t_off, c_tot, d_total, n, src_len):
        _tle.raw.call(
            msb_s2_2b,
            (
                mask,
                grad,
                out,
                t_off,
                c_tot,
                d_total,
                n.to(tl.int64),
                src_len.to(tl.int64),
            ),
        )

    @triton.jit(do_not_specialize=["n", "src_len"])
    def _msb_s2_4b_kernel(mask, grad, out, t_off, c_tot, d_total, n, src_len):
        _tle.raw.call(
            msb_s2_4b,
            (
                mask,
                grad,
                out,
                t_off,
                c_tot,
                d_total,
                n.to(tl.int64),
                src_len.to(tl.int64),
            ),
        )

    @triton.jit(do_not_specialize=["n", "src_len"])
    def _msb_s2_8b_kernel(mask, grad, out, t_off, c_tot, d_total, n, src_len):
        _tle.raw.call(
            msb_s2_8b,
            (
                mask,
                grad,
                out,
                t_off,
                c_tot,
                d_total,
                n.to(tl.int64),
                src_len.to(tl.int64),
            ),
        )

    _MSB_FUSED_KERNELS = {
        1: (_msb_fused_1b_kernel, 32768),
        2: (_msb_fused_2b_kernel, 32768),
        4: (_msb_fused_4b_kernel, 32768),
        8: (_msb_fused_8b_kernel, 16384),
    }
    _MSB_FUSED12_KERNELS = {
        1: _msb_fused12_1b_kernel,
        2: _msb_fused12_2b_kernel,
        4: _msb_fused12_4b_kernel,
        8: _msb_fused12_8b_kernel,
    }
    _MSB_S2_KERNELS = {
        1: _msb_s2_1b_kernel,
        2: _msb_s2_2b_kernel,
        4: _msb_s2_4b_kernel,
        8: _msb_s2_8b_kernel,
    }
    _HAS_RAW_MSB = True
except Exception:
    _HAS_RAW_MSB = False


def _get_raw_state(device):
    state = _MSB_RAW_STATE.get(device)
    if state is None:
        with torch_device_fn.device(device):
            t_off = torch.empty(768, dtype=torch.int32, device=device)
            c_tot = torch.empty(16, dtype=torch.int32, device=device)
            c_flag = torch.zeros(16, dtype=torch.int32, device=device)
            d_tot = torch.empty(1, dtype=torch.int32, device=device)
            h_tot = torch.empty(1, dtype=torch.int32, pin_memory=True)
        state = [t_off, c_tot, c_flag, d_tot, h_tot, 0]
        _MSB_RAW_STATE[device] = state
    return state


# Direct runtime D2H copy for reading the 4/8-byte total mask count scalar
# back to host without queueing an ATen copy op onto the device timeline.
_CUDA_MEMCPY = None
_CUDA_MEMCPY_ASYNC = None
_CUDA_STREAM_SYNC = None
try:
    _rt = ctypes.CDLL(None)
    _fn = _rt.cudaMemcpy
    _fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    _fn.restype = ctypes.c_int
    _CUDA_MEMCPY = _fn
    _fn_a = _rt.cudaMemcpyAsync
    _fn_a.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    _fn_a.restype = ctypes.c_int
    _fn_s = _rt.cudaStreamSynchronize
    _fn_s.argtypes = [ctypes.c_void_p]
    _fn_s.restype = ctypes.c_int
    _CUDA_MEMCPY_ASYNC = _fn_a
    _CUDA_STREAM_SYNC = _fn_s
except Exception:
    pass


def _read_d_scalar(d_scalar, h_buf, device):
    nbytes = d_scalar.element_size()
    if _CUDA_MEMCPY is not None and nbytes in (4, 8):
        stream = torch_device_fn.current_stream(device)
        s_ptr = stream.cuda_stream
        h_ptr = h_buf.data_ptr()
        d_ptr = d_scalar.data_ptr()
        if s_ptr == 0:
            rc = _CUDA_MEMCPY(h_ptr, d_ptr, nbytes, 2)
        elif _CUDA_MEMCPY_ASYNC is not None and _CUDA_STREAM_SYNC is not None:
            rc = _CUDA_MEMCPY_ASYNC(h_ptr, d_ptr, nbytes, 2, s_ptr)
            if rc == 0:
                rc = _CUDA_STREAM_SYNC(s_ptr)
        else:
            rc = -1
        if rc == 0:
            if nbytes == 4:
                return ctypes.c_int32.from_address(h_ptr).value
            return ctypes.c_int64.from_address(h_ptr).value
    try:
        h_buf.copy_(d_scalar, non_blocking=True)
        torch_device_fn.current_stream(device).synchronize()
        return int(h_buf[0].item())
    except NotImplementedError:
        c = d_scalar.to("cpu", non_blocking=True)
        torch_device_fn.current_stream(device).synchronize()
        return int(c[0].item())


def _masked_select_backward_raw(grad, mask, out, validate):
    n = out.numel()
    src_len = grad.numel()
    es = grad.element_size()
    view_dt = _ES_TO_VIEW[es]
    m = mask.view(torch.uint8).reshape(-1)
    g = grad.view(view_dt).reshape(-1)
    o = out.view(view_dt).reshape(-1)
    dev = out.device
    state = _get_raw_state(dev)
    t_off, c_tot, c_flag, d_tot, h_tot, gen = state
    fused_k, fused_max = _MSB_FUSED_KERNELS[es]
    with torch_device_fn.device(dev):
        if n <= fused_max:
            fused_k[(1,)](m, g, o, d_tot, n, src_len)
        elif n <= 1572864:
            if gen >= 0x7FFFFFF0:
                c_flag.zero_()
                gen = 0
            gen += 1
            state[5] = gen
            _MSB_FUSED12_KERNELS[es][(12,)](
                m, g, o, c_tot, c_flag, d_tot, gen, n, src_len
            )
        else:
            _msb_s1_kernel[(12,)](m, t_off, c_tot, n)
            _MSB_S2_KERNELS[es][(12,)](m, g, o, t_off, c_tot, d_tot, n, src_len)
        if validate and src_len < n:
            if _read_d_scalar(d_tot, h_tot, dev) > src_len:
                raise RuntimeError(
                    "Number of elements of source < number of ones in mask"
                )
    return out


@libentry()
@triton.jit
def _masked_select_backward_single_pass_kernel(
    grad_ptr,
    mask_ptr,
    out_ptr,
    total_count_ptr,
    grad_numel,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    offsets = tl.arange(0, BLOCK_SIZE)
    valid = offsets < n_elements
    # Clamp instead of masking the load: OOB lanes must never be read (see
    # module docstring), the clamp keeps the address in the allocation and the
    # `tl.where` below zeroes the lanes past n_elements.
    safe_mask = tl.minimum(offsets, n_elements - 1)
    selected = tl.where(valid, tl.load(mask_ptr + safe_mask) != 0, False).to(tl.int32)
    tl.store(total_count_ptr, tl.sum(selected, axis=0))
    grad_offsets = tl.cumsum(selected, axis=0) - 1
    source_valid = (selected != 0) & (grad_offsets < grad_numel)
    safe_grad = tl.minimum(tl.maximum(grad_offsets, 0), grad_numel - 1)
    values = tl.load(grad_ptr + safe_grad)
    tl.store(out_ptr + offsets, tl.where(source_valid, values, 0), mask=valid)


@libentry()
@triton.jit(do_not_specialize=["n_elements", "num_blocks", "num_blocks_per_row"])
def _masked_select_backward_redundant_prefix_kernel(
    grad_ptr,
    mask_ptr,
    out_ptr,
    grad_numel,
    n_elements,
    num_blocks,
    num_blocks_per_row,
    BLOCK_SIZE: tl.constexpr,
):
    row_id = tl.program_id(0)
    start_block = row_id * num_blocks_per_row
    last_block_id = tl.minimum(num_blocks - 1, start_block + num_blocks_per_row - 1)
    lane = tl.arange(0, BLOCK_SIZE)

    # For medium tensors, redundant mask reads are cheaper than allocating and
    # synchronizing a global prefix-sum workspace.  Every block except the last
    # is fully in-bounds, but keep the clamp everywhere for uniformity.
    #
    # This kernel only scatters the gradient.  The global count used for the
    # ``source < mask ones`` validation comes from
    # ``_masked_select_backward_count_kernel``: on the flagtree XPU compiler
    # the masked tail store below corrupts a ``tl.sum`` over the same block
    # (even though the reduction precedes the store in source order), so the
    # count must not be computed here.
    grad_advance = 0
    prefix_offsets = lane
    for _ in range(0, start_block):
        grad_advance += tl.sum(
            tl.load(mask_ptr + tl.minimum(prefix_offsets, n_elements - 1)).to(tl.int32),
            axis=0,
        )
        prefix_offsets += BLOCK_SIZE

    offsets = start_block * BLOCK_SIZE + lane
    for _ in range(start_block, last_block_id):
        selected = tl.where(
            offsets < n_elements,
            tl.load(mask_ptr + tl.minimum(offsets, n_elements - 1)) != 0,
            False,
        ).to(tl.int32)
        grad_offsets = grad_advance + tl.cumsum(selected, axis=0) - 1
        safe_grad = tl.minimum(tl.maximum(grad_offsets, 0), grad_numel - 1)
        values = tl.load(grad_ptr + safe_grad)
        # Every block handled by this loop is fully inside ``n_elements`` (the
        # only partial block is the tail below), so this store needs no mask.
        tl.store(out_ptr + offsets, tl.where(selected != 0, values, 0))
        grad_advance += tl.sum(selected, axis=0)
        offsets += BLOCK_SIZE

    valid = offsets < n_elements
    selected = tl.where(
        valid, tl.load(mask_ptr + tl.minimum(offsets, n_elements - 1)) != 0, False
    ).to(tl.int32)
    grad_offsets = grad_advance + tl.cumsum(selected, axis=0) - 1
    safe_grad = tl.minimum(tl.maximum(grad_offsets, 0), grad_numel - 1)
    values = tl.load(grad_ptr + safe_grad)
    tl.store(out_ptr + offsets, tl.where(selected != 0, values, 0), mask=valid)


@libentry()
@triton.jit(do_not_specialize=["n_elements", "num_blocks", "num_blocks_per_row"])
def _masked_select_backward_count_kernel(
    mask_ptr,
    part_sums_ptr,
    n_elements,
    num_blocks,
    num_blocks_per_row,
    BLOCK_SIZE: tl.constexpr,
):
    row_id = tl.program_id(0)
    start_block = row_id * num_blocks_per_row
    offsets = start_block * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    last_block_id = tl.minimum(num_blocks - 1, start_block + num_blocks_per_row - 1)

    count = 0
    for _ in range(start_block, last_block_id):
        count += tl.sum(
            tl.load(mask_ptr + tl.minimum(offsets, n_elements - 1)).to(tl.int32),
            axis=0,
        )
        offsets += BLOCK_SIZE
    valid = offsets < n_elements
    count += tl.sum(
        tl.where(
            valid,
            tl.load(mask_ptr + tl.minimum(offsets, n_elements - 1)),
            False,
        ).to(tl.int32),
        axis=0,
    )
    tl.store(part_sums_ptr + row_id, count)


@libentry()
@triton.jit(do_not_specialize=["num_programs"])
def _masked_select_backward_prefix_kernel(
    part_sums_ptr,
    total_count_ptr,
    num_programs,
    NP_BLOCK: tl.constexpr,
):
    offsets = tl.arange(0, NP_BLOCK)
    valid = offsets < num_programs
    safe = tl.minimum(offsets, num_programs - 1)
    counts = tl.where(valid, tl.load(part_sums_ptr + safe), 0)
    tl.store(total_count_ptr, tl.sum(counts, axis=0))
    prefixes = tl.cumsum(counts, axis=0) - counts
    tl.store(part_sums_ptr + offsets, prefixes, mask=valid)


@libentry()
@triton.jit(do_not_specialize=["n_elements", "num_blocks", "num_blocks_per_row"])
def _masked_select_backward_scatter_kernel(
    grad_ptr,
    mask_ptr,
    part_sums_ptr,
    out_ptr,
    grad_numel,
    n_elements,
    num_blocks,
    num_blocks_per_row,
    BLOCK_SIZE: tl.constexpr,
):
    row_id = tl.program_id(0)
    start_block = row_id * num_blocks_per_row
    offsets = start_block * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    last_block_id = tl.minimum(num_blocks - 1, start_block + num_blocks_per_row - 1)

    grad_advance = tl.load(part_sums_ptr + row_id)

    for _ in range(start_block, last_block_id):
        selected = tl.where(
            offsets < n_elements,
            tl.load(mask_ptr + tl.minimum(offsets, n_elements - 1)) != 0,
            False,
        ).to(tl.int32)
        grad_offsets = grad_advance + tl.cumsum(selected, axis=0) - 1
        safe_grad = tl.minimum(tl.maximum(grad_offsets, 0), grad_numel - 1)
        values = tl.load(grad_ptr + safe_grad)
        # Full block: unmasked store (see the medium-path kernel for why a
        # masked store here breaks the following ``tl.sum`` on XPU).
        tl.store(out_ptr + offsets, tl.where(selected != 0, values, 0))
        grad_advance += tl.sum(selected, axis=0)
        offsets += BLOCK_SIZE

    valid = offsets < n_elements
    selected = tl.where(
        valid, tl.load(mask_ptr + tl.minimum(offsets, n_elements - 1)) != 0, False
    ).to(tl.int32)
    grad_offsets = grad_advance + tl.cumsum(selected, axis=0) - 1
    safe_grad = tl.minimum(tl.maximum(grad_offsets, 0), grad_numel - 1)
    values = tl.load(grad_ptr + safe_grad)
    tl.store(out_ptr + offsets, tl.where(selected != 0, values, 0), mask=valid)


def _masked_select_backward_real(grad, mask, out, validate=True):
    n_elements = out.numel()
    if n_elements == 0:
        return out

    grad = contiguous(grad)
    if _HAS_RAW_MSB and n_elements < 2**31 and grad.element_size() in _ES_TO_VIEW:
        return _masked_select_backward_raw(grad, mask, out, validate)

    # Zero-initialise: a missed kernel store must never leave garbage that the
    # host-side ``grad.numel() < total_count`` validation would misread.
    total_count = torch.zeros((), dtype=torch.int64, device=out.device)
    if n_elements <= 32768:
        block_size = triton.next_power_of_2(n_elements)
        num_warps = 4 if block_size < 2048 else min(16, block_size // 256)
        with torch_device_fn.device(out.device):
            _masked_select_backward_single_pass_kernel[(1,)](
                grad,
                mask,
                out,
                total_count,
                grad.numel(),
                n_elements,
                BLOCK_SIZE=block_size,
                num_warps=num_warps,
            )
        if validate and grad.numel() < n_elements and grad.numel() < total_count.item():
            raise RuntimeError("Number of elements of source < number of ones in mask")
        return out

    block_size = bracket_next_power_of_2(n_elements, 128, 4096)
    num_warps = min(16, block_size // 32)
    sm_count = torch_device_fn.get_device_properties(mask.device).multi_processor_count
    num_blocks = triton.cdiv(n_elements, block_size)
    num_programs = min(num_blocks, sm_count)
    num_blocks_per_row = triton.cdiv(num_blocks, num_programs)
    num_programs = triton.cdiv(num_blocks, num_blocks_per_row)

    scan_block = triton.next_power_of_2(num_programs)
    index_dtype = torch.int32 if n_elements < 2**31 else torch.int64

    if n_elements <= 262144:
        with torch_device_fn.device(out.device):
            part_sums = torch.empty(num_programs, dtype=index_dtype, device=out.device)
            # Count with a store-free kernel first (see the scatter kernel's
            # note on the flagtree masked-store defect), then reduce the
            # per-program counts into ``total_count``.
            _masked_select_backward_count_kernel[(num_programs,)](
                mask,
                part_sums,
                n_elements,
                num_blocks,
                num_blocks_per_row,
                BLOCK_SIZE=block_size,
                num_warps=num_warps,
            )
            _masked_select_backward_prefix_kernel[(1,)](
                part_sums,
                total_count,
                num_programs,
                NP_BLOCK=scan_block,
                num_warps=4,
            )
            _masked_select_backward_redundant_prefix_kernel[(num_programs,)](
                grad,
                mask,
                out,
                grad.numel(),
                n_elements,
                num_blocks,
                num_blocks_per_row,
                BLOCK_SIZE=block_size,
                num_warps=num_warps,
            )
        if validate and grad.numel() < n_elements and grad.numel() < total_count.item():
            raise RuntimeError("Number of elements of source < number of ones in mask")
        return out

    with torch_device_fn.device(out.device):
        part_sums = torch.empty(num_programs, dtype=index_dtype, device=out.device)
        _masked_select_backward_count_kernel[(num_programs,)](
            mask,
            part_sums,
            n_elements,
            num_blocks,
            num_blocks_per_row,
            BLOCK_SIZE=block_size,
            num_warps=num_warps,
        )
        _masked_select_backward_prefix_kernel[(1,)](
            part_sums,
            total_count,
            num_programs,
            NP_BLOCK=scan_block,
            num_warps=4,
        )
        _masked_select_backward_scatter_kernel[(num_programs,)](
            grad,
            mask,
            part_sums,
            out,
            grad.numel(),
            n_elements,
            num_blocks,
            num_blocks_per_row,
            BLOCK_SIZE=block_size,
            num_warps=num_warps,
        )
    if validate and grad.numel() < n_elements and grad.numel() < total_count.item():
        raise RuntimeError("Number of elements of source < number of ones in mask")
    return out


def masked_select_backward(grad, input, mask):
    logger.debug("GEMS_KUNLUNXIN MASKED_SELECT_BACKWARD")

    if mask.dtype != torch.bool:
        raise RuntimeError(
            f"masked_scatter_ only supports boolean masks, but got {mask.dtype}"
        )
    if grad.dtype != input.dtype:
        raise RuntimeError(
            "masked_scatter: expected self and source to have same dtypes but got "
            f"{input.dtype} and {grad.dtype}"
        )
    if grad.device != input.device or mask.device != input.device:
        raise RuntimeError("grad, input, and mask must be on the same device")

    input_expanded, mask_expanded = _broadcast_views(input, mask)
    mask_contiguous = contiguous(mask_expanded)
    # ATen materialises a dense (contiguous) result; empty_like(preserve_format)
    # would produce an F-contiguous / mis-strided buffer on this backend.
    with torch_device_fn.device(input.device):
        result = torch.zeros(
            input_expanded.shape, dtype=input.dtype, device=input.device
        )
    if result.numel() == 0:
        return result
    if grad.numel() == 0:
        # No selected elements: the output is all zeros.  Skipping the kernels
        # also avoids a grad_numel == 0 clamp (min(x, -1) would go OOB).
        return result

    if input.is_complex():
        physical_grad = grad.conj() if grad.is_conj() else grad
        # ``.real`` / ``.imag`` are metadata views of the complex storage
        # (equivalent to indexing ``view_as_real``); no torch compute call is
        # involved and the actual gather runs in the Triton kernels above.
        real_dtype = physical_grad.real.dtype
        real = torch.empty(input_expanded.shape, dtype=real_dtype, device=grad.device)
        imag = torch.empty_like(real)
        _masked_select_backward_real(physical_grad.real, mask_contiguous, real)
        _masked_select_backward_real(
            neg(physical_grad.imag) if grad.is_conj() else physical_grad.imag,
            mask_contiguous,
            imag,
            validate=False,
        )
        copy_(result.real, real)
        copy_(result.imag, imag)
        return result
    else:
        _masked_select_backward_real(grad, mask_contiguous, result)
        return result
