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

import flag_gems
from flag_gems import runtime
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry, libtuner
from flag_gems.utils.device_info import get_sm_count

logger = logging.getLogger(__name__)

BIAS_NONE = 0
BIAS_VECTOR = 1
BIAS_GROUPED = 2


@triton.jit
def _decode_e4m3(bits, FNUZ: tl.constexpr):
    # Load FP8 storage as bytes: several backends cannot represent FP8 pointers.
    bits = bits.to(tl.int32)
    exponent = (bits >> 3) & 15
    mantissa = bits & 7
    if FNUZ:
        power = ((exponent + 119) << 23).to(tl.float32, bitcast=True)
        subnormal = mantissa.to(tl.float32) * 0.0009765625
        is_nan = bits == 128
    else:
        power = ((exponent + 120) << 23).to(tl.float32, bitcast=True)
        subnormal = mantissa.to(tl.float32) * 0.001953125
        is_nan = (bits & 127) == 127
    value = tl.where(exponent == 0, subnormal, power * (1.0 + mantissa * 0.125))
    value = tl.where((bits & 128) != 0, -value, value)
    return tl.where(is_nan, float("nan"), value).to(tl.float16)


@triton.jit
def _decode_e4m3_tensor(X, Y, N: tl.constexpr, FNUZ: tl.constexpr, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    bits = tl.load(X + offsets, offsets < N, other=0)
    tl.store(Y + offsets, _decode_e4m3(bits, FNUZ), offsets < N)


def get_autotune_config():
    configs = runtime.get_tuned_config("scaled_grouped_mm")
    if configs:
        return configs

    return [
        triton.Config(
            {"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 64},
            num_stages=3,
            num_warps=4,
        ),
        triton.Config(
            {"BLOCK_M": 64, "BLOCK_N": 128, "BLOCK_K": 64},
            num_stages=3,
            num_warps=4,
        ),
        triton.Config(
            {"BLOCK_M": 128, "BLOCK_N": 64, "BLOCK_K": 64},
            num_stages=3,
            num_warps=4,
        ),
        triton.Config(
            {"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 64},
            num_stages=3,
            num_warps=4,
        ),
    ]


@libentry()
@libtuner(
    configs=get_autotune_config(),
    key=["M", "N", "K", "A_IS_2D", "B_IS_2D"],
    warmup=2,
    rep=4,
)
@triton.jit
def scaled_grouped_mm_kernel(
    A,
    B,
    ScaleA,
    ScaleB,
    Offs,
    Bias,
    C,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    NUM_GROUPS: tl.constexpr,
    stride_ag: tl.constexpr,
    stride_am: tl.constexpr,
    stride_ak: tl.constexpr,
    stride_bg: tl.constexpr,
    stride_bk: tl.constexpr,
    stride_bn: tl.constexpr,
    stride_cg: tl.constexpr,
    stride_cm: tl.constexpr,
    stride_cn: tl.constexpr,
    stride_sag: tl.constexpr,
    stride_sbg: tl.constexpr,
    A_IS_2D: tl.constexpr,
    B_IS_2D: tl.constexpr,
    BIAS_MODE: tl.constexpr,
    E4M3: tl.constexpr,
    FNUZ: tl.constexpr,
    IS_FP8: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    total_grid = tl.num_programs(axis=0).to(tl.int64)
    tile_idx = tl.program_id(axis=0).to(tl.int64)
    zero = tl.full((), 0, dtype=tl.int64)
    iterated_tiles = zero
    offset_end = zero

    for group_idx in tl.range(NUM_GROUPS):
        m_start = zero
        n_start = zero
        k_start = zero
        m_size = tl.full((), M, dtype=tl.int64)
        n_size = tl.full((), N, dtype=tl.int64)
        k_size = tl.full((), K, dtype=tl.int64)
        scale_a_start = zero
        scale_b_start = zero

        if A_IS_2D or B_IS_2D:
            offset_start = offset_end
            offset_end = tl.load(Offs + group_idx).to(tl.int64)
            group_size = offset_end - offset_start

            if A_IS_2D and not B_IS_2D:
                m_start = offset_start
                m_size = group_size
                scale_a_start = offset_start
            elif not A_IS_2D and B_IS_2D:
                n_start = offset_start
                n_size = group_size
                scale_b_start = offset_start
            else:
                k_start = offset_start
                k_size = group_size
                scale_a_start = group_idx * M
                scale_b_start = group_idx * N
        else:
            scale_a_start = group_idx * stride_sag
            scale_b_start = group_idx * stride_sbg

        num_m_tiles = tl.cdiv(m_size, BLOCK_M)
        num_n_tiles = tl.cdiv(n_size, BLOCK_N)
        num_tiles = num_m_tiles * num_n_tiles
        current_problem_end = iterated_tiles + num_tiles

        if tile_idx >= iterated_tiles and tile_idx < current_problem_end:
            loop_count = (current_problem_end - tile_idx + total_grid - 1) // total_grid
            for _ in tl.range(loop_count):
                tile_idx_in_group = tile_idx - iterated_tiles
                pid_m = tile_idx_in_group % num_m_tiles
                pid_n = tile_idx_in_group // num_m_tiles

                offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
                offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
                offs_k = tl.arange(0, BLOCK_K)

                acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
                # Static trip count: a loop-carried ``acc += tl.dot`` inside a
                # *dynamic* K loop is miscompiled on gcu400 once the tiles
                # reach 64 (the partial sums come back mangled).  K blocks
                # beyond a smaller group's k_size stay fully masked and now
                # contribute exact zeros.
                for k_block in tl.static_range((K + BLOCK_K - 1) // BLOCK_K):
                    k_offset = k_block * BLOCK_K
                    group_offs_k = k_offset + offs_k
                    a_ptrs = (
                        A
                        + (0 if A_IS_2D else group_idx * stride_ag)
                        + (m_start + offs_m[:, None]) * stride_am
                        + (k_start + group_offs_k[None, :]) * stride_ak
                    )
                    b_ptrs = (
                        B
                        + (0 if B_IS_2D else group_idx * stride_bg)
                        + (k_start + group_offs_k[:, None]) * stride_bk
                        + (n_start + offs_n[None, :]) * stride_bn
                    )
                    a_mask = (offs_m[:, None] < m_size) & (
                        group_offs_k[None, :] < k_size
                    )
                    b_mask = (group_offs_k[:, None] < k_size) & (
                        offs_n[None, :] < n_size
                    )
                    a = tl.load(a_ptrs, mask=a_mask, other=0.0)
                    b = tl.load(b_ptrs, mask=b_mask, other=0.0)
                    if E4M3:
                        a = _decode_e4m3(a, FNUZ)
                        b = _decode_e4m3(b, FNUZ)
                    # gcu400 does not reliably zero the masked lanes of a
                    # strided load feeding tl.dot: an un-cleared NaN bit in the
                    # padded K tail turns the whole output tile into NaN on
                    # some allocator histories (measured on the reduction
                    # addressing case: 3/15 elements NaN).  An fp8 select would
                    # link against the non-PIC ``tops_select_v1_fp8e4m3fn``
                    # (ld.lld relocation error), so the clear is for the
                    # non-fp8 dtypes only -- the fp8 dot keeps the masked-load
                    # ``other=0.0`` behaviour.
                    if not IS_FP8:
                        a = tl.where(a_mask, a, 0.0)
                        b = tl.where(b_mask, b, 0.0)
                    acc += tl.dot(a, b, out_dtype=tl.float32, allow_tf32=False)

                if A_IS_2D:
                    scale_a = tl.load(
                        ScaleA + scale_a_start + offs_m[:, None],
                        mask=offs_m[:, None] < m_size,
                        other=0.0,
                    )
                else:
                    scale_a = tl.load(
                        ScaleA + group_idx * stride_sag + offs_m[:, None],
                        mask=offs_m[:, None] < m_size,
                        other=0.0,
                    )

                if B_IS_2D:
                    scale_b = tl.load(
                        ScaleB + scale_b_start + offs_n[None, :],
                        mask=offs_n[None, :] < n_size,
                        other=0.0,
                    )
                else:
                    scale_b = tl.load(
                        ScaleB + group_idx * stride_sbg + offs_n[None, :],
                        mask=offs_n[None, :] < n_size,
                        other=0.0,
                    )

                c = acc * scale_a * scale_b

                if BIAS_MODE == 1:
                    if B_IS_2D and not A_IS_2D:
                        bias_offset = n_start
                    else:
                        bias_offset = 0
                    bias = tl.load(
                        Bias + bias_offset + offs_n[None, :],
                        mask=offs_n[None, :] < n_size,
                        other=0.0,
                    )
                    c += bias
                elif BIAS_MODE == 2:
                    bias = tl.load(
                        Bias + group_idx * N + offs_n[None, :],
                        mask=offs_n[None, :] < n_size,
                        other=0.0,
                    )
                    c += bias

                c_mask = (offs_m[:, None] < m_size) & (offs_n[None, :] < n_size)
                if A_IS_2D != B_IS_2D:
                    c_ptrs = (
                        C
                        + (m_start + offs_m[:, None]) * stride_cm
                        + (n_start + offs_n[None, :]) * stride_cn
                    )
                else:
                    c_ptrs = (
                        C
                        + group_idx * stride_cg
                        + offs_m[:, None] * stride_cm
                        + offs_n[None, :] * stride_cn
                    )
                tl.store(c_ptrs, c, mask=c_mask)
                tile_idx += total_grid

        iterated_tiles = current_problem_end


def _float8_dtypes():
    return tuple(
        getattr(torch, name)
        for name in (
            "float8_e4m3fn",
            "float8_e5m2",
            "float8_e4m3fnuz",
            "float8_e5m2fnuz",
        )
        if hasattr(torch, name)
    )


def _is_float8_dtype(dtype):
    return dtype in _float8_dtypes()


def _default_out_dtype(dtype):
    if _is_float8_dtype(dtype):
        return torch.bfloat16
    return dtype


def _check_dims(mat_a, mat_b):
    if mat_a.dim() not in (2, 3):
        raise RuntimeError("mat_a has to be 2D or 3D")
    if mat_b.dim() not in (2, 3):
        raise RuntimeError("mat_b has to be 2D or 3D")
    if mat_a.dtype != mat_b.dtype:
        raise RuntimeError(
            f"mat_a and mat_b must have the same dtype, got {mat_a.dtype} and {mat_b.dtype}"
        )


def _check_offsets(offs, need_offsets, num_groups):
    if need_offsets:
        if offs is None:
            raise RuntimeError("offs must be provided when either input is 2D")
        if offs.dim() != 1:
            raise RuntimeError("offs has to be 1D")
        if offs.dtype != torch.int32:
            raise RuntimeError("offs has to be int32")
        if offs.numel() != num_groups:
            raise RuntimeError(
                f"offs length must match the group count, got {offs.numel()} and {num_groups}"
            )
        return offs.contiguous()

    if offs is not None:
        raise RuntimeError("offs must be None when both inputs are 3D")
    return None


def _resolve_shapes(mat_a, mat_b, offs):
    a_is_2d = mat_a.dim() == 2
    b_is_2d = mat_b.dim() == 2
    need_offsets = a_is_2d or b_is_2d

    if a_is_2d:
        M, K = mat_a.shape
    else:
        num_groups_a, M, K = mat_a.shape

    if b_is_2d:
        BK, N = mat_b.shape
    else:
        num_groups_b, BK, N = mat_b.shape

    if K != BK:
        raise RuntimeError(
            f"mat_a and mat_b shapes cannot be multiplied ({K} and {BK})"
        )

    if need_offsets:
        if a_is_2d and b_is_2d:
            num_groups = offs.numel() if offs is not None else 0
            out_shape = (num_groups, M, N)
        elif a_is_2d:
            num_groups = num_groups_b
            out_shape = (M, N)
        else:
            num_groups = num_groups_a
            out_shape = (M, N)
    else:
        if num_groups_a != num_groups_b:
            raise RuntimeError(
                f"matrix batch sizes have to match, got {num_groups_a} and {num_groups_b}"
            )
        num_groups = num_groups_a
        out_shape = (num_groups, M, N)

    offs = _check_offsets(offs, need_offsets, num_groups)
    return a_is_2d, b_is_2d, num_groups, M, N, K, out_shape, offs


def _normalize_scale(scale, mat, *, dim, num_groups, scale_multiplier, name):
    if scale.dtype != torch.float32:
        raise RuntimeError(f"{name} must be a float32 tensor")

    if mat.dim() == 2:
        expected = mat.shape[dim] * scale_multiplier
        if scale.dim() != 1 or scale.numel() != expected:
            raise RuntimeError(f"{name} must be a 1D tensor with length {expected}")
        return scale.reshape(expected).contiguous()

    expected_shape = (num_groups, mat.shape[1 + dim])
    if scale.dim() != 2 or tuple(scale.shape) != expected_shape:
        raise RuntimeError(f"{name} must have shape {expected_shape}")
    return scale.contiguous()


def _normalize_bias(bias, *, a_is_2d, b_is_2d, num_groups, N):
    if bias is None:
        return None, BIAS_NONE

    if bias.dim() == 1 and bias.numel() == N:
        return bias.contiguous(), BIAS_VECTOR

    can_use_grouped_bias = not (b_is_2d and not a_is_2d)
    if can_use_grouped_bias and bias.numel() == num_groups * N:
        return bias.reshape(num_groups, N).contiguous(), BIAS_GROUPED

    expected = f"({N},)"
    if can_use_grouped_bias:
        expected = f"{expected} or ({num_groups}, {N})"
    raise RuntimeError(f"bias must have shape {expected}")


def _native_e4m3_dot(dtype, device):
    # FP8 storage/casts alone do not imply a working FP8 dot instruction.
    if dtype == getattr(torch, "float8_e4m3fn", None):
        if runtime.device.vendor_name == "nvidia":
            return torch.cuda.get_device_capability(device) >= (8, 9)
        if runtime.device.vendor_name == "mthreads":
            # MUSA capability is vendor-specific; S5000 reports (3, 1).
            return torch_device_fn.get_device_capability(device) == (3, 1)
        if runtime.device.vendor_name == "hygon":
            arch = torch.cuda.get_device_properties(device).gcnArchName.split(":")[0]
            return arch == "gfx936"
        if runtime.device.vendor_name == "enflame":
            # GCU400 lowers float8_e4m3fn tl.dot to hardware and accumulates
            # in FP32 exactly.  Feeding FP8 pointers straight to the dot is
            # both exact and ~2x faster than decoding the bytes in-kernel.
            # e4m3fnuz does not compile here, so it keeps the decode path.
            return True
    if torch.version.hip and dtype == getattr(torch, "float8_e4m3fnuz", None):
        arch = torch.cuda.get_device_properties(device).gcnArchName.split(":")[0]
        return arch in ("gfx940", "gfx941", "gfx942")
    return False


def _supports_triton_dot(dtype):
    return dtype in (torch.float16, torch.bfloat16, torch.float32) or _is_float8_dtype(
        dtype
    )


def _scale_and_add_bias(out, scale_a, scale_b, bias, out_dtype):
    out = out * scale_a * scale_b
    if bias is not None:
        out = out + bias
    return out.to(out_dtype)


def _scaled_grouped_mm_fallback(
    mat_a,
    mat_b,
    scale_a,
    scale_b,
    offs,
    bias,
    out_dtype,
    a_is_2d,
    b_is_2d,
    num_groups,
):
    out_chunks = []
    starts = [0]
    if offs is not None:
        starts += offs.detach().cpu().tolist()

    if a_is_2d and not b_is_2d:
        for group_idx in range(num_groups):
            m_start, m_end = starts[group_idx], starts[group_idx + 1]
            chunk = mat_a[m_start:m_end].float().mm(mat_b[group_idx].float())
            chunk_bias = None
            if bias is not None:
                chunk_bias = bias if bias.dim() == 1 else bias[group_idx]
            out_chunks.append(
                _scale_and_add_bias(
                    chunk,
                    scale_a[m_start:m_end].reshape(-1, 1),
                    scale_b[group_idx].reshape(1, -1),
                    chunk_bias,
                    out_dtype,
                )
            )
        return flag_gems.cat(out_chunks, dim=0)

    if not a_is_2d and b_is_2d:
        for group_idx in range(num_groups):
            n_start, n_end = starts[group_idx], starts[group_idx + 1]
            chunk = mat_a[group_idx].float().mm(mat_b[:, n_start:n_end].float())
            chunk_bias = bias[n_start:n_end] if bias is not None else None
            out_chunks.append(
                _scale_and_add_bias(
                    chunk,
                    scale_a[group_idx].reshape(-1, 1),
                    scale_b[n_start:n_end].reshape(1, -1),
                    chunk_bias,
                    out_dtype,
                )
            )
        return flag_gems.cat(out_chunks, dim=1)

    if a_is_2d and b_is_2d:
        scale_a = scale_a.reshape(num_groups, mat_a.shape[0])
        scale_b = scale_b.reshape(num_groups, mat_b.shape[1])
        for group_idx in range(num_groups):
            k_start, k_end = starts[group_idx], starts[group_idx + 1]
            chunk = mat_a[:, k_start:k_end].float().mm(mat_b[k_start:k_end].float())
            chunk_bias = None
            if bias is not None:
                chunk_bias = bias if bias.dim() == 1 else bias[group_idx]
            out_chunks.append(
                _scale_and_add_bias(
                    chunk,
                    scale_a[group_idx].reshape(-1, 1),
                    scale_b[group_idx].reshape(1, -1),
                    chunk_bias,
                    out_dtype,
                )
            )
        return flag_gems.stack(out_chunks, dim=0)

    for group_idx in range(num_groups):
        chunk = mat_a[group_idx].float().mm(mat_b[group_idx].float())
        chunk_bias = None
        if bias is not None:
            chunk_bias = bias if bias.dim() == 1 else bias[group_idx]
        out_chunks.append(
            _scale_and_add_bias(
                chunk,
                scale_a[group_idx].reshape(-1, 1),
                scale_b[group_idx].reshape(1, -1),
                chunk_bias,
                out_dtype,
            )
        )
    return flag_gems.stack(out_chunks, dim=0)


def scaled_grouped_mm(
    self,
    mat2,
    scale_a,
    scale_b,
    offs=None,
    bias=None,
    scale_result=None,
    out_dtype=None,
    use_fast_accum=False,
):
    logger.debug("GEMS_ENFLAME_GCU400 SCALED_GROUPED_MM")
    if scale_result is not None:
        raise RuntimeError("scale_result is not supported for scaled_grouped_mm")

    _check_dims(self, mat2)
    (
        a_is_2d,
        b_is_2d,
        num_groups,
        M,
        N,
        K,
        out_shape,
        offs,
    ) = _resolve_shapes(self, mat2, offs)

    output_dtype = out_dtype or _default_out_dtype(self.dtype)
    scale_multiplier = num_groups if a_is_2d and b_is_2d else 1
    scale_a = _normalize_scale(
        scale_a,
        self,
        dim=0,
        num_groups=num_groups,
        scale_multiplier=scale_multiplier,
        name="scale_a",
    )
    scale_b = _normalize_scale(
        scale_b,
        mat2,
        dim=1,
        num_groups=num_groups,
        scale_multiplier=scale_multiplier,
        name="scale_b",
    )
    bias, bias_mode = _normalize_bias(
        bias, a_is_2d=a_is_2d, b_is_2d=b_is_2d, num_groups=num_groups, N=N
    )

    if not _supports_triton_dot(self.dtype):
        return _scaled_grouped_mm_fallback(
            self,
            mat2,
            scale_a,
            scale_b,
            offs,
            bias,
            output_dtype,
            a_is_2d,
            b_is_2d,
            num_groups,
        )

    # Both operands reach tl.dot as row-major [tile_rows, tile_k] / [tile_k,
    # tile_cols] loads, so the innermost stride has to be 1.  Strided loads are
    # otherwise fine, but on GCU400 a reduction-major operand (e.g. a
    # transposed B, stride(K)=1 with stride(N)=K) keeps the out-of-range lanes
    # of the masked tail K tile alive: tl.dot then reduces those lanes into
    # every output column, so a K=65/N=5 transposed-B probe returned NaN for
    # column 4.  Normalize that layout on the host instead of paying for a
    # pointer clamp in the tile address, which downgrades the 2D DMA path.
    if self.stride(-1) != 1:
        self = self.contiguous()
    if mat2.stride(-1) != 1:
        mat2 = mat2.contiguous()

    e4m3 = self.dtype in tuple(
        getattr(torch, name)
        for name in ("float8_e4m3fn", "float8_e4m3fnuz")
        if hasattr(torch, name)
    )
    fnuz = self.dtype == getattr(torch, "float8_e4m3fnuz", None)
    e4m3 = e4m3 and not _native_e4m3_dot(self.dtype, self.device)
    if e4m3:
        self = self.view(torch.uint8)
        mat2 = mat2.view(torch.uint8)
        if runtime.device.vendor_name in ("iluvatar", "enflame"):
            # CoreX 4.4 and GCU400 both miscompile byte decoding fused into
            # the dot loop.  The very same bytes decoded by a standalone pass
            # and fed to the dot as FP16 match a float32 reference exactly,
            # while decoding them inside the k-loop does not.
            #
            # On GCU400 the split is the reduction length, not the group
            # count: K=64 is exact, while K=65, 96, 128, 256 and 512 return
            # NaN or denormals.  It reproduces with a single group and with
            # both K-major and C-contiguous B, so neither the group-offset
            # addressing nor the second operand's layout is involved.
            # Materialize FP16 on device first in both cases.
            #
            # e4m3fn no longer reaches this code on GCU400 -- it takes the
            # native FP8 dot path instead (see _native_e4m3_dot).  This is
            # what keeps e4m3fnuz, whose dot does not compile here, correct.
            decoded = []
            with torch_device_fn.device(self.device):
                for operand in (self, mat2):
                    storage = operand.contiguous()
                    result = torch.empty(
                        storage.shape, dtype=torch.float16, device=storage.device
                    )
                    if storage.numel():
                        _decode_e4m3_tensor[(triton.cdiv(storage.numel(), 256),)](
                            storage, result, storage.numel(), fnuz, 256
                        )
                    decoded.append(result)
            self, mat2 = decoded
            e4m3 = False

    out = torch.empty(out_shape, dtype=output_dtype, device=self.device)
    if out.numel() == 0:
        return out

    stride_ag = self.stride(0) if not a_is_2d else 0
    stride_am = self.stride(-2)
    stride_ak = self.stride(-1)
    stride_bg = mat2.stride(0) if not b_is_2d else 0
    stride_bk = mat2.stride(-2)
    stride_bn = mat2.stride(-1)
    stride_cg = out.stride(0) if out.dim() == 3 else 0
    stride_cm = out.stride(-2)
    stride_cn = out.stride(-1)
    stride_sag = scale_a.stride(0) if scale_a.dim() == 2 else 0
    stride_sbg = scale_b.stride(0) if scale_b.dim() == 2 else 0

    grid = (get_sm_count(),)
    with torch_device_fn.device(self.device):
        scaled_grouped_mm_kernel[grid](
            self,
            mat2,
            scale_a,
            scale_b,
            offs,
            bias,
            out,
            M,
            N,
            K,
            num_groups,
            stride_ag,
            stride_am,
            stride_ak,
            stride_bg,
            stride_bk,
            stride_bn,
            stride_cg,
            stride_cm,
            stride_cn,
            stride_sag,
            stride_sbg,
            A_IS_2D=a_is_2d,
            B_IS_2D=b_is_2d,
            BIAS_MODE=bias_mode,
            E4M3=e4m3,
            FNUZ=fnuz,
            IS_FP8=_is_float8_dtype(self.dtype),
        )
    return out
