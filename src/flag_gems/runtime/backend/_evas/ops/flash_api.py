import logging
import math

import torch
import triton

from flag_gems.ops.flash_api import CHECK_DEVICE, fwd_params
from flag_gems.runtime import torch_device_fn
from flag_gems.utils.random_utils import philox_backend_seed_offset

from ..utils.double_die import is_double_die_enabled
from .flash_kernel import (
    block_m_splitkv_heuristic,
    block_n_splitkv_heuristic,
    flash_fwd_kernel,
    flash_fwd_splitkv_combine_kernel,
    flash_fwd_splitkv_kernel,
    flash_varlen_fwd_kernel,
    is_even_mn,
)

logger = logging.getLogger(__name__)


def mha_fwd(
    q,
    k,
    v,
    out,
    alibi_slopes,
    p_dropout,
    softmax_scale,
    is_causal,
    window_size_left,
    window_size_right,
    softcap,
    return_softmax,
    disable_splitkv=False,
):
    logger.debug("GEMS_EVAS MHA_FWD")
    CHECK_DEVICE(q), CHECK_DEVICE(k), CHECK_DEVICE(v)
    q_dtype = q.dtype
    q_device = q.device
    assert q_dtype in (
        torch.float16,
        torch.bfloat16,
    ), "FlashAttention only support fp16 and bf16 data type"
    assert q_dtype == k.dtype
    assert q_dtype == v.dtype
    assert q.stride(-1) == 1, "Input tensor must have contiguous last dimension"
    assert k.stride(-1) == 1, "Input tensor must have contiguous last dimension"
    assert v.stride(-1) == 1, "Input tensor must have contiguous last dimension"
    batch_size, seqlen_q, num_heads, head_size = q.size()
    _, seqlen_k, num_heads_k, _ = k.size()

    if out is not None:
        assert out.stride(-1) == 1
        assert out.dtype == q.dtype
        assert out.size() == (batch_size, seqlen_q, num_heads, head_size)
        CHECK_DEVICE(out)

    assert head_size % 8 == 0, "head_size must be a multiple of 8"
    assert num_heads % num_heads_k == 0
    if window_size_left >= seqlen_k and window_size_right >= seqlen_q:
        window_size_left = window_size_right = -1
    if seqlen_q == 1 and alibi_slopes is None:
        is_causal = False
    if is_causal:
        window_size_right = 0

    is_causal = window_size_left < 0 and window_size_right == 0
    is_local = window_size_left >= 0 and window_size_right >= 0
    seqlenq_ngroups_swapped = (
        seqlen_q == 1
        and alibi_slopes is None
        and num_heads > num_heads_k
        and window_size_left < 0
        and window_size_right < 0
        and p_dropout == 0
    )
    q_groups = num_heads // num_heads_k

    if seqlenq_ngroups_swapped:
        q = q.reshape(batch_size, num_heads_k, q_groups, head_size).transpose(1, 2)
        seqlen_q = q_groups
        num_heads = num_heads_k

    round_multiple = lambda x, m: (x + m - 1) // m * m
    head_size_rounded = round_multiple(head_size, 32)
    seqlen_q_rounded = round_multiple(seqlen_q, 128)
    seqlen_k_rounded = round_multiple(seqlen_k, 32)

    assert head_size <= 256
    assert head_size == head_size_rounded

    def splits_heuristic(num_tasks, num_sms, n_blocks):
        n_waves = triton.cdiv(num_tasks, num_sms)
        efficiency = (num_tasks / num_sms) / n_waves
        if efficiency > 0.8 or n_waves > 1:
            return 1
        return min(
            triton.cdiv(n_blocks, 2),
            int(math.floor(1.0 / efficiency)),
            num_sms,
        )

    with torch_device_fn.device(q_device):
        lse = torch.empty(
            (batch_size, num_heads, seqlen_q), dtype=torch.float, device=q_device
        )

        if out is not None:
            if seqlenq_ngroups_swapped:
                out = out.reshape(
                    batch_size, num_heads_k, q_groups, head_size
                ).transpose(1, 2)
        else:
            out = torch.empty_like(q, dtype=v.dtype)

        if p_dropout > 0:
            is_dropout = True
            increment = batch_size * num_heads * 32
            philox_seed, philox_offset = philox_backend_seed_offset(increment)
            philox_args = torch.tensor(
                [philox_seed, philox_offset], dtype=torch.int64, device=q_device
            )
        else:
            is_dropout = False
            philox_args = torch.empty((2,), dtype=torch.int64, device=q_device)

        p_dropout = 1 - p_dropout
        p_dropout_in_uint8_t = math.floor(p_dropout * 255.0)
        rp_dropout = 1.0 / p_dropout

        if return_softmax:
            assert is_dropout, "Only supported with non-zero dropout."
            p = torch.empty(
                (batch_size, num_heads, seqlen_q_rounded, seqlen_k_rounded),
                device=q_device,
            )
        else:
            p = torch.empty((), device=q_device)

        log2e = 1.4426950408889634074
        if softcap > 0.0:
            is_softcap = True
            adjusted_scale_softmax = softcap
            adjusted_softcap = softmax_scale / softcap
            adjusted_scale_softmax_log2e = softcap * log2e
        else:
            is_softcap = False
            adjusted_softcap = 0.0
            adjusted_scale_softmax = softmax_scale
            adjusted_scale_softmax_log2e = softmax_scale * log2e

        if alibi_slopes is not None:
            assert alibi_slopes.device == q_device
            assert alibi_slopes.dtype == torch.float
            assert alibi_slopes.stride(-1) == 1
            assert alibi_slopes.shape in (
                (num_heads,),
                (batch_size, num_heads),
            )
            alibi_slopes_batch_stride = (
                alibi_slopes.stride(0) if alibi_slopes.ndim == 2 else 0
            )
            is_alibi = True
        else:
            alibi_slopes_batch_stride = 0
            is_alibi = False

        params = fwd_params(
            q,
            k,
            v,
            out,
            p,
            lse,
            q.stride(-3),
            k.stride(-3),
            v.stride(-3),
            q.stride(-2),
            k.stride(-2),
            v.stride(-2),
            out.stride(-3),
            out.stride(-2),
            q.stride(0),
            k.stride(0),
            v.stride(0),
            out.stride(0),
            False,
            None,
            False,
            None,
            False,
            None,
            batch_size,
            0,
            num_heads,
            num_heads_k,
            num_heads // num_heads_k,
            seqlen_q,
            seqlen_k,
            seqlen_q_rounded,
            seqlen_k_rounded,
            head_size,
            head_size_rounded,
            is_softcap,
            adjusted_softcap,
            adjusted_scale_softmax,
            adjusted_scale_softmax_log2e,
            is_dropout,
            p_dropout,
            rp_dropout,
            p_dropout_in_uint8_t,
            philox_args,
            return_softmax,
            is_causal,
            is_local,
            window_size_left,
            window_size_right,
            seqlenq_ngroups_swapped,
            False,
            is_alibi,
            alibi_slopes,
            alibi_slopes_batch_stride,
            0,
            None,
            0,
            0,
            0,
        )

        def dispatch():
            block_k = triton.next_power_of_2(head_size)
            if not is_dropout and not is_local and not disable_splitkv:
                block_m = block_m_splitkv_heuristic(head_size, seqlen_q)
                num_tasks = batch_size * num_heads * triton.cdiv(seqlen_q, block_m)
                block_n = block_n_splitkv_heuristic(head_size)
                num_blocks = triton.cdiv(seqlen_k, block_n)
                num_splits = splits_heuristic(num_tasks, 16, num_blocks)

                if num_splits > 1:
                    logger.debug("kernel: flash_fwd_splitkv")
                    even_mn = is_even_mn(
                        seqlen_q,
                        seqlen_k,
                        block_m,
                        block_n,
                        window_size_left,
                        window_size_right,
                    )
                    if q_device.type == "lpu" and is_double_die_enabled():
                        lse_splits = torch.ops.lpu.empty_with_format(
                            [num_splits, batch_size, num_heads, seqlen_q],
                            dtype=torch.float,
                            device=q_device,
                            split_dim=None,
                            die_affinity=0,
                        )
                        out_splits = torch.ops.lpu.empty_with_format(
                            [num_splits, batch_size, num_heads, seqlen_q, head_size],
                            dtype=torch.float,
                            device=q_device,
                            split_dim=None,
                            die_affinity=0,
                        )
                    else:
                        lse_splits = torch.empty(
                            (num_splits, batch_size, num_heads, seqlen_q),
                            dtype=torch.float,
                            device=q_device,
                        )
                        out_splits = torch.empty(
                            (
                                num_splits,
                                batch_size,
                                num_heads,
                                seqlen_q,
                                head_size,
                            ),
                            dtype=torch.float,
                            device=q_device,
                        )
                    grid = (
                        triton.cdiv(seqlen_q, block_m),
                        num_splits,
                        batch_size * num_heads,
                    )
                    params.o_ptr = out_splits
                    params.softmax_lse_ptr = lse_splits
                    flash_fwd_splitkv_kernel[grid](
                        *params.args(),
                        IS_EVEN_MN=even_mn,
                        PRE_LOAD_V=True,
                        blocks_per_split=triton.cdiv(num_blocks, num_splits),
                        BLOCK_M=block_m,
                        BLOCK_N=block_n,
                        BLOCK_K=block_k,
                        num_warps=1,
                        num_stages=1,
                    )

                    combine_block_m = (
                        4 if head_size >= 128 else 8 if head_size >= 64 else 16
                    )
                    grid = (
                        triton.cdiv(batch_size * num_heads * seqlen_q, combine_block_m),
                    )
                    flash_fwd_splitkv_combine_kernel[grid](
                        out_ptr=out,
                        lse_ptr=lse,
                        head_size=head_size,
                        out_split_stride=out_splits.stride(0),
                        lse_split_stride=lse_splits.stride(0),
                        out_b_stride=out.stride(0),
                        out_s_stride=out.stride(-3),
                        out_h_stride=out.stride(-1),
                        out_splits_ptr=out_splits,
                        lse_splits_ptr=lse_splits,
                        n_splits=num_splits,
                        BLOCK_M=combine_block_m,
                        BLOCK_K=block_k,
                        q_total=batch_size * num_heads * seqlen_q,
                        MAX_N_SPLITS=triton.next_power_of_2(num_splits),
                        num_warps=1,
                        num_stages=1,
                    )
                    return

            logger.debug("kernel: flash_fwd")
            block_m = 16 if seqlen_q <= 16 else (32 if seqlen_q <= 32 else 64)
            block_n = 64
            even_mn = is_even_mn(
                seqlen_q,
                seqlen_k,
                block_m,
                block_n,
                window_size_left,
                window_size_right,
            )
            grid = (
                triton.cdiv(seqlen_q, block_m),
                num_heads,
                batch_size,
            )
            flash_fwd_kernel[grid](
                *params.args(),
                IS_EVEN_MN=even_mn,
                PRE_LOAD_V=False,
                BLOCK_M=block_m,
                BLOCK_N=block_n,
                BLOCK_K=block_k,
                num_warps=1,
                num_stages=1,
            )

        dispatch()

        if seqlenq_ngroups_swapped:
            out = out.transpose(1, 2).reshape(
                (batch_size, 1, num_heads_k * seqlen_q, head_size)
            )
            q = q.transpose(1, 2).reshape(
                (batch_size, 1, num_heads_k * seqlen_q, head_size)
            )
            lse = lse.reshape((batch_size, num_heads_k * seqlen_q, 1))

        unused = torch.empty((), dtype=torch.int64, device=q_device)

    return out, q, k, v, lse, philox_args, unused, p


def _ensure_varlen_index_tensor(t, device):
    if t is None:
        return None
    if t.device != device or t.dtype != torch.int32 or not t.is_contiguous():
        t = t.to(device=device, dtype=torch.int32).contiguous()
    return t


def _mha_varlan_fwd_evas(
    q,
    k,
    v,
    out,
    lse,
    cu_seqlens_q,
    cu_seqlens_k,
    seqused_k,
    leftpad_k,
    page_table,
    alibi_slopes,
    max_seqlen_q,
    max_seqlen_k,
    p_dropout,
    softmax_scale,
    zero_tensors,
    is_causal,
    window_size_left,
    window_size_right,
    softcap,
    return_softmax,
    gen,
    num_splits=0,
):
    del gen
    if num_splits > 0:
        raise RuntimeError("num_splits > 0 is not implemented in GEMS.")
    CHECK_DEVICE(q), CHECK_DEVICE(k), CHECK_DEVICE(v)
    q_device = q.device
    q_dtype = q.dtype
    assert q_dtype in (
        torch.float16,
        torch.bfloat16,
    ), "FlashAttention only support fp16 and bf16 data type"
    assert q_dtype == k.dtype == v.dtype
    assert q.ndim == 3
    assert q.stride(-1) == 1, "Input tensor must have contiguous last dimension"
    assert k.stride(-1) == 1, "Input tensor must have contiguous last dimension"
    assert v.stride(-1) == 1, "Input tensor must have contiguous last dimension"
    assert leftpad_k is None, "leftpad_k is not supported"

    cu_seqlens_q = _ensure_varlen_index_tensor(cu_seqlens_q, q_device)
    cu_seqlens_k = _ensure_varlen_index_tensor(cu_seqlens_k, q_device)
    seqused_k = _ensure_varlen_index_tensor(seqused_k, q_device)
    is_paged = page_table is not None
    if is_paged:
        page_table = _ensure_varlen_index_tensor(page_table, q_device)
    else:
        page_table = torch.empty((0, 0), device=q_device, dtype=torch.int32)

    if cu_seqlens_k is None:
        cu_seqlens_k = torch.empty_like(cu_seqlens_q)

    total_q, num_heads, head_size = q.shape
    num_heads_k = k.shape[2] if is_paged else k.shape[1]
    batch_size = cu_seqlens_q.numel() - 1
    block_size = k.shape[1] if is_paged else 1
    num_pages = k.shape[0] if is_paged else 0

    assert num_heads > 0
    assert head_size <= 256 and head_size % 8 == 0
    assert num_heads % num_heads_k == 0
    assert k.shape == v.shape and k.stride() == v.stride()
    assert cu_seqlens_q.shape == (batch_size + 1,)
    assert cu_seqlens_k.shape == (batch_size + 1,)
    if is_paged:
        assert k.shape == (num_pages, block_size, num_heads_k, head_size)
    if seqused_k is not None:
        assert seqused_k.shape == (batch_size,)
    if out is not None:
        assert out.shape == q.shape and out.dtype == q.dtype
        assert out.stride(-1) == 1
        CHECK_DEVICE(out)
    if lse is not None:
        assert lse.shape == (num_heads, total_q)
        assert lse.dtype == torch.float32
        CHECK_DEVICE(lse)

    if max_seqlen_q == 1 and alibi_slopes is None:
        is_causal = False
    if is_causal:
        window_size_right = 0
    if window_size_left >= max_seqlen_k:
        window_size_left = -1
    if window_size_right >= max_seqlen_k:
        window_size_right = -1
    is_local = window_size_left >= 0

    if softcap > 0.0:
        assert p_dropout == 0, "dropout is not supported when softcap is enabled"

    round_multiple = lambda x, m: (x + m - 1) // m * m
    head_size_rounded = round_multiple(head_size, 32) if head_size <= 192 else 256
    seqlen_q_rounded = round_multiple(max_seqlen_q, 128)
    seqlen_k_rounded = round_multiple(max_seqlen_k, 32)
    # seqlen_k in the EVAS varlen kernel is only an upper bound clamp when
    # per-sequence lengths come from seqused_k or cu_seqlens_k; quantizing to
    # seqlen_k_rounded avoids recompiling on every single decode step.
    seqlen_k_bound = (
        seqlen_k_rounded
        if (seqused_k is not None or cu_seqlens_k is not None)
        else max_seqlen_k
    )

    log2e = 1.4426950408889634074
    if softcap > 0.0:
        is_softcap = True
        adjusted_scale_softmax = softcap
        adjusted_softcap = softmax_scale / softcap
        adjusted_scale_softmax_log2e = softcap * log2e
    else:
        is_softcap = False
        adjusted_softcap = 0.0
        adjusted_scale_softmax = softmax_scale
        adjusted_scale_softmax_log2e = softmax_scale * log2e

    if alibi_slopes is not None:
        assert alibi_slopes.device == q_device
        assert alibi_slopes.dtype == torch.float32
        assert alibi_slopes.stride(-1) == 1
        assert alibi_slopes.shape in (
            (num_heads,),
            (batch_size, num_heads),
        )
        alibi_slopes_batch_stride = (
            alibi_slopes.stride(0) if alibi_slopes.ndim == 2 else 0
        )
        is_alibi = True
    else:
        alibi_slopes = torch.empty((0,), dtype=torch.float32, device=q_device)
        alibi_slopes_batch_stride = 0
        is_alibi = False

    with torch_device_fn.device(q_device):
        output = out if out is not None else torch.empty_like(q, dtype=v.dtype)
        softmax_lse = (
            lse
            if lse is not None
            else torch.empty((num_heads, total_q), dtype=torch.float32, device=q_device)
        )

        if total_q == 0:
            unused = torch.empty((), dtype=torch.int64, device=q_device)
            p = torch.empty((), device=q_device)
            return output, q, k, v, softmax_lse, unused, unused, p

        if p_dropout > 0:
            is_dropout = True
            increment = batch_size * num_heads * 32
            seed, offset = philox_backend_seed_offset(increment)
            philox_args = torch.tensor(
                [seed, offset], dtype=torch.int64, device=q_device
            )
        else:
            is_dropout = False
            philox_args = torch.empty((2,), dtype=torch.int64, device=q_device)

        keep_probability = 1.0 - p_dropout
        p_dropout_in_uint8_t = math.floor(keep_probability * 255.0)
        rp_dropout = 1.0 / keep_probability
        if return_softmax:
            assert is_dropout, "Only supported with non-zero dropout."
            p = torch.empty(
                (batch_size, num_heads, seqlen_q_rounded, seqlen_k_rounded),
                device=q_device,
            )
        else:
            p = torch.empty((), device=q_device)

        if zero_tensors:
            output.zero_()
            softmax_lse.fill_(float("-inf"))

        block_m = 16 if max_seqlen_q <= 16 else (32 if max_seqlen_q <= 32 else 64)
        block_n = 64
        block_k = triton.next_power_of_2(head_size)
        grid = (
            triton.cdiv(max_seqlen_q, block_m),
            batch_size,
            num_heads,
        )

        logger.debug(
            "Running EVAS flash_varlen_fwd_kernel with BLOCK_M=%s BLOCK_N=%s BLOCK_K=%s",
            block_m,
            block_n,
            block_k,
        )
        flash_varlen_fwd_kernel[grid](
            q,
            k,
            v,
            output,
            p,
            softmax_lse,
            q.stride(-3),
            k.stride(-3),
            v.stride(-3),
            q.stride(-2),
            k.stride(-2),
            v.stride(-2),
            output.stride(-3),
            output.stride(-2),
            q.stride(0),
            k.stride(0),
            v.stride(0),
            output.stride(0),
            True,
            cu_seqlens_q,
            seqused_k is None,
            cu_seqlens_k,
            seqused_k is not None,
            seqused_k if seqused_k is not None else cu_seqlens_k,
            batch_size,
            num_pages,
            num_heads,
            num_heads_k,
            num_heads // num_heads_k,
            max_seqlen_q,
            seqlen_k_bound,
            seqlen_q_rounded,
            seqlen_k_rounded,
            head_size,
            head_size_rounded,
            is_softcap,
            adjusted_softcap,
            adjusted_scale_softmax,
            adjusted_scale_softmax_log2e,
            is_dropout,
            keep_probability,
            rp_dropout,
            p_dropout_in_uint8_t,
            philox_args,
            return_softmax,
            is_causal,
            is_local,
            window_size_left,
            window_size_right,
            False,
            is_paged,
            is_alibi,
            alibi_slopes,
            alibi_slopes_batch_stride,
            total_q,
            page_table,
            page_table.stride(0) if is_paged else 0,
            block_size,
            k.stride(0) if is_paged else 0,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            BLOCK_K=block_k,
            num_warps=1,
            num_stages=1,
        )

        unused = torch.empty((), dtype=torch.int64, device=q_device)

    return output, q, k, v, softmax_lse, philox_args, unused, p


def mha_varlan_fwd(
    q,
    k,
    v,
    out,
    cu_seqlens_q,
    cu_seqlens_k,
    seqused_k,
    leftpad_k,
    page_table,
    alibi_slopes,
    max_seqlen_q,
    max_seqlen_k,
    p_dropout,
    softmax_scale,
    zero_tensors,
    is_causal,
    window_size_left,
    window_size_right,
    softcap,
    return_softmax,
    gen,
    num_splits=0,
):
    logger.debug("GEMS_EVAS MHA_VARLAN_FWD")
    return _mha_varlan_fwd_evas(
        q,
        k,
        v,
        out,
        None,
        cu_seqlens_q,
        cu_seqlens_k,
        seqused_k,
        leftpad_k,
        page_table,
        alibi_slopes,
        max_seqlen_q,
        max_seqlen_k,
        p_dropout,
        softmax_scale,
        zero_tensors,
        is_causal,
        window_size_left,
        window_size_right,
        softcap,
        return_softmax,
        gen,
        num_splits=num_splits,
    )


def mha_varlan_fwd_opt(
    q,
    k,
    v,
    out,
    lse,
    cu_seqlens_q,
    cu_seqlens_k,
    seqused_k,
    leftpad_k,
    page_table,
    alibi_slopes,
    max_seqlen_q,
    max_seqlen_k,
    p_dropout,
    softmax_scale,
    zero_tensors,
    is_causal,
    window_size_left,
    window_size_right,
    softcap,
    return_softmax,
    gen,
):
    logger.debug("GEMS_EVAS MHA_VARLAN_FWD_OPT")
    return _mha_varlan_fwd_evas(
        q,
        k,
        v,
        out,
        lse,
        cu_seqlens_q,
        cu_seqlens_k,
        seqused_k,
        leftpad_k,
        page_table,
        alibi_slopes,
        max_seqlen_q,
        max_seqlen_k,
        p_dropout,
        softmax_scale,
        zero_tensors,
        is_causal,
        window_size_left,
        window_size_right,
        softcap,
        return_softmax,
        gen,
    )


__all__ = ["mha_fwd", "mha_varlan_fwd", "mha_varlan_fwd_opt"]
