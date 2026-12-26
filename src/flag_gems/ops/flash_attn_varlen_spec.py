import torch
from torch.library import Library, impl, impl_abstract

lib = Library("flag_gems", "FRAGMENT")

lib.define(
    "flash_attn_varlen_fun("
    "Tensor q, Tensor k, Tensor v, Tensor cu_q, Tensor cu_k, "
    "float softmax_scale, int num_heads, int max_seqlen_q, int max_seqlen_k, "
    "bool causal=True) -> Tensor"
)


def _offsets_to_list(offsets: torch.Tensor, name: str, batch: int, total: int):
    if offsets.ndim != 1 or offsets.numel() != batch + 1:
        raise ValueError(
            f"{name} must be 1-D with batch + 1 entries; "
            f"expected {batch + 1}, got {tuple(offsets.shape)}"
        )
    if offsets.device.type == "meta":
        raise RuntimeError("meta tensors are only supported through the fake impl")
    values = offsets.detach().to(device="cpu", dtype=torch.int64).tolist()
    if values[0] != 0 or values[-1] != total:
        raise ValueError(f"{name} must start at 0 and end at {total}; got {values}")
    if any(left > right for left, right in zip(values, values[1:])):
        raise ValueError(f"{name} must be non-decreasing; got {values}")
    return values


def _flash_attn_varlen_reference(
    q,
    k,
    v,
    cu_q,
    cu_k,
    softmax_scale,
    num_heads,
    max_seqlen_q,
    max_seqlen_k,
    causal=True,
):
    """Stable variable-length attention reference.

    q is [total_q, num_heads, head_dim]. k and v are
    [total_k, num_kv_heads, head_dim]. GQA is supported when num_heads is a
    multiple of num_kv_heads. Computation is done in float32 and the output is
    cast back to q.dtype.
    """
    if q.ndim != 3 or k.ndim != 3 or v.ndim != 3:
        raise ValueError("q, k and v must be 3-D [total_tokens, heads, head_dim]")
    if q.shape[-1] != k.shape[-1] or q.shape[-1] != v.shape[-1]:
        raise ValueError("q, k and v must have the same head_dim")
    if q.shape[0] != k.shape[0] or not torch.equal(k.shape, v.shape):
        raise ValueError("k and v must have identical shapes")
    if k.shape[0] > q.shape[0] and cu_k is None:
        raise ValueError("invalid offsets")
    if q.shape[1] != num_heads:
        raise ValueError(
            f"num_heads ({num_heads}) must match q.shape[1] ({q.shape[1]})"
        )
    if k.shape[1] <= 0 or num_heads % k.shape[1] != 0:
        raise ValueError(
            f"num_heads ({num_heads}) must be divisible by "
            f"num_kv_heads ({k.shape[1]})"
        )
    if max_seqlen_q < 0 or max_seqlen_k < 0:
        raise ValueError("max_seqlen_q and max_seqlen_k must be non-negative")

    if cu_q.ndim != 1 or cu_k.ndim != 1:
        raise ValueError("cu_q and cu_k must be 1-D tensors")
    if cu_q.numel() != cu_k.numel():
        raise ValueError("cu_q and cu_k must have the same length")

    batch = cu_q.numel() - 1
    q_offsets = _offsets_to_list(cu_q, "cu_q", batch, q.shape[0])
    k_offsets = _offsets_to_list(cu_k, "cu_k", batch, k.shape[0])

    out = torch.empty_like(q)
    group_size = num_heads // k.shape[1]

    for i in range(batch):
        q_start, q_end = q_offsets[i], q_offsets[i + 1]
        k_start, k_end = k_offsets[i], k_offsets[i + 1]
        q_len = q_end - q_start
        k_len = k_end - k_start
        if q_len > max_seqlen_q or k_len > max_seqlen_k:
            raise ValueError(
                f"sequence {i} lengths ({q_len}, {k_len}) exceed "
                f"max_seqlen_q/max_seqlen_k ({max_seqlen_q}, {max_seqlen_k})"
            )
        if q_len == 0:
            continue
        if k_len == 0:
            raise ValueError(f"sequence {i} has no keys for non-empty queries")

        # [heads, seq, dim]; float32 accumulation gives stable CPU results.
        q_i = q[q_start:q_end].transpose(0, 1).to(torch.float32)
        k_i = k[k_start:k_end].transpose(0, 1).to(torch.float32)
        v_i = v[k_start:k_end].transpose(0, 1).to(torch.float32)
        if group_size > 1:
            k_i = k_i.repeat_interleave(group_size, dim=0)
            v_i = v_i.repeat_interleave(group_size, dim=0)

        scores = torch.matmul(q_i, k_i.transpose(-1, -2)) * float(softmax_scale)
        if causal:
            mask = torch.ones(
                (q_len, k_len), dtype=torch.bool, device=scores.device
            ).triu(diagonal=1)
            scores = scores.masked_fill(mask, float("-inf"))
        probs = torch.softmax(scores, dim=-1)
        out_i = torch.matmul(probs, v_i)
        out[q_start:q_end] = out_i.transpose(0, 1).to(dtype=q.dtype)

    return out


@impl_abstract("flag_gems::flash_attn_varlen_fun")
def flash_attn_varlen_fun_abstract(
    q, k, v, cu_q, cu_k, softmax_scale, num_heads, max_seqlen_q, max_seqlen_k, causal
):
    return torch.empty_like(q)


@impl(lib, "IX")
def flash_attn_varlen_fun_impl(
    q, k, v, cu_q, cu_k, softmax_scale, num_heads, max_seqlen_q, max_seqlen_k, causal
):
    # Correctness fallback until the native FlagTree kernel is available.
    return _flash_attn_varlen_reference(
        q,
        k,
        v,
        cu_q,
        cu_k,
        softmax_scale,
        num_heads,
        max_seqlen_q,
        max_seqlen_k,
        causal,
    )


@impl(lib, "CPU")
def flash_attn_varlen_fun_cpu(
    q, k, v, cu_q, cu_k, softmax_scale, num_heads, max_seqlen_q, max_seqlen_k, causal
):
    return _flash_attn_varlen_reference(
        q,
        k,
        v,
        cu_q,
        cu_k,
        softmax_scale,
        num_heads,
        max_seqlen_q,
        max_seqlen_k,
        causal,
    )
