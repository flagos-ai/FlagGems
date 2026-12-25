import logging
import math

import torch
import triton
import triton.language as tl

from flag_gems.ops.sparse_sampled_addmm import _grad_to_dense, _sample_grad_kernel
from flag_gems.ops.sparse_sampled_addmm import (
    _SparseSampledAddmm as _CommonSparseSampledAddmm,
)
from flag_gems.runtime import device as runtime_device
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry
from flag_gems.utils import triton_lang_extension as ext

from .bmm import _SAFE_FALLBACK_CONFIG, _clamp_tile, _select_gemm_config

logger = logging.getLogger(__name__)


_SAMPLED_ADDMM_DTYPES = {
    torch.float16,
    torch.bfloat16,
    torch.float32,
    torch.float64,
}


def _broadcast_sparse_csr(input, shape):
    if input.shape == shape:
        # torch_gcu's sparse CSR front end leaks freshly allocated index buffers
        # (~nnz * 8 bytes) per call; indices are read-only, so share them.
        return torch.sparse_csr_tensor(
            input.crow_indices(),
            input.col_indices(),
            input.values().clone(),
            size=input.shape,
            dtype=input.dtype,
            device=input.device,
        )
    if input.dim() != 2 or shape[-2:] != input.shape:
        raise RuntimeError(
            f"sparse_sampled_addmm: Cannot broadcast CSR tensor of shape "
            f"{tuple(input.shape)} to {tuple(shape)}"
        )
    M, N = input.shape
    batch_shape = shape[:-2]
    B = math.prod(batch_shape)
    nnz = input._nnz()

    crow = (
        input.crow_indices()
        .unsqueeze(0)
        .expand(B, M + 1)
        .reshape(batch_shape + (M + 1,))
        .contiguous()
    )
    col = (
        input.col_indices()
        .unsqueeze(0)
        .expand(B, nnz)
        .reshape(batch_shape + (nnz,))
        .contiguous()
    )
    val = (
        input.values()
        .unsqueeze(0)
        .expand(B, nnz)
        .reshape(batch_shape + (nnz,))
        .contiguous()
    )
    return torch.sparse_csr_tensor(
        crow, col, val, size=shape, dtype=input.dtype, device=input.device
    )


def _prepare_sparse_csr_parts(input, shape):
    """Index/value tensors of ``_broadcast_sparse_csr(input, shape)``, uninitialized values.

    The dense gather writes every value slot from ``input.values()`` directly, so
    cloning/broadcasting the input values into the fresh output first only adds a
    copy kernel and host overhead.  Returning the parts separately also lets the
    caller build the ``torch.sparse_csr_tensor`` wrapper after the kernels are
    launched, so that host-side construction overlaps with device execution.
    """
    if input.shape == shape:
        return (
            input.crow_indices(),
            input.col_indices(),
            torch.empty(input.values().shape, dtype=input.dtype, device=input.device),
        )
    if input.dim() != 2 or shape[-2:] != input.shape:
        raise RuntimeError(
            f"sparse_sampled_addmm: Cannot broadcast CSR tensor of shape "
            f"{tuple(input.shape)} to {tuple(shape)}"
        )
    M, N = input.shape
    batch_shape = shape[:-2]
    B = math.prod(batch_shape)
    nnz = input._nnz()

    crow = (
        input.crow_indices()
        .unsqueeze(0)
        .expand(B, M + 1)
        .reshape(batch_shape + (M + 1,))
        .contiguous()
    )
    col = (
        input.col_indices()
        .unsqueeze(0)
        .expand(B, nnz)
        .reshape(batch_shape + (nnz,))
        .contiguous()
    )
    val = torch.empty(batch_shape + (nnz,), dtype=input.dtype, device=input.device)
    return crow, col, val


def _broadcast_values(input, shape):
    """Values of ``_broadcast_sparse_csr(input, shape)`` without building a CSR.

    The out variant only has to seed ``out.values()`` with the structural values of
    ``input`` (they carry the ``beta * input`` term of the epilogue); its indices are
    already given by ``out``.  Rebuilding the whole sparse tensor there is not just
    redundant work: constructing ``torch.sparse_csr_tensor`` from freshly allocated
    index/value tensors leaks device memory in the torch_gcu front end, about
    ``nnz * 8`` bytes per call, which exhausts the device after a few hundred
    benchmark iterations on the large shapes.
    """
    if input.shape == shape:
        return input.values()
    nnz = input._nnz()
    batch_shape = shape[:-2]
    num_batches = math.prod(batch_shape)
    # Same expansion as the sparse broadcast: one shared pattern over the batch.
    return (
        input.values()
        .unsqueeze(0)
        .expand(num_batches, nnz)
        .reshape(batch_shape + (nnz,))
    )


# GCU limits one grid dimension to 65535 programs.
_MAX_GRID_1D = 65535

# GCU400 topology: 24 SIPs with at most two resident programs per SIP.
_GRID_CAP = 48

# Budget for the batch-wide slot map.  A ``B x M x N`` int32 map removes the
# per-batch launch sequence, but the largest benchmark shapes would need about 1 GB
# for it, so beyond this budget the map is rebuilt once per batch instead.  The
# budget is deliberately below the point where a batch-wide launch starts to lose:
# at 4096^3 the whole batch no longer fits in cache, and one launch over all
# batches measured 2.3x slower than the per-batch sequence (100.6ms vs 41.0ms).
_SLOT_MAP_BUDGET_BYTES = 128 << 20

# Budget for the dense scratch buffer of the two-stage epilogue.  The dense path
# (coalesced tile store, then a value-order fold) is cheaper than the per-nonzero
# scatter at every benchmarked shape; it is bounded only by device memory, and the
# largest case (16 x 4096^3, fp32 scratch) needs 1 GiB of the 144 GiB board.
_DENSE_EPI_BUDGET_BYTES = 2 << 30


@libentry()
@triton.jit(
    do_not_specialize=[
        "alpha",
        "beta",
        "stride_mat1_b",
        "stride_mat1_m",
        "stride_mat2_b",
        "stride_mat2_k",
    ]
)
def sparse_sampled_addmm_kernel(
    mat1_ptr,
    mat2_ptr,
    idx_ptr,
    val_ptr,
    alpha,
    beta,
    M,
    N,
    K,
    stride_mat1_b,
    stride_mat1_m,
    stride_mat2_b,
    stride_mat2_k,
    stride_val_b,
    dense_ptr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    TILES_PER_BATCH: tl.constexpr,
    DENSE_EPI: tl.constexpr,
    GROUP_M: tl.constexpr,
    EVEN: tl.constexpr,
    IS_FP64: tl.constexpr,
    MANUAL_DOT: tl.constexpr,
    WARP_SPECIALIZE: tl.constexpr,
    BATCHES: tl.constexpr,
):
    """One output tile of ``mat1 @ mat2``, scattered onto the structural nonzeros.

    ``sampled_addmm`` only keeps the product at the structural nonzeros of the
    sparse operand, so ``idx_ptr`` maps every tile position to its value slot (-1
    outside the pattern) and the tile result is written selectively.  The dense
    product is computed with ``tl.dot`` on ``make_block_ptr`` tiles, matching the
    backend ``bmm`` kernel's matrix-unit path; a per-nonzero gather formulation
    is 6x slower here (the gathered ``mat2`` column is a scattered access), and
    the structural sparsity of the benchmark shapes (10%) is far too low for a
    sparse-only sweep to pay off.

    The tile walk mirrors the backend ``bmm`` kernel: a persistent grid-stride
    loop over ``(batch, tile)``, ``GROUP_M`` swizzle for L2 reuse, and a static
    ``EVEN`` branch so the K loop keeps its software pipeline instead of
    degrading ``tl.dot`` to scalar math.
    """
    pid = tl.program_id(0)
    num_programs = tl.num_programs(0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    total_tiles = TILES_PER_BATCH * BATCHES

    for tile_id in tl.range(
        pid, total_tiles, num_programs, warp_specialize=WARP_SPECIALIZE
    ):
        pid_b = tile_id // TILES_PER_BATCH
        pid_local = tile_id % TILES_PER_BATCH

        # Grouped ordering: consecutive programs stay inside a GROUP_M-tall row
        # band so the shared ``mat2`` block of that band is reused from cache
        # before eviction.
        width = GROUP_M * num_pid_n
        group_id = pid_local // width
        first_pid_m = group_id * GROUP_M
        group_size = min(num_pid_m - first_pid_m, GROUP_M)
        pid_m = first_pid_m + (pid_local % group_size)
        pid_n = (pid_local % width) // group_size

        a_bp = tl.make_block_ptr(
            base=mat1_ptr + pid_b * stride_mat1_b,
            shape=(M, K),
            strides=(stride_mat1_m, 1),
            offsets=((pid_m * BLOCK_M).to(tl.int32), 0),
            block_shape=(BLOCK_M, BLOCK_K),
            order=(1, 0),
        )
        b_bp = tl.make_block_ptr(
            base=mat2_ptr + pid_b * stride_mat2_b,
            shape=(K, N),
            strides=(stride_mat2_k, 1),
            offsets=(0, (pid_n * BLOCK_N).to(tl.int32)),
            block_shape=(BLOCK_K, BLOCK_N),
            order=(1, 0),
        )

        acc_dtype = tl.float64 if IS_FP64 else tl.float32
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=acc_dtype)
        # EVEN is a compile-time constant: when M/N/K are all multiples of the
        # selected tiles the masks are dropped entirely, which is what keeps
        # tl.dot on the matrix units.
        if EVEN:
            for k in range(0, tl.cdiv(K, BLOCK_K)):
                a = tl.load(a_bp)
                b_val = tl.load(b_bp)
                if IS_FP64:
                    if MANUAL_DOT:
                        acc += tl.sum(a[:, :, None] * b_val[None, :, :], axis=1)
                    else:
                        acc += tl.dot(a, b_val, allow_tf32=False)
                else:
                    acc += tl.dot(a, b_val, out_dtype=tl.float32, allow_tf32=False)
                a_bp = tl.advance(a_bp, (0, BLOCK_K))
                b_bp = tl.advance(b_bp, (BLOCK_K, 0))
        else:
            for k in range(0, tl.cdiv(K, BLOCK_K)):
                a = tl.load(a_bp, boundary_check=(0, 1), padding_option="zero")
                b_val = tl.load(b_bp, boundary_check=(0, 1), padding_option="zero")
                if IS_FP64:
                    if MANUAL_DOT:
                        acc += tl.sum(a[:, :, None] * b_val[None, :, :], axis=1)
                    else:
                        acc += tl.dot(a, b_val, allow_tf32=False)
                else:
                    acc += tl.dot(a, b_val, out_dtype=tl.float32, allow_tf32=False)
                a_bp = tl.advance(a_bp, (0, BLOCK_K))
                b_bp = tl.advance(b_bp, (BLOCK_K, 0))

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_m_batch = pid_b * M + offs_m

        if DENSE_EPI:
            # Write the whole tile: the store is fully coalesced and the
            # value-order gather runs afterwards (see
            # ``_csr_dense_gather_kernel``).  Scattering the tile straight onto
            # the value slots instead costs one dependent random access per
            # nonzero and measured 60% of the runtime on the mid shapes.
            dense_ptrs = dense_ptr + offs_m_batch[:, None] * N + offs_n[None, :]
            if EVEN:
                tl.store(dense_ptrs, acc)
            else:
                tl.store(
                    dense_ptrs,
                    acc,
                    mask=(offs_m[:, None] < M) & (offs_n[None, :] < N),
                )
        else:
            # Epilogue: only the structural nonzeros of this tile are written
            # back.
            tile_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
            if EVEN:
                idx = tl.load(idx_ptr + offs_m_batch[:, None] * N + offs_n[None, :])
            else:
                idx = tl.load(
                    idx_ptr + offs_m_batch[:, None] * N + offs_n[None, :],
                    mask=tile_mask,
                    other=-1,
                )
            sampled_mask = idx >= 0

            # Value slots are local to the batch, so only the value vector needs
            # the batch offset (a scalar add on the gather offsets, outside the
            # dot path).
            val_offs = pid_b * stride_val_b + idx
            old = tl.load(val_ptr + val_offs, mask=sampled_mask, other=0.0)
            new = alpha * acc + beta * old.to(acc_dtype)
            tl.store(val_ptr + val_offs, new.to(old.dtype), mask=sampled_mask)


@libentry()
@triton.jit
def _csr_row_index_kernel(
    crow_ptr,
    rowid_ptr,
    rows_per_batch,
    num_batches,
    stride_crow_b,
    stride_rowid_b,
    BLOCK: tl.constexpr,
    ROWS: tl.constexpr,
):
    """Fill the row id of every value slot of the CSR pattern, in value order."""
    pid = tl.program_id(0)
    num_programs = tl.num_programs(0)

    total_rows = rows_per_batch * num_batches
    total_groups = tl.cdiv(total_rows, ROWS)
    offs = tl.arange(0, BLOCK)
    for gid in tl.range(pid, total_groups, num_programs):
        grs = gid * ROWS + tl.arange(0, ROWS)
        valid = grs < total_rows
        b = grs // rows_per_batch
        r = grs - b * rows_per_batch
        crow_idx = b * stride_crow_b + r
        lo = tl.load(crow_ptr + crow_idx, mask=valid, other=0).to(tl.int32)
        hi = tl.load(crow_ptr + crow_idx + 1, mask=valid, other=0).to(tl.int32)
        run = hi - lo
        max_run = tl.max(run)
        rid_base = b[:, None] * stride_rowid_b + lo[:, None]
        tgt = r[:, None] + tl.zeros((ROWS, BLOCK), tl.int32)
        for off in tl.range(0, max_run, BLOCK):
            e = off + offs
            mask = valid[:, None] & (e[None, :] < run[:, None])
            tl.store(rowid_ptr + rid_base + e[None, :], tgt, mask=mask)


@libentry()
@triton.jit(do_not_specialize=["alpha", "beta"])
def _csr_dense_gather_kernel(
    col_ptr,
    rowid_ptr,
    val_ptr,
    in_val_ptr,
    dense_ptr,
    alpha,
    beta,
    N,
    rows_per_batch,
    nnz,
    num_batches,
    stride_col_b,
    stride_rowid_b,
    stride_val_b,
    stride_in_val_b,
    BLOCK: tl.constexpr,
):
    """Fold the dense product back onto the CSR values, in value order.

    Chunks of consecutive value slots are processed in one vector step, so the
    stores are coalesced and the dense reads are the only strided access.  The
    row of each slot is taken from ``rowid_ptr`` (``_csr_row_index_kernel``).
    The ``old`` term is read from ``in_val_ptr`` (the input values, whose batch
    stride may be 0 for a broadcast input), so the output values never need to be
    pre-seeded with a copy of the input values.
    """
    pid = tl.program_id(0)
    num_programs = tl.num_programs(0)

    chunks_per_batch = tl.cdiv(nnz, BLOCK)
    total_chunks = chunks_per_batch * num_batches
    for gid in tl.range(pid, total_chunks, num_programs):
        b = gid // chunks_per_batch
        cid = gid - b * chunks_per_batch
        e = cid * BLOCK + tl.arange(0, BLOCK)
        mask = e < nnz
        c = tl.load(col_ptr + b * stride_col_b + e, mask=mask, other=0)
        r = tl.load(rowid_ptr + b * stride_rowid_b + e, mask=mask, other=0)
        old = tl.load(in_val_ptr + b * stride_in_val_b + e, mask=mask, other=0.0)
        d_idx = (b * rows_per_batch + r).to(tl.int64) * N + c
        prod = tl.load(dense_ptr + d_idx, mask=mask, other=0.0)
        res = alpha * prod + beta * old.to(prod.dtype)
        tl.store(val_ptr + b * stride_val_b + e, res.to(old.dtype), mask=mask)


@libentry()
@triton.jit
def _csr_value_index_kernel(
    crow_ptr,
    col_ptr,
    idx_ptr,
    N,
    rows_per_batch,
    num_batches,
    stride_crow_b,
    stride_col_b,
    BLOCK: tl.constexpr,
):
    """Scatter the value slot of every structural nonzero into the slot map.

    The map is pre-cleared to -1 by the caller: a bulk elementwise clear runs at
    streaming bandwidth, while clearing row-by-row here was 2x slower overall (the
    per-row stores stay tiny).  Rows of all batches are strided over the grid, so
    the launch stays inside the per-dimension program limit for tall operands and
    the batch loop disappears.
    """
    pid = ext.program_id(0)
    num_programs = ext.num_programs(0)

    total_rows = rows_per_batch * num_batches
    for gr in tl.range(pid, total_rows, num_programs):
        b = gr // rows_per_batch
        r = gr - b * rows_per_batch
        crow_b = crow_ptr + b * stride_crow_b
        row_start = tl.load(crow_b + r).to(tl.int32)
        row_end = tl.load(crow_b + r + 1).to(tl.int32)
        out_base = idx_ptr + gr.to(tl.int64) * N

        for estart in tl.range(row_start, row_end, BLOCK):
            e = estart + tl.arange(0, BLOCK)
            mask = e < row_end
            c = tl.load(col_ptr + b * stride_col_b + e, mask=mask, other=0)
            tl.store(out_base + c, e, mask=mask)


def _select_kernel_config(B, M, N, K, dtype):
    """Tile shape for the sampled product.

    The dense product is the same GEMM that ``bmm`` runs, so the sampled addmm
    reuses the backend GEMM tile table (swept per shape tier on GCU400) and
    the same persistent-grid matrix-unit path instead of duplicating a second,
    hand-picked configuration.  On the saturated fp32 band a 256-deep K block
    keeps the matrix-unit loop deep enough (measured on the benchmark shapes).
    """
    block_m, block_n, block_k, num_warps, num_stages, even = _select_gemm_config(
        B, M, N, K, dtype
    )
    if dtype == torch.float32 and block_m == 128 and block_n == 256 and K % 256 == 0:
        block_k = 256
    tiles = triton.cdiv(M, block_m) * triton.cdiv(N, block_n)
    even = M % block_m == 0 and N % block_n == 0 and K % block_k == 0
    return block_m, block_n, block_k, num_warps, num_stages, even, tiles


def _sparse_sampled_addmm_impl(input, mat1, mat2, *, beta=1.0, alpha=1.0, out=None):
    if input.layout != torch.sparse_csr:
        raise RuntimeError(
            f"sparse_sampled_addmm: Expected input to have sparse csr layout, "
            f"but got {input.layout}"
        )
    if mat1.layout != torch.strided:
        raise RuntimeError(
            f"sparse_sampled_addmm: Expected mat1 to have strided layout, "
            f"but got {mat1.layout}"
        )
    if mat2.layout != torch.strided:
        raise RuntimeError(
            f"sparse_sampled_addmm: Expected mat2 to have strided layout, "
            f"but got {mat2.layout}"
        )
    if out is not None and out.layout != torch.sparse_csr:
        raise RuntimeError(
            f"sparse_sampled_addmm: Expected out to have sparse csr layout, "
            f"but got {out.layout}"
        )

    if input.dtype not in _SAMPLED_ADDMM_DTYPES:
        raise RuntimeError(
            f"sparse_sampled_addmm: Expected input to be floating-point, "
            f"but got {input.dtype}"
        )
    if input.dtype != mat1.dtype or input.dtype != mat2.dtype:
        raise RuntimeError(
            f"sparse_sampled_addmm: Expected all inputs to have the same dtype, "
            f"but got input={input.dtype}, mat1={mat1.dtype}, mat2={mat2.dtype}"
        )

    if input.dense_dim() != 0:
        raise RuntimeError("sparse_sampled_addmm: Expected non-hybrid input tensor")
    if out is not None and out.dense_dim() != 0:
        raise RuntimeError("sparse_sampled_addmm: Expected non-hybrid out tensor")

    if mat1.dim() < 2 or mat2.dim() < 2:
        raise RuntimeError(
            "sparse_sampled_addmm: Expected mat1 and mat2 to be at least 2-D matrices"
        )

    batch_dims = mat1.shape[:-2]
    M, K = mat1.shape[-2:]
    N = mat2.shape[-1]

    if mat2.shape[:-2] != batch_dims:
        raise RuntimeError(
            "sparse_sampled_addmm: Expected mat1 and mat2 to have the same batch size"
        )
    if input.dim() > 2 and input.shape[:-2] != batch_dims:
        raise RuntimeError(
            "sparse_sampled_addmm: Expected input and mat1 to have the same batch size"
        )
    if input.shape[-2] != M or input.shape[-1] != N:
        raise RuntimeError(
            "sparse_sampled_addmm: input.shape[-2:] must match (M, N) of mat1 @ mat2"
        )
    if mat2.shape[-2] != K:
        raise RuntimeError(
            "sparse_sampled_addmm: mat1 and mat2 shapes cannot be multiplied"
        )

    out_shape = batch_dims + (M, N)
    B = math.prod(batch_dims) if batch_dims else 1

    nnz_per_batch = input._nnz()
    nnz = nnz_per_batch * B

    # Two epilogues are available, picked by device-memory budget:
    #   * dense: the tile is stored into a dense ``B*M x N`` scratch buffer (fully
    #     coalesced) and ``_csr_dense_gather_kernel`` folds it onto the values in
    #     value order.  No slot map is needed at all.
    #   * slot map: the tile is scattered straight onto the value slots, which needs
    #     a ``B x M x N`` int32 map (about 1 GB at the largest shapes) plus a clear.
    # The dense scratch keeps the accumulator precision (fp32 for the 16-bit inputs)
    # so the two-stage epilogue rounds exactly once, like the fused one: a bf16
    # scratch rounded the product before ``alpha`` and failed the tight tolerances.
    if input.dtype in (torch.float16, torch.bfloat16):
        dense_dtype = torch.float32
    else:
        dense_dtype = input.dtype
    dense_epi = B * M * N * dense_dtype.itemsize <= _DENSE_EPI_BUDGET_BYTES

    out_values_seeded = True
    out_parts = None
    if out is None:
        if dense_epi:
            out_parts = _prepare_sparse_csr_parts(input, out_shape)
            out_values_seeded = False
        else:
            out = _broadcast_sparse_csr(input, out_shape)
    else:
        if out.shape != out_shape:
            raise RuntimeError(
                f"sparse_sampled_addmm: Expected out shape {out_shape}, got {out.shape}"
            )
        if out._nnz() != nnz_per_batch:
            raise RuntimeError(
                f"sparse_sampled_addmm: Expected out nnz per batch {nnz_per_batch}, "
                f"got {out._nnz()}"
            )
        if out is not input:
            out_values_seeded = False
            if not dense_epi:
                # Copy the values only: ``out`` already carries the structure, and
                # going through ``_broadcast_sparse_csr`` here would build (and leak)
                # a second sparse tensor on every call.  See ``_broadcast_values``.
                out.values().copy_(
                    _broadcast_values(input, out_shape).reshape(out.values().shape)
                )
                out_values_seeded = True

    if mat1.numel() == 0 or mat2.numel() == 0 or nnz == 0 or alpha == 0.0 or K == 0:
        if out_parts is not None:
            crow_p, col_p, val_p = out_parts
            out = torch.sparse_csr_tensor(
                crow_p,
                col_p,
                val_p,
                size=out_shape,
                dtype=input.dtype,
                device=input.device,
            )
            out_values_seeded = False
        if not out_values_seeded:
            out.values().copy_(
                _broadcast_values(input, out_shape).reshape(out.values().shape)
            )
        out.values().mul_(beta)
        return out

    mat1_f = mat1.contiguous().reshape(B, M, K)
    mat2_f = mat2.contiguous().reshape(B, K, N)
    if out_parts is None:
        val_f = out.values().reshape(B, nnz_per_batch)
    else:
        crow_p, col_p, val_p = out_parts
        val_f = val_p.reshape(B, nnz_per_batch)
    if not dense_epi:
        if out_parts is None:
            crow_2d = out.crow_indices().reshape(B, M + 1).contiguous()
            col_2d = out.col_indices().reshape(B, nnz_per_batch).contiguous()
        else:
            crow_2d = crow_p.reshape(B, M + 1).contiguous()
            col_2d = col_p.reshape(B, nnz_per_batch).contiguous()

    # Tile shape comes from the swept GEMM table (the product is a plain bmm); the
    # reduction is covered by one constexpr K block whenever K is small.
    (
        BLOCK_M,
        BLOCK_N,
        BLOCK_K,
        num_warps,
        num_stages,
        even,
        tiles_per_batch,
    ) = _select_kernel_config(B, M, N, K, input.dtype)
    is_fp64 = input.dtype == torch.float64
    manual_dot = is_fp64 and runtime_device.vendor_name == "metax"
    if manual_dot:
        BLOCK_M = min(BLOCK_M, 16)
        BLOCK_N = min(BLOCK_N, 16)
        BLOCK_K = min(BLOCK_K, 16)
        even = M % BLOCK_M == 0 and N % BLOCK_N == 0 and K % BLOCK_K == 0
    warp_specialize = (
        input.dtype in (torch.float16, torch.bfloat16)
        and not (K < 128 or (M <= 512 and N <= 512 and K <= 512))
        and even
    )
    if input.dtype == torch.float32 and BLOCK_M == 128 and BLOCK_N == 256 and even:
        warp_specialize = True

    # One launch for the whole batch needs a batch-wide addressable scratch, so it is
    # only possible while the per-batch overhead it saves is worth the footprint.
    # The dense scratch is allocated whole-batch, so with the dense epilogue a single
    # launch can address every batch; the slot map instead only pays for a grouped
    # launch while a ``B x M x N`` int32 map fits its own budget.
    if dense_epi:
        batch_grouped = B > 1
    else:
        batch_grouped = B > 1 and B * M * N * 4 <= _SLOT_MAP_BUDGET_BYTES
    num_batches = B if batch_grouped else 1
    dense_buf = None
    idx_map = None
    if dense_epi:
        dense_buf = torch.empty((B * M, N), dtype=dense_dtype, device=input.device)
    elif batch_grouped:
        idx_map = torch.empty((B, M, N), dtype=torch.int32, device=input.device)
    else:
        idx_map = torch.empty((M, N), dtype=torch.int32, device=input.device)

    grid_fill = (min(M * num_batches, _MAX_GRID_1D),)
    # Value-order fold: one chunk of consecutive slots per program step, and a
    # separate pass fills the row id of each slot (the dense fold needs it).
    rowid_rows = 16
    rowid_block = 512
    grid_rowid = (min(triton.cdiv(B * M, rowid_rows), _GRID_CAP),)
    gather_block = 1024
    grid_gather = (min(triton.cdiv(nnz_per_batch, gather_block) * B, _GRID_CAP),)

    logger.debug(
        "GEMS SPARSE_SAMPLED_ADDMM, [shape info]: batch=%s, M=%s, N=%s, K=%s, "
        "nnz=%s, BLOCK_M=%s, BLOCK_N=%s, BLOCK_K=%s, warps=%s, stages=%s, "
        "even=%s, grouped=%s, dense_epi=%s",
        B,
        M,
        N,
        K,
        nnz,
        BLOCK_M,
        BLOCK_N,
        BLOCK_K,
        num_warps,
        num_stages,
        even,
        batch_grouped,
        dense_epi,
    )

    batch_tiles = triton.cdiv(M, BLOCK_M) * triton.cdiv(N, BLOCK_N)
    total_tiles = batch_tiles * num_batches
    grid_dot = (min(total_tiles, 24 if warp_specialize else _GRID_CAP),)
    dot_launch = dict(
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        BLOCK_K=BLOCK_K,
        TILES_PER_BATCH=batch_tiles,
        DENSE_EPI=dense_epi,
        GROUP_M=4,
        EVEN=even,
        IS_FP64=is_fp64,
        MANUAL_DOT=manual_dot,
        WARP_SPECIALIZE=warp_specialize,
        BATCHES=num_batches,
        num_warps=num_warps,
        num_stages=num_stages,
    )

    def _run_dot(batch_offset, grid, launch):
        # Non-grouped launches slice one batch out (so no batch term reaches the
        # kernel); grouped launches pass the flattened operands, which the kernel
        # addresses through the batch stride.
        if batch_grouped:
            mat1_arg, mat2_arg = mat1_f, mat2_f
            val_arg = val_f
            dense_arg = dense_buf
            map_arg = idx_map if idx_map is not None else dense_buf
            stride_mat1_b = mat1_f.stride(0)
            stride_mat2_b = mat2_f.stride(0)
        else:
            mat1_arg, mat2_arg = mat1_f[batch_offset], mat2_f[batch_offset]
            val_arg = val_f[batch_offset]
            # The dense scratch is indexed by row only, so a per-batch launch takes
            # its own ``M``-row slice of it.
            dense_arg = (
                dense_buf[batch_offset * M :] if dense_buf is not None else idx_map
            )
            map_arg = idx_map if idx_map is not None else dense_arg
            stride_mat1_b = mat1_f.stride(0)
            stride_mat2_b = mat2_f.stride(0)
        return sparse_sampled_addmm_kernel[grid](
            mat1_arg,
            mat2_arg,
            map_arg,
            val_arg,
            alpha,
            beta,
            M,
            N,
            K,
            stride_mat1_b,
            mat1_f.stride(1),
            stride_mat2_b,
            mat2_f.stride(1),
            nnz_per_batch,
            dense_arg,
            **launch,
        )

    # Conservative retry used when the swept tiles do not fit the DSM budget.
    fb_m = _clamp_tile(M, _SAFE_FALLBACK_CONFIG[0])
    fb_n = _clamp_tile(N, _SAFE_FALLBACK_CONFIG[1])
    fb_k = min(_clamp_tile(K, _SAFE_FALLBACK_CONFIG[2], floor=16), 32)
    fb_tiles = triton.cdiv(M, fb_m) * triton.cdiv(N, fb_n)
    fallback_launch = dict(
        BLOCK_M=fb_m,
        BLOCK_N=fb_n,
        BLOCK_K=fb_k,
        TILES_PER_BATCH=fb_tiles,
        DENSE_EPI=dense_epi,
        GROUP_M=4,
        EVEN=(M % fb_m == 0 and N % fb_n == 0 and K % fb_k == 0),
        IS_FP64=is_fp64,
        MANUAL_DOT=manual_dot,
        WARP_SPECIALIZE=False,
        BATCHES=num_batches,
        num_warps=2,
        num_stages=1,
    )
    fallback_grid = (min(fb_tiles * num_batches, _GRID_CAP),)

    def _build_slot_map(batch_offset):
        if batch_grouped:
            idx_map.fill_(-1)
            _csr_value_index_kernel[grid_fill](
                crow_2d,
                col_2d,
                idx_map,
                N,
                M,
                B,
                crow_2d.stride(0),
                col_2d.stride(0),
                BLOCK=256,
            )
        else:
            idx_map.fill_(-1)
            _csr_value_index_kernel[grid_fill](
                crow_2d[batch_offset],
                col_2d[batch_offset],
                idx_map,
                N,
                M,
                1,
                crow_2d.stride(0),
                col_2d.stride(0),
                BLOCK=256,
            )

    with torch_device_fn.device(input.device):
        if dense_epi:
            # Launch the product first, then build the gather inputs while the
            # matrix units are busy: the remaining host work overlaps with the
            # dot kernel instead of serializing in front of it.
            if batch_grouped:
                try:
                    _run_dot(0, grid_dot, dot_launch)
                except triton.runtime.errors.OutOfResources:
                    _run_dot(0, fallback_grid, fallback_launch)
            else:
                for b in range(B):
                    try:
                        _run_dot(b, grid_dot, dot_launch)
                    except triton.runtime.errors.OutOfResources:
                        _run_dot(b, fallback_grid, fallback_launch)
            rowid_buf = torch.empty(
                (B, nnz_per_batch), dtype=torch.int32, device=input.device
            )
            if out_parts is None:
                crow_2d = out.crow_indices().reshape(B, M + 1).contiguous()
                col_2d = out.col_indices().reshape(B, nnz_per_batch).contiguous()
            else:
                crow_2d = crow_p.reshape(B, M + 1).contiguous()
                col_2d = col_p.reshape(B, nnz_per_batch).contiguous()
            in_val_f = _broadcast_values(input, out_shape).reshape(B, nnz_per_batch)
            _csr_row_index_kernel[grid_rowid](
                crow_2d,
                rowid_buf,
                M,
                B,
                crow_2d.stride(0),
                rowid_buf.stride(0),
                BLOCK=rowid_block,
                ROWS=rowid_rows,
                # The 2D grouped masked store miswrites row ids with more than one warp here.
                num_warps=1,
            )
            _csr_dense_gather_kernel[grid_gather](
                col_2d,
                rowid_buf,
                val_f,
                in_val_f,
                dense_buf,
                alpha,
                beta,
                N,
                M,
                nnz_per_batch,
                B,
                col_2d.stride(0),
                rowid_buf.stride(0),
                val_f.stride(0),
                in_val_f.stride(0),
                BLOCK=gather_block,
            )
        elif batch_grouped:
            _build_slot_map(0)
            try:
                _run_dot(0, grid_dot, dot_launch)
            except triton.runtime.errors.OutOfResources:
                _run_dot(0, fallback_grid, fallback_launch)
        else:
            for b in range(B):
                _build_slot_map(b)
                try:
                    _run_dot(b, grid_dot, dot_launch)
                except triton.runtime.errors.OutOfResources:
                    _run_dot(b, fallback_grid, fallback_launch)

    if out_parts is not None:
        # Build the wrapper after the launches so the host-side construction
        # overlaps with device execution instead of serializing in front of it.
        out = torch.sparse_csr_tensor(
            crow_p,
            col_p,
            val_p,
            size=out_shape,
            dtype=input.dtype,
            device=input.device,
        )
    return out


class _SparseSampledAddmm(_CommonSparseSampledAddmm):
    """Forward runs the shared implementation; the backward keeps the GEMMs
    on the GCU-specific Triton ``bmm``/``mul``/``sum_dim`` kernels."""

    @staticmethod
    def backward(ctx, grad_output):
        from .bmm import bmm
        from .mul import mul
        from .sum import sum_dim

        input, mat1, mat2 = ctx.saved_tensors
        grad_input = grad_mat1 = grad_mat2 = None
        if ctx.needs_input_grad[0]:
            if grad_output.layout == torch.strided:
                grad_input = mul(grad_output, ctx.beta)
            else:
                grad_input = torch.sparse_csr_tensor(
                    grad_output.crow_indices(),
                    grad_output.col_indices(),
                    mul(grad_output.values(), ctx.beta),
                    size=grad_output.shape,
                    device=input.device,
                    dtype=input.dtype,
                )
            if input.dim() == 2 and grad_output.dim() > 2:
                grad_input = sum_dim(
                    _grad_to_dense(grad_input), list(range(grad_output.dim() - 2))
                )
        if ctx.needs_input_grad[1] or ctx.needs_input_grad[2]:
            grad_dense = _grad_to_dense(grad_output)
            sampled = torch.zeros_like(grad_dense)
            rows, cols = grad_dense.shape[-2:]
            batches = math.prod(grad_dense.shape[:-2])
            pattern = _broadcast_sparse_csr(input, grad_dense.shape)
            if rows and pattern._nnz() and batches:
                with torch_device_fn.device(input.device):
                    _sample_grad_kernel[(batches * rows,)](
                        pattern.crow_indices(),
                        pattern.col_indices(),
                        grad_dense,
                        sampled,
                        rows,
                        cols,
                        pattern._nnz(),
                        BLOCK=256,
                    )
            sampled = mul(sampled, ctx.alpha).reshape(batches, rows, cols)
            if ctx.needs_input_grad[1]:
                right = mat2.reshape(batches, mat2.shape[-2], cols)
                grad_mat1 = bmm(sampled, right.transpose(-1, -2)).reshape(mat1.shape)
            if ctx.needs_input_grad[2]:
                left = mat1.reshape(batches, rows, mat1.shape[-1])
                grad_mat2 = bmm(left.transpose(-1, -2), sampled).reshape(mat2.shape)
        return grad_input, grad_mat1, grad_mat2, None, None


def sparse_sampled_addmm(input, mat1, mat2, *, beta=1.0, alpha=1.0):
    logger.debug("GEMS_ENFLAME_GCU400 SPARSE_SAMPLED_ADDMM")
    if torch.is_grad_enabled() and (
        (
            torch.is_tensor(input)
            and input.requires_grad
            and input.layout == torch.sparse_csr
        )
        or (torch.is_tensor(mat1) and mat1.requires_grad)
        or (torch.is_tensor(mat2) and mat2.requires_grad)
    ):
        return _SparseSampledAddmm.apply(input, mat1, mat2, beta, alpha)
    return _sparse_sampled_addmm_impl(input, mat1, mat2, beta=beta, alpha=alpha)


def sparse_sampled_addmm_out(input, mat1, mat2, *, beta=1.0, alpha=1.0, out=None):
    logger.debug("GEMS_ENFLAMESPARSE_SAMPLED_ADDMM_OUT")
    if out is None:
        raise TypeError("sparse_sampled_addmm(): out must be provided for out variant")
    return _sparse_sampled_addmm_impl(
        input, mat1, mat2, beta=beta, alpha=alpha, out=out
    )
