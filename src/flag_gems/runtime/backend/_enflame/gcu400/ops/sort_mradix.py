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
"""GCU400 stable sort over the last dimension via TLE-Struct + TLE-Raw.

Ported from the Enflame kurama tree
(``triton_gcu/test/triton36/python/triton/gcu_tle/raw/tops/05-sort.py``),
where it is developed and validated. Kurama is the upstream source of truth
for these kernels; keep the two copies in sync.

Level 1 keeps a row in one SIP's L1 (power-of-two rows up to 32768 lanes, and
physical-arena non-power-of-two rows up to 56832 lanes); level 2 spreads a row
over one cluster of SIPs in the cluster shared buffer up to 262144 lanes. Both
are stable LSD radix sorts using the hardware MRADIX unit from
``sort_mradix.tops``.
"""

import logging
import os
from pathlib import Path

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

_NARROW_QUERY = None


def _int64_is_narrow(t):
    """Was ``t`` allocated with narrow (compact int32) int64 storage?"""
    global _NARROW_QUERY
    if _NARROW_QUERY is None:
        try:
            from torch_gcu import _C as _gcu_c
        except ImportError:
            _gcu_c = None
        _NARROW_QUERY = getattr(_gcu_c, "_is_gcu_narrow_type", False)
    if _NARROW_QUERY:
        return bool(_NARROW_QUERY(t))
    env = os.environ.get("TORCH_GCU_ENABLE_INT64_AND_UINT64", "")
    if env in ("true", "false"):
        return env == "false"
    try:
        enabled = int(env or 0) != 0
    except ValueError:
        enabled = False
    return not enabled


def _compact_int32_view(t64):
    """Metadata-only int32 alias of a narrow int64 tensor's value row."""
    flat = t64.view(-1)
    return flat.view(torch.int32)[: flat.numel()].view(t64.shape)


class _LegacyCommonIR:
    # CommonIR drops the local_alloc mesh_share attr, so cluster rows fall into per-SIP DSM.
    def __enter__(self):
        self._state = None
        try:
            import triton.backends.enflame.compiler as _gcu_compiler
            import triton.experimental.tle.language.gpu.semantic as _tle_semantic
        except ImportError:
            return self
        self._state = (
            _tle_semantic,
            _tle_semantic.COMMON_IR_ENABLED,
            _gcu_compiler,
            getattr(_gcu_compiler, "COMMON_IR_ENABLED", False),
        )
        _tle_semantic.COMMON_IR_ENABLED = False
        _gcu_compiler.COMMON_IR_ENABLED = False
        return self

    def __exit__(self, exc_type, exc, traceback):
        if self._state is not None:
            _tle_semantic, old_semantic, _gcu_compiler, old_compiler = self._state
            _tle_semantic.COMMON_IR_ENABLED = old_semantic
            _gcu_compiler.COMMON_IR_ENABLED = old_compiler
        return False


try:
    import triton.experimental.tle.language as tle
    from triton.experimental.tle.language import raw as tle_raw
    from triton.experimental.tle.raw import dialect
    from triton.experimental.tle.raw.runtime import registry as _tle_raw_registry
    from triton.language.core import builtin

    # Being "importable on the Python side" alone does not mean TLE-Raw is
    # usable: triton's TLE python package may exist while the C++ binding
    # triton._C.libtriton.tle is missing (e.g. a PyPI triton overriding the
    # flagtree version). In that case triton.experimental.tle.raw silently
    # skips the tops backend and the @dialect(name="tops") below raises
    # KeyError, so rely on whether the dialect is actually registered.
    HAS_TLE_RAW = "tops" in _tle_raw_registry
except ImportError:  # pragma: no cover - TLE is part of the gcu400 toolchain
    HAS_TLE_RAW = False

# Largest row the level-2 cluster buffer holds; mirrored in the module below.
MAX_SORT_COLS = 262144
SUPPORTED_DTYPES = (
    torch.float32,
    torch.float16,
    torch.bfloat16,
    torch.int32,
    torch.int16,
    torch.int8,
    torch.uint8,
    torch.bool,
)


if HAS_TLE_RAW:

    DEVICE = triton.runtime.driver.active.get_active_torch_device()

    # One digit per pass.  The GCU MRADIX register is a 32-bin unit; 5 bits per
    # pass is the hardware radix width, not a free tuning knob.
    RADIX_BITS = 5

    # Warps per CTA.  S1 (L3->L1) and S3 (L1->L3) are bandwidth-bound and gain
    # nothing, but S2 -- the radix loop, and the dominating part -- is a scan +
    # histogram + rank per pass, so more warps are worth supporting.
    #
    # S2c's entry needs the whole 32-bin prefix in the sub-thread that drives
    # MRADIX (sub-thread 0), and `tl.histogram`/`tle.cumsum` keep the counts and
    # prefix one slice per sub-thread (32 bins over 4 warps = 8 each).  The entry
    # asserts `bases_dim0 >= 32`, so a sliced value must never reach it.  Rather
    # than staging the prefix in a shared row (a store + a barrier per pass),
    # `_whole_prefix` replicates it: broadcasting the 32 bins to one copy per
    # sub-thread makes every sub-thread's own buffer a whole contiguous 32-bin row
    # (`dim0 == 32` at 1, 2 and 4 warps -- measured), so the value crosses the same
    # `ptr + dim0 + stride0` ABI it does at num_warps == 1, with no staging, no
    # fence, and no kernel-side branch on the warp count.
    #
    # 1 stays the default because more warps do not pay: S1/S3 are stream copies
    # and S2 is one 32-bin scan plus a rank per pass.  Measured
    # (nw=1 -> 2 -> 4, fp32): 1024x512 0.139/0.888/0.931 ms (0.139/0.523/0.574
    # fp16), 256x4096 0.108/0.291/0.301 (0.061/0.170/0.176 fp16), 64x16384
    # 0.091/0.142/0.143 (0.056/0.086/0.086 fp16).  Rows are the parallel axis
    # (one CTA per SIP), so the row-short shapes pay the fences most.
    NUM_WARPS = 1

    # ---------------------------------------------------------------------------
    # GCU400 launch geometry and row budgets
    # ---------------------------------------------------------------------------
    # The chip is 4 clusters (SIC) of 6 SIPs each, 24 SIPs in all.  A SIP is one
    # hardware thread and the unit a plain `grid=(G,)` launch fills; a cluster is
    # the unit a `tle.device_mesh({"block_cluster": [...]})` launch fills, and on
    # that path the grid is a *cluster* count (see `L2_*` below and the skill's
    # cluster-launch reference).
    #
    # All three come from the driver, not from a hardcoded full card, for the same
    # reason `GRID_SIZE` does: CI's runner is a VM on a reduced/virtualized board,
    # which exposes fewer SIPs -- and the cluster launch has to be sized to what
    # the board actually fills.  The mapping is the driver's own: `sip_count` is the
    # total (one CTA per SIP for level 1), `multi_processor_count` is the number of
    # SICs (clusters) and `max_threads_per_multi_processor` the hardware threads per
    # SIC (SIPs per cluster, i.e. the cluster mesh width).  `main()` prints them so a
    # CI log shows the reduced-board numbers.
    _PROPS = torch.gcu.get_device_properties(DEVICE.index)
    GCU400_CLUSTERS = _PROPS.multi_processor_count  # SIC: cluster count
    GCU400_SIPS_PER_CLUSTER = _PROPS.max_threads_per_multi_processor  # SIPs / SIC

    # One CTA per SIP: MRADIX's state (mradix_w_base/offset, cntbase) is SIP-shared
    # and not reentrant, so co-resident CTAs corrupt each other's rank.  A reduced
    # or virtualized board exposes fewer SIPs than a full card (CI's runner does),
    # so take the count from the driver instead of hardcoding 24.  A
    # two-program-per-SIP schedule would need DSM <= 448KB and is not compiled
    # correctly for this kernel today either.
    GRID_SIZE = _PROPS.sip_count

    # The two memory sizes a row can live in, from the topsop GCU400 sort host
    # (`GCU_VDMEM_SIZE` / `GCU_CSB_SIZE` in
    # topsop/lib/kernel/cc_kernel/sort/sort_host_gcu400.tops): one SIP's L1 (VDMEM)
    # and one cluster's shared buffer (CSB).
    GCU400_VDMEM_BYTES = 896 * 1024  # 0xE0000
    GCU400_CSB_BYTES = 6 * 1024 * 1024  # 0x600000

    # Live 32-bit rows per sorted row: two key rows and two index rows, ping-ponged
    # across the radix passes.  This is topsop's `space_nums` (4 for a 32-bit key);
    # same divisor, same two buffers.
    SORT_ROWS_PER_ROW = 4

    def _floor_pow2(v):
        """Largest power of two ``<= v`` (``tl.arange`` needs a power-of-two extent)."""
        return 1 << (v.bit_length() - 1)

    # Largest row that fits one SIP's L1: topsop divides VDMEM by the live rows and
    # the key width (57344 elements).  Triton's `tl.arange(0, BLOCK_N)` forces a
    # power-of-two extent, so the usable ceiling is the floor power of two --
    # 32768.  That is the measured maximum too: BLOCK_N = 32768 compiles and is
    # correct, while BLOCK_N = 65536 asks for 1376256 B and fails with
    # `OutOfResources: dsm memory, Hardware limit: 917504`.
    L1_POW2_MAX = _floor_pow2(GCU400_VDMEM_BYTES // (SORT_ROWS_PER_ROW * 4))
    # Non-power-of-two L1 rows use four rank-1 physical arenas (no 2**k extent
    # check) and a tiled S1/S2c/S3 loop; the production cap measured on GCU400 is
    # 56832 lanes.  Four arenas of 56832 32-bit lanes need 4 x 227328 B (each
    # physical allocation rounds up to a 2 KiB boundary) plus the 2 KiB count cell,
    # which fits the 917504 B (896 KiB) VDMEM; the next 128-lane vector (57344)
    # asks for 919552 B and fails `OutOfResources`.  The row is rounded to whole
    # 128-lane key vectors, so the host budget check works on `n_align`.
    L1_NONPOW2_MAX = 56832
    # Legacy name kept for the L1 buffer limit documented in references/sort-l2.md;
    # the automatic level-1 route now covers the non-power-of-two path too.
    DEFAULT_MAX_BLOCK_N = L1_NONPOW2_MAX

    # ---------------------------------------------------------------------------
    # Key transform: value bits -> order preserving unsigned key
    # ---------------------------------------------------------------------------

    @triton.jit
    def _to_key(x, CANON_FLOAT: tl.constexpr = False):
        """Monotone ascending unsigned key of ``x`` (bit-exact, dtype generic).

        With CANON_FLOAT (used by argsort) floating-point inputs are first mapped to
        torch's comparison order: every NaN collapses to the positive quiet-NaN
        pattern and -0.0 collapses to +0.0, so equal keys let LSD stability match
        the stable reference order of NaN/signed-zero ties.
        """
        x_ty = x.dtype
        nbits: tl.constexpr = x_ty.primitive_bitwidth
        utype = tl.dtype(f"uint{nbits}")
        u = x.to(utype, bitcast=True)

        if CANON_FLOAT:
            if x_ty.is_floating():
                if nbits == 32:
                    MAG_MASK: tl.constexpr = 0x7FFFFFFF
                    INF_MAG: tl.constexpr = 0x7F800000
                    QUIET_NAN: tl.constexpr = 0x7FC00000
                elif x_ty.is_bf16():
                    MAG_MASK: tl.constexpr = 0x7FFF
                    INF_MAG: tl.constexpr = 0x7F80
                    QUIET_NAN: tl.constexpr = 0x7FC0
                else:
                    MAG_MASK: tl.constexpr = 0x7FFF
                    INF_MAG: tl.constexpr = 0x7C00
                    QUIET_NAN: tl.constexpr = 0x7E00
                mag = u & tl.full((1,), MAG_MASK, utype)
                u = tl.where(mag > INF_MAG, tl.full((1,), QUIET_NAN, utype), u)
                u = tl.where(mag == 0, tl.zeros((1,), utype), u)

        if x_ty.is_floating():
            hi: tl.constexpr = 1 << (nbits - 1)
            s = u >> (nbits - 1)
            m = tl.where(
                s != 0, tl.full((1,), 0xFFFFFFFF, utype), tl.full((1,), hi, utype)
            )
            u = u ^ m
        elif x_ty.is_int_signed():
            u = u ^ tl.full((1,), 1 << (nbits - 1), utype)
        return u

    @triton.jit
    def _from_key(k, out_dtype):
        """Inverse of ``_to_key`` (used to restore the value after sorting)."""
        nbits: tl.constexpr = k.dtype.primitive_bitwidth
        utype = tl.dtype(f"uint{nbits}")
        if out_dtype.is_floating():
            hi: tl.constexpr = 1 << (nbits - 1)
            s = k >> (nbits - 1)
            m = tl.where(
                s != 0, tl.full((1,), hi, utype), tl.full((1,), 0xFFFFFFFF, utype)
            )
            k = k ^ m
        elif out_dtype.is_int_signed():
            k = k ^ tl.full((1,), 1 << (nbits - 1), utype)
        return k.to(out_dtype, bitcast=True)

    # ---------------------------------------------------------------------------
    # Device unit: the stable group rank (`sort_mradix.tops`)
    # ---------------------------------------------------------------------------
    #
    # `sort_mradix.tops` is self-contained: the shared device unit and the
    # legacy L1 kernel both live in this single raw source file.
    _TOPS_DIR = Path(__file__).resolve().parent
    _SORT_TOPS = _TOPS_DIR / "sort_mradix.tops"

    #: One key vector: 128 32-bit lanes = 512 B.
    L2_VEC_LEN = 128
    VEC_LEN = tl.constexpr(L2_VEC_LEN)

    @dialect(
        name="tops",
        file=_SORT_TOPS,
        extern_func_name="stable_rank_scatter",
        deferred=True,
    )
    def _edsl_stable_rank_scatter(*args, **kwargs):
        """``stable_rank_scatter(dst0, dst1, src0, src1, bases, nvec, shift,
        radix_bits, tid)``: rank and scatter in one
        pass, so the offsets never reach a row.  L1 and L2 share this entry; ``tid``
        selects the sub-thread that drives MRADIX (0 for a single-SIP launch, the
        warp-specialize worker partition's start id for L2 S2c)."""
        ...

    @dialect(
        name="tops",
        file=_SORT_TOPS,
        extern_func_name="stable_rank_scatter_iota",
        deferred=True,
    )
    def _edsl_stable_rank_scatter_iota(*args, **kwargs):
        """``stable_rank_scatter_iota(dst0, dst1, src0, bases, nvec, idx_base,
        shift, radix_bits, tid)``: pass 0's scatter,
        where the second payload row is the identity ``idx_base + iota`` generated in
        registers instead of loaded from a staged index row."""
        ...

    @dialect(
        name="tops",
        file=_SORT_TOPS,
        extern_func_name="stable_rank_hist",
        deferred=True,
    )
    def _edsl_stable_rank_hist(*args, **kwargs):
        """``stable_rank_hist(cnt_row, keys, nvec, shift, radix_bits, tid)``:
        the 32-bin digit histogram of ``nvec`` 128-lane
        vectors, counted by the MRADIX unit (``mradix_cntbase`` ->
        ``mradix_r_base``).  One masked 32-lane vector store lands the counts.
        ``tid`` is the sub-thread that drives MRADIX -- the S2a worker partition's
        start id, the same convention as ``stable_rank_scatter``."""
        ...

    @triton.jit
    def _whole_prefix(prefix, NW: tl.constexpr, BINS: tl.constexpr):
        """Replicate a ``BINS``-bin prefix into one whole copy per sub-thread.

        ``tle.cumsum`` and ``tl.histogram`` answer one slice per sub-thread, so the
        raw rank entry -- which requires ``bases_dim0 >= BINS`` in one contiguous
        row -- would see only its own slice.  Broadcasting the value to ``NW``
        copies makes every sub-thread's buffer a whole ``BINS``-lane row, so the
        entry reads the value through the ordinary tensor operand ABI at any
        ``num_warps``.  At ``NW == 1`` the broadcast is a pure layout operation --
        one copy at zero width is the value itself, no instruction -- which is the
        default launch width.  A wider launch does materialise the copies, and that
        is still cheaper than staging the prefix in a shared row (a store plus a
        barrier).
        """
        return tl.reshape(
            tl.broadcast_to(tl.reshape(prefix, (1, BINS)), (NW, BINS)), (NW * BINS,)
        )

    @triton.jit
    def _barrier(mesh, USE_CLUSTER: tl.constexpr):
        """The ordering primitive the launch kind calls for.

        ``USE_CLUSTER`` is the L2 (cluster-launch) kernel: one program is one
        cluster of six SIPs, and ordering across them needs the block-wide
        rendezvous, ``tle.distributed_barrier(mesh)`` -> ``gcu.cluster_barrier`` ->
        ``tops_syncthreads``.  ``tl.debug_barrier`` is only ``tops_syncsubthreads``
        (the sub-threads of one SIP), so it cannot publish a histogram to the other
        five SIPs.

        The L1 kernel is a plain launch: one program is one SIP, so what its raw
        entries need is the sub-thread barrier, ``tl.debug_barrier``; it passes
        ``mesh=None`` and that path never touches the argument.

        ``USE_CLUSTER`` is a constexpr, so each kernel folds to exactly one of
        the two and no runtime branch reaches IR.  Both are also safe to call when
        the region has a single warp: ``TleToTritonGCUPass`` drops a
        ``gpu.barrier`` whose enclosing region runs on one sub-thread (the
        cluster-barrier path is unaffected -- it is a different op), so there is no
        need to guard the call sites with ``num_warps > 1``.
        """
        if USE_CLUSTER:
            tle.distributed_barrier(mesh)
        else:
            tl.debug_barrier()

    @triton.jit
    def _l2_ws_noop():
        """No-op function used as the empty default region of warp_specialize.

        An empty default region (only ``ttg.warp_yield``) marks an in-place reuse
        ``tle.gpu.warp_specialize``: worker partitions run on the kernel's own
        warps in declaration order from warp 0.  S2a and S2b+S2c need only one
        warp, so each WS has a single 1-warp work partition and the remaining
        kernel warps run the empty default region and fall through.
        """
        pass

    @triton.jit
    def _l2_s2a_ws_worker(
        mbox, ksrc, mcell, src_head, nvec, shift, TID: tl.constexpr, RADIX: tl.constexpr
    ):
        """S2a on the reuse worker partition's single sub-thread: raw MRADIX count.

        The in-place reuse worker is the first worker partition, so its start id
        is warp 0 (``TID=0``) -- the same convention ``stable_rank_scatter`` uses
        for S2c.  The remaining kernel warps run the empty default region.  The counts
        land in this SIP's mailbox cell straight out of the MRADIX registers; the
        cluster barrier after the WS makes them visible to the whole cluster.  The
        count and the scatter must walk the same ``[sip*LPS, ...)`` window (see
        ``_l2_lps``).
        """
        tle_raw.call(
            _edsl_stable_rank_hist,
            [
                tle.gpu.local_ptr(mbox, (mcell,)),
                tle.gpu.local_ptr(ksrc, (src_head,)),
                nvec,
                shift,
                RADIX,
                TID,
            ],
            output_indices=[],
        )

    @triton.jit
    def _l2_s2c_ws_worker(
        mbox,
        vsrc,
        isrc_ptr,
        vdst,
        idst,
        sip,
        src_head,
        nvec,
        TID: tl.constexpr,
        VEC_LEN: tl.constexpr,
        SIPS: tl.constexpr,
        BINS: tl.constexpr,
        SHIFT: tl.constexpr,
        RADIX: tl.constexpr,
        IOTA: tl.constexpr,
    ):
        """S2b + S2c on the reuse worker partition's single sub-thread, in Triton.

        The worker owns exactly one warp (warp 0 of the in-place reuse WS), so the
        whole 32-bin row lives on this one sub-thread: the six masked DSM loads
        from the mailbox, the two running sums (``total`` over the cluster,
        ``earlier`` over the SIPs before this one), the 32-bin exclusive prefix
        and the rank + scatter are all ordinary Triton or a single raw call.  This
        is the level-1 body's shape (``tl.histogram`` -> ``tle.cumsum`` ->
        ``stable_rank_scatter``) with the histogram replaced by the six-cell
        cluster exchange -- which is the point: a rank-1 32-lane ``tle.cumsum`` at
        ``num_warps=4`` always takes the master-thread path (``deslice`` +
        ``gpu.barrier`` + serial scan + ``slice``), but inside this one-warp
        partition it is the same single 32-lane scan level 1 uses.

        Only the MRADIX rank+scatter stays hardware, through
        ``stable_rank_scatter`` (the same entry level 1 uses): that entry's guard
        is ``subThreadIdx.x == tid`` with ``tid`` = this partition's start id,
        which is warp 0 (``TID=0``) in the in-place reuse layout.  The base
        crosses the ordinary tensor-operand ABI and, at one warp, ``dim0`` is the
        whole 32 bins, so no ``_whole_prefix`` replication is needed.

        The cluster barriers stay outside the WS: the caller publishes the mailbox
        before it and reads the scattered row after it.
        """
        blane = tl.arange(0, BINS)
        total = tl.zeros((BINS,), tl.int32)
        earlier = tl.zeros((BINS,), tl.int32)
        # Unrolled on purpose: a runtime `range` carries `total`/`earlier` through
        # loop TAR spill buffers (memref<32xi32> alloc + tar_load/tar_store per
        # iteration); `tl.static_range` turns the six cells into constant offsets
        # (`getMemRefBasePtr` strided path, `cluster-launch.md` §4.3) and keeps both
        # sums in registers.  Measured: 128x65536 f32 2.720 -> 2.600 ms (-4.4%),
        # int8 0.976 -> 0.944 ms, 64x131072 f32 -2.6%, 32x262144 f32 -1.3%.
        for j in tl.static_range(0, SIPS):
            cj = tl.load(tle.gpu.local_ptr(mbox, (j * VEC_LEN + blane,)))
            total += cj
            earlier += tl.where(j < sip, cj, 0)
        pre, _ = tle.cumsum(total, axis=0)
        bases = tle.gpu.memory_space((pre + earlier).to(tl.uint32), "register")
        if IOTA:
            # Pass 0: the index row is the identity over the whole row, so this
            # SIP's window generates `src_head + iota` instead of loading `isrc`.
            tle_raw.call(
                _edsl_stable_rank_scatter_iota,
                [
                    tle.gpu.local_ptr(vdst, (0,)),
                    tle.gpu.local_ptr(idst, (0,)),
                    tle.gpu.local_ptr(vsrc, (src_head,)),
                    bases,
                    nvec,
                    src_head,
                    SHIFT,
                    RADIX,
                    TID,
                ],
                output_indices=[],
            )
        else:
            tle_raw.call(
                _edsl_stable_rank_scatter,
                [
                    tle.gpu.local_ptr(vdst, (0,)),
                    tle.gpu.local_ptr(idst, (0,)),
                    tle.gpu.local_ptr(vsrc, (src_head,)),
                    isrc_ptr,
                    bases,
                    nvec,
                    SHIFT,
                    RADIX,
                    TID,
                ],
                output_indices=[],
            )

    # ---------------------------------------------------------------------------
    # Level 2: cluster-resident radix sort
    # ---------------------------------------------------------------------------
    #
    # A row past the L1 limit is sorted by one cluster of six SIPs.  The row lives
    # in the cluster shared buffer (CSB) instead of one SIP's L1, and every SIP
    # addresses that buffer with the same base -- which is what makes a scatter
    # compute its destination once for the whole row instead of once per SIP.
    #
    # The buffer is an ordinary `tle.gpu.alloc` row carrying the
    # `ttg.local_alloc.mesh_share` marker: the backend keeps one cluster-wide copy
    # at a constant offset instead of a per-SIP replica, and every `local_ptr` into
    # it is then the same address in all six SIPs.  The backend has shipped that
    # allocation form for a while (it is what `tle.pipe` and `tle.remote` allocate
    # through), but TLE's Python surface has no kwarg for it, so the marker is set
    # on the handle here; `_mesh_share` is the whole of the level-2-specific device
    # plumbing, and the collector that sizes the pool reads the same attribute.
    #
    # The staged steps are: S1 and S3 as Triton tile loops (`_to_key`/`_from_key`
    # plus a `tl.store`), and S2a + S2b+S2c each in a one-warp
    # `tle.gpu.warp_specialize` worker.  S2a is the raw `stable_rank_hist` count
    # entry (see the S2a block below); in S2b+S2c the only raw part is the MRADIX
    # rank+scatter entry `stable_rank_scatter` in `sort_mradix.tops` (with `tid`
    # = the partition start id).  S2a
    # counts this SIP's `[sip*LPS, ...)` window by key vector and lands the 32
    # counts in its own mailbox vector.
    # The block-wide barrier between them is Triton's own
    # `tle.distributed_barrier(mesh)`.  The six-way
    # split is plain SPMD: every SIP runs this body with the same tensor shapes and
    # takes its slice of the row from `tle.shard_id`, so no device code knows about
    # SIPs.  The six 32-bin histograms meet in a 6x32 mailbox in the same buffer,
    # one barrier apart, and S2c gets the row pointer shifted to the SIP's slice so
    # the global ranks are written exactly once.
    #
    # The buffer holds two key rows and two index rows of 32 bits, and Triton sizes
    # a shared allocation with a power-of-two shape, so the widest row is 262144
    # elements (~4 MiB); the row is rounded up to whole 512 B key vectors, so the
    # lanes in [N, N_ALIGN) are pads that sort behind every real element.
    _L2_MESH = tle.device_mesh(
        {"block_cluster": [("cluster_x", GCU400_SIPS_PER_CLUSTER)]}
    )
    # One program is one cluster, so the launch geometry is the two GCU400
    # constants above: GCU400_SIPS_PER_CLUSTER SIPs of one cluster cooperate, and
    # GCU400_CLUSTERS programs cover the whole card; more programs only queue
    # behind them.  Both come from the driver, so a reduced board launches fewer
    # (see the constants' comment).
    L2_SIPS = GCU400_SIPS_PER_CLUSTER
    # Constexpr copy of the cluster width for device code: `@triton.jit` globals
    # must be `tl.constexpr` instances, and the host keeps the plain int.
    L2_SIPS_CONST = tl.constexpr(L2_SIPS)
    L2_BLOCKS = GCU400_CLUSTERS
    # Mailbox cells: the cluster's SIP count rounded up to a power of two (six on a
    # full card, so eight).  A power-of-two extent is what Triton needs for the
    # allocation; the cells past `L2_SIPS` are never addressed.
    L2_MBOX_CELLS = tl.constexpr(triton.next_power_of_2(L2_SIPS))
    # Warps per CTA on the cluster launch.  S1/S3 use the extra sub-threads:
    # Triton splits each `S1_TILE` tile of the tile loop across them, the same
    # parallelism topsop gets by striping the row over
    # `blockDim.x * DEFAULT_SUBTHREAD_NUM = 24` workers.  The radix entries do not:
    # S2a/S2b+S2c run in the one-warp `tle.gpu.warp_specialize` workers below.
    #
    # Measured: S1+S3 alone is 0.147 ms on 128x65536 f32 at nw=4.
    L2_NUM_WARPS = 4
    # S2a and S2b+S2c run in in-place reuse `tle.gpu.warp_specialize` workers
    # configured with one warp each (empty no-op default region), while the rest
    # of the kernel keeps `L2_NUM_WARPS` (S1/S3 unchanged).  Each WS has a single
    # 1-warp work partition that reuses kernel warp 0 (start id 0, raw `TID` = 0);
    # the remaining three kernel warps run the empty default region.  The launch
    # stays `num_warps=4` (`ttg.total-num-warps=4`).  One warp is
    # what makes the whole 32-bin row land on a single sub-thread, so
    # `tle.cumsum` is the cheap single 32-lane scan instead of the master-thread
    # path it takes at the launch width (see the S2b block), and the count's
    # mailbox write is the raw MRADIX one instead of a shared 32-lane bounce.  The
    # cluster barriers stay outside the WS calls, in the launch partition.
    # The per-SIP slice is rounded up to this many lanes, so the six-way split
    # wastes at most 127 lanes (one 512 B key vector) per SIP.  That quantum is
    # also what the count and the scatter walk, and both are paid per 128-lane
    # vector, so a tighter split is directly cheaper: at 64K it is 86 vectors
    # instead of the 88 a 1024-lane quantum gives.
    L2_SPAN_QUANTUM = 128

    # The count and the scatter must share one partition of each row, because S2b
    # adds up the counts of the SIPs *before* this one: the ranks are only right
    # when this SIP's elements really do follow the elements of SIPs 0..sip-1.  The
    # partition is a contiguous window of whole 128-lane key vectors per SIP (see
    # `_l2_lps`), which is also what lets it be balanced: a whole-tile split could
    # only round the tile count up six ways, wasting 3.125% of every pass on the
    # benchmark shapes.
    #
    # The raw count entry (`stable_rank_hist`) addresses that window directly by
    # key vector: it is handed the window base and the number of whole 128-lane
    # vectors (`nvec`), so the balanced partition needs no power-of-two lane tile
    # and no prefix mask.
    def _l2_lps(n_align):
        """Key vectors per SIP in the count/scatter partition -- a *compile-time*
        value.

        This is topsop's ``loop_per_sip = uint_cnt / thread_num``: SIP ``i`` owns
        the *contiguous* vector window ``[i*lps, (i+1)*lps)`` clipped at the row, so
        the six-way split wastes at most ``6*lps - nvec`` vectors rather than the
        ``ceil(nvec/lps)*lps`` an even chunk would -- 0.2% to 0.8% on the benchmark
        shapes instead of the 3.125% a whole-tile split costs.

        It must come from the row's real ``n_align``, not the power-of-two
        ``BLOCK_N``: a row just over a power of two (``N=65537`` needs
        ``BLOCK_N=131072`` but is ``n_align=65664`` lanes) would otherwise give every
        SIP the window of a double-width row and pay 2x on the stage that is ~80% of
        the kernel.  The launcher knows ``n_align``, so it passes the result in as a
        constexpr; the kernel's runtime ``NVEC = N_ALIGN / 128`` is the same number.
        """
        return -(-(n_align // L2_VEC_LEN) // L2_SIPS)

    # Largest row: two key + two index rows of BLOCK_N 32-bit lanes must fit the
    # 6 MiB cluster buffer, and BLOCK_N is the next power of two of N_ALIGN.  Same
    # division as level 1, one level up: CSB / live rows / 4 bytes = 393216
    # elements, floored to the power-of-two extent 262144.
    L2_MAX_N = _floor_pow2(GCU400_CSB_BYTES // (SORT_ROWS_PER_ROW * 4))

    @builtin
    def _mesh_share(buf, _semantic=None):
        """Mark a shared allocation as one cluster-wide copy (no per-SIP replica).

        Same attribute the backend's `mesh_share` lowering looks for; without it a
        shared allocation inside a cluster launch is replicated per SIP, which is
        exactly what a cross-SIP scatter cannot use.
        """
        buf.handle.set_attr(
            "ttg.local_alloc.mesh_share", _semantic.builder.get_bool_attr(True)
        )
        return buf

    def l2_plan(n, vec_elems=128):
        """``(n_align, block_n, span)`` for a row of ``n`` elements.

        ``n_align`` is the row rounded up to whole 512 B key vectors -- the sorted
        universe, pads included -- ``block_n`` the power-of-two buffer extent, and
        ``span`` the width of one SIP's slice.  SIP ``s`` starts at lane
        ``s * span`` and its slice is clipped at ``n_align``: six slices of
        ``ceil(n_align / 6)`` lanes, rounded up the same way.

        ``vec_elems`` is one source vector in elements (512 B of the input dtype).
        Rounded up to it, every slice starts on a source-vector boundary, which is
        what lets the S1/S3 pass move whole 512 B vectors (topsop's
        ``sort_dims_align = AlignUp(sort_dims, vlen * thread_num)``).  At 32-bit
        input it is 128 lanes and the rounding is a no-op.
        """
        n_align = -(-n // L2_VEC_LEN) * L2_VEC_LEN
        span = -(-n_align // L2_SIPS)
        span = -(-span // L2_SPAN_QUANTUM) * L2_SPAN_QUANTUM
        span = -(-span // vec_elems) * vec_elems
        return n_align, triton.next_power_of_2(n_align), span

    @triton.jit(do_not_specialize=["N", "N_ALIGN", "n_seg"])
    def _sort_l2_radix(
        in_ptr,
        out_val_ptr,
        out_idx_ptr,
        N,
        N_ALIGN,
        n_seg,
        DESC: tl.constexpr,
        BLOCK_N: tl.constexpr,  # power-of-two buffer extent, >= N_ALIGN
        SPAN: tl.constexpr,  # lanes per SIP slice, a multiple of 128
        LPS: tl.constexpr,  # key vectors per SIP in count/scatter (see _l2_lps)
        RADIX_BITS: tl.constexpr,
        mesh: tl.constexpr,
        # Warps per CTA as a constexpr, the launch's `L2_NUM_WARPS`.  The WS
        # workers reuse these warps in place and start at warp 0, so the raw
        # entries get `TID=0` (see `stable_rank_hist` / `stable_rank_scatter`).
        NW: tl.constexpr = 4,
        EXPORT_VALUE: tl.constexpr = True,
        CANON_FLOAT: tl.constexpr = False,
    ):
        """One row per cluster: S1 + radix passes + S3, the level-1 body six times.

        ``tle.shard_id`` is the SIP coordinate: every SIP runs the same program with
        the same shapes and offsets its row pointers by its own slice, so the body
        below is written once.  ``n_seg`` rows are dealt round robin over the
        ``num_programs`` clusters.

        S1/S3 are a Triton tile loop over the SIP's slice (`_to_key` / `_from_key`
        plus a masked store, see `S1_TILE`); S2a (raw `stable_rank_hist`) and
        S2b+S2c (Triton exchange/prefix, raw `stable_rank_scatter`) each run in
        its own one-warp `tle.gpu.warp_specialize` worker.  ``num_warps`` is 4
        (see ``L2_NUM_WARPS``): Triton splits each S1/S3 tile over the sub-threads.
        """
        KEY_DTYPE: tl.constexpr = tl.uint32
        IDX_DTYPE: tl.constexpr = tl.int32
        SIPS: tl.constexpr = L2_SIPS_CONST
        # The cluster histogram mailbox: one whole 512 B vector per SIP, so a SIP's
        # 32 counts (`1 << RADIX_BITS` of them) sit at `sip * VEC_LEN` and the
        # worker reads them back with a masked 32-lane vector access, reading what
        # the count entry wrote.
        # Eight cells keep the extent a power of two.  The cluster width itself is a
        # driver value (`SIPS`, not always six), so the extent is the power-of-two
        # ceiling of that width instead of a literal 8.
        MBOX: tl.constexpr = L2_MBOX_CELLS * VEC_LEN
        # One bin count per digit (`1 << RADIX_BITS`): the lane extent of a
        # histogram / prefix vector and the width the six-cell exchange walks.
        BINS_C: tl.constexpr = 1 << RADIX_BITS

        x_ty = in_ptr.dtype.element_ty
        nbits: tl.constexpr = x_ty.primitive_bitwidth
        NPASS: tl.constexpr = (nbits + RADIX_BITS - 1) // RADIX_BITS

        # The cluster shared key/index rows.  `mesh_share` is what makes them one
        # copy with one address in every SIP (see the block comment).
        vbuf = tle.gpu.alloc([2, BLOCK_N], dtype=KEY_DTYPE, scope=tle.gpu.smem)
        ibuf = tle.gpu.alloc([2, BLOCK_N], dtype=IDX_DTYPE, scope=tle.gpu.smem)
        mbox = tle.gpu.alloc([MBOX], dtype=IDX_DTYPE, scope=tle.gpu.smem)
        _mesh_share(vbuf)
        _mesh_share(ibuf)
        _mesh_share(mbox)

        sip = tle.shard_id(mesh, "cluster_x")  # type: ignore[arg-type]
        head = sip * SPAN

        # This SIP's S1/S3 slice: `SPAN` lanes, which `l2_plan` rounded up to whole
        # source vectors (512 B of the input dtype), so the slice starts on a vector
        # boundary.  `NLIVE` are real elements, the rest is the [N, N_ALIGN) pad
        # band.  The slice may run past `N_ALIGN` by up to one source vector; those
        # lanes are still inside the power-of-two key rows and nothing reads them
        # (the count/scatter window stops at `NVEC` key vectors).
        nlive = tl.maximum(tl.minimum(N - head, SPAN), 0)
        # The lanes of the slice that belong to the key rows: the six slices overlap
        # at the row end (`6 * SPAN >= N_ALIGN`), and the last SIP's slice must stop
        # at `N_ALIGN` or its pad band would run past the key rows.  S1 fills
        # [NLIVE, nwrite) with the all-ones key; everything at or past `nwrite` in
        # the slice is past the key rows and gets no write at all.
        nwrite = tl.maximum(tl.minimum(N_ALIGN - head, SPAN), 0)
        # S1/S3 walk the slice in `S1_TILE`-lane tiles.  `SPAN` is not a power of two
        # (65536 rows -> 11008), which `tl.arange` rejects, so the tile is a fixed
        # power of two and the last one carries the prefix masks.  The loop bound is
        # a runtime `range` on purpose: `tl.static_range` unrolls the tiles and is
        # measurably slower on the wide rows.  Keeping the tile smaller than the
        # slice is what keeps the register/DSM footprint from growing with the row:
        # one `next_pow2(SPAN)` tile does not fit at 262144 rows (DSM OOM), and
        # larger tiles (16384/32768) lose on the 131072/262144-row shapes.
        S1_TILE: tl.constexpr = 8192
        S1_NT: tl.constexpr = (SPAN + S1_TILE - 1) // S1_TILE

        # The count/scatter partition: `LPS` contiguous key vectors of the row per
        # SIP, SIP 0 first.  This is topsop's `loop_per_sip`, and it is the same
        # window for both stages by construction, which is the invariant S2b
        # depends on (see the block comment at `_l2_lps`).
        NVEC = N_ALIGN // VEC_LEN
        sip_vec = sip * LPS
        # A short row leaves the tail SIPs with `sip_vec >= NVEC` and `nvec == 0`,
        # and the entry must never be handed a pointer past the row (it would
        # compute a base outside the buffer even though it touches nothing).
        nvec = tl.maximum(tl.minimum(sip_vec + LPS, NVEC) - sip_vec, 0)
        src_head = tl.minimum(sip_vec, NVEC) * VEC_LEN
        # This SIP's mailbox cell, 512 B aligned: the counts of one SIP land in the
        # first 32 lanes of that vector, which S2b reads back.
        mcell = sip * VEC_LEN

        # `tl.program_id(0)` is the *block* id, not the cluster id: the cluster
        # launch adds the `cluster_x` axis, so the hardware block is
        # `cluster * SIPS + sip` and `tle.shard_id` is `program_id % SIPS` (see
        # `tle/language/distributed.py`).  The grid is a cluster count
        # (`num_programs == grid * SIPS`), so both sides divide by SIPS.
        pid = tl.program_id(0) // SIPS
        nclusters = tl.num_programs(0) // SIPS
        nrows = tl.cdiv(n_seg - pid, nclusters)

        for r in range(0, nrows, 1):
            seg = pid + r * nclusters
            base = seg * N

            # S1: L3 -> registers -> cluster buffer, with the key transform inline
            # (topsop cvtToUint).  Each SIP writes its own slice; together they lay
            # down the whole key and index rows.  Lanes in [N, N_ALIGN) are pads and
            # get the all-ones key, so they sort behind every real element.
            #
            # Plain Triton: a `S1_TILE`-lane tile loop over the slice, `nlive` marks
            # the real elements and `nwrite` where the key rows stop.
            #
            # The full tiles carry no mask at all and only the tail tiles do.  A
            # masked tile lowers to `vector.maskedload` + `arith.select` on every
            # tile, and at `L2_NUM_WARPS=4` that costs a few percent on the wide
            # 32-bit rows; leaving `nt_full` unmasked keeps the mask cost to the
            # tail tiles.
            nt_full = tl.maximum((nlive + (S1_TILE - 1)) // S1_TILE - 1, 0)
            for t in range(0, nt_full):
                slane = t * S1_TILE + tl.arange(0, S1_TILE)
                skey = _to_key(tl.load(in_ptr + base + head + slane), CANON_FLOAT).to(
                    KEY_DTYPE
                )
                if DESC:
                    skey = skey ^ tl.full((1,), 0xFFFFFFFF, KEY_DTYPE)
                tl.store(tle.gpu.local_ptr(vbuf.slot(0), (head + slane,)), skey)
            for t in range(nt_full, S1_NT):
                slane = t * S1_TILE + tl.arange(0, S1_TILE)
                svalid = slane < nlive
                swrite = slane < nwrite
                sraw = tl.load(in_ptr + base + head + slane, mask=svalid, other=0)
                skey = _to_key(sraw, CANON_FLOAT).to(KEY_DTYPE)
                if DESC:
                    skey = skey ^ tl.full((1,), 0xFFFFFFFF, KEY_DTYPE)
                skey = tl.where(svalid, skey, tl.full((1,), 0xFFFFFFFF, KEY_DTYPE))
                tl.store(
                    tle.gpu.local_ptr(vbuf.slot(0), (head + slane,)), skey, mask=swrite
                )
            _barrier(mesh, USE_CLUSTER=True)

            # S2: the per-digit radix loop (topsop's shift loop).
            for p in tl.static_range(0, NPASS):
                src = p % 2
                dst = 1 - src
                shift = p * RADIX_BITS

                # S2a: histogram of this SIP's key-vector window (topsop
                # unroll_radix_cntbase), one count per bin, then one masked
                # 32-lane store into this SIP's mailbox cell.  It runs in a
                # single 1-warp in-place reuse `tle.gpu.warp_specialize` worker
                # (`_l2_s2a_ws_worker`, warp 0); the other three kernel warps run
                # the empty default region, so the count's mailbox write stays the
                # raw MRADIX store.
                #
                # The raw entry is handed the SIP's window base (`src_head`) and
                # its width in whole key vectors (`nvec`), i.e. the balanced
                # `[sip*LPS, ...)` window clipped at the row.  It drives the MRADIX
                # unit from the sub-thread named by `TID` (warp 0 after in-place
                # reuse) -- `mradix_w_base`, `mradix_cntbase` per 128-lane vector,
                # `mradix_r_base` -- and stores the 32 counts into the first lanes
                # of this SIP's mailbox vector.  No digit tile and no partial tail
                # row: the entry addresses key vectors directly (see `_l2_lps`).
                tle.gpu.warp_specialize(
                    [
                        (_l2_ws_noop, ()),
                        (
                            _l2_s2a_ws_worker,
                            (
                                mbox,
                                vbuf.slot(src),
                                mcell,
                                src_head,
                                nvec,
                                shift,
                                0,
                                RADIX_BITS,
                            ),
                        ),
                    ],
                    [1],
                    [8],
                )

                # The S2a counts must be visible to the whole cluster before any
                # SIP's worker reads them: this is the publish barrier, and it stays
                # in the launch partition.
                _barrier(mesh, USE_CLUSTER=True)

                # S2b + S2c: publish the six histograms and take back the two
                # values this SIP needs -- the exclusive prefix of the global
                # histogram (topsop mradix_r_base + the 32-bin prefix scan) and the
                # number of equal digits in the SIPs before it -- then scatter with
                # them.  Both steps run in a single 1-warp in-place reuse
                # `tle.gpu.warp_specialize` worker (`_l2_s2c_ws_worker`, warp 0);
                # the other three kernel warps run the empty default region:
                # one warp owns the whole 32-bin row, so the six-cell exchange and
                # the 32-bin prefix are the level-1 body's shape -- `tle.cumsum`
                # over 32 lanes is the cheap single scan here, where at the launch
                # `num_warps` it is the master-thread path (`isScanDimSplit`: the
                # 32 lanes are split across the sub-threads) -- and the masked DSM
                # loads and `tl.where` are ordinary tile ops.  The scatter is the
                # raw MRADIX entry `stable_rank_scatter`, which takes `tid` (warp 0
                # after in-place reuse) instead of assuming sub-thread 0
                # incorrectly, so only the rank+scatter stays hardware.
                #
                # `src` is this SIP's window and `nvec` its width; `dst` stays at
                # the row base because the ranks are global.  Count and scatter walk
                # the same `[sip*LPS, ...)` window, which is what makes the
                # SIPs-before contribution correct.  Both cluster barriers stay
                # outside the WS call: one before, so the mailbox is published, one
                # after, so no SIP overwrites it until every scatter is done.
                # Materialise the index-source pointer before the WS: the raw
                # buffer-argument conversion cannot infer a descriptor for a
                # worker buffer that only the non-IOTA path uses, and
                # canonicalisation drops an unused buffer bridge in the IOTA
                # specialisation.  A scalar local pointer is not converted.
                isrc_ptr = tle.gpu.local_ptr(ibuf.slot(src), (src_head,))
                tle.gpu.warp_specialize(
                    [
                        (_l2_ws_noop, ()),
                        (
                            _l2_s2c_ws_worker,
                            (
                                mbox,
                                vbuf.slot(src),
                                isrc_ptr,
                                vbuf.slot(dst),
                                ibuf.slot(dst),
                                sip,
                                src_head,
                                nvec,
                                0,
                                VEC_LEN,
                                SIPS,
                                BINS_C,
                                shift,
                                RADIX_BITS,
                                p == 0,
                            ),
                        ),
                    ],
                    [1],
                    [8],
                )

                # The worker writes every lane of the destination row, so the
                # default partition must not read it -- and no SIP may rewrite the
                # mailbox -- until every SIP is done.
                _barrier(mesh, USE_CLUSTER=True)

            # S3: cluster buffer -> registers -> L3, with the inverse transform
            # inline (topsop cvtToDst).  The sorted universe is [0, N), so the pads
            # never reach the output.  Same `S1_TILE`-lane tile loop as S1, over the
            # same slice, and the same unmasked-full / masked-tail split.
            cur = NPASS % 2
            _kty: tl.constexpr = tl.dtype(f"uint{nbits}")
            for t in range(0, nt_full):
                slane = t * S1_TILE + tl.arange(0, S1_TILE)
                if EXPORT_VALUE:
                    okey = tl.load(tle.gpu.local_ptr(vbuf.slot(cur), (head + slane,)))
                    ukey = okey
                    if DESC:
                        ukey = ukey ^ tl.full((1,), 0xFFFFFFFF, KEY_DTYPE)
                    tl.store(
                        out_val_ptr + base + head + slane,
                        _from_key(ukey.to(_kty), x_ty),
                    )
                oidx = tl.load(tle.gpu.local_ptr(ibuf.slot(cur), (head + slane,)))
                tl.store(out_idx_ptr + base + head + slane, oidx)
            for t in range(nt_full, S1_NT):
                slane = t * S1_TILE + tl.arange(0, S1_TILE)
                svalid = slane < nlive
                if EXPORT_VALUE:
                    okey = tl.load(
                        tle.gpu.local_ptr(vbuf.slot(cur), (head + slane,)),
                        mask=svalid,
                        other=0,
                    )
                    ukey = okey
                    if DESC:
                        ukey = ukey ^ tl.full((1,), 0xFFFFFFFF, KEY_DTYPE)
                    oval = _from_key(ukey.to(_kty), x_ty)
                    tl.store(out_val_ptr + base + head + slane, oval, mask=svalid)
                oidx = tl.load(
                    tle.gpu.local_ptr(ibuf.slot(cur), (head + slane,)),
                    mask=svalid,
                    other=0,
                )
                tl.store(out_idx_ptr + base + head + slane, oidx, mask=svalid)
            _barrier(mesh, USE_CLUSTER=True)

    # ---------------------------------------------------------------------------
    # The five-step kernel
    # ---------------------------------------------------------------------------

    @triton.jit(do_not_specialize=["N", "N_ALIGN", "n_seg"])
    def _sort_l1_radix(
        in_ptr,
        out_val_ptr,
        out_idx_ptr,
        N,
        N_ALIGN,
        n_seg,
        BLOCK_N: tl.constexpr,  # padded row width, >= N and >= VLEN
        DESC: tl.constexpr,
        EXPORT_VALUE: tl.constexpr,
        PAD_VALUE: tl.constexpr,
        TRIM: tl.constexpr,  # the pad covers whole 128-lane rows (see S2a)
        RADIX_BITS: tl.constexpr,
        NW: tl.constexpr,  # == the launch num_warps; sizes the prefix copy
        CANON_FLOAT: tl.constexpr = False,
    ):
        """One CTA per row segment; S2 is the per-digit radix loop.

        S2a is ``tl.histogram``, S2b is ``tle.cumsum`` and S2c is the shared
        ``sort_mradix.tops`` call, so the algorithm layer stays aligned with topsop
        and the hardware rank stays in one place.

        ``N_ALIGN`` is ``ceil(N/128) * 128``: the row rounded up to whole 512 B key
        rows.  Both S2a (through the histogram's ``size_in``) and S2c (through
        ``nvec``) stop there instead of at the power-of-two ``BLOCK_N``, so the
        padded lanes only exist between ``N`` and ``N_ALIGN``, never as whole
        extra rows.
        """
        KEY_DTYPE: tl.constexpr = tl.uint32  # type: ignore[assignment]
        IDX_DTYPE: tl.constexpr = tl.int32  # type: ignore[assignment]

        BINS: tl.constexpr = 1 << RADIX_BITS  # type: ignore[assignment, operator]

        x_ty = in_ptr.dtype.element_ty
        nbits: tl.constexpr = x_ty.primitive_bitwidth
        BPE: tl.constexpr = nbits // 8
        VLEN: tl.constexpr = 512 // BPE
        NPASS: tl.constexpr = (nbits + RADIX_BITS - 1) // RADIX_BITS
        kty = tl.dtype(f"uint{nbits}")
        full: tl.constexpr = (1 << nbits) - 1  # type: ignore[assignment, operator]

        tl.static_assert(BLOCK_N % VLEN == 0)

        lane = tl.arange(0, BLOCK_N)

        # Two ping-pong buffers indexed by the (compile-time) pass parity.  Keys are
        # always 32-bit, so the same uint32 buffer serves every input dtype and
        # S1/S3 transform in registers instead of staging a second tile.
        vbuf = tle.gpu.alloc([2, BLOCK_N], dtype=KEY_DTYPE, scope=tle.gpu.smem)  # type: ignore[arg-type]
        ibuf = tle.gpu.alloc([2, BLOCK_N], dtype=IDX_DTYPE, scope=tle.gpu.smem)  # type: ignore[arg-type]

        pid = tl.program_id(0)
        num_programs = tl.num_programs(0)
        nrows = tl.cdiv(n_seg - pid, num_programs)

        for r in range(0, nrows, 1):
            seg = pid + r * num_programs
            base = seg * N
            valid = lane < N
            # Whole 512 B key rows only: S2a counts `size_in = N_ALIGN` and S2c
            # moves `nvec = N_ALIGN / 128` rows.  Lanes in [N, N_ALIGN) are pads.
            trim = lane < N_ALIGN

            # S1: L3 -> registers -> L1, with the key transform inline (topsop
            # cvtToUint).  The padded tail is pinned to the all-ones key: it is
            # never a visible element, sorts behind every real element, and its bin
            # base therefore always sits above the real lanes.
            raw = tl.load(in_ptr + base + lane, mask=valid, other=PAD_VALUE)
            skey = _to_key(raw, CANON_FLOAT).to(KEY_DTYPE)
            if DESC:
                skey = skey ^ tl.full((1,), full, KEY_DTYPE)
            skey = tl.where(valid, skey, tl.full((1,), full, KEY_DTYPE))

            tl.store(tle.gpu.local_ptr(vbuf.slot(0), (lane,)), skey)

            # S2: the per-digit radix loop (topsop's shift loop).
            for p in tl.static_range(0, NPASS):
                src = p % 2
                dst = 1 - src
                shift = p * RADIX_BITS

                # S2a: histogram (topsop unroll_radix_cntbase).  `register` keeps
                # the counts in a private buffer so SROA folds the histogram into
                # registers.  A prefix mask (`lane < n`) folds into the histogram's
                # `size_in` (TritonFusion buildHistogramCountOperands), so the
                # count loop runs ceil(N/128) whole 512 B rows and never needs a
                # partial (masked) tail row; the pads inside the last row are the
                # all-ones key too and only move their own rank.  TRIM is a
                # constexpr, so a 2**k row keeps the constant-length count.
                #
                # This whole-row 32-bin pattern is the one the GCU lowering
                # fuses into `mradix_cntbase` + `mradix_r_base`.
                key = tl.load(tle.gpu.local_ptr(vbuf.slot(src), (lane,)))
                digit = ((key >> shift) & (BINS - 1)).to(tl.int32)
                if TRIM:
                    cnt = tl.histogram(digit, BINS, mask=trim)
                else:
                    cnt = tl.histogram(digit, BINS)
                cnt = tle.gpu.memory_space(cnt, "register")

                # S2b: exclusive prefix (topsop mradix_r_base).  One sub-thread
                # owns all 32 bins, so the scan is a single 32-lane op.  `register`
                # is a placement hint only: it keeps the prefix in a per-thread
                # buffer instead of writing it back to a shared row.  The raw-call
                # ABI does not depend on it -- S2c hands the value over as a plain
                # tensor operand and the entry declares the tensor-DSL
                # (ptr + dim0 + stride0) form.
                block_sum, _total = tle.cumsum(cnt, axis=0)
                block_sum = tle.gpu.memory_space(block_sum, "register")

                # S2c: stable rank + scatter (topsop mradix_w_base +
                # unroll_radix_offset).  One entry ranks and moves both payload
                # rows, so the offsets never reach a row.  `nvec` is the row width
                # in 128-lane rows, i.e. ceil(N/128) -- the entry's own contract --
                # so hand it the real width, not the padded one.  Pass 0 keeps the
                # full width: it lays the pad tail of *both* ping-pong rows down
                # once, and every later pass leaves [N_ALIGN, BLOCK_N) untouched.
                #
                # `_whole_prefix` gives every sub-thread a whole 32-bin copy, which
                # is what the entry's `bases_dim0 >= 32` contract needs at any
                # `num_warps`; see the `NUM_WARPS` note above.
                bases = tle.gpu.memory_space(
                    _whole_prefix(block_sum.to(tl.uint32), NW, BINS), "register"
                )
                # Only sub-thread 0 drives MRADIX, so with more than one warp the
                # rows are read and written by one sub-thread while the others are
                # still in S1 or already in S3.  Two fences keep that ordered: one
                # so the source rows every sub-thread just wrote are visible to
                # sub-thread 0, one so nobody reads the destination rows until it
                # has scattered them.  `_barrier` picks the SIP-local one here (a
                # plain launch: `tl.debug_barrier`); `TleToTritonGCUPass` erases it
                # when the region runs on one sub-thread, so no `NW > 1` guard is
                # needed.
                # Pass 0's payload is the identity row, so the entry generates it
                # (`stable_rank_scatter_iota`) instead of reading a staged index
                # row: S1 does not write `ibuf.slot(0)` at all, and pass 0 does not
                # load `src1`.  Every later pass reads the index row pass 0 wrote.
                nvec = BLOCK_N // VEC_LEN if p == 0 or not TRIM else N_ALIGN // VEC_LEN
                _barrier(None, USE_CLUSTER=False)
                if p == 0:
                    tle_raw.call(
                        _edsl_stable_rank_scatter_iota,
                        [
                            tle.gpu.local_ptr(vbuf.slot(dst), (0,)),
                            tle.gpu.local_ptr(ibuf.slot(dst), (0,)),
                            tle.gpu.local_ptr(vbuf.slot(src), (0,)),
                            bases,
                            nvec,
                            0,
                            shift,
                            RADIX_BITS,
                            0,
                        ],
                        output_indices=[],
                    )
                else:
                    tle_raw.call(
                        _edsl_stable_rank_scatter,
                        [
                            tle.gpu.local_ptr(vbuf.slot(dst), (0,)),
                            tle.gpu.local_ptr(ibuf.slot(dst), (0,)),
                            tle.gpu.local_ptr(vbuf.slot(src), (0,)),
                            tle.gpu.local_ptr(ibuf.slot(src), (0,)),
                            bases,
                            nvec,
                            shift,
                            RADIX_BITS,
                            0,
                        ],
                        output_indices=[],
                    )
                _barrier(None, USE_CLUSTER=False)

            # S3: L1 -> registers -> L3, with the inverse transform inline (topsop
            # cvtToDst).
            cur = NPASS % 2
            if EXPORT_VALUE:
                key = tl.load(tle.gpu.local_ptr(vbuf.slot(cur), (lane,)))
                if DESC:
                    key = key ^ tl.full((1,), full, KEY_DTYPE)
                val = _from_key(key.to(kty), x_ty)
                tl.store(out_val_ptr + base + lane, val, mask=valid)

            idx = tl.load(tle.gpu.local_ptr(ibuf.slot(cur), (lane,)))
            tl.store(out_idx_ptr + base + lane, idx, mask=valid)

    # ---------------------------------------------------------------------------
    # Level 1 non-power-of-two rows (physical arenas + tiled S1/S3)
    # ---------------------------------------------------------------------------

    @triton.jit(do_not_specialize=["N", "n_seg"])
    def _sort_l1_nonpow2(
        in_ptr,
        out_val_ptr,
        out_idx_ptr,
        N,
        n_seg,
        NA: tl.constexpr,  # row extent in lanes: ceil(N/128)*128
        DESC: tl.constexpr,
        EXPORT_VALUE: tl.constexpr,
        PAD_VALUE: tl.constexpr,
        RADIX_BITS: tl.constexpr,
        NW: tl.constexpr,
        CANON_FLOAT: tl.constexpr = False,
    ):
        """Level 1 for rows above ``L1_POW2_MAX``: one CTA per row, four rank-1
        physical arenas instead of `[2, BLOCK_N]` power-of-two rows.

        ``tl.arange`` requires a power-of-two extent, so the power-of-two kernel
        stops at 32768 lanes even though one SIP's VDMEM holds 16 B/lane x 56832
        lanes (four physical arenas plus the count cell).  A rank-1 allocation with
        ``nv_mma_shared_layout=False`` is a plain linear arena of any length; S1/S3
        walk it in `S13`-lane tiles, S2a counts with the raw `stable_rank_hist`
        entry (no per-pass `tl.histogram` scratch) and S2c ranks/scatters directly
        over ``NA // 128`` vectors.  The ping-pong rows are four separate arenas
        because physical arenas do not support `alias=`; the static pass parity
        picks the source/destination pair in Python/Triton compile time.
        """
        KEY_DTYPE: tl.constexpr = tl.uint32  # type: ignore[assignment]
        IDX_DTYPE: tl.constexpr = tl.int32  # type: ignore[assignment]
        BINS: tl.constexpr = 1 << RADIX_BITS  # type: ignore[assignment, operator]
        VLEN: tl.constexpr = VEC_LEN
        S13: tl.constexpr = 2048
        NT: tl.constexpr = (NA + S13 - 1) // S13
        NVEC: tl.constexpr = NA // VLEN

        tl.static_assert(NA % VLEN == 0)

        x_ty = in_ptr.dtype.element_ty
        nbits: tl.constexpr = x_ty.primitive_bitwidth
        NPASS: tl.constexpr = (nbits + RADIX_BITS - 1) // RADIX_BITS
        kty = tl.dtype(f"uint{nbits}")
        full: tl.constexpr = (1 << nbits) - 1  # type: ignore[assignment, operator]

        kv = tle.gpu.alloc(
            [NA], dtype=KEY_DTYPE, scope=tle.gpu.smem, nv_mma_shared_layout=False
        )  # type: ignore[arg-type]
        ki = tle.gpu.alloc(
            [NA], dtype=IDX_DTYPE, scope=tle.gpu.smem, nv_mma_shared_layout=False
        )  # type: ignore[arg-type]
        kv2 = tle.gpu.alloc(
            [NA], dtype=KEY_DTYPE, scope=tle.gpu.smem, nv_mma_shared_layout=False
        )  # type: ignore[arg-type]
        ki2 = tle.gpu.alloc(
            [NA], dtype=IDX_DTYPE, scope=tle.gpu.smem, nv_mma_shared_layout=False
        )  # type: ignore[arg-type]
        cnt_cell = tle.gpu.alloc([VLEN], dtype=tl.int32, scope=tle.gpu.smem)  # type: ignore[arg-type]

        i13 = tl.arange(0, S13)
        ib = tl.arange(0, BINS)
        pid = tl.program_id(0)
        num_programs = tl.num_programs(0)
        nrows = tl.cdiv(n_seg - pid, num_programs)

        for r in range(0, nrows, 1):
            seg = pid + r * num_programs
            base = seg * N

            # S1: L3 -> key arena, in S13-lane tiles.  `tf.where` pins the pad band
            # [N, NA) to the all-ones key; unlike the fused `tl.histogram` path the
            # count goes through the raw MRADIX entry, so the select does not
            # break a fusion pattern.
            for t in tl.range(0, NT):
                o = t * S13 + i13
                live = o < N
                inb = o < NA
                raw = tl.load(in_ptr + base + o, mask=live, other=PAD_VALUE)
                skey = _to_key(raw, CANON_FLOAT).to(KEY_DTYPE)
                if DESC:
                    skey = skey ^ tl.full((1,), full, KEY_DTYPE)
                skey = tl.where(live, skey, tl.full((1,), full, KEY_DTYPE))
                tl.store(tle.gpu.local_ptr(kv, (o,)), skey, mask=inb)

            # S2: per-digit radix passes.  `kv`/`ki` and `kv2`/`ki2` are the two
            # ping-pong stages; the pass parity is compile time.
            for p in tl.static_range(0, NPASS):
                shift = p * RADIX_BITS
                if p % 2 == 0:
                    vsrc = kv
                    isrc = ki
                    vdst = kv2
                    idst = ki2
                else:
                    vsrc = kv2
                    isrc = ki2
                    vdst = kv
                    idst = ki

                # S2a: raw MRADIX count over all NVEC key vectors into cnt_cell.
                _barrier(None, USE_CLUSTER=False)
                tle_raw.call(
                    _edsl_stable_rank_hist,
                    [
                        tle.gpu.local_ptr(cnt_cell, (0,)),
                        tle.gpu.local_ptr(vsrc, (0,)),
                        NVEC,
                        shift,
                        RADIX_BITS,
                        0,
                    ],
                    output_indices=[],
                )
                _barrier(None, USE_CLUSTER=False)
                cnt = tl.load(tle.gpu.local_ptr(cnt_cell, (ib,)))
                cnt = tle.gpu.memory_space(cnt, "register")
                block_sum, _total = tle.cumsum(cnt, axis=0)
                block_sum = tle.gpu.memory_space(block_sum, "register")
                bases = tle.gpu.memory_space(
                    _whole_prefix(block_sum.to(tl.uint32), NW, BINS), "register"
                )

                # S2c: pass 0 generates the index row in the entry; later passes
                # scatter the index row pass 0 wrote.
                _barrier(None, USE_CLUSTER=False)
                if p == 0:
                    tle_raw.call(
                        _edsl_stable_rank_scatter_iota,
                        [
                            tle.gpu.local_ptr(vdst, (0,)),
                            tle.gpu.local_ptr(idst, (0,)),
                            tle.gpu.local_ptr(vsrc, (0,)),
                            bases,
                            NVEC,
                            0,
                            shift,
                            RADIX_BITS,
                            0,
                        ],
                        output_indices=[],
                    )
                else:
                    tle_raw.call(
                        _edsl_stable_rank_scatter,
                        [
                            tle.gpu.local_ptr(vdst, (0,)),
                            tle.gpu.local_ptr(idst, (0,)),
                            tle.gpu.local_ptr(vsrc, (0,)),
                            tle.gpu.local_ptr(isrc, (0,)),
                            bases,
                            NVEC,
                            shift,
                            RADIX_BITS,
                            0,
                        ],
                        output_indices=[],
                    )
                _barrier(None, USE_CLUSTER=False)

            # S3: final arena -> L3, same S13-lane tile loop.
            # Pass `p` writes slot `1 - p % 2`, so after `NPASS` passes the
            # result sits in slot `NPASS % 2` (the same `cur = NPASS % 2`
            # convention as the power-of-two kernel).
            if NPASS % 2 == 1:
                vfin = kv2
                ifin = ki2
            else:
                vfin = kv
                ifin = ki
            for t in tl.range(0, NT):
                o = t * S13 + i13
                live = o < N
                if EXPORT_VALUE:
                    key = tl.load(tle.gpu.local_ptr(vfin, (o,)), mask=live, other=0)
                    if DESC:
                        key = key ^ tl.full((1,), full, KEY_DTYPE)
                    val = _from_key(key.to(kty), x_ty)
                    tl.store(out_val_ptr + base + o, val, mask=live)
                idx = tl.load(tle.gpu.local_ptr(ifin, (o,)), mask=live, other=0)
                tl.store(out_idx_ptr + base + o, idx, mask=live)

    # ---------------------------------------------------------------------------
    # Host wrapper
    # ---------------------------------------------------------------------------

    def pad_value_for(dtype: torch.dtype, descending: bool):
        """Padding value: the extreme that sorts last in the chosen order."""
        if dtype == torch.bool:
            return 0 if descending else 1
        if dtype.is_floating_point:
            return float("-inf") if descending else float("inf")
        info = torch.iinfo(dtype)
        return info.min if descending else info.max

    def _row_shape(x: torch.Tensor):
        """``(row width, row count)`` of a 2-D-contiguous tensor."""
        if x.ndim < 1:
            raise ValueError("sort requires at least one dimension")
        if not x.is_contiguous():
            raise ValueError("input must be contiguous (call .contiguous())")
        n = x.shape[-1]
        if n == 0:
            raise ValueError("sorting an empty dimension is not supported")
        return n, x.numel() // n

    def sort_last_dim(
        x: torch.Tensor,
        descending: bool = False,
        out_vals: torch.Tensor | None = None,
        out_idx: torch.Tensor | None = None,
        max_block_n: int = DEFAULT_MAX_BLOCK_N,
        level: int | None = None,
    ):
        """Stable sort along the last dim. Returns ``(values, indices)``.

        Routing follows the topsop GCU400 sort host: a row that fits one SIP's L1
        (``n <= max_block_n``, capped at ``L1_NONPOW2_MAX`` for non-power-of-two
        rows and ``L1_POW2_MAX`` for the power-of-two extent) runs level 1 -- the
        power-of-two kernel up to 32768 lanes, the physical-arena kernel above it;
        a wider row runs level 2 in one cluster's shared buffer, up to ``L2_MAX_N``.
        Beyond that there is no level 3 (topsop spills to a workspace tensor and a
        separate kernel), so the call raises instead of silently degrading.

        ``level`` overrides the choice for testing: 1 forces level 1 (and raises if
        the row does not fit), 2 forces level 2 (and raises if the row is too
        narrow for the six-SIP split), and ``None`` -- the default -- routes by
        width.

        ``indices`` is ``int64`` (torch convention); internally the ping-pong
        buffers stay 32-bit so the L1 budget is unaffected.
        """
        n, n_seg = _row_shape(x)
        orig_dtype = x.dtype
        is_bool = orig_dtype == torch.bool
        if is_bool:
            x = x.view(torch.uint8)
        if orig_dtype in (torch.int64, torch.uint64, torch.float64):
            raise ValueError(
                f"{orig_dtype} values are not supported: the radix rank is a "
                f"32-bit operation (float64/int64 would need two digit planes)"
            )

        if level not in (None, 1, 2):
            raise ValueError(f"level must be 1, 2 or None, got {level!r}")

        # BLOCK_N is the compile-time padded row width of the power-of-two kernel:
        # max(VLEN, next_pow2(N)), hence BLOCK_N >= N.  The extra lanes are padding
        # and sort last.  Rows past L1_POW2_MAX use the non-power-of-two kernel,
        # which is sized by n_align instead (for wider dtypes VLEN > 128, but the
        # non-power-of-two arena always uses 128-lane key vectors: the raw entries
        # work on 32-bit keys, 512 B per vector).
        block_n = max(512 // x.element_size(), triton.next_power_of_2(n))
        n_align = -(-n // 128) * 128
        trim = n_align < block_n

        # topsop's two checks, in its order: level 1 while the row fits one SIP's
        # L1, level 2 while it fits one cluster's CSB, refuse above that.  The old
        # power-of-two L1 path is still bounded by `block_n`; the non-power-of-two
        # path is bounded by `n` (its arena is `n_align`, up to L1_NONPOW2_MAX).
        l1_limit = min(max_block_n, L1_NONPOW2_MAX)
        if level == 1:
            use_l2 = False
        elif level == 2:
            use_l2 = True
        else:
            if n <= L1_POW2_MAX:
                use_l2 = block_n > max_block_n
            else:
                use_l2 = n > l1_limit

        if use_l2:
            if block_n > L2_MAX_N:
                raise ValueError(
                    f"N={n} (BLOCK_N={block_n}) exceeds the level-2 cluster buffer: "
                    f"one cluster of {L2_SIPS} SIPs holds {L2_MAX_N} 32-bit lanes "
                    f"per row ({GCU400_CSB_BYTES // 1024} KiB CSB / "
                    f"{SORT_ROWS_PER_ROW} live rows / 4 bytes).  Wider rows are not "
                    f"supported by this kernel; split the dimension and sort the "
                    f"pieces, or use the topsop level-3 workspace path."
                )
        elif n <= L1_POW2_MAX:
            if block_n > max_block_n:
                raise ValueError(
                    f"N={n} needs BLOCK_N={block_n} > max_block_n={max_block_n}: "
                    f"the level-1 power-of-two kernel keeps the row in one SIP's "
                    f"L1 ({GCU400_VDMEM_BYTES // 1024} KiB VDMEM / "
                    f"{SORT_ROWS_PER_ROW} live rows / 4 bytes covers "
                    f"{GCU400_VDMEM_BYTES // (SORT_ROWS_PER_ROW * 4)} elements, and "
                    f"a power-of-two extent caps it at {L1_POW2_MAX}).  Pass "
                    f"level=2 (up to {L2_MAX_N}) or use the automatic routing."
                )
        else:
            if n > l1_limit:
                raise ValueError(
                    f"N={n} exceeds the level-1 non-power-of-two row budget "
                    f"max_block_n={max_block_n} (kernel cap {L1_NONPOW2_MAX} "
                    f"lanes in one SIP's {GCU400_VDMEM_BYTES // 1024} KiB VDMEM: "
                    f"4 rows x 4 B + compiler fixed scratch).  Pass level=2 "
                    f"(up to {L2_MAX_N}) or use the automatic routing."
                )

        if out_vals is None:
            out_vals = torch.empty_like(x)
        elif is_bool:
            out_vals = out_vals.view(torch.uint8)
        # The kernel widens its int32 index row directly into the int64 output.
        idx_result = None
        if out_idx is not None and out_idx.dtype == torch.int32:
            idx_out = out_idx
            idx_write = out_idx
        elif out_idx is None or (
            out_idx.dtype == torch.int64
            and out_idx.shape == x.shape
            and out_idx.is_contiguous()
            and out_idx.device == x.device
        ):
            idx_out = (
                torch.empty(x.shape, device=x.device, dtype=torch.int64)
                if out_idx is None
                else out_idx
            )
            idx_write = (
                _compact_int32_view(idx_out) if _int64_is_narrow(idx_out) else idx_out
            )
        else:
            idx_out = torch.empty(x.shape, device=x.device, dtype=torch.int32)
            idx_write = idx_out
            idx_result = out_idx

        if n == 1:
            # degenerate: one element per row, no radix pass needed
            out_vals.copy_(x)
            idx_write.zero_()
            if is_bool:
                out_vals = out_vals.view(orig_dtype)
            if idx_result is None:
                return out_vals, idx_out
            return out_vals, _finish_idx(idx_result, idx_write)

        if use_l2:
            # Six slices of whole 512 B key vectors; the buffer is the row rounded
            # up to whole key vectors, then to a power of two.  `l2_span` is the
            # S1/S3 slice; the count and the scatter use the balanced per-SIP
            # vector window of `_l2_lps` instead (see the comment at that helper).
            l2_n_align, l2_block_n, l2_span = l2_plan(
                n, vec_elems=512 // x.element_size()
            )
            # Each slice is rounded up, so a row that is not much wider than one
            # slice leaves the tail SIPs with `head >= n_align`: no lanes, hence a
            # zero-vector rank call.  Automatic routing never gets here (such a row
            # is far below `max_block_n` and takes level 1); only a forced `level=2`
            # can, so tell the caller to drop the override.
            if (L2_SIPS - 1) * l2_span >= l2_n_align:
                raise ValueError(
                    f"N={n} is too small for the level-2 layout: the row is spread "
                    f"over {L2_SIPS} SIPs of {l2_span}-lane slices, and a row this "
                    f"narrow leaves the tail SIPs with no lanes.  Automatic routing "
                    f"would pick level 1 here; drop level=2 (or pass level=1)."
                )
            with _LegacyCommonIR():
                _sort_l2_radix[(min(L2_BLOCKS, n_seg),)](
                    x,
                    out_vals,
                    idx_write,
                    n,
                    l2_n_align,
                    n_seg,
                    DESC=descending,
                    BLOCK_N=l2_block_n,
                    SPAN=l2_span,
                    LPS=_l2_lps(l2_n_align),
                    RADIX_BITS=RADIX_BITS,
                    mesh=_L2_MESH,
                    NW=L2_NUM_WARPS,
                    num_warps=L2_NUM_WARPS,
                    num_ctas=1,
                )
        elif n <= L1_POW2_MAX:
            _sort_l1_radix[(min(GRID_SIZE, n_seg),)](
                x,
                out_vals,
                idx_write,
                n,
                n_align,
                n_seg,
                BLOCK_N=block_n,
                DESC=descending,
                EXPORT_VALUE=True,
                PAD_VALUE=pad_value_for(orig_dtype, descending),
                TRIM=trim,
                RADIX_BITS=RADIX_BITS,
                NW=NUM_WARPS,
                num_warps=NUM_WARPS,
                num_stages=1,
            )
        else:
            _sort_l1_nonpow2[(min(GRID_SIZE, n_seg),)](
                x,
                out_vals,
                idx_write,
                n,
                n_seg,
                NA=n_align,
                DESC=descending,
                EXPORT_VALUE=True,
                PAD_VALUE=pad_value_for(orig_dtype, descending),
                RADIX_BITS=RADIX_BITS,
                NW=NUM_WARPS,
                num_warps=NUM_WARPS,
                num_stages=1,
            )

        if is_bool:
            out_vals = out_vals.view(orig_dtype)
        if idx_result is None:
            return out_vals, idx_out
        return out_vals, _finish_idx(idx_result, idx_write)

    def _finish_idx(out_idx, idx32):
        """Widen the 32-bit internal index to the caller's dtype on the host."""
        if out_idx is None:
            return idx32.to(torch.int64)
        if out_idx.dtype != torch.int32:
            out_idx.copy_(idx32)
        return out_idx

    def sort_mradix_supported(x):
        """Is ``x`` inside the stable radix sort envelope?"""
        if not HAS_TLE_RAW:
            return False
        if x.dtype not in SUPPORTED_DTYPES:
            return False
        if x.ndim < 1 or x.numel() == 0:
            return False
        if not x.is_contiguous():
            return False
        n = x.shape[-1]
        if n <= 0 or n > L2_MAX_N:
            return False
        return True

    def sort_mradix(x, out_shape, descending, out_vals=None, out_idx32=None):
        """Sort the last dim of a contiguous tensor (stable, LSD radix).

        Returns ``(values, indices)``; indices are int64 when ``out_idx32`` is
        None, or written into ``out_idx32`` when provided.
        """
        logger.debug("GEMS_ENFLAME_GCU400 SORT_MRADIX")
        vals, idx = sort_last_dim(
            x, descending=descending, out_vals=out_vals, out_idx=out_idx32
        )
        return vals.reshape(out_shape), idx.reshape(out_shape)

else:

    def sort_mradix_supported(x):
        return False

    def sort_mradix(x, out_shape, descending, out_vals=None, out_idx32=None):
        raise RuntimeError("TLE-Raw is not available in this toolchain")
