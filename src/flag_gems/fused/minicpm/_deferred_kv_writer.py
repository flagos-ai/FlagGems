"""Write native int8 window entries inline and flush encoded KV pages at the decode tail."""

import torch
import triton
import triton.language as tl

from . import int4_kv as I  # noqa: E741
from .int4_kv import _write_kernel

BATCH = 64
LAYERS = 42
_STATES = {}


@triton.jit
def _stage(
    KR,
    VR,
    SLOTMAP,
    CU,
    SEQ,
    ROWS,
    C8,
    C16,
    WPG,
    META,
    TAGS,
    STAGED_K,
    STAGED_V,
    READY,
    ADDRESSES,
    LAYER: tl.constexpr,
    V2: tl.constexpr,
):
    token = tl.program_id(0)
    head = tl.program_id(1)
    if (token == 0) & (head == 0):
        tl.store(ADDRESSES + LAYER * 2, C8.to(tl.uint64))
        tl.store(ADDRESSES + LAYER * 2 + 1, SLOTMAP.to(tl.uint64))
    sl = tl.load(SLOTMAP + token)
    if sl < 0:
        if head == 0:
            tl.store(READY + LAYER * 64 + token, 0)
        return
    row = token
    if (tl.load(CU + row) != token) | (tl.load(CU + row + 1) != token + 1):
        lo, hi = 0, 64
        while lo < hi:
            mid = (lo + hi) // 2
            before = tl.load(CU + mid) <= token
            lo = tl.where(before, mid + 1, lo)
            hi = tl.where(before, hi, mid)
        row = lo - 1
    slot = tl.load(ROWS + row)
    position = tl.load(SEQ + row) - 1
    if head == 0:
        tl.store(READY + LAYER * 64 + token, (slot >= 0).to(tl.int32))
    if slot < 0:
        _write_kernel(
            KR,
            VR,
            SLOTMAP,
            CU,
            SEQ,
            ROWS,
            0,
            C16,
            C8,
            WPG,
            WPG,
            META,
            META,
            TAGS,
            256,
            128,
            2112,
            4224,
            HAS_WIN=False,
            W=128,
            V2=V2,
        )
    else:
        words = tl.arange(0, 32)
        planes = tl.arange(0, 4)
        dim = words[:, None] * 4 + planes[None, :]
        offset = token.to(tl.int64) * 256 + head * 128 + dim
        k = tl.load(KR + offset)
        v = tl.load(VR + offset)
        staging_offset = LAYER * 64 * 256 + offset
        tl.store(STAGED_K + staging_offset, k)
        tl.store(STAGED_V + staging_offset, v)
        ks = tl.maximum(tl.max(tl.max(tl.abs(k), 1)) / 127.0, 1e-8)
        vs = tl.maximum(tl.max(tl.max(tl.abs(v), 1)) / 127.0, 1e-8)
        kq = tl.floor(k / ks + 0.5)
        vq = tl.floor(v / vs + 0.5)
        ku = (tl.minimum(tl.maximum(kq, -127.0), 127.0).to(tl.int32) & 255) ^ 128
        vu = (tl.minimum(tl.maximum(vq, -127.0), 127.0).to(tl.int32) & 255) ^ 128
        kw = tl.sum(ku << (8 * planes[None, :]), axis=1)
        vw = tl.sum(vu << (8 * planes[None, :]), axis=1)
        page = slot * 8 + (position % 128) // 16
        in_page = position % 16
        payload = WPG + page * 2048 + in_page * 64 + head * 32 + words
        tl.store(payload, kw)
        tl.store(payload + 1024, vw)
        scales = META + page * 64 + head * 16 + in_page
        tl.store(scales, ks)
        tl.store(scales + 32, vs)
        if head == 0:
            tl.store(TAGS + slot * 128 + position % 128, position)


@triton.jit
def _flush(KR, VR, READY, ADDRESSES, ROLE_LAYERS, COUNTER, V2: tl.constexpr):
    token = tl.program_id(0)
    group = tl.program_id(2)
    layer = tl.load(ROLE_LAYERS + group)
    if not V2:
        if (token == 0) & (tl.program_id(1) == 0) & (group == 0):
            tl.store(COUNTER, tl.load(COUNTER) + 1)
    if tl.load(READY + layer * 64 + token) == 0:
        return
    c8 = tl.load(ADDRESSES + layer * 2).to(tl.pointer_type(tl.uint8))
    mapping = tl.load(ADDRESSES + layer * 2 + 1).to(tl.pointer_type(tl.int64))
    k = KR + layer * 64 * 256
    v = VR + layer * 64 * 256
    _write_kernel(
        k,
        v,
        mapping,
        ROLE_LAYERS,
        ROLE_LAYERS,
        ROLE_LAYERS,
        0,
        c8.to(tl.pointer_type(tl.int16)),
        c8,
        c8,
        c8,
        k,
        v,
        ROLE_LAYERS,
        256,
        128,
        2112,
        4224,
        HAS_WIN=False,
        W=128,
        V2=V2,
    )


class State:
    def __init__(self, device):
        shape = (LAYERS, BATCH, 2, 128)
        self.k = torch.empty(shape, device=device, dtype=torch.float32)
        self.v = torch.empty_like(self.k)
        self.ready = torch.empty((LAYERS, BATCH), device=device, dtype=torch.int32)
        self.addresses = torch.empty((LAYERS, 2), device=device, dtype=torch.int64)
        self.counter = torch.zeros((), device=device, dtype=torch.int32)
        self.roles = tuple(
            torch.tensor(
                [i for i in range(LAYERS) if (i in I._V2_SET) == role],
                device=device,
                dtype=torch.int32,
            )
            for role in (False, True)
        )
        self.marked = set()
        self.pending_layers = []

    def write(self, layer, k, v, mapping, c8, c16, win, cu, seq, v2):
        self.pending_layers.append(layer)
        tags, rows = I.layer_state(k.device, layer)
        _stage[(BATCH, 2)](
            k,
            v,
            mapping,
            cu,
            seq,
            rows,
            c8,
            c16,
            win.k32,
            win.ks,
            tags,
            self.k,
            self.v,
            self.ready,
            self.addresses,
            LAYER=layer,
            V2=v2,
            num_warps=1,
        )
        if layer not in self.marked and torch.cuda.is_current_stream_capturing():
            self.marked.add(layer)
            I.logger.warning("E136 deferred writer capture layer=%d", layer)

    def flush(self):
        assert self.pending_layers == list(range(LAYERS)), self.pending_layers
        self.pending_layers.clear()
        for v2, layers in zip((False, True), self.roles):
            _flush[(BATCH, 2, layers.numel())](
                self.k,
                self.v,
                self.ready,
                self.addresses,
                layers,
                self.counter,
                V2=v2,
                num_warps=1,
            )


def state(device):
    key = torch.device(device)
    if key not in _STATES:
        _STATES[key] = State(device)
    return _STATES[key]
