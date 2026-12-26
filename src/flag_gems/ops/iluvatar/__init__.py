"""Iluvatar backend ops skeleton with cpu fallback"""
from __future__ import annotations

from . import mm
from . import addmm
from . import bmm
from . import conv2d
from . import mm_glu
from . import flash_mla
from . import flash_attn_varlen

mm = mm.mm
addmm = addmm.addmm
bmm = bmm.bmm
conv2d = conv2d.conv2d
mm_glu = mm_glu.mm_glu
flash_mla = flash_mla.flash_mla
flash_attn_varlen = flash_attn_varlen.flash_attn_varlen

__all__ = [
    "mm",
    "addmm",
    "bmm",
    "conv2d",
    "mm_glu",
    "flash_mla",
    "flash_attn_varlen",
]
