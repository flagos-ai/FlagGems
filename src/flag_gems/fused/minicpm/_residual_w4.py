"""Derive the MiniCPM5-2B residual basis and packed GU from the local checkpoint."""

import json
import math
import os
import time
from pathlib import Path

import torch

from . import _group_a8_mlp, _h128_basis, _native_pair_mlp, _packed_pair_reader, w8a8
from .fused_layers import logger

_CHECKPOINT_CONFIG = {
    "model_type": "llama",
    "num_hidden_layers": 42,
    "hidden_size": 2048,
    "intermediate_size": 6144,
    "vocab_size": 130560,
    "num_attention_heads": 16,
    "num_key_value_heads": 2,
    "tie_word_embeddings": False,
}

_PROJECTIONS = (
    (
        "gu",
        "mlp",
        "gate_up_proj",
        ("mlp.gate_proj.weight", "mlp.up_proj.weight"),
        "post_attention_layernorm",
    ),
    ("down", "mlp", "down_proj", ("mlp.down_proj.weight",), None),
    (
        "qkv",
        "self_attn",
        "qkv_proj",
        (
            "self_attn.q_proj.weight",
            "self_attn.k_proj.weight",
            "self_attn.v_proj.weight",
        ),
        "input_layernorm",
    ),
    ("o", "self_attn", "o_proj", ("self_attn.o_proj.weight",), None),
)


class _Checkpoint:
    def __init__(self, root, index, device):
        from safetensors import safe_open

        self.root = root
        self.index = index
        self.device = device
        self.safe_open = safe_open

    def open(self, key):
        return self.safe_open(self.root / self.index[key], framework="pt", device="cpu")

    def tensor(self, key):
        with self.open(key) as shard:
            return shard.get_tensor(key).to(self.device)


class _ResidualBasis:
    def __init__(self, device):
        hadamard = torch.ones((1, 1), dtype=torch.float32, device=device)
        for _ in range(11):
            upper = torch.cat((hadamard, hadamard), dim=1)
            lower = torch.cat((hadamard, -hadamard), dim=1)
            hadamard = torch.cat((upper, lower), dim=0)
        self.matrix = hadamard * (1 / math.sqrt(2048))
        generator = torch.Generator().manual_seed(259214)
        self.sign = (
            2 * torch.randint(0, 2, (2048,), generator=generator, dtype=torch.int8) - 1
        ).to(device, torch.float32)

    def rotate(self, weight, gamma=None, *, output_axis=False):
        rows = weight.T.contiguous() if output_axis else weight
        factor = self.sign if gamma is None else self.sign * gamma.float()
        rotated = ((rows.float() * factor) @ self.matrix).to(torch.bfloat16)
        return rotated.T.contiguous() if output_axis else rotated


def _pack_gate_up(weight):
    # Both representations share the same original W8 codes and paired scales.
    # Decode reads native paired layout; the prefill GEMM reads row-major layout.
    codes, row_scale = w8a8.quantize_weight(weight, False)
    packed, paired_scale = _native_pair_mlp.prepare_weight(codes, row_scale)
    _packed_pair_reader.bind_prefill_image(packed, codes, paired_scale)
    return packed, paired_scale


def _decode_candidate(weight):
    from . import _gu_m32_w4

    n, k = weight.shape
    codes = torch.empty_like(weight, dtype=torch.int8)
    scales = torch.empty(n, device=weight.device, dtype=torch.float32)
    _gu_m32_w4.fit_weight[(n, 1)](
        weight, codes, scales, K=k, WIDTH=k, BLOCK=k, ROW_SCALE=True, num_warps=8
    )
    # Rank by the less accurately represented of the gate and up projections.
    width = n // 2
    ratios = []
    for start in (0, width):
        original = weight[start : start + width].float()
        delta = (
            codes[start : start + width].float() * scales[start : start + width, None]
            - original
        )
        ratios.append(float(delta.norm() / original.norm().clamp_min(1e-12)))
    packed, paired = _gu_m32_w4.prepare_weight(codes, scales * 0.0625)
    return max(ratios), packed.view(n // 2, k), paired


def _install_mixed(layers, candidates):
    images = _packed_pair_reader._PREFILL_IMAGES
    _n_w4 = (
        (len(layers) // 2)
        if os.environ.get("FLAGOS_CARD_A_PROFILE", "balanced").strip().lower()
        == "throughput"
        else 0
    )
    chosen = sorted(range(len(layers)), key=lambda i: (candidates[i][0], i))[:_n_w4]
    for number in chosen:
        mod = layers[number].mlp.gate_up_proj
        weight = mod.weight
        previous = weight.data_ptr()
        prefill_codes, prefill_scale = images.pop(previous)
        name = _group_a8_mlp._CAPTURE_PENDING.pop(previous)
        _, packed, decode_scale = candidates[number]
        weight.data = packed
        mod.w8a8_scale.copy_(decode_scale)
        _packed_pair_reader.bind_prefill_image(weight, prefill_codes, prefill_scale)
        _group_a8_mlp.bind_capture_layer(weight, name)
    logger.warning(
        "E450 selected W4 decode layers=%s count=%d W8 prefill=%d",
        sorted(chosen),
        len(chosen),
        len(layers),
    )
    candidates.clear()
    return len(chosen)


def _copy_weight(weight, scale, pair):
    codes, factors = pair
    assert weight.shape == codes.shape and weight.dtype == codes.dtype
    assert scale.shape == factors.shape and scale.dtype == factors.dtype
    weight.copy_(codes)
    scale.copy_(factors)
    assert torch.equal(weight, codes) and torch.equal(scale, factors)


def _rotate_embedding_and_head(model, checkpoint, basis):
    gamma = checkpoint.tensor("model.norm.weight")
    embed = model.model.embed_tokens.weight
    head = model.lm_head
    with checkpoint.open("model.embed_tokens.weight") as shard:
        rows = shard.get_slice("model.embed_tokens.weight")
        for lo in range(0, embed.shape[0], 4096):
            hi = min(lo + 4096, embed.shape[0])
            rotated = basis.rotate(rows[lo:hi].to(checkpoint.device))
            embed[lo:hi].copy_(rotated)
            assert torch.equal(embed[lo:hi], rotated)
    with checkpoint.open("lm_head.weight") as shard:
        rows = shard.get_slice("lm_head.weight")
        for lo in range(0, head.weight.shape[0], 4096):
            hi = min(lo + 4096, head.weight.shape[0])
            rotated = basis.rotate(rows[lo:hi].to(checkpoint.device), gamma)
            _copy_weight(
                head.weight[lo:hi],
                head._e127_head_scale[lo:hi],
                w8a8.quantize_weight(rotated, False),
            )
    model.model.norm.weight.fill_(1)


def _rotate_layer(layer, number, checkpoint, basis, candidates):
    prefix = f"model.layers.{number}."
    for role, group, projection, keys, norm in _PROJECTIONS:
        module = getattr(getattr(layer, group), projection)
        gamma = checkpoint.tensor(prefix + norm + ".weight") if norm else None
        pieces = [
            basis.rotate(
                checkpoint.tensor(prefix + key),
                gamma,
                output_axis=role in ("o", "down"),
            )
            for key in keys
        ]
        weight = pieces[0] if len(pieces) == 1 else torch.cat(pieces, dim=0)
        if role == "gu":
            candidates.append(_decode_candidate(weight))
            codes, scales = _pack_gate_up(weight)
            target = module.weight
            name = _group_a8_mlp._CAPTURE_PENDING.pop(target.data_ptr())
            target.data = codes
            _group_a8_mlp.bind_capture_layer(target, name)
            module.w8a8_scale.copy_(scales)
            assert target.data_ptr() == codes.data_ptr() and torch.equal(
                module.w8a8_scale, scales
            )
        else:
            pair = (
                _h128_basis.quant_weight(weight)
                if role == "down"
                else w8a8.quantize_weight(weight, False)
            )
            _copy_weight(module.weight, module.w8a8_scale, pair)
    layer.input_layernorm.weight.fill_(1)
    layer.post_attention_layernorm.weight.fill_(1)
    from .fused_layers import register_unit_norm

    register_unit_norm(layer.input_layernorm.weight)
    register_unit_norm(layer.post_attention_layernorm.weight)


@torch.inference_mode()
def install_if_supported(model, model_path):
    root = Path(model_path)
    config_path = root / "config.json"
    index_path = root / "model.safetensors.index.json"
    if not config_path.is_file() or not index_path.is_file():
        return
    config = json.loads(config_path.read_text())
    if any(config.get(key) != value for key, value in _CHECKPOINT_CONFIG.items()):
        return

    layers = model.model.layers
    head = model.lm_head
    if (
        len(layers) != 42
        or model.model.embed_tokens.weight.dtype != torch.bfloat16
        or head.weight.dtype != torch.int8
        or head.weight.shape != (130560, 2048)
        or getattr(head, "_e127_head_scale", None) is None
    ):
        return
    for layer in layers:
        if not (
            getattr(layer.mlp.gate_up_proj, "_e110_packed_gu", False)
            and getattr(layer.mlp.down_proj, "_e110_h128_down", False)
        ):
            return
        for group, projection in (
            (group, projection) for _, group, projection, _, _ in _PROJECTIONS
        ):
            module = getattr(getattr(layer, group), projection)
            if module.weight.dtype != torch.int8 or module.bias is not None:
                return

    index = json.loads(index_path.read_text())["weight_map"]
    keys = {"model.embed_tokens.weight", "lm_head.weight", "model.norm.weight"}
    for number in range(42):
        prefix = f"model.layers.{number}."
        for _, _, _, weights, norm in _PROJECTIONS:
            keys.update(prefix + key for key in weights)
            if norm:
                keys.add(prefix + norm + ".weight")
    if not keys <= index.keys() or any(
        not (root / index[key]).is_file() for key in keys
    ):
        return

    start = time.monotonic()
    device = model.model.embed_tokens.weight.device
    checkpoint = _Checkpoint(root, index, device)
    basis = _ResidualBasis(device)
    _rotate_embedding_and_head(model, checkpoint, basis)
    candidates = []
    for number, layer in enumerate(layers):
        _rotate_layer(layer, number, checkpoint, basis, candidates)
    narrow = _install_mixed(layers, candidates)
    for layer in layers:
        _packed_pair_reader.stripe_prefill(layer.mlp.gate_up_proj.weight)
    torch.cuda.synchronize()
    _group_a8_mlp._LAST_PREFILL_GU = layers[-1].mlp.gate_up_proj.weight.data_ptr()
    packed_bytes = sum(layer.mlp.gate_up_proj.weight.nbytes for layer in layers)
    assert packed_bytes == 1056964608 - narrow * 12582912
    images = _packed_pair_reader._PREFILL_IMAGES
    assert all(layer.mlp.gate_up_proj.weight.data_ptr() in images for layer in layers)
    resident = [images[layer.mlp.gate_up_proj.weight.data_ptr()] for layer in layers]
    resident_bytes = sum(codes.nbytes for codes, scale in resident)
    scale_bytes = sum(scale.nbytes for codes, scale in resident)
    logger.info(
        "E436 native W8 prefill GU installed layers=%d scale_bytes=%d",
        len(layers),
        scale_bytes,
    )
    logger.info(
        "E279 prefill GU resident layers=%d bytes=%d", len(layers), resident_bytes
    )
    logger.info(
        "E437 native W8 decode GU installed layers=%d packed_bytes=%d seconds=%.3f",
        len(layers) - narrow,
        packed_bytes,
        time.monotonic() - start,
    )
