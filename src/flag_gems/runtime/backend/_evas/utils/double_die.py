from typing import Optional, Tuple

import torch


def is_double_die_enabled() -> bool:
    try:
        import torch_lpu

        return bool(torch_lpu.lpu.is_double_die_enabled())
    except Exception:
        return False


def is_stream_capturing(device: Optional[torch.device] = None) -> bool:
    """Return True when the current LPU stream is recording an LPU graph."""
    lpu = getattr(torch, "lpu", None)
    fn = getattr(lpu, "is_current_stream_capturing", None)
    if not callable(fn):
        return False
    try:
        if device is not None and getattr(device, "type", None) != "lpu":
            return False
        return bool(fn())
    except Exception:
        return False


def replicate_to_dies(
    tensor: torch.Tensor,
    *,
    device: Optional[torch.device] = None,
    synchronize: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Materialize one full copy of ``tensor`` on each die.

    The copy is not synchronized: launching a kernel right after it can read
    inputs that are not copied yet. Only hand-crafted cases hit this reliably,
    so ``synchronize`` is off by default.
    """
    device = tensor.device if device is None else device
    # A split source keeps half of its data on each die, so materialize a
    # single-die contiguous replica on die 0 before broadcasting.
    source = tensor
    die0_replica = None
    if source.device.type == "lpu" and (
        source.split_dim() != -1 or not source.is_contiguous()
    ):
        if synchronize:
            torch.lpu.synchronize()
        source = copy_to_die(source, 0)
        if source.device == device:
            die0_replica = source
    replicas = []
    for die_id in (0, 1):
        if die_id == 0 and die0_replica is not None:
            replicas.append(die0_replica)
            continue
        if synchronize:
            torch.lpu.synchronize()
        with torch.lpu.SingleDieMode(die_affinity=die_id):
            replica = torch.ops.lpu.empty_with_format(
                list(source.shape),
                dtype=source.dtype,
                device=device,
                split_dim=None,
                die_affinity=die_id,
            )
            replica.copy_(source)
        replicas.append(replica)

    return replicas[0], replicas[1]


def copy_to_die(tensor, die):
    if tensor is None:
        return None
    if (
        tensor.split_dim() == -1
        and tensor.die_affinity() == die
        and tensor.is_contiguous()
    ):
        return tensor

    replica = torch.ops.lpu.empty_with_format(
        list(tensor.shape),
        dtype=tensor.dtype,
        device=tensor.device,
        split_dim=None,
        die_affinity=die,
    )
    replica.copy_(tensor)
    return replica


__all__ = [
    "copy_to_die",
    "is_double_die_enabled",
    "is_stream_capturing",
    "replicate_to_dies",
]
