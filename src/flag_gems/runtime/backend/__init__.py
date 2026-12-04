"""Runtime backend state required by the upstream code generation policy."""

from types import SimpleNamespace

from flag_gems.runtime import device


_state = SimpleNamespace(
    vendor_module=SimpleNamespace(
        CORE_NUM=40,
        TOTAL_CORE_NUM=40,
        vendor_info=SimpleNamespace(vendor_name=device.vendor_name),
    )
)


class BackendArchEvent:
    """Compatibility event exposing the active architecture when available."""

    def __init__(self, arch=None):
        self.arch = arch or device.vendor_name

__all__ = ["_state"]
