# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0


def _unsafe_view(tensor, size):
    """Compatibility entry point for Torch-FL's metadata view bridge."""
    return tensor.view(size)
