"""EVAS LibEntry wrapper.

FlagTree EVAS always uses automatic dual-die scheduling with no per-launch
placement kwargs, so the common LibEntry cache key covers the full identity.
"""

from flag_gems.utils.libentry import LibEntry


def libentry():
    return LibEntry
