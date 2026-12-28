# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Rebuild a call that was recorded against a benchmark's own torch_op.

``_recon.materialize`` reconstructs an *aten* call: it walks the aten schema to
supply parameters the record omits and coerces a recorded scalar into the int
list the schema declares (``kernel_size=2`` -> ``[2, 2]``).

Both are wrong when the baseline reference is the torch-level function the
benchmark declared rather than an aten overload. The record is already a
complete, valid call to that function -- the benchmark executed it -- so a
parameter the aten schema calls missing is one the function defaults, and
fabricating it changes the call. The coercion is worse than cosmetic:
``config()`` keys the record on these very values while ``base.py`` keys the
lookup on what the benchmark passed, so an expanded scalar makes the record
unfindable.

The schema is still needed to tell a recorded tensor shape from a genuine int
list (``input=[1, 3, 512, 512]`` is a tensor, ``output_size=[1024, 1024]`` is
not), so it is consulted for types but never for arity.
"""

import _recon

# Values whose recorded form is not what the callee takes: a dtype and a device
# are stored as strings, and a layout/memory format has no accepted spelling.
_TYPED = ("ScalarType", "Layout", "MemoryFormat", "Device")


def _value(value, typ, dtype, device, name=None):
    raw = typ.replace("(a!)", "").replace("(a)", "").rstrip("?").strip()
    if raw in _TYPED or _recon._clean_type(typ)[0] in ("Tensor", "TensorList"):
        return _recon._materialize_value(value, typ, dtype, device, name)
    return value


def materialize(schema, detail, dtype, device):
    """-> (args, kwargs) holding the recorded values, tensors materialized."""
    schema_args = _recon.parse_schema(schema)
    by_name = {a["name"]: a["type"] for a in schema_args}
    pos_args, kwargs = _recon.split_detail(detail)

    args = []
    for i, value in enumerate(pos_args):
        spec = schema_args[i] if i < len(schema_args) else None
        typ = spec["type"] if spec else "Tensor"
        args.append(_value(value, typ, dtype, device, spec["name"] if spec else None))

    return tuple(args), {
        name: _value(value, by_name.get(name, "Tensor"), dtype, device, name)
        for name, value in kwargs.items()
    }
