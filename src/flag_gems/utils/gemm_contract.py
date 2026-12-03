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

"""Output metadata checks shared by mm and bmm."""

import functools

import torch

from flag_gems.ops.copy import copy_
from flag_gems.ops.fill import fill_scalar_


def prepare_out(out, shape, dtype, device):
    if out.dtype != dtype:
        raise RuntimeError(f"expected out dtype {dtype}, got {out.dtype}")
    if out.device != device:
        raise RuntimeError("input and out must be on the same device")
    if tuple(out.shape) != tuple(shape):
        out.resize_(shape)
    if any(size > 1 and stride == 0 for size, stride in zip(out.shape, out.stride())):
        raise RuntimeError("out has overlapping elements")
    return out


def matrix_contract(rank, *, out=False, contiguous_out=False):
    """Validate GEMM metadata before launch; preserve out identity and aliases."""

    def decorate(fn):
        @functools.wraps(fn)
        def checked(a, b, *args, **kwargs):
            if a.ndim != rank or b.ndim != rank:
                raise RuntimeError(f"expected two {rank}-D tensors")
            if a.dtype != b.dtype or a.device != b.device:
                raise RuntimeError("matrix inputs must have the same dtype and device")
            if a.shape[-1] != b.shape[-2] or (rank == 3 and a.shape[0] != b.shape[0]):
                raise RuntimeError("incompatible matrix dimensions")
            shape = (*a.shape[:-1], b.shape[-1])
            if out:
                result = kwargs.pop("out", args[0] if args else None)
                if result is None:
                    raise TypeError("out is required")
                # An alias must be read completely before resizing or writing it.
                alias = torch._C._is_alias_of(result, a) or torch._C._is_alias_of(
                    result, b
                )
                if result.dtype != a.dtype or result.device != a.device:
                    raise RuntimeError("out must have the input dtype and device")
                if alias:
                    target = torch.empty(shape, dtype=a.dtype, device=a.device)
                else:
                    prepare_out(result, shape, a.dtype, a.device)
                    target = (
                        torch.empty(shape, dtype=a.dtype, device=a.device)
                        if contiguous_out and not result.is_contiguous()
                        else result
                    )
            else:
                result = target = None
            if a.shape[-1] == 0 or any(size == 0 for size in shape):
                if target is None:
                    target = torch.empty(shape, dtype=a.dtype, device=a.device)
                if target.numel():
                    fill_scalar_(target, 0)
            elif out:
                fn(a, b, out=target)
            else:
                return fn(a, b, **kwargs)
            if out:
                if target is not result:
                    prepare_out(result, shape, a.dtype, a.device)
                    copy_(result, target)
                return result
            return target

        return checked

    return decorate
