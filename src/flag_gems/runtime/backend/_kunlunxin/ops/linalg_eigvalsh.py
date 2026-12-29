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

"""Kunlunxin implementation of ``torch.linalg.eigvalsh`` / ``linalg_eigvalsh.out``.

The generic register-tile kernel in ``flag_gems/ops/linalg_eigvalsh.py`` uses
``tl.trans`` and 2-D arithmetic-tile reductions; on the XPU3 Triton backend
those do not legalize (``TritonXPULegalize`` / ``out of resource: uni_sram``).
It also rejects ``tt.reduce`` inside a runtime loop.

For the small matrix orders this operator targets (``n <= 8``) the operator is
lowered to a scalar-register Jacobi kernel instead: the packed upper triangle of
the symmetric matrix lives in per-entry Triton values (each a vector over the
batch lanes), the pair schedule is unrolled once into the body of a runtime
sweep loop, and every rotation is pure elementwise arithmetic on those values.
All matrices of a batch (up to 64 lanes) are processed as lanes of one vector
program, so the whole operator is a single kernel launch.  The diagonal is
sorted ascending by an in-register odd-even transposition network.

Each plane rotation normalises the pair by its local maximum magnitude before
forming ``cos``/``sin``.  That keeps the rotation finite for extreme matrix
scales (e.g. ``1e-13`` or ``1e18``) where the unnormalised discriminant
``d1^2 + 4*apq^2`` would underflow or overflow; the matrix update itself still
uses the original scale.

All computation that produces the returned values happens inside the device
kernel; the host wrapper only validates metadata, allocates the output (or
resizes the provided ``out``) and launches.
"""

import importlib
import importlib.util
import logging
import os

import torch
import triton

from flag_gems.utils.code_cache import code_cache_dir

logger = logging.getLogger(__name__)

# Number of cyclic Jacobi sweeps needed per matrix order for float32 accuracy.
# Cyclic Jacobi converges quadratically, so a handful of sweeps reaches the
# float32 floor for the small orders this kernel targets.
_SWEEPS = {1: 1, 2: 1, 3: 3, 4: 4, 5: 4, 6: 4, 7: 4, 8: 5}
_MAX_SCALAR_N = 8
_BATCH_CHUNK = 64
_KERNELS = {}


def _generate_source(n):
    """Emit the Triton kernel for an ``n x n`` matrix (one sweep unrolled)."""
    lines = []
    emit = lines.append
    emit("import triton")
    emit("import triton.language as tl")
    emit("")
    emit("@triton.jit")
    emit(
        f"def _eigvalsh_klx_kernel_{n}("
        "A_ptr, Out_ptr, B, s_b, s_r, s_c, s_o, nsw, "
        "UPLO_L: tl.constexpr, W: tl.constexpr):"
    )
    emit("    bl = tl.arange(0, W)")
    emit("    bmask = bl < B")
    emit("    blc = tl.minimum(bl, B - 1)")
    emit("    boff = blc * s_b")
    # Packed upper triangle: a{i}_{j} holds A[i, j] for i <= j.
    for i in range(n):
        for j in range(i, n):
            if i == j:
                emit(
                    f"    a{i}_{j} = tl.load(A_ptr + boff + {i} * s_r + {j} * s_c, "
                    "mask=bmask, other=0.0)"
                )
            else:
                emit("    if UPLO_L:")
                emit(
                    f"        a{i}_{j} = tl.load(A_ptr + boff + {j} * s_r + {i} * s_c, "
                    "mask=bmask, other=0.0)"
                )
                emit("    else:")
                emit(
                    f"        a{i}_{j} = tl.load(A_ptr + boff + {i} * s_r + {j} * s_c, "
                    "mask=bmask, other=0.0)"
                )
    if n > 1:
        emit("    for sw in range(0, nsw):")
        ind = "        "
        for p in range(n - 1):
            for q in range(p + 1, n):
                pre = f"_{p}_{q}"
                body = [
                    (f"app{pre}", f"a{p}_{p}"),
                    (f"aqq{pre}", f"a{q}_{q}"),
                    (f"apq{pre}", f"a{p}_{q}"),
                    # Normalize only the rotation. Matrix updates retain the
                    # original scale, so extreme matrix magnitudes neither
                    # underflow the cutoff nor overflow the discriminant.
                    (
                        f"scale{pre}",
                        f"tl.maximum(tl.abs(apq{pre}), "
                        f"tl.maximum(tl.abs(app{pre}), tl.abs(aqq{pre})))",
                    ),
                    (f"safe{pre}", f"tl.where(scale{pre} > 0.0, scale{pre}, 1.0)"),
                    (f"off{pre}", f"apq{pre} / safe{pre}"),
                    (f"d1{pre}", f"aqq{pre} / safe{pre} - app{pre} / safe{pre}"),
                    (
                        f"rr{pre}",
                        f"tl.sqrt(d1{pre} * d1{pre} + 4.0 * off{pre} * off{pre})",
                    ),
                    (f"qv{pre}", f"tl.abs(d1{pre}) + rr{pre}"),
                    (f"den{pre}", f"2.0 * rr{pre} * qv{pre}"),
                    (
                        f"act{pre}",
                        f"(tl.abs(off{pre}) > 1e-12) & (den{pre} > 1e-30)",
                    ),
                    (f"iw{pre}", f"tl.rsqrt(tl.where(act{pre}, den{pre}, 1.0))"),
                    (f"c{pre}", f"tl.where(act{pre}, qv{pre} * iw{pre}, 1.0)"),
                    (
                        f"s{pre}",
                        f"tl.where(act{pre}, tl.where(d1{pre} >= 0.0, "
                        f"2.0 * off{pre} * iw{pre}, -2.0 * off{pre} * iw{pre}), 0.0)",
                    ),
                    (f"c2{pre}", f"c{pre} * c{pre}"),
                    (f"s2{pre}", f"s{pre} * s{pre}"),
                    (f"cs{pre}", f"2.0 * c{pre} * s{pre}"),
                    (
                        f"dpp{pre}",
                        f"c2{pre} * app{pre} - cs{pre} * apq{pre} + s2{pre} * aqq{pre}",
                    ),
                    (
                        f"dqq{pre}",
                        f"s2{pre} * app{pre} + cs{pre} * apq{pre} + c2{pre} * aqq{pre}",
                    ),
                ]
                for name, expr in body:
                    emit(ind + f"{name} = {expr}")
                for k in range(n):
                    if k == p or k == q:
                        continue
                    x = f"a{k}_{p}" if k < p else f"a{p}_{k}"
                    y = f"a{k}_{q}" if k < q else f"a{q}_{k}"
                    emit(ind + f"x{pre}_{k} = {x}")
                    emit(ind + f"y{pre}_{k} = {y}")
                    emit(ind + f"{x} = c{pre} * x{pre}_{k} - s{pre} * y{pre}_{k}")
                    emit(ind + f"{y} = s{pre} * x{pre}_{k} + c{pre} * y{pre}_{k}")
                emit(ind + f"a{p}_{p} = dpp{pre}")
                emit(ind + f"a{q}_{q} = dqq{pre}")
                # Keep the rotated corner exactly zero while preserving the
                # loop-carried vector type.
                emit(ind + f"a{p}_{q} = a{p}_{q} * 0.0")
    # Odd-even transposition sort of the diagonal, lane-wise for all batches.
    for pass_idx in range(n):
        for i in range(pass_idx % 2, n - 1, 2):
            emit(f"    lo{i}_{pass_idx} = tl.minimum(a{i}_{i}, a{i+1}_{i+1})")
            emit(f"    hi{i}_{pass_idx} = tl.maximum(a{i}_{i}, a{i+1}_{i+1})")
            emit(f"    a{i}_{i} = lo{i}_{pass_idx}")
            emit(f"    a{i+1}_{i+1} = hi{i}_{pass_idx}")
    # Clamp the store row as well: even if a tail lane ignores the mask it
    # rewrites the last valid row with the identical value it computed.
    emit("    ooff = tl.minimum(bl, B - 1) * s_o")
    for i in range(n):
        emit(f"    tl.store(Out_ptr + ooff + {i}, a{i}_{i}, mask=bmask)")
    return "\n".join(lines) + "\n"


def _get_kernel(n):
    kernel = _KERNELS.get(n)
    if kernel is not None:
        return kernel
    source = _generate_source(n)
    path = code_cache_dir() / f"linalg_eigvalsh_kunlunxin_{n}.py"
    tmp_path = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp_path.write_text(source, encoding="utf-8")
    os.replace(tmp_path, path)
    spec = importlib.util.spec_from_file_location(
        f"_gen_linalg_eigvalsh_kunlunxin_{n}", str(path)
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    kernel = getattr(module, f"_eigvalsh_klx_kernel_{n}")
    _KERNELS[n] = kernel
    return kernel


def _validate_input(tensor, uplo):
    if uplo not in ("L", "U"):
        raise RuntimeError(
            "Expected UPLO argument to be 'L' or 'U', but got " + str(uplo)
        )
    if tensor.dim() < 2:
        raise RuntimeError(
            "linalg.eigh: The input tensor A must have at least 2 dimensions."
        )
    if tensor.shape[-1] != tensor.shape[-2]:
        raise RuntimeError(
            "linalg.eigh: A must be batches of square matrices, but they are %d by %d matrices"
            % (tensor.shape[-2], tensor.shape[-1])
        )
    if tensor.is_complex():
        raise RuntimeError(
            "linalg_eigvalsh: complex input is not supported by the kunlunxin kernel"
        )
    if not tensor.dtype.is_floating_point:
        raise RuntimeError(
            "linalg_eigvalsh: expected a floating point tensor, got "
            + str(tensor.dtype)
        )


def _launch(mat, out, n, uplo):
    """Run the generated kernel over ``(B, n, n)`` -> contiguous ``(B, n)``."""
    kernel = _get_kernel(n)
    batch = mat.shape[0]
    sweeps = _SWEEPS[n]
    uplo_l = uplo == "L"
    start = 0
    while start < batch:
        chunk = min(batch - start, _BATCH_CHUNK)
        width = triton.next_power_of_2(chunk)
        a = mat[start : start + chunk]
        o = out[start : start + chunk]
        kernel[(1,)](
            a,
            o,
            chunk,
            a.stride(0),
            a.stride(1),
            a.stride(2),
            o.stride(0),
            sweeps,
            uplo_l,
            W=width,
            num_warps=1,
            num_stages=1,
        )
        start += chunk


def _generic_ops():
    return importlib.import_module("flag_gems.ops.linalg_eigvalsh")


def linalg_eigvalsh(self, UPLO="L"):
    logger.debug("GEMS_KUNLUNXIN LINALG_EIGVALSH")
    _validate_input(self, UPLO)
    n = int(self.shape[-1])
    if n == 0 or self.numel() == 0:
        return torch.empty(self.shape[:-2] + (n,), device=self.device, dtype=self.dtype)
    if n > _MAX_SCALAR_N:
        return _generic_ops().linalg_eigvalsh(self, UPLO)

    batch = int(self.numel() // (n * n))
    mat = self.reshape(batch, n, n)
    out = torch.empty((batch, n), device=self.device, dtype=self.dtype)
    _launch(mat, out, n, UPLO)
    return out.reshape(self.shape[:-2] + (n,))


def linalg_eigvalsh_out(self, UPLO="L", *, out):
    """Out overload of ``linalg_eigvalsh`` written directly into ``out``."""
    logger.debug("GEMS_KUNLUNXIN LINALG_EIGVALSH_OUT")
    _validate_input(self, UPLO)
    if out.dtype != self.dtype:
        raise RuntimeError(
            "Expected out tensor to have dtype %s, but got %s instead"
            % (self.dtype, out.dtype)
        )
    n = int(self.shape[-1])
    result_shape = self.shape[:-2] + (n,)
    out.resize_(result_shape)
    if n == 0 or self.numel() == 0:
        return out
    if n > _MAX_SCALAR_N:
        return _generic_ops().linalg_eigvalsh_out(self, UPLO, out=out)

    batch = int(self.numel() // (n * n))
    mat = self.reshape(batch, n, n)
    if out.is_contiguous():
        _launch(mat, out.reshape(batch, n), n, UPLO)
        return out
    result = torch.empty((batch, n), device=self.device, dtype=self.dtype)
    _launch(mat, result, n, UPLO)
    out.copy_(result.reshape(result_shape))
    return out


__all__ = ["linalg_eigvalsh", "linalg_eigvalsh_out"]
