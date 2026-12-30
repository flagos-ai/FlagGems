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

import ast
import importlib.util
import sys
import types
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
OP_REGISTRAR_PATH = ROOT / "src" / "flag_gems" / "runtime" / "op_registrar.py"


def _load_op_registrar_module():
    loaded = sys.modules.get("flag_gems.runtime.op_registrar")
    if loaded is not None:
        return loaded

    try:
        from flag_gems.runtime import op_registrar

        return op_registrar
    except ModuleNotFoundError as exc:
        if exc.name not in ("flag_gems", "triton") and not (exc.name or "").startswith(
            "triton."
        ):
            raise
    except RuntimeError as exc:
        if "No device were detected" not in str(exc):
            raise

    # CPU-only hosts without Triton or an accelerator still load the real
    # op_registrar.py file with minimal package stubs so PyTorch's real
    # dispatcher is exercised.
    module_name = "_test_isolated_flag_gems.runtime.op_registrar"
    existing = sys.modules.get(module_name)
    if existing is not None:
        return existing

    pkg_root = "_test_isolated_flag_gems"
    runtime_pkg = f"{pkg_root}.runtime"
    backend_pkg = f"{runtime_pkg}.backend"
    device_finder_mod = f"{backend_pkg}.device_finder"

    stub_modules = {
        pkg_root: types.ModuleType(pkg_root),
        runtime_pkg: types.ModuleType(runtime_pkg),
        backend_pkg: types.ModuleType(backend_pkg),
        f"{runtime_pkg}.common": types.ModuleType(f"{runtime_pkg}.common"),
        f"{runtime_pkg}.error": types.ModuleType(f"{runtime_pkg}.error"),
        device_finder_mod: types.ModuleType(device_finder_mod),
    }
    stub_modules[pkg_root].__path__ = []
    stub_modules[runtime_pkg].__path__ = []
    stub_modules[backend_pkg].__path__ = []
    stub_modules[f"{runtime_pkg}.common"].vendors = types.SimpleNamespace(
        NVIDIA="nvidia",
        ASCEND="ascend",
        CAMBRICON="cambricon",
        KUNLUNXIN="kunlunxin",
    )
    stub_modules[f"{runtime_pkg}.error"].register_error = lambda e: (
        _ for _ in ()
    ).throw(e)
    stub_modules[backend_pkg].get_unused_ops = lambda _vendor: []
    stub_modules[device_finder_mod].DeviceDetector = lambda: types.SimpleNamespace(
        dispatch_key="CUDA",
        vendor="nvidia",
        vendor_name="nvidia",
        name="cuda",
    )
    stub_modules[runtime_pkg].backend = stub_modules[backend_pkg]
    stub_modules[runtime_pkg].common = stub_modules[f"{runtime_pkg}.common"]
    stub_modules[runtime_pkg].error = stub_modules[f"{runtime_pkg}.error"]

    for name, mod in stub_modules.items():
        sys.modules[name] = mod

    spec = importlib.util.spec_from_file_location(module_name, OP_REGISTRAR_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


op_registrar_mod = _load_op_registrar_module()
GeneralOpRegistrar = op_registrar_mod.GeneralOpRegistrar


def _make_registrar(reg_key, lib, vendor_name=None):
    """Construct a GeneralOpRegistrar bound to a test dispatch key without
    running vendor-specific __init__ patches."""
    if vendor_name is None:
        vendor_name = "ascend" if reg_key == "PrivateUse1" else "nvidia"
    vendors = op_registrar_mod.common.vendors
    vendor = getattr(vendors, vendor_name.upper(), vendor_name)
    reg = GeneralOpRegistrar.__new__(GeneralOpRegistrar)
    reg.device = types.SimpleNamespace(
        dispatch_key=reg_key,
        vendor=vendor,
        vendor_name=vendor_name,
        name=reg_key.lower(),
    )
    reg.lib = lib
    reg.reg_key = reg_key
    reg.all_ops = []
    reg.all_keys = []
    return reg


def _dummy_op(*args, **kwargs):
    raise AssertionError("accelerator kernel must not be invoked for CPU/meta tensors")


@pytest.mark.parametrize("reg_key", ["CUDA", "PrivateUse1"])
def test_generic_autograd_fallthrough_preserves_cpu_and_meta_autograd(reg_key):
    """Generic ('Autograd', fallthrough_kernel) must scope to Autograd<reg_key>
    so CPU and meta tensors keep PyTorch's native autograd formulas."""
    # Compute native PyTorch reference gradients BEFORE installing scoped impls.
    expected_x = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
    expected_y = torch.tensor([4.0, 5.0, 6.0], requires_grad=True)
    (expected_x + expected_y).log().tanh().clone().sum().backward()

    config = (
        (
            "add.Tensor",
            _dummy_op,
            None,
            (("Autograd", torch.library.fallthrough_kernel),),
        ),
        ("abs", _dummy_op, None, (("Autograd", torch.library.fallthrough_kernel),)),
        ("log", _dummy_op, None, (("Autograd", torch.library.fallthrough_kernel),)),
        ("tanh", _dummy_op, None, (("Autograd", torch.library.fallthrough_kernel),)),
        ("clone", _dummy_op, None, (("Autograd", torch.library.fallthrough_kernel),)),
    )

    with torch.library._scoped_library("aten", "IMPL") as lib:
        reg = _make_registrar(reg_key, lib)
        for key, fn, _cond, extra in config:
            reg.register_impl(key, fn, extra)

        # Dispatch table confirms Autograd<reg_key> gets fallthrough while
        # AutogradCPU keeps its native autograd kernel.
        table = torch._C._dispatch_dump_table("aten::add.Tensor")
        assert f"Autograd{reg_key}: fallthrough" in table
        assert "AutogradCPU: fallthrough" not in table

        # CPU add / log / tanh / clone keep grad_fn and exact native gradients.
        x = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
        y = torch.tensor([4.0, 5.0, 6.0], requires_grad=True)
        z = (x + y).log().tanh().clone()
        assert z.requires_grad and z.grad_fn is not None
        z.sum().backward()
        assert torch.equal(x.grad, expected_x.grad)
        assert torch.equal(y.grad, expected_y.grad)

        # CPU abs (which delegates to abs.out internally) must not crash with
        # the out= autograd RuntimeError and must compute exact gradients.
        a = torch.tensor([-2.0, 3.0], requires_grad=True)
        b = torch.abs(a)
        assert b.requires_grad and b.grad_fn is not None
        b.sum().backward()
        assert torch.equal(a.grad, torch.tensor([-1.0, 1.0]))

        # Meta tensors (used by torch.compile / FakeTensor tracing) must keep grad_fn.
        m1 = torch.empty(3, device="meta", requires_grad=True)
        m2 = torch.empty(3, device="meta", requires_grad=True)
        mout = m1 + m2
        assert mout.requires_grad and mout.grad_fn is not None


@pytest.mark.parametrize("reg_key", ["CUDA", "PrivateUse1"])
def test_composite_conjugate_and_sparse_entries_preserve_cpu_autograd(reg_key):
    """Multi-key entries like aten::real (with Conjugate) and aten::_sparse_addmm
    must scope their generic Autograd fallthrough to Autograd<reg_key>."""

    def _real_conj(x):
        return torch.ops.aten.real.default(x.resolve_conj())

    with torch.library._scoped_library("aten", "IMPL") as lib:
        reg = _make_registrar(reg_key, lib)
        reg.register_impl(
            "real",
            _dummy_op,
            (
                (reg_key, _dummy_op),
                (torch._C.DispatchKey.Conjugate.name, _real_conj),
                ("Autograd", torch.library.fallthrough_kernel),
            ),
        )
        reg.register_impl(
            "_sparse_addmm",
            _dummy_op,
            (
                ("Autograd", torch.library.fallthrough_kernel),
                f"Sparse{reg_key}",
                f"SparseCsr{reg_key}",
            ),
        )

        real_table = torch._C._dispatch_dump_table("aten::real")
        assert f"Autograd{reg_key}: fallthrough" in real_table
        assert "AutogradCPU: fallthrough" not in real_table

        sparse_table = torch._C._dispatch_dump_table("aten::_sparse_addmm")
        assert f"Autograd{reg_key}: fallthrough" in sparse_table
        assert "AutogradCPU: fallthrough" not in sparse_table

        z = torch.tensor([1.0 + 2.0j, 3.0 - 4.0j], requires_grad=True)
        out = torch.real(z)
        assert out.requires_grad and out.grad_fn is not None
        out.sum().backward()
        assert torch.equal(z.grad, torch.tensor([1.0 + 0.0j, 1.0 + 0.0j]))

        zc = torch.tensor([1.0 + 2.0j, 3.0 - 4.0j], requires_grad=True)
        out_conj = torch.real(zc.conj())
        assert out_conj.requires_grad and out_conj.grad_fn is not None
        out_conj.sum().backward()
        assert torch.equal(zc.grad, torch.tensor([1.0 + 0.0j, 1.0 + 0.0j]))


def test_resolve_dispatch_impls_edge_cases():
    """Verify non-fallthrough Autograd entries, explicit backend Autograd
    precedence in both orders, one-shot generator inputs, and CPU backend
    scoping."""
    with torch.library._scoped_library("aten", "IMPL") as lib:
        # 1. Plain ("Autograd",) or ("Autograd", custom_fn) must NOT be rewritten.
        reg_cuda = _make_registrar("CUDA", lib)
        _, impls_plain = reg_cuda._resolve_dispatch_impls(_dummy_op, ("Autograd",))
        assert impls_plain == [("Autograd", _dummy_op)]

        def _custom_autograd(*args, **kwargs):
            return None

        _, impls_custom = reg_cuda._resolve_dispatch_impls(
            _dummy_op, (("Autograd", _custom_autograd),)
        )
        assert impls_custom == [("Autograd", _custom_autograd)]

        # 2. One-shot generator/iterator extra_dispatch_keys must not be exhausted.
        gen = (
            spec
            for spec in (("Autograd", torch.library.fallthrough_kernel), "SparseCUDA")
        )
        _, impls_gen = reg_cuda._resolve_dispatch_impls(_dummy_op, gen)
        assert impls_gen == [
            ("AutogradCUDA", torch.library.fallthrough_kernel),
            ("SparseCUDA", _dummy_op),
        ]

        # 3. If an explicit Autograd<reg_key> entry is already present (plain key
        # or 2-tuple, in either order), drop the redundant rewritten fallthrough
        # instead of registering Autograd<reg_key> twice.
        reg_p1 = _make_registrar("PrivateUse1", lib, vendor_name="evas")
        _, impls_dedup = reg_p1._resolve_dispatch_impls(
            _dummy_op,
            (("Autograd", torch.library.fallthrough_kernel), "AutogradPrivateUse1"),
        )
        assert impls_dedup == [("AutogradPrivateUse1", _dummy_op)]

        for specs in (
            (
                ("Autograd", torch.library.fallthrough_kernel),
                ("AutogradPrivateUse1", _custom_autograd),
            ),
            (
                ("AutogradPrivateUse1", _custom_autograd),
                ("Autograd", torch.library.fallthrough_kernel),
            ),
        ):
            _, impls_pair = reg_p1._resolve_dispatch_impls(_dummy_op, specs)
            assert impls_pair == [("AutogradPrivateUse1", _custom_autograd)]

        # 4. CPU backend scopes generic Autograd fallthrough to AutogradCPU,
        # leaving AutogradMeta intact.
        reg_cpu = _make_registrar("CPU", lib, vendor_name="arm")
        _, impls_cpu = reg_cpu._resolve_dispatch_impls(
            _dummy_op, (("Autograd", torch.library.fallthrough_kernel),)
        )
        assert impls_cpu == [("AutogradCPU", torch.library.fallthrough_kernel)]

        # 5. Empty/missing reg_key leaves generic Autograd unchanged safely.
        reg_empty = _make_registrar("", lib)
        _, impls_empty = reg_empty._resolve_dispatch_impls(
            _dummy_op, (("Autograd", torch.library.fallthrough_kernel),)
        )
        assert impls_empty == [("Autograd", torch.library.fallthrough_kernel)]


def test_ast_exec_without_torch_in_scope_still_resolves_non_autograd_keys():
    """Keep compatibility with host-only AST exec tests (test_dynamic_override.py)
    that instantiate GeneralOpRegistrar without torch in globals."""
    tree = ast.parse(OP_REGISTRAR_PATH.read_text())
    body_nodes = [
        node
        for node in tree.body
        if isinstance(node, ast.Assign)
        or (isinstance(node, ast.ClassDef) and node.name == "GeneralOpRegistrar")
    ]
    scope = {
        "DeviceDetector": lambda: types.SimpleNamespace(
            dispatch_key="CUDA", vendor="test", vendor_name="test", name="cuda"
        ),
        "common": types.SimpleNamespace(vendors=op_registrar_mod.common.vendors),
        "backend": types.SimpleNamespace(get_unused_ops=lambda _vendor: []),
        "error": types.SimpleNamespace(
            register_error=lambda e: (_ for _ in ()).throw(e)
        ),
    }
    exec(
        compile(
            ast.Module(body=body_nodes, type_ignores=[]), "<registrar class>", "exec"
        ),
        scope,
    )
    assert "torch" not in scope
    registered = []
    library = types.SimpleNamespace(
        impl=lambda key, fn, device: registered.append((key, fn, device))
    )
    scope["GeneralOpRegistrar"]((("add.Tensor", _dummy_op),), lib=library)
    assert registered == [("add.Tensor", _dummy_op, "CUDA")]
