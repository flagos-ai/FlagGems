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

import pytest
import torch

import flag_gems

from . import accuracy_utils as utils

ROLL_SHIFTS_DIMS = [
    (1, 0),
    (-1, 0),
    (2, -1),
    (3, 1),
]


@pytest.mark.roll
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES + utils.ALL_INT_DTYPES)
@pytest.mark.parametrize("shifts_dims", ROLL_SHIFTS_DIMS)
def test_roll_single_dim(shape, dtype, shifts_dims):
    shifts, dims = shifts_dims
    ndim = len(shape)
    # Adjust dims if it's out of range for this shape
    if dims >= ndim or dims < -ndim:
        # Skip test if dims is out of range for the specified shape
        return

    if dtype in utils.ALL_FLOAT_DTYPES:
        inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    else:
        inp = torch.randint(-1000, 1000, shape, device=flag_gems.device).to(dtype)
    ref_inp = utils.to_reference(inp, False)

    ref_out = torch.roll(ref_inp, shifts, dims)
    res_out = flag_gems.roll(inp, shifts, dims)

    utils.gems_assert_equal(res_out, ref_out)


ROLL_MULTI_DIMS = [
    ((1, 2), (0, 1)),
    ((-1, 1), (0, -1)),
    ((2, -2), (-2, -1)),
]


@pytest.mark.roll
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize("shifts_dims", ROLL_MULTI_DIMS)
def test_roll_multi_dims(shape, dtype, shifts_dims):
    shifts, dims = shifts_dims
    ndim = len(shape)
    # Check all dims are valid for this shape
    for d in dims:
        if d >= ndim or d < -ndim:
            # Skip the case when dims is out of range for the shape
            return

    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp, False)

    ref_out = torch.roll(ref_inp, shifts, dims)
    res_out = flag_gems.roll(inp, shifts, dims)

    utils.gems_assert_equal(res_out, ref_out)


ROLL_FLATTEN_SHIFTS = [1, -1, 5, -3]


@pytest.mark.roll
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize("shifts", ROLL_FLATTEN_SHIFTS)
def test_roll_flatten(shape, dtype, shifts):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp, False)

    # Roll without specifying dims (flatten case)
    ref_out = torch.roll(ref_inp, shifts)
    res_out = flag_gems.roll(inp, shifts)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.roll
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_roll_with_non_dense_input(shape, dtype):
    if len(shape) < 2:
        # Need at least 2D for non-dense test
        return

    shape_dilated = tuple(item * 2 for item in shape)
    inp = torch.randn(shape_dilated, dtype=dtype, device=flag_gems.device)[::2, ::2]
    ref_inp = utils.to_reference(inp, False)

    shifts = 2
    dims = 0

    ref_out = torch.roll(ref_inp, shifts, dims)
    res_out = flag_gems.roll(inp, shifts, dims)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.roll_backward
@pytest.mark.parametrize(
    "shape,shifts,dims",
    [
        ((7, 11), 3, 0),
        ((4, 5, 6), -2, -1),
        ((3, 5, 7), (1, -2), (0, 2)),
        ((3, 5, 7), (2, -1), (1, 1)),
        ((17,), 5, None),
    ],
)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_roll_backward(shape, shifts, dims, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    grad = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp.detach()).requires_grad_()
    res_inp = inp.detach().requires_grad_()

    ref_out = (
        torch.roll(ref_inp, shifts, dims)
        if dims is not None
        else torch.roll(ref_inp, shifts)
    )
    res_out = flag_gems.roll(res_inp, shifts, dims)
    (ref_grad,) = torch.autograd.grad(ref_out, ref_inp, utils.to_reference(grad))
    (res_grad,) = torch.autograd.grad(res_out, res_inp, grad)
    direct_grad = flag_gems.roll_backward(grad, shifts, dims)

    utils.gems_assert_equal(res_grad, ref_grad)
    utils.gems_assert_equal(direct_grad, ref_grad)


@pytest.mark.roll_backward
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_roll_backward_registered_dispatch(dtype):
    inp = torch.randn((7, 11), dtype=dtype, device=flag_gems.device, requires_grad=True)
    grad = torch.randn((7, 11), dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp.detach()).requires_grad_()
    (ref_grad,) = torch.autograd.grad(
        torch.roll(ref_inp, (2, -3), (0, 1)),
        ref_inp,
        utils.to_reference(grad),
    )

    lib = torch.library.Library("aten", "IMPL")
    previous_registrar = getattr(flag_gems, "current_work_registrar", None)
    try:
        flag_gems.only_enable(lib=lib, include=["roll"])
        out = torch.roll(inp, (2, -3), (0, 1))
        assert "RollAutogradFunction" in type(out.grad_fn).__name__
        (res_grad,) = torch.autograd.grad(out, inp, grad)
    finally:
        lib._destroy()
        flag_gems.current_work_registrar = previous_registrar

    utils.gems_assert_equal(res_grad, ref_grad)


@pytest.mark.roll_backward
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_roll_backward_noncontiguous(dtype):
    inp = torch.randn((5, 7), dtype=dtype, device=flag_gems.device).t()
    grad = torch.randn((5, 7), dtype=dtype, device=flag_gems.device).t()
    ref_inp = utils.to_reference(inp.detach()).requires_grad_()
    res_inp = inp.detach().requires_grad_()

    (ref_grad,) = torch.autograd.grad(
        torch.roll(ref_inp, 2, 0), ref_inp, utils.to_reference(grad)
    )
    (res_grad,) = torch.autograd.grad(flag_gems.roll(res_inp, 2, 0), res_inp, grad)
    utils.gems_assert_equal(res_grad, ref_grad)


def _msprof_env(root):
    import ctypes
    import os
    from pathlib import Path

    # Some CANN builds link msprof_analysis against the development name.
    # A runtime-only image may provide just the SQLite 3 soname.
    try:
        ctypes.CDLL("libsqlite3.so")
        return None
    except OSError:
        pass

    # Python can bundle SQLite statically. Resolve the system library
    # explicitly and identify its mapped file by the address of its symbol.
    runtime = ctypes.CDLL("libsqlite3.so.0")
    address = ctypes.cast(runtime.sqlite3_libversion, ctypes.c_void_p).value
    with open("/proc/self/maps") as mappings:
        for line in mappings:
            region = line.split(maxsplit=1)[0]
            start, end = region.split("-")
            if int(start, 16) <= address < int(end, 16):
                path = line.rstrip().split(maxsplit=5)[5]
                library = Path(path).resolve(strict=True)
                break
        else:
            raise RuntimeError("Cannot locate the mapped SQLite 3 runtime")

    (Path(root) / "libsqlite3.so").symlink_to(library)
    env = os.environ.copy()
    search = env.get("LD_LIBRARY_PATH")
    env["LD_LIBRARY_PATH"] = root + os.pathsep + search if search else root
    return env


def _ascend_roll_backward_tasks(out, inp, grad):
    import sqlite3
    import subprocess
    from contextlib import closing
    from pathlib import Path
    from tempfile import TemporaryDirectory

    from torch_npu import profiler

    # Keep the capture path short even under long pytest and runner paths.
    # Read CANN tasks directly: torch_npu's optional post-processing can
    # fail after export and leave no merged PyTorch database.
    with TemporaryDirectory() as root:
        torch.npu.synchronize()
        with profiler.profile(
            activities=[profiler.ProfilerActivity.NPU],
            schedule=profiler.schedule(wait=0, warmup=1, active=1, repeat=1),
            on_trace_ready=profiler.tensorboard_trace_handler(
                root, worker_name="roll", analyse_flag=False
            ),
        ) as prof:
            prof.step()  # Finish warmup before the only backward call.
            torch.autograd.grad(out, inp, grad)
            torch.npu.synchronize()
            prof.step()

        captures = list(Path(root).glob("*_ascend_pt/PROF_*"))
        assert len(captures) == 1, f"Expected one CANN capture, got {captures}"
        export = subprocess.run(
            ["msprof", "--export=on", "--type=db", f"--output={captures[0]}"],
            env=_msprof_env(root),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=120,
        )
        # msprof can report success even when its Python worker fails.
        failed = "Traceback (" in export.stdout or "ImportError:" in export.stdout
        assert (
            export.returncode == 0 and not failed
        ), f"msprof export failed: {export.stdout}"
        traces = list(captures[0].glob("msprof_*.db"))
        assert (
            len(traces) == 1
        ), f"Expected one msprof DB, got {traces}: {export.stdout}"
        # Count the entire step. A copy or an unnamed task must also fail.
        with closing(sqlite3.connect(traces[0].as_uri() + "?mode=ro", uri=True)) as db:
            return db.execute("""
                SELECT kind.value, kernel.value, task.endNs - task.startNs
                FROM TASK AS task
                LEFT JOIN STRING_IDS AS kind ON kind.id = task.taskType
                LEFT JOIN COMPUTE_TASK_INFO AS info
                    ON info.globalTaskId = task.globalTaskId
                LEFT JOIN STRING_IDS AS kernel ON kernel.id = info.name
                """).fetchall()


@pytest.mark.roll_backward
@utils._SKIP_CUDA_PROFILER_ON_NPU
def test_roll_backward_single_kernel():
    if flag_gems.vendor_name == "enflame":
        pytest.skip(
            "enflame GCU / ascend torch profiler reports device_time_total=0 for "
            "every kernel activity on this backend, so the single-launch assertion "
            "cannot observe the backward kernel"
        )
    from torch.profiler import ProfilerActivity, profile

    inp = torch.randn(
        (32, 64), dtype=torch.float32, device=flag_gems.device, requires_grad=True
    )
    grad = torch.randn((32, 64), dtype=torch.float32, device=flag_gems.device)
    out = flag_gems.roll(inp, (3, -5), (0, 1))

    if flag_gems.vendor_name == "ascend":
        tasks = _ascend_roll_backward_tasks(out, inp, grad)
        assert len(tasks) == 1, tasks
        kind, name, duration = tasks[0]
        assert kind == "KERNEL_AIVEC" and duration > 0, tasks
        assert name and "_roll_dense" in name.lower(), tasks
        launches = [(name, 1)]
    else:
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            torch.autograd.grad(out, inp, grad)
            flag_gems.runtime.torch_device_fn.synchronize()

        launches = [
            (event.key, event.count)
            for event in prof.key_averages()
            if event.device_time_total > 0
        ]
    kernels = [item for item in launches if "roll" in item[0].lower()]
    assert len(kernels) == 1 and kernels[0][1] == 1, launches
    assert sum(count for _, count in launches) == 1, launches


@pytest.mark.roll
@pytest.mark.parametrize(
    "shape,strided,shifts,dims",
    [
        ((9, 11), False, (2, -3), (0, -1)),
        ((9, 11), True, (2, -3), (0, -1)),
        ((9, 11), True, 2**40 + 1, None),
        ((9, 11), True, (2, -2), (1, -1)),
        ((9, 11), False, 0, 1),
        ((0, 11), False, (1, 3), (0, 1)),
    ],
)
def test_roll_int16_edges(shape, strided, shifts, dims):
    ref_inp = torch.arange(shape[0] * shape[1], dtype=torch.int16).reshape(shape)
    if ref_inp.numel():
        ref_inp[0, 0] = torch.iinfo(torch.int16).min
        ref_inp[0, 2] = torch.iinfo(torch.int16).max
    inp = ref_inp.to(flag_gems.device)
    if strided:
        ref_inp, inp = ref_inp.t()[::2, :], inp.t()[::2, :]
    kwargs = {"shifts": shifts}
    if dims is not None:
        kwargs["dims"] = dims
    ref_out = torch.roll(ref_inp, **kwargs)
    out = flag_gems.roll(inp, **kwargs)
    utils.gems_assert_equal(out, ref_out)
    if inp.numel():
        assert inp.untyped_storage().data_ptr() != out.untyped_storage().data_ptr()
    utils.gems_assert_equal(inp, ref_inp)


@pytest.mark.roll
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend", reason="Ascend layout regression"
)
@pytest.mark.parametrize(
    "shape,memory_format",
    [((2, 3, 4, 5), torch.channels_last), ((2, 3, 4, 5, 6), torch.channels_last_3d)],
)
def test_roll_ascend_channels_last(shape, memory_format):
    ref_inp = torch.empty(shape, dtype=torch.int16, memory_format=memory_format)
    ref_inp.random_(-32768, 32767)
    inp = ref_inp.to(flag_gems.device)
    assert inp.is_contiguous(memory_format=memory_format)
    for shifts, dims in ((1, 1), ((2, 1), (1, -1)), (7, None)):
        reference = (
            torch.roll(ref_inp, shifts)
            if dims is None
            else torch.roll(ref_inp, shifts, dims)
        )
        actual = flag_gems.roll(inp, shifts, dims)
        utils.gems_assert_equal(actual, reference)
        assert actual.stride() == reference.stride()


@pytest.mark.roll
@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend layout coverage")
@pytest.mark.parametrize(
    "shape,memory_format",
    [((2, 3, 5, 7), torch.channels_last), ((2, 3, 4, 5, 6), torch.channels_last_3d)],
)
def test_roll_ascend_conjugate_channels_last(shape, memory_format):
    host = torch.randn(shape, dtype=torch.complex64).contiguous(
        memory_format=memory_format
    )
    inp = host.to(flag_gems.device).conj()
    assert inp.is_conj() and inp.is_contiguous(memory_format=memory_format)
    for shifts, dims in (
        ((2, -1), (1, 3)),
        ((1, -1), (1, 1)),
        ((1, 3), (0, 1)),
        (0, 1),
    ):
        ref = torch.roll(host.conj(), shifts, dims)
        actual = flag_gems.roll(inp, shifts, dims)
        assert actual.stride() == ref.stride()
        assert actual.untyped_storage().data_ptr() != inp.untyped_storage().data_ptr()
        utils.gems_assert_equal(actual.cpu().resolve_conj(), ref.resolve_conj())
    utils.gems_assert_equal(inp.cpu().resolve_conj(), host.conj().resolve_conj())


@pytest.mark.roll
@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend storage coverage")
def test_roll_ascend_preserves_float_bits():
    host = torch.tensor(
        [0, -2147483648, 0x7F800000, -0x00800000, 0x7FC01234, 0x7F7FFFFF],
        dtype=torch.int32,
    ).view(torch.float32)
    inp = host.to(flag_gems.device)
    actual = flag_gems.roll(inp, -(2**40) + 5)
    expected = torch.roll(host.view(torch.int32), -(2**40) + 5)
    utils.gems_assert_equal(actual.cpu().view(torch.int32), expected)


@pytest.mark.roll
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend", reason="Ascend dispatch coverage"
)
@pytest.mark.parametrize("shifts,dims", [(5, None), ((2, -3), (0, 1))])
def test_roll_ascend_registered_forward_backward(shifts, dims):
    host = torch.randn((7, 19), dtype=torch.float32, requires_grad=True)
    inp = host.detach().to(flag_gems.device).requires_grad_()
    host_grad = torch.randn_like(host)
    kwargs = {"shifts": shifts}
    if dims is not None:
        kwargs["dims"] = dims
    reference = torch.roll(host, **kwargs)
    (reference_grad,) = torch.autograd.grad(reference, host, host_grad)

    lib = torch.library.Library("aten", "IMPL")
    previous_registrar = getattr(flag_gems, "current_work_registrar", None)
    try:
        flag_gems.only_enable(lib=lib, include=["roll"])
        actual = torch.roll(inp, **kwargs)
        (actual_grad,) = torch.autograd.grad(actual, inp, host_grad.to(inp.device))
    finally:
        lib._destroy()
        flag_gems.current_work_registrar = previous_registrar

    utils.gems_assert_equal(actual, reference)
    utils.gems_assert_equal(actual_grad, reference_grad)


@pytest.mark.roll
@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend tile boundaries")
@pytest.mark.parametrize(
    "shape,step,shifts,dims",
    [
        ((2049, 8193), 1, -113, None),
        ((1025, 63), 1, (3, -5), (0, 1)),
        ((101, 127), 2, -7, 0),
        ((101, 129), 3, 5, 0),
    ],
)
def test_roll_ascend_tile_boundaries(shape, step, shifts, dims):
    host = torch.randint(-32768, 32768, shape, dtype=torch.int16)
    inp = host.to(flag_gems.device)[::step]
    reference = torch.roll(host[::step], shifts, dims if dims is not None else ())
    actual = flag_gems.roll(inp, shifts, dims)
    utils.gems_assert_equal(actual, reference)
    utils.gems_assert_equal(inp, host[::step])
    assert actual.stride() == reference.stride()
    assert actual.untyped_storage().data_ptr() != inp.untyped_storage().data_ptr()
