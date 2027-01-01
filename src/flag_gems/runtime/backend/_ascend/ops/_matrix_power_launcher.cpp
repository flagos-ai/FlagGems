// Copyright 2026 FlagOS Contributors
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include <Python.h>
#include <pybind11/pybind11.h>
#include <runtime/runtime/rt.h>
#include <torch/csrc/Dtype.h>
#include <torch/csrc/autograd/python_variable.h>
#include <torch/library.h>
#include <torch_npu/csrc/core/npu/NPUFunctions.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include <array>
#include <memory>
#include <string>

namespace py = pybind11;
namespace {
// 910B FlagTree launcher ABI. The Python side checks the generated layout
// and excludes kernels requiring workspaces or synchronization locks.
struct __attribute__((packed)) Arguments {
  uint64_t control;
  void *lock;
  void *workspace;
  void *src;
  void *dst;
  int32_t m, square, size, full, count, extra, grid, y, z;
};

// Queue five row kernels together, then commit the inverse only if every
// residual passes. No storage or stream is cached.
struct __attribute__((packed)) InverseRow {
  uint64_t control;
  void *lock;
  void *workspace;
  void *a;
  void *b;
  void *out;
  void *status;
  int32_t m, grid, y, z;
};

py::cpp_function make_inverse(py::tuple kernels, int device, int m, int grid) {
  TORCH_CHECK(kernels.size() == 4 && m > 0 && m <= 64 && grid > 0 && grid % m == 0);
  std::array<void *, 4> functions;
  for (size_t i = 0; i < functions.size(); ++i) {
    functions[i] = reinterpret_cast<void *>(kernels[i].attr("function").cast<uintptr_t>());
  }
  return py::cpp_function([=](py::handle input, py::handle output) {
    (void)kernels;  // Own the executables for the lifetime of this launcher.
    if (c10_npu::current_device() != device) return false;
    for (auto obj : {input, output}) {
      if (!THPVariable_CheckExact(obj.ptr())) return false;
      const auto &t = THPVariable_Unpack(obj.ptr());
      if (!t.device().is_privateuseone() || t.get_device() != device || !t.is_contiguous() ||
          t.numel() != int64_t(grid) * m || t.scalar_type() != at::kFloat || t.is_neg() ||
          (uintptr_t(t.data_ptr()) % 16))
        return false;
    }
    auto a = THPVariable_Unpack(input.ptr());
    auto out = THPVariable_Unpack(output.ptr());
    py::gil_scoped_release release;
    auto stream = c10_npu::getCurrentNPUStream(device);
    auto raw = stream.stream(false);
    auto x = at::empty_like(a), y = at::empty_like(a), r = at::empty_like(a);
    auto status = at::empty({grid}, a.options().dtype(at::kInt));
    std::array<void *, 6> data {a.data_ptr(),
                                x.data_ptr(),
                                y.data_ptr(),
                                r.data_ptr(),
                                status.data_ptr(),
                                out.data_ptr()};
    auto submit = [&](bool finish) {
      at_npu::native::OpCommand::RunOpApiV3(
          "matrix_power_out",
          [functions, raw, data, m, grid, finish]() -> int {
            uint64_t control;
            uint32_t len;
            int rc = rtGetC2cCtrlAddr(&control, &len);
            if (rc) return rc;
            auto run = [&](int kernel, int left, int right, int dst) {
              InverseRow
                  p {control, nullptr, nullptr, data[left], data[right], data[dst], data[4], m, grid, 1, 1};
              return rtKernelLaunch(functions[kernel], grid, &p, sizeof(p), nullptr, raw);
            };
            if (finish) return run(1, 1, 3, 5);
            if ((rc = run(0, 0, 1, 3))) return rc;  // seed
            if ((rc = run(1, 1, 3, 2))) return rc;  // first update
            if ((rc = run(2, 0, 2, 3))) return rc;  // residual
            if ((rc = run(1, 2, 3, 1))) return rc;  // second update
            return run(3, 0, 1, 3);                 // checked residual
          },
          false,
          &stream);
    };
    submit(false);
    // Read only the status bits. On rejection, the pivoted path still
    // sees the unmodified input, even for an aliased output.
    auto host = status.cpu();
    auto flags = host.const_data_ptr<int32_t>();
    for (int i = 0; i < grid; ++i) {
      if (flags[i]) return false;
    }
    submit(true);
    return true;
  });
}

struct __attribute__((packed)) Product {
  uint64_t control;
  void *lock;
  void *workspace;
  void *a;
  void *b;
  void *dst;
  int32_t batch, m, sa, ra, sb, rb, sc, rc, grid, y, z;
};

// Only compiled code and the index schedule survive across calls. A
// thread may switch devices, streams or storage between consecutive calls.
struct Plan {
  void *fn;
  int dev;
  at::ScalarType dtype;
  int m, batch, grid;
  int64_t exponent;
  std::string steps;

  bool run(const at::Tensor &x, int64_t n, at::Tensor &out) const {
    if (n != exponent) return false;
    if (!x.device().is_privateuseone() || x.get_device() != dev || out.device() != x.device() ||
        x.scalar_type() != dtype || out.scalar_type() != dtype || x.dim() < 2 || x.size(-1) != m ||
        x.size(-2) != m || x.numel() != int64_t(batch) * m * m || !x.sizes().equals(out.sizes()) ||
        !x.is_contiguous() || !out.is_contiguous() || x.is_alias_of(out) || x.is_neg() || out.is_neg() ||
        c10_npu::current_device() != dev)
      return false;

    void *src = x.data_ptr(), *dst = out.data_ptr();
    if ((uintptr_t(src) | uintptr_t(dst)) % 16) return false;
    auto stream = c10_npu::getCurrentNPUStream(dev);
    auto raw = stream.stream(false);
    const int sq = m * m;
    if (steps.empty()) {
      int size = sq * batch, full = size / (x.element_size() == 4 ? 8192 : 16384);
      Arguments p {0, nullptr, nullptr, src, dst, m, sq, size, full, full / grid, full % grid, grid, 1, 1};
      at_npu::native::OpCommand::RunOpApiV3(
          "matrix_power_out",
          [fn = fn, grid = grid, p, raw]() mutable -> int {
            uint64_t control;
            uint32_t len;
            int rc = rtGetC2cCtrlAddr(&control, &len);
            if (rc) return rc;
            p.control = control;
            return rtKernelLaunch(fn, grid, &p, sizeof(p), nullptr, raw);
          },
          false,
          &stream);
    } else {
      // Copy the small index sequence for the asynchronous task. Scratch
      // tensors are allocated on the caller's current stream, just like out.

      std::array<at::Tensor, 2> scratch;
      std::array<void *, 4> ptrs {src, dst, nullptr, nullptr};
      for (int i = 0; i < 2; ++i) {
        if (steps.find(static_cast<char>(i + 2)) != std::string::npos) {
          scratch[i] = at::empty_like(x);
          ptrs[i + 2] = scratch[i].data_ptr();
        }
      }
      Product p {0, nullptr, nullptr, nullptr, nullptr, nullptr, batch, m, sq, m, sq, m, sq, m, grid, 1, 1};
      at_npu::native::OpCommand::RunOpApiV3(
          "matrix_power_out",
          [fn = fn, grid = grid, p, raw, steps = steps, ptrs]() mutable -> int {
            uint64_t control;
            uint32_t len;
            int rc = rtGetC2cCtrlAddr(&control, &len);
            if (rc) return rc;
            p.control = control;
            for (size_t i = 0; i < steps.size(); i += 3) {
              p.a = ptrs[steps[i]];
              p.b = ptrs[steps[i + 1]];
              p.dst = ptrs[steps[i + 2]];
              rc = rtKernelLaunch(fn, grid, &p, sizeof(p), nullptr, raw);
              if (rc) return rc;
            }
            return 0;
          },
          false,
          &stream);
    }
    return true;
  }
};

// The Python plan cache owns the executable. Eviction expires the typed
// fast path on every thread, even if a previous call used the same shape.
thread_local std::weak_ptr<Plan> last;

at::Tensor &power(const at::Tensor &x, int64_t n, at::Tensor &out) {
  if (auto plan = last.lock(); plan && plan->run(x, n, out)) return out;
  py::gil_scoped_acquire gil;
  auto op = py::module_::import("flag_gems").attr("matrix_power_out");
  auto input = py::reinterpret_steal<py::object>(THPVariable_Wrap(x));
  auto result = py::reinterpret_steal<py::object>(THPVariable_Wrap(out));
  op(input, n, py::arg("out") = result);
  return out;
}

py::cpp_function make_plan(py::object kernel,
                           uintptr_t fn,
                           int device,
                           py::object dtype,
                           int m,
                           int batch,
                           int grid,
                           int64_t n,
                           py::bytes schedule) {
  TORCH_CHECK(THPDtype_Check(dtype.ptr()), "expected a matrix_power dtype");
  TORCH_CHECK(m > 0 && batch > 0 && grid > 0 && n >= 0, "invalid matrix_power launch dimensions");
  auto type = reinterpret_cast<THPDtype *>(dtype.ptr())->scalar_type;
  std::string steps = schedule;
  TORCH_CHECK(steps.size() % 3 == 0 && (n < 2) == steps.empty() &&
                  steps.find_first_not_of("\0\1\2\3", 0, 4) == std::string::npos,
              "invalid matrix_power schedule");
  auto plan = std::make_shared<Plan>(
      Plan {reinterpret_cast<void *>(fn), device, type, m, batch, grid, n, std::move(steps)});
  return py::cpp_function([plan, kernel](py::handle a, py::handle exponent, py::handle y) {
    if (!THPVariable_CheckExact(a.ptr()) || !THPVariable_CheckExact(y.ptr()) ||
        !PyLong_CheckExact(exponent.ptr()))
      return false;
    int overflow = 0;
    auto n = PyLong_AsLongLongAndOverflow(exponent.ptr(), &overflow);
    if (overflow || n != plan->exponent) return false;
    auto out = THPVariable_Unpack(y.ptr());
    if (!plan->run(THPVariable_Unpack(a.ptr()), n, out)) return false;
    last = plan;
    return true;
  });
}
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("inverse", make_inverse);
  m.def("plan", make_plan);
  m.def("install", [](torch::Library &lib) {
    lib.impl("matrix_power.out", torch::dispatch(c10::DispatchKey::PrivateUse1, TORCH_FN(power)));
  });
}
