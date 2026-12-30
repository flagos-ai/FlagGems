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

#pragma once

#include <c10/core/Device.h>
#include <c10/core/DeviceGuard.h>
#include <c10/core/Stream.h>
#include <torch/torch.h>

// Backend-specific includes and type definitions
#if defined(FLAGGEMS_USE_CUDA) || defined(FLAGGEMS_USE_IX)
#include <c10/cuda/CUDAStream.h>
#include <cuda.h>
namespace flag_gems {
namespace backend {
  using StreamType = c10::cuda::CUDAStream;
  using RawStreamType = CUstream;
}  // namespace backend
}  // namespace flag_gems
#elif defined(FLAGGEMS_USE_MACA)
#include <c10/cuda/CUDAStream.h>
#include <mcc/mcc_global.h>
namespace flag_gems {
namespace backend {
  using StreamType = c10::cuda::CUDAStream;
  using RawStreamType = mcStream_t;
}  // namespace backend
}  // namespace flag_gems
#elif defined(FLAGGEMS_USE_NPU)
#include <acl/acl.h>
#include "torch_npu/csrc/core/npu/NPUFunctions.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"
namespace flag_gems {
namespace backend {
  using StreamType = c10_npu::NPUStream;
  using RawStreamType = aclrtStream;
}  // namespace backend
}  // namespace flag_gems
#elif defined(FLAGGEMS_USE_MUSA)
#include <musa_runtime.h>
#include "torch_musa/csrc/core/MUSAStream.h"
namespace flag_gems {
namespace backend {
  using StreamType = c10::musa::MUSAStream;
  using RawStreamType = musaStream_t;
}  // namespace backend
}  // namespace flag_gems
#elif defined(FLAGGEMS_USE_GCU)
#include <tops_runtime_api.h>
namespace flag_gems {
namespace backend {
  using StreamType = topsStream_t;
  using RawStreamType = topsStream_t;
}  // namespace backend
}  // namespace flag_gems
#elif defined(FLAGGEMS_USE_HCU)
#include <c10/hip/HIPStream.h>
#include <hip/hip_runtime.h>
namespace flag_gems {
namespace backend {
  using StreamType = decltype(c10::hip::getCurrentHIPStream());
  using RawStreamType = hipStream_t;
}  // namespace backend
}  // namespace flag_gems
#elif defined(FLAGGEMS_USE_MLU)
#include <cnrt.h>
#include "framework/core/MLUStream.h"
#include "framework/core/device.h"
namespace flag_gems {
namespace backend {
  using StreamType = torch_mlu::MLUStream;
  using RawStreamType = cnrtQueue_t;
}  // namespace backend
}  // namespace flag_gems
#endif

namespace flag_gems {
namespace backend {

  // Get the current stream for the given device
  inline StreamType getCurrentStream(const at::Device& device) {
#if defined(FLAGGEMS_USE_CUDA) || defined(FLAGGEMS_USE_IX) || defined(FLAGGEMS_USE_MACA)
    return c10::cuda::getCurrentCUDAStream(device.index());
#elif defined(FLAGGEMS_USE_NPU)
    return c10_npu::getCurrentNPUStream(device.index());
#elif defined(FLAGGEMS_USE_MUSA)
    return c10::musa::getCurrentMUSAStream(device.index());
#elif defined(FLAGGEMS_USE_GCU)
    (void)device;
    return nullptr;
#elif defined(FLAGGEMS_USE_HCU)
    return c10::hip::getCurrentHIPStream(device.index());
#elif defined(FLAGGEMS_USE_MLU)
    return torch_mlu::getCurrentMLUStream(device.index());
#else
#error \
    "No backend defined. Define one of: FLAGGEMS_USE_CUDA, FLAGGEMS_USE_IX, FLAGGEMS_USE_NPU, FLAGGEMS_USE_MUSA, FLAGGEMS_USE_GCU, FLAGGEMS_USE_HCU, FLAGGEMS_USE_MACA, FLAGGEMS_USE_MLU"
#endif
  }

  // Get the current stream for the default device
  inline StreamType getCurrentStream() {
#if defined(FLAGGEMS_USE_CUDA) || defined(FLAGGEMS_USE_IX) || defined(FLAGGEMS_USE_MACA)
    return c10::cuda::getCurrentCUDAStream();
#elif defined(FLAGGEMS_USE_NPU)
    return c10_npu::getCurrentNPUStream();
#elif defined(FLAGGEMS_USE_MUSA)
    return c10::musa::getCurrentMUSAStream();
#elif defined(FLAGGEMS_USE_GCU)
    return nullptr;
#elif defined(FLAGGEMS_USE_HCU)
    return c10::hip::getCurrentHIPStream();
#elif defined(FLAGGEMS_USE_MLU)
    return torch_mlu::getCurrentMLUStream();
#else
#error "No backend defined"
#endif
  }

  // Get the raw stream from a typed stream (for passing to triton_jit)
  inline RawStreamType getRawStream(const StreamType& stream) {
#if defined(FLAGGEMS_USE_MACA)
    return reinterpret_cast<mcStream_t>(stream.stream());
#elif defined(FLAGGEMS_USE_GCU)
    return stream;
#else
    return stream.stream();
#endif
  }

  // Check if tensor is on the correct device type for this backend
  inline void checkDeviceType(const at::Tensor& tensor, const char* tensor_name) {
#if defined(FLAGGEMS_USE_CUDA) || defined(FLAGGEMS_USE_IX) || defined(FLAGGEMS_USE_MACA)
    TORCH_CHECK(tensor.is_cuda(), tensor_name, " must be on CUDA device, but got ", tensor.device());
#elif defined(FLAGGEMS_USE_NPU)
    TORCH_CHECK(tensor.is_privateuseone(), tensor_name, " must be on NPU device, but got ", tensor.device());
#elif defined(FLAGGEMS_USE_MUSA)
    TORCH_CHECK(tensor.is_privateuseone(), tensor_name, " must be on MUSA device, but got ", tensor.device());
#elif defined(FLAGGEMS_USE_GCU)
    TORCH_CHECK(tensor.is_privateuseone(), tensor_name, " must be on GCU device, but got ", tensor.device());
#elif defined(FLAGGEMS_USE_HCU)
    TORCH_CHECK(tensor.is_cuda(), tensor_name, " must be on HCU device, but got ", tensor.device());
#elif defined(FLAGGEMS_USE_MLU)
    TORCH_CHECK(tensor.is_privateuseone(), tensor_name, " must be on MLU device, but got ", tensor.device());
#else
#error "No backend defined"
#endif
  }

  // Check if tensor is on the correct device type (returns bool instead of throwing)
  inline bool isOnDevice(const at::Tensor& tensor) {
#if defined(FLAGGEMS_USE_CUDA) || defined(FLAGGEMS_USE_IX) || defined(FLAGGEMS_USE_MACA)
    return tensor.is_cuda();
#elif defined(FLAGGEMS_USE_NPU)
    return tensor.is_privateuseone();
#elif defined(FLAGGEMS_USE_MUSA)
    return tensor.is_privateuseone();
#elif defined(FLAGGEMS_USE_GCU)
    return tensor.is_privateuseone();
#elif defined(FLAGGEMS_USE_HCU)
    return tensor.is_cuda();
#elif defined(FLAGGEMS_USE_MLU)
    return tensor.is_privateuseone();
#else
#error "No backend defined"
#endif
  }

  // Get the device type string for error messages
  inline const char* getDeviceTypeName() {
#if defined(FLAGGEMS_USE_CUDA)
    return "CUDA";
#elif defined(FLAGGEMS_USE_IX)
    return "IX (CUDA-compatible)";
#elif defined(FLAGGEMS_USE_MACA)
    return "MACA (CUDA-compatible)";
#elif defined(FLAGGEMS_USE_NPU)
    return "NPU";
#elif defined(FLAGGEMS_USE_MUSA)
    return "MUSA";
#elif defined(FLAGGEMS_USE_GCU)
    return "GCU";
#elif defined(FLAGGEMS_USE_HCU)
    return "HCU";
#elif defined(FLAGGEMS_USE_MLU)
    return "MLU";
#else
#error "No backend defined"
#endif
  }

  // Get the torch device type used by the active backend.
  inline at::DeviceType getBackendDeviceType() {
#if defined(FLAGGEMS_USE_CUDA) || defined(FLAGGEMS_USE_IX) || defined(FLAGGEMS_USE_HCU) || \
    defined(FLAGGEMS_USE_MACA)
    return at::kCUDA;
#elif defined(FLAGGEMS_USE_NPU) || defined(FLAGGEMS_USE_MUSA) || defined(FLAGGEMS_USE_GCU) || \
    defined(FLAGGEMS_USE_MLU)
    return at::kPrivateUse1;
#else
#error "No backend defined"
#endif
  }

  // Get the current device index for the active backend.
  inline c10::DeviceIndex getCurrentDeviceIndex() {
#if defined(FLAGGEMS_USE_CUDA) || defined(FLAGGEMS_USE_IX) || defined(FLAGGEMS_USE_MACA)
    return at::cuda::current_device();
#elif defined(FLAGGEMS_USE_MUSA)
    return c10::musa::current_device();
#elif defined(FLAGGEMS_USE_NPU)
    return 0;  // TODO: NPU current device query
#elif defined(FLAGGEMS_USE_GCU)
    return 0;
#elif defined(FLAGGEMS_USE_HCU)
    return at::cuda::current_device();
#elif defined(FLAGGEMS_USE_MLU)
    return torch_mlu::current_device();
#else
    return 0;
#endif
  }

  // Get the current torch device for the active backend.
  inline at::Device getCurrentDevice() {
    return at::Device(getBackendDeviceType(), getCurrentDeviceIndex());
  }

  // Get the default torch device for tensors allocated by this backend.
  inline at::Device getDefaultDevice(int index = 0) {
    return at::Device(getBackendDeviceType(), static_cast<c10::DeviceIndex>(index));
  }

  // Check if the backend device is available.
  inline bool isDeviceAvailable() {
#if defined(FLAGGEMS_USE_CUDA) || defined(FLAGGEMS_USE_IX) || defined(FLAGGEMS_USE_MACA)
    return torch::cuda::is_available();
#elif defined(FLAGGEMS_USE_NPU)
    return c10_npu::device_count() > 0;
#elif defined(FLAGGEMS_USE_MUSA)
    return true;
#elif defined(FLAGGEMS_USE_GCU)
    return true;
#elif defined(FLAGGEMS_USE_HCU)
    return torch::cuda::is_available();
#elif defined(FLAGGEMS_USE_MLU)
    return torch_mlu::device_count() > 0;
#else
    return false;
#endif
  }

  // Synchronize the backend device.
  inline void synchronize() {
#if defined(FLAGGEMS_USE_CUDA) || defined(FLAGGEMS_USE_IX) || defined(FLAGGEMS_USE_MACA)
    torch::cuda::synchronize();
#elif defined(FLAGGEMS_USE_NPU)
    // NPU sync if needed
#elif defined(FLAGGEMS_USE_MUSA)
    // MUSA sync if needed
#elif defined(FLAGGEMS_USE_GCU)
    topsDeviceSynchronize();
#elif defined(FLAGGEMS_USE_HCU)
    hipDeviceSynchronize();
#elif defined(FLAGGEMS_USE_MLU)
    torch_mlu::synchronize();
#endif
  }

}  // namespace backend
}  // namespace flag_gems
