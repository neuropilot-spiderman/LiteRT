// Copyright 2025 Google LLC.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//      http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "litert/vendors/mediatek/dispatch/nps_secure_tensor_buffer.h"

#include <unistd.h>

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <new>
#include <unordered_map>
#include <unordered_set>

#include "litert/c/internal/litert_custom_tensor_buffer_handlers_def.h"
#include "litert/c/internal/litert_logging.h"
#include "litert/c/litert_common.h"
#include "litert/c/litert_custom_tensor_buffer.h"
#include "litert/c/litert_model_types.h"
#include "litert/c/litert_tensor_buffer_types.h"

namespace litert::mediatek::nps {
namespace {

struct SecureBuffer {
  HwMemoryInfo base;  // Must remain first for LiteRT handle conversion.
  size_t bytes;
  int fd;        // Passed to the NP Security service.
  void* handle;  // Owned by NP Security.
  bool is_output;
  SecureBufferBackend backend;
};

SecureBufferBackend g_backend = {};
std::mutex g_backend_mutex;
std::mutex g_buffers_mutex;
std::unordered_set<const SecureBuffer*> g_buffers;
std::unordered_map<HwMemoryHandle, const SecureBuffer*> g_handles;
uintptr_t g_next_handle = 1;

SecureBufferBackend GetBackend() {
  std::lock_guard<std::mutex> lock(g_backend_mutex);
  return g_backend;
}

LiteRtStatus Create(LiteRtGpuDeviceId, LiteRtGpuQueueId,
                    const LiteRtRankedTensorType* tensor_type,
                    LiteRtTensorBufferType buffer_type, size_t bytes,
                    size_t packed_bytes, HwMemoryInfoPtr* out) {
  const bool is_input = buffer_type == kSecureInputBufferType;
  const bool is_output = buffer_type == kSecureOutputBufferType;
  if (out == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  *out = nullptr;
  if (tensor_type == nullptr || (!is_input && !is_output) || bytes == 0 ||
      bytes != packed_bytes) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  const SecureBufferBackend backend = GetBackend();
  const auto alloc =
      is_input ? backend.alloc_input_buffer : backend.alloc_output_buffer;
  if (backend.ca == nullptr || alloc == nullptr ||
      backend.free_buffer == nullptr || backend.lock_buffer == nullptr ||
      backend.unlock_buffer == nullptr) {
    LITERT_LOG(LITERT_ERROR,
               "[NPS-SECURE] custom buffer: no NP-Security backend");
    return kLiteRtStatusErrorRuntimeFailure;
  }
  uintptr_t handle_id = 0;
  {
    std::lock_guard<std::mutex> lock(g_buffers_mutex);
    if (g_next_handle == 0) {
      return kLiteRtStatusErrorRuntimeFailure;
    }
    handle_id = g_next_handle++;
  }
  int fd = -1;
  void* handle = nullptr;
  const int alloc_status = alloc(backend.ca, bytes, &fd, &handle);
  if (alloc_status != 0 || fd < 0 || handle == nullptr) {
    if (handle != nullptr) {
      backend.free_buffer(handle);
    } else if (fd >= 0) {
      close(fd);
    }
    LITERT_LOG(LITERT_ERROR,
               "[NPS-SECURE] custom buffer: NP-Security alloc failed (%zu B)",
               bytes);
    return kLiteRtStatusErrorRuntimeFailure;
  }
  std::unique_ptr<SecureBuffer> buffer(new (std::nothrow) SecureBuffer{});
  if (buffer == nullptr) {
    backend.free_buffer(handle);
    return kLiteRtStatusErrorRuntimeFailure;
  }
  buffer->base.memory_handle = reinterpret_cast<HwMemoryHandle>(handle_id);
  buffer->base.raw_handle = handle;
  buffer->bytes = bytes;
  buffer->fd = fd;
  buffer->handle = handle;
  buffer->is_output = is_output;
  buffer->backend = backend;
  buffer->backend.owner = nullptr;
  buffer->backend.ca = nullptr;
  {
    std::lock_guard<std::mutex> lock(g_buffers_mutex);
    g_buffers.insert(buffer.get());
    g_handles.emplace(buffer->base.memory_handle, buffer.get());
  }
  *out = &buffer.release()->base;
  LITERT_LOG(LITERT_INFO, "[NPS-SECURE] custom buffer %zu B (fd=%d) - type %d",
             bytes, fd, static_cast<int>(buffer_type));
  return kLiteRtStatusOk;
}

LiteRtStatus Import(LiteRtGpuDeviceId, LiteRtGpuQueueId,
                    const LiteRtRankedTensorType*, LiteRtTensorBufferType,
                    HwMemoryHandle, size_t, size_t /*packed_bytes*/,
                    HwMemoryInfoPtr* out) {
  if (out == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  *out = nullptr;
  // HwMemoryHandle is opaque; it is not a dma-buf file descriptor.
  return kLiteRtStatusErrorUnsupported;
}

LiteRtStatus Destroy(HwMemoryInfoPtr info) {
  if (info == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  auto* b = reinterpret_cast<SecureBuffer*>(info);
  {
    std::lock_guard<std::mutex> lock(g_buffers_mutex);
    if (g_buffers.erase(b) == 0) {
      return kLiteRtStatusErrorInvalidArgument;
    }
    g_handles.erase(b->base.memory_handle);
  }
  if (b->handle != nullptr && b->backend.free_buffer != nullptr) {
    b->backend.free_buffer(b->handle);
  }
  delete b;
  return kLiteRtStatusOk;
}

LiteRtStatus Lock(HwMemoryInfoPtr info, LiteRtTensorBufferLockMode mode,
                  void** host_memory_ptr) {
  if (info == nullptr || host_memory_ptr == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  auto* b = reinterpret_cast<SecureBuffer*>(info);
  void* handle = nullptr;
  decltype(SecureBufferBackend::lock_buffer) lock_buffer = nullptr;
  {
    std::lock_guard<std::mutex> lock(g_buffers_mutex);
    if (g_buffers.find(b) == g_buffers.end()) {
      return kLiteRtStatusErrorInvalidArgument;
    }
    handle = b->handle;
    lock_buffer = b->backend.lock_buffer;
  }
  if (handle == nullptr || lock_buffer == nullptr) {
    LITERT_LOG(LITERT_ERROR,
               "[NPS-SECURE] custom buffer: not lockable (imported/secure)");
    return kLiteRtStatusErrorUnsupported;
  }
  int for_write = 0;
  switch (mode) {
    case kLiteRtTensorBufferLockModeRead:
      break;
    case kLiteRtTensorBufferLockModeWrite:
    case kLiteRtTensorBufferLockModeReadWrite:
      for_write = 1;
      break;
    default:
      return kLiteRtStatusErrorInvalidArgument;
  }
  void* va = nullptr;
  if (lock_buffer(handle, for_write, &va) != 0 ||
      va == nullptr) {
    LITERT_LOG(LITERT_ERROR,
               "[NPS-SECURE] custom buffer: no CPU access (secure buffer)");
    return kLiteRtStatusErrorUnsupported;
  }
  *host_memory_ptr = va;
  return kLiteRtStatusOk;
}

LiteRtStatus Unlock(HwMemoryInfoPtr info) {
  if (info == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  auto* b = reinterpret_cast<SecureBuffer*>(info);
  void* handle = nullptr;
  decltype(SecureBufferBackend::unlock_buffer) unlock_buffer = nullptr;
  {
    std::lock_guard<std::mutex> lock(g_buffers_mutex);
    if (g_buffers.find(b) == g_buffers.end()) {
      return kLiteRtStatusErrorInvalidArgument;
    }
    handle = b->handle;
    unlock_buffer = b->backend.unlock_buffer;
  }
  if (handle == nullptr || unlock_buffer == nullptr) {
    return kLiteRtStatusOk;
  }
  return unlock_buffer(handle) == 0
             ? kLiteRtStatusOk
             : kLiteRtStatusErrorRuntimeFailure;
}

// This buffer type does not use GPU device or queue identifiers.
LiteRtCustomTensorBufferHandlersDef TheHandlers = {
    .abi_header = {.struct_size = sizeof(LiteRtCustomTensorBufferHandlersDef),
                   .major_version = 1,
                   .minor_version = 0,
                   .reserved = 0},
    .create_func = Create,
    .destroy_func = Destroy,
    .lock_func = Lock,
    .unlock_func = Unlock,
    .clear_func = nullptr,
    .import_func = Import,
    .device_tag = kLiteRtEnvOptionTagNull,
    .queue_tag = kLiteRtEnvOptionTagNull,
    .num_supported_buffer_types = 2,
    .supported_buffer_types = {kSecureInputBufferType, kSecureOutputBufferType},
};

}  // namespace

void SetBackend(const void* owner, const SecureBufferBackend& backend) {
  if (owner == nullptr) {
    return;
  }
  std::lock_guard<std::mutex> lock(g_backend_mutex);
  g_backend = backend;
  g_backend.owner = owner;
}

void ClearBackend(const void* owner) {
  std::lock_guard<std::mutex> lock(g_backend_mutex);
  if (g_backend.owner == owner) {
    g_backend = {};
  }
}

LiteRtCustomTensorBufferHandlersDef* HandlersDef() { return &TheHandlers; }

bool GetBufferFd(HwMemoryHandle handle, int64_t context_id, int* fd,
                 size_t* bytes) {
  if (handle == nullptr || fd == nullptr || bytes == nullptr) {
    return false;
  }
  std::lock_guard<std::mutex> lock(g_buffers_mutex);
  const auto found = g_handles.find(handle);
  if (found == g_handles.end()) {
    return false;
  }
  const auto* b = found->second;
  if (b->fd < 0 || context_id <= 0 ||
      b->backend.context_id != context_id) {
    return false;
  }
  *fd = b->fd;
  *bytes = b->bytes;
  return true;
}

bool IsOutputBuffer(HwMemoryHandle handle) {
  if (handle == nullptr) {
    return false;
  }
  std::lock_guard<std::mutex> lock(g_buffers_mutex);
  const auto found = g_handles.find(handle);
  if (found == g_handles.end()) {
    return false;
  }
  const auto* buffer = found->second;
  return buffer->is_output && buffer->handle != nullptr;
}

}  // namespace litert::mediatek::nps
