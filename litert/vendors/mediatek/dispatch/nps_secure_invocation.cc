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

#include "litert/vendors/mediatek/dispatch/nps_secure_invocation.h"

#include <dlfcn.h>
#include <fcntl.h>
#include <unistd.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <memory>
#include <mutex>
#include <unordered_map>

#include "litert/c/internal/litert_logging.h"
#include "litert/c/internal/litert_runtime_context.h"
#include "litert/c/litert_common.h"
#include "litert/c/litert_tensor_buffer.h"
#include "litert/c/litert_tensor_buffer_requirements.h"
#include "litert/c/litert_tensor_buffer_types.h"
#include "litert/cc/litert_ranked_tensor_type.h"
#include "litert/vendors/c/litert_dispatch.h"
#include "litert/vendors/mediatek/dispatch/nps_secure_tensor_buffer.h"
#include "litert/vendors/mediatek/nps_ca_api.h"

namespace litert::mediatek::nps {

namespace {

std::mutex g_active_invocation_mutex;
bool g_has_active_invocation = false;

struct RegisteredBuffer {
  LiteRtTensorBuffer tensor_buffer;
  std::atomic<bool> registered{true};
};

struct AttachedBuffer {
  AttachedBuffer() = default;
  ~AttachedBuffer() { Clear(); }

  AttachedBuffer(const AttachedBuffer&) = delete;
  AttachedBuffer& operator=(const AttachedBuffer&) = delete;

  void Clear() {
    if (fd >= 0) close(fd);
    fd = -1;
    bytes = 0;
    handle = 0;
    registration.reset();
  }

  std::shared_ptr<RegisteredBuffer> registration;
  LiteRtTensorBufferHandle handle = 0;
  int fd = -1;
  size_t bytes = 0;
};

}  // namespace

struct SecureInvocation {
  SecureInvocation() {
    std::lock_guard<std::mutex> lock(g_active_invocation_mutex);
    if (!g_has_active_invocation) {
      g_has_active_invocation = true;
      owns_active_slot = true;
    }
  }
  SecureInvocation(const SecureInvocation&) = delete;
  SecureInvocation& operator=(const SecureInvocation&) = delete;
  ~SecureInvocation() {
    // Tensor buffers may outlive this invocation.
    ClearBackend(this);
    if (ca != nullptr && free_ca != nullptr) {
      free_ca(ca);
    }
    if (library != nullptr) {
      dlclose(library);
    }
    if (owns_active_slot) {
      std::lock_guard<std::mutex> lock(g_active_invocation_mutex);
      g_has_active_invocation = false;
    }
  }

  bool owns_active_slot = false;
  void* library = nullptr;
  NpsCa* ca = nullptr;
  int64_t context_id = 0;  // Borrowed; owned by the app/server.
  const LiteRtRuntimeContext* runtime_context = nullptr;
  int64_t input_size = 0;
  int64_t output_size = 0;
  AttachedBuffer input_buffer;
  AttachedBuffer output_buffer;

  NpsCaOpenFn open_ca = nullptr;
  NpsCaFreeFn free_ca = nullptr;
  NpsCaGetTensorSizeFn get_input_size = nullptr;
  NpsCaGetTensorSizeFn get_output_size = nullptr;
  NpsCaSetInputFdFn set_input_fd = nullptr;
  NpsCaInvokeFn invoke = nullptr;
  NpsCaAllocSessionBufferFn alloc_input_buffer = nullptr;
  NpsCaAllocSessionBufferFn alloc_output_buffer = nullptr;
  NpsCaFreeIoBufferFn free_io_buffer = nullptr;
  NpsCaLockIoBufferFn lock_io_buffer = nullptr;
  NpsCaUnlockIoBufferFn unlock_io_buffer = nullptr;
};

namespace {

std::unordered_map<LiteRtTensorBufferHandle, std::shared_ptr<RegisteredBuffer>>
    g_registered_buffers;
std::mutex g_registered_buffers_mutex;
LiteRtTensorBufferHandle g_next_registered_buffer_handle = 1;

int BackendAllocIoBuffer(void* context, size_t bytes, int* fd, void** handle) {
  auto* invocation = static_cast<SecureInvocation*>(context);
  return invocation == nullptr || invocation->alloc_input_buffer == nullptr
             ? -1
             : invocation->alloc_input_buffer(invocation->ca,
                                               invocation->context_id, bytes,
                                               fd, handle);
}

int BackendAllocOutputBuffer(void* context, size_t bytes, int* fd,
                             void** handle) {
  auto* invocation = static_cast<SecureInvocation*>(context);
  return invocation == nullptr || invocation->alloc_output_buffer == nullptr
             ? -1
             : invocation->alloc_output_buffer(invocation->ca,
                                                invocation->context_id, bytes,
                                                fd, handle);
}

void DoDestroy(SecureInvocation* invocation) { delete invocation; }

SecureInvocation* DoCreate(const LiteRtRuntimeContext* runtime_context,
                           int num_inputs, int num_outputs,
                           int64_t context_id) {
  if (runtime_context == nullptr || context_id <= 0 || num_inputs != 1 ||
      num_outputs != 1) {
    LITERT_LOG(LITERT_ERROR,
               "[NPS-SECURE] expected app context_id and one input/output");
    return nullptr;
  }

  auto invocation = std::make_unique<SecureInvocation>();
  if (!invocation->owns_active_slot) {
    LITERT_LOG(LITERT_ERROR,
               "[NPS-SECURE] only one active invocation context is supported "
               "per process");
    return nullptr;
  }

  const char* library_path = getenv("NPS_CA_LIB");
  if (library_path == nullptr) {
    library_path = "libnpsecurity_ca.so";
  }
  void* library = dlopen(library_path, RTLD_NOW | RTLD_LOCAL | RTLD_NODELETE);
  if (library == nullptr) {
    LITERT_LOG(LITERT_ERROR, "[NPS-SECURE] dlopen(%s) failed: %s", library_path,
               dlerror());
    return nullptr;
  }

  invocation->library = library;
  invocation->runtime_context = runtime_context;
  invocation->context_id = context_id;
  invocation->open_ca =
      reinterpret_cast<NpsCaOpenFn>(dlsym(library, "nps_ca_open"));
  invocation->free_ca =
      reinterpret_cast<NpsCaFreeFn>(dlsym(library, "nps_ca_free"));
  invocation->get_input_size = reinterpret_cast<NpsCaGetTensorSizeFn>(
      dlsym(library, "nps_ca_get_input_size"));
  invocation->get_output_size = reinterpret_cast<NpsCaGetTensorSizeFn>(
      dlsym(library, "nps_ca_get_output_size"));
  invocation->set_input_fd = reinterpret_cast<NpsCaSetInputFdFn>(
      dlsym(library, "nps_ca_set_input_fd"));
  invocation->invoke =
      reinterpret_cast<NpsCaInvokeFn>(dlsym(library, "nps_ca_invoke"));
  invocation->alloc_input_buffer = reinterpret_cast<NpsCaAllocSessionBufferFn>(
      dlsym(library, "nps_ca_alloc_input_buffer"));
  invocation->alloc_output_buffer = reinterpret_cast<NpsCaAllocSessionBufferFn>(
      dlsym(library, "nps_ca_alloc_output_buffer"));
  invocation->free_io_buffer = reinterpret_cast<NpsCaFreeIoBufferFn>(
      dlsym(library, "nps_ca_free_io_buffer"));
  invocation->lock_io_buffer = reinterpret_cast<NpsCaLockIoBufferFn>(
      dlsym(library, "nps_ca_lock_io_buffer"));
  invocation->unlock_io_buffer = reinterpret_cast<NpsCaUnlockIoBufferFn>(
      dlsym(library, "nps_ca_unlock_io_buffer"));

  if (invocation->open_ca == nullptr || invocation->free_ca == nullptr ||
      invocation->get_input_size == nullptr ||
      invocation->get_output_size == nullptr ||
      invocation->set_input_fd == nullptr || invocation->invoke == nullptr ||
      invocation->alloc_input_buffer == nullptr ||
      invocation->alloc_output_buffer == nullptr ||
      invocation->free_io_buffer == nullptr ||
      invocation->lock_io_buffer == nullptr ||
      invocation->unlock_io_buffer == nullptr) {
    LITERT_LOG(LITERT_ERROR, "[NPS-SECURE] required nps_ca_* symbol missing");
    return nullptr;
  }

  invocation->ca = invocation->open_ca();
  if (invocation->ca == nullptr) {
    LITERT_LOG(LITERT_ERROR, "[NPS-SECURE] nps_ca_open failed");
    return nullptr;
  }

  invocation->input_size =
      invocation->get_input_size(invocation->ca, context_id, /*index=*/0);
  invocation->output_size =
      invocation->get_output_size(invocation->ca, context_id, /*index=*/0);
  if (invocation->input_size <= 0 || invocation->output_size <= 0) {
    LITERT_LOG(LITERT_ERROR,
               "[NPS-SECURE] context_id=%lld is not a prepared model session",
               static_cast<long long>(context_id));
    return nullptr;
  }

  SecureBufferBackend backend = {};
  backend.context_id = context_id;
  backend.ca = invocation.get();
  backend.alloc_input_buffer = BackendAllocIoBuffer;
  backend.alloc_output_buffer = BackendAllocOutputBuffer;
  backend.free_buffer = invocation->free_io_buffer;
  backend.lock_buffer = invocation->lock_io_buffer;
  backend.unlock_buffer = invocation->unlock_io_buffer;
  SetBackend(invocation.get(), backend);

  LITERT_LOG(LITERT_INFO,
             "[NPS-SECURE] borrowed app context_id=%lld; TA I/O=%lld/%lld B",
             static_cast<long long>(context_id),
             static_cast<long long>(invocation->input_size),
             static_cast<long long>(invocation->output_size));
  return invocation.release();
}

int SetInputBuffer(SecureInvocation* invocation) {
  const AttachedBuffer& buffer = invocation->input_buffer;
  if (buffer.fd < 0 || buffer.registration == nullptr ||
      !buffer.registration->registered.load(std::memory_order_acquire) ||
      buffer.bytes != static_cast<size_t>(invocation->input_size)) {
    LITERT_LOG(LITERT_ERROR,
               "[NPS-SECURE] no registered input buffer attached");
    return -1;
  }

  // Pass the session input DMA-BUF fd; the service recognizes its backing.
  return invocation->set_input_fd(invocation->ca, invocation->context_id,
                                  buffer.fd, buffer.bytes, /*index=*/0);
}

int ValidateOutputBuffer(SecureInvocation* invocation) {
  const AttachedBuffer& buffer = invocation->output_buffer;
  if (buffer.fd < 0 || buffer.registration == nullptr ||
      !buffer.registration->registered.load(std::memory_order_acquire) ||
      buffer.bytes != static_cast<size_t>(invocation->output_size)) {
    LITERT_LOG(LITERT_ERROR,
               "[NPS-SECURE] no registered output buffer attached");
    return -1;
  }
  return 0;
}

int DoInvoke(SecureInvocation* invocation) {
  if (invocation == nullptr || invocation->ca == nullptr) {
    return -1;
  }
  if (SetInputBuffer(invocation) != 0) {
    LITERT_LOG(LITERT_ERROR, "[NPS-SECURE] setting this invoke's input failed");
    return -1;
  }
  if (ValidateOutputBuffer(invocation) != 0) {
    return -1;
  }
  // Session setup and lifetime remain owned by the app.
  return invocation->invoke(invocation->ca, invocation->context_id);
}

LiteRtStatus DoBuildRequirements(SecureInvocation* invocation, int64_t bytes,
                                 LiteRtTensorBufferType buffer_type,
                                 const LiteRtRankedTensorType* tensor_type,
                                 LiteRtTensorBufferRequirements* out) {
  if (invocation == nullptr || out == nullptr || tensor_type == nullptr ||
      bytes <= 0) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  const auto tensor_bytes = litert::RankedTensorType(*tensor_type).Bytes();
  if (!tensor_bytes.HasValue() || *tensor_bytes != static_cast<size_t>(bytes)) {
    LITERT_LOG(LITERT_ERROR,
               "[NPS-SECURE] graph tensor size does not match TA contract");
    return kLiteRtStatusErrorInvalidArgument;
  }
  const LiteRtTensorBufferType types[] = {buffer_type};
  if (invocation->runtime_context->create_tensor_buffer_requirements(
          1, types, static_cast<size_t>(bytes), 0, nullptr, out) !=
      kLiteRtStatusOk) {
    return kLiteRtStatusErrorRuntimeFailure;
  }
  return kLiteRtStatusOk;
}

LiteRtStatus AttachBuffer(SecureInvocation* invocation,
                          LiteRtTensorBufferHandle handle, bool is_output) {
  if (invocation == nullptr || handle == 0) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  std::lock_guard<std::mutex> lock(g_registered_buffers_mutex);
  const auto found = g_registered_buffers.find(handle);
  if (found == g_registered_buffers.end()) {
    return kLiteRtStatusErrorInvalidArgument;
  }

  // Resolve the borrowed LiteRT tensor while unregister cannot retire it.
  LiteRtTensorBufferType type;
  HwMemoryHandle memory = nullptr;
  const LiteRtTensorBuffer tensor = found->second->tensor_buffer;
  const LiteRtTensorBufferType expected_type =
      is_output ? kSecureOutputBufferType : kSecureInputBufferType;
  if (invocation->runtime_context->get_tensor_buffer_type(tensor, &type) !=
          kLiteRtStatusOk ||
      type != expected_type ||
      invocation->runtime_context
              ->get_tensor_buffer_custom_tensor_buffer_handle(tensor, &memory) !=
          kLiteRtStatusOk ||
      memory == nullptr || IsOutputBuffer(memory) != is_output) {
    return kLiteRtStatusErrorInvalidArgument;
  }

  int borrowed_fd = -1;
  size_t bytes = 0;
  const size_t expected_bytes = static_cast<size_t>(
      is_output ? invocation->output_size : invocation->input_size);
  if (!GetBufferFd(memory, invocation->context_id, &borrowed_fd, &bytes) ||
      bytes != expected_bytes) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  const int owned_fd = fcntl(borrowed_fd, F_DUPFD_CLOEXEC, 0);
  if (owned_fd < 0) return kLiteRtStatusErrorRuntimeFailure;

  AttachedBuffer& attachment =
      is_output ? invocation->output_buffer : invocation->input_buffer;
  attachment.Clear();
  attachment.registration = found->second;
  attachment.handle = handle;
  attachment.fd = owned_fd;
  attachment.bytes = bytes;
  return kLiteRtStatusOk;
}

}  // namespace

SecureInvocation* CreateInvocation(const LiteRtRuntimeContext* runtime_context,
                                   int num_inputs, int num_outputs,
                                   int64_t context_id) {
  return DoCreate(runtime_context, num_inputs, num_outputs, context_id);
}

void DestroyInvocation(SecureInvocation* invocation) { DoDestroy(invocation); }

int Invoke(SecureInvocation* invocation) { return DoInvoke(invocation); }

LiteRtStatus BuildInputRequirements(SecureInvocation* invocation,
                                    int graph_input_index,
                                    const LiteRtRankedTensorType* tensor_type,
                                    LiteRtTensorBufferRequirements* out) {
  if (invocation == nullptr || graph_input_index != 0) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  return DoBuildRequirements(invocation, invocation->input_size,
                             kSecureInputBufferType, tensor_type, out);
}

LiteRtStatus BuildOutputRequirements(SecureInvocation* invocation,
                                     int graph_output_index,
                                     const LiteRtRankedTensorType* tensor_type,
                                     LiteRtTensorBufferRequirements* out) {
  if (invocation == nullptr || graph_output_index != 0) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  return DoBuildRequirements(invocation, invocation->output_size,
                             kSecureOutputBufferType, tensor_type, out);
}

LiteRtStatus StashBuffer(LiteRtTensorBuffer tensor_buffer,
                         LiteRtTensorBufferHandle* handle) {
  if (tensor_buffer == nullptr || handle == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  *handle = 0;
  std::lock_guard<std::mutex> lock(g_registered_buffers_mutex);
  if (g_next_registered_buffer_handle == 0) {
    return kLiteRtStatusErrorRuntimeFailure;
  }
  const LiteRtTensorBufferHandle candidate = g_next_registered_buffer_handle;
  auto registration = std::make_shared<RegisteredBuffer>();
  registration->tensor_buffer = tensor_buffer;
  if (!g_registered_buffers.emplace(candidate, std::move(registration)).second) {
    return kLiteRtStatusErrorRuntimeFailure;
  }
  g_next_registered_buffer_handle =
      candidate == std::numeric_limits<LiteRtTensorBufferHandle>::max()
          ? 0
          : candidate + 1;
  *handle = candidate;
  return kLiteRtStatusOk;
}

LiteRtStatus UnstashBuffer(LiteRtTensorBufferHandle handle) {
  if (handle == 0) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  std::lock_guard<std::mutex> lock(g_registered_buffers_mutex);
  const auto found = g_registered_buffers.find(handle);
  if (found == g_registered_buffers.end()) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  found->second->registered.store(false, std::memory_order_release);
  g_registered_buffers.erase(found);
  return kLiteRtStatusOk;
}

LiteRtStatus AttachInput(SecureInvocation* invocation, int graph_input_index,
                         LiteRtTensorBufferHandle handle) {
  if (invocation == nullptr || graph_input_index != 0) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  return AttachBuffer(invocation, handle, false);
}

LiteRtStatus DetachInput(SecureInvocation* invocation, int graph_input_index,
                         LiteRtTensorBufferHandle handle) {
  if (invocation == nullptr || graph_input_index != 0) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  if (handle == 0 || invocation->input_buffer.handle != handle) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  invocation->input_buffer.Clear();
  return kLiteRtStatusOk;
}

LiteRtStatus AttachOutput(SecureInvocation* invocation, int graph_output_index,
                          LiteRtTensorBufferHandle handle) {
  if (invocation == nullptr || graph_output_index != 0) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  return AttachBuffer(invocation, handle, true);
}

LiteRtStatus DetachOutput(SecureInvocation* invocation, int graph_output_index,
                          LiteRtTensorBufferHandle handle) {
  if (invocation == nullptr || graph_output_index != 0) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  if (handle == 0 || invocation->output_buffer.handle != handle) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  invocation->output_buffer.Clear();
  return kLiteRtStatusOk;
}

}  // namespace litert::mediatek::nps
