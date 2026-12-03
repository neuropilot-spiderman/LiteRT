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
//
#ifndef ODML_LITERT_LITERT_VENDORS_MEDIATEK_DISPATCH_NPS_SECURE_TENSOR_BUFFER_H_
#define ODML_LITERT_LITERT_VENDORS_MEDIATEK_DISPATCH_NPS_SECURE_TENSOR_BUFFER_H_

#include <cstddef>
#include <cstdint>

#include "litert/c/internal/litert_custom_tensor_buffer_handlers_def.h"
#include "litert/c/litert_custom_tensor_buffer.h"
#include "litert/c/litert_tensor_buffer_types.h"
#include "litert/vendors/mediatek/nps_ca_api.h"

namespace litert::mediatek::nps {

// Vendor buffer type reserved by LiteRT for custom buffers.
constexpr LiteRtTensorBufferType kSecureInputBufferType =
    static_cast<LiteRtTensorBufferType>(
        kLiteRtTensorBufferTypeUserCustomBuffer + 1);  // 101
constexpr LiteRtTensorBufferType kSecureOutputBufferType =
    static_cast<LiteRtTensorBufferType>(
        kLiteRtTensorBufferTypeUserCustomBuffer + 2);  // 102

// Platform buffer operations provided by the NP Security CA.
struct SecureBufferBackend {
  const void* owner;
  int64_t context_id;
  void* ca;
  // Returns the buffer fd and an opaque platform handle.
  int (*alloc_input_buffer)(void* ca, size_t bytes, int* out_fd,
                            void** out_handle);
  int (*alloc_output_buffer)(void* ca, size_t bytes, int* out_fd,
                             void** out_handle);
  NpsCaFreeIoBufferFn free_buffer;
  // Maps and unmaps the shared NPS input and output buffers.
  NpsCaLockIoBufferFn lock_buffer;
  NpsCaUnlockIoBufferFn unlock_buffer;
};

// Set and cleared with the secure invocation lifecycle.
void SetBackend(const void* owner, const SecureBufferBackend& backend);
void ClearBackend(const void* owner);

LiteRtCustomTensorBufferHandlersDef* HandlersDef();

// Returns the fd and size associated with a LiteRT custom buffer handle.
bool GetBufferFd(HwMemoryHandle handle, int64_t context_id, int* fd,
                 size_t* bytes);
bool IsOutputBuffer(HwMemoryHandle handle);

}  // namespace litert::mediatek::nps

#endif  // ODML_LITERT_LITERT_VENDORS_MEDIATEK_DISPATCH_NPS_SECURE_TENSOR_BUFFER_H_
