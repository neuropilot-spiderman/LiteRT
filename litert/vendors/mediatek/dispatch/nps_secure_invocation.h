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
#ifndef ODML_LITERT_LITERT_VENDORS_MEDIATEK_DISPATCH_NPS_SECURE_INVOCATION_H_
#define ODML_LITERT_LITERT_VENDORS_MEDIATEK_DISPATCH_NPS_SECURE_INVOCATION_H_

#include <cstdint>

#include "litert/c/internal/litert_runtime_context.h"
#include "litert/c/litert_common.h"
#include "litert/c/litert_model_types.h"
#include "litert/c/litert_tensor_buffer.h"
#include "litert/c/litert_tensor_buffer_requirements.h"
#include "litert/c/litert_tensor_buffer_types.h"
#include "litert/vendors/c/litert_dispatch.h"

namespace litert::mediatek::nps {

// Holds a Binder client and borrows the app-provisioned context_id.
struct SecureInvocation;

// Opens the CA and binds to a prepared app-provisioned context.
// Returns nullptr on failure.
SecureInvocation* CreateInvocation(const LiteRtRuntimeContext* rc,
                                   int num_inputs, int num_outputs,
                                   int64_t context_id);

// Releases invocation resources. The app owns the session lifetime.
void DestroyInvocation(SecureInvocation* s);

// Runs inference and returns 0 on success or a nonzero error code.
int Invoke(SecureInvocation* s);

LiteRtStatus BuildInputRequirements(SecureInvocation* s, int graph_input_index,
                                    const LiteRtRankedTensorType* tensor_type,
                                    LiteRtTensorBufferRequirements* out);
LiteRtStatus BuildOutputRequirements(SecureInvocation* s,
                                     int graph_output_index,
                                     const LiteRtRankedTensorType* tensor_type,
                                     LiteRtTensorBufferRequirements* out);

LiteRtStatus StashBuffer(LiteRtTensorBuffer tensor_buffer,
                         LiteRtTensorBufferHandle* handle);
LiteRtStatus UnstashBuffer(LiteRtTensorBufferHandle handle);
LiteRtStatus AttachInput(SecureInvocation* s, int graph_input_index,
                         LiteRtTensorBufferHandle handle);
LiteRtStatus DetachInput(SecureInvocation* s, int graph_input_index,
                         LiteRtTensorBufferHandle handle);
LiteRtStatus AttachOutput(SecureInvocation* s, int graph_output_index,
                          LiteRtTensorBufferHandle handle);
LiteRtStatus DetachOutput(SecureInvocation* s, int graph_output_index,
                          LiteRtTensorBufferHandle handle);

}  // namespace litert::mediatek::nps

#endif  // ODML_LITERT_LITERT_VENDORS_MEDIATEK_DISPATCH_NPS_SECURE_INVOCATION_H_
