// Copyright 2024 Google LLC.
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

#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>

#include "absl/strings/string_view.h"  // from @com_google_absl
#include "litert/c/internal/litert_scheduling_info.h"
#include "litert/c/litert_any.h"

#if LITERT_HAS_AHWB_SUPPORT
#include <android/hardware_buffer.h>
#endif

#include "litert/c/internal/litert_logging.h"
#include "litert/c/internal/litert_logging_helper_with_runtime_context.h"
#include "litert/c/litert_common.h"
#include "litert/c/litert_environment.h"
#include "litert/c/litert_environment_options.h"
#include "litert/c/litert_model.h"
#include "litert/c/litert_opaque_options.h"
#include "litert/c/litert_options.h"
#include "litert/c/litert_tensor_buffer_types.h"
#include "litert/c/options/litert_mediatek_options.h"
#include "litert/cc/internal/litert_context_wrapper.h"
#include "litert/cc/internal/litert_opaque_options_wrapper.h"
#include "litert/cc/internal/litert_options_wrapper.h"
#include "litert/cc/litert_expected.h"
#include "litert/vendors/c/litert_dispatch.h"
#include "litert/vendors/c/litert_dispatch_api.h"
#include "litert/vendors/mediatek/dispatch/litert_dispatch_device_context.h"
#include "litert/vendors/mediatek/dispatch/litert_dispatch_invocation_context.h"
#include "litert/vendors/mediatek/dispatch/nps_secure_invocation.h"
#include "litert/vendors/mediatek/dispatch/nps_secure_tensor_buffer.h"
#include "litert/vendors/mediatek/neuron_adapter_api.h"
#include "litert/vendors/mediatek/schema/schema_resolver.h"

namespace {

namespace nps = litert::mediatek::nps;

// LiteRT's dispatch wrapper requires a non-null device-context handle even
// when the secure path does not use the Neuron-backed context.
struct SecureDeviceContext {
  int64_t context_id;
};
class DispatchHandles {
 public:
  using NormalAdapter = std::shared_ptr<litert::mediatek::NeuronAdapterApi>;

  void AddNormalDevice(LiteRtDispatchDeviceContext device,
                       NormalAdapter adapter) {
    std::lock_guard<std::mutex> lock(mutex_);
    normal_devices_.emplace(device, std::move(adapter));
  }

  NormalAdapter GetNormalAdapter(LiteRtDispatchDeviceContext device) const {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto found = normal_devices_.find(device);
    return found == normal_devices_.end() ? nullptr : found->second;
  }

  bool DestroyNormalDevice(LiteRtDispatchDeviceContext device) {
    NormalAdapter adapter;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      const auto found = normal_devices_.find(device);
      if (found == normal_devices_.end()) {
        return false;
      }
      adapter = std::move(found->second);
      normal_devices_.erase(found);
    }
    delete device;
    return true;
  }

  LiteRtStatus CreateSecureDevice(int64_t context_id,
                                 LiteRtDispatchDeviceContext* out) {
    std::unique_ptr<SecureDeviceContext> device(
        new (std::nothrow) SecureDeviceContext{context_id});
    if (device == nullptr) return kLiteRtStatusErrorRuntimeFailure;
    const auto handle =
        reinterpret_cast<LiteRtDispatchDeviceContext>(device.get());
    std::lock_guard<std::mutex> lock(mutex_);
    devices_.emplace(handle, std::move(device));
    *out = handle;
    return kLiteRtStatusOk;
  }

  std::optional<int64_t> SecureContextId(
      LiteRtDispatchDeviceContext device) const {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto found = devices_.find(device);
    if (found == devices_.end()) return std::nullopt;
    return found->second->context_id;
  }

  bool DestroySecureDevice(LiteRtDispatchDeviceContext device) {
    std::lock_guard<std::mutex> lock(mutex_);
    return devices_.erase(device) != 0;
  }

  void AddSecureInvocation(LiteRtDispatchInvocationContext invocation) {
    std::lock_guard<std::mutex> lock(mutex_);
    invocations_.insert(invocation);
  }

  void AddNormalInvocation(LiteRtDispatchInvocationContext invocation) {
    std::lock_guard<std::mutex> lock(mutex_);
    normal_invocations_.insert(invocation);
  }

  bool IsSecureInvocation(LiteRtDispatchInvocationContext invocation) const {
    std::lock_guard<std::mutex> lock(mutex_);
    return invocations_.count(invocation) != 0;
  }

  template <typename SecureCallback, typename NormalCallback>
  LiteRtStatus RouteDevice(LiteRtDispatchDeviceContext device,
                           SecureCallback secure_callback,
                           NormalCallback normal_callback) const {
    if (device == nullptr) {
      return kLiteRtStatusErrorInvalidArgument;
    }
    if (const auto context_id = SecureContextId(device);
        context_id.has_value()) {
      return secure_callback(*context_id);
    }
    if (GetNormalAdapter(device) == nullptr) {
      return kLiteRtStatusErrorInvalidArgument;
    }
    return normal_callback(device);
  }

  template <typename SecureCallback, typename NormalCallback>
  LiteRtStatus RouteInvocation(LiteRtDispatchInvocationContext invocation,
                               SecureCallback secure_callback,
                               NormalCallback normal_callback) const {
    if (invocation == nullptr) {
      return kLiteRtStatusErrorInvalidArgument;
    }
    if (IsSecureInvocation(invocation)) {
      return secure_callback(
          reinterpret_cast<nps::SecureInvocation*>(invocation));
    }
    {
      std::lock_guard<std::mutex> lock(mutex_);
      if (normal_invocations_.count(invocation) == 0) {
        return kLiteRtStatusErrorInvalidArgument;
      }
    }
    return normal_callback(invocation);
  }

  bool DestroySecureInvocation(LiteRtDispatchInvocationContext invocation) {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      if (invocations_.erase(invocation) == 0) {
        return false;
      }
    }
    nps::DestroyInvocation(
        reinterpret_cast<nps::SecureInvocation*>(invocation));
    return true;
  }

  bool DestroyNormalInvocation(LiteRtDispatchInvocationContext invocation) {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      if (normal_invocations_.erase(invocation) == 0) {
        return false;
      }
    }
    delete invocation;
    return true;
  }

 private:
  mutable std::mutex mutex_;
  std::unordered_map<LiteRtDispatchDeviceContext, NormalAdapter> normal_devices_;
  std::unordered_map<LiteRtDispatchDeviceContext,
                     std::unique_ptr<SecureDeviceContext>> devices_;
  std::unordered_set<LiteRtDispatchInvocationContext> invocations_;
  std::unordered_set<LiteRtDispatchInvocationContext> normal_invocations_;
};
DispatchHandles dispatch_handles;

std::shared_ptr<litert::mediatek::NeuronAdapterApi> static_neuron_adapter;
char BuildId[256];

std::optional<std::string> static_shared_library_dir;
bool static_dispatch_initialized = false;

}  // namespace

namespace litert {
namespace mediatek {

// /////////////////////////////////////////////////////////////////////////////
// Basic Execution API
// /////////////////////////////////////////////////////////////////////////////

std::optional<std::string> GetSharedLibraryDir(
    const LiteRtRuntimeContext* runtime_context,
    LiteRtEnvironmentOptions environment_options) {
  LiteRtAny dispatch_lib_dir_any;
  auto status = runtime_context->get_environment_options_value(
      environment_options, kLiteRtEnvOptionTagDispatchLibraryDir,
      &dispatch_lib_dir_any);
  if (status != kLiteRtStatusOk) {
    LITERT_LOG(LITERT_INFO, "Failed to get dispatch library dir option: %s",
               LiteRtGetStatusString(status));
    return std::nullopt;
  }
  return std::string(dispatch_lib_dir_any.str_value);
}

struct DispatchRequest {
  std::unique_ptr<LrtMediatekOptions, decltype(&LrtDestroyMediatekOptions)>
      options{nullptr, LrtDestroyMediatekOptions};
  bool secure_inference = false;
  int64_t context_id = 0;
};

litert::Expected<DispatchRequest> ResolveDispatchRequest(
    const LiteRtRuntimeContext* runtime_context, LiteRtOptions options) {
  LrtMediatekOptions* parsed_options = nullptr;
  const char* mt_payload = "";
  if (options) {
    litert::internal::OptionsWrapper internal_options(
        litert::internal::ContextWrapper(runtime_context), options);
    auto opaque_options_result = internal_options.GetOpaqueOptions();
    if (opaque_options_result) {
      auto payload_data_result =
          opaque_options_result->FindOpaqueOptions("mediatek");
      if (payload_data_result && payload_data_result.Value() != nullptr) {
        mt_payload = reinterpret_cast<const char*>(payload_data_result.Value());
      }
    }
  }

  auto create_status =
      LrtCreateMediatekOptionsFromToml(mt_payload, &parsed_options);
  if (create_status != kLiteRtStatusOk) {
    LITERT_LOG(LITERT_ERROR, "Failed to parse Mediatek options: %d",
               create_status);
    return litert::Error(create_status, "Failed to parse MediaTek options");
  }

  DispatchRequest request;
  request.options.reset(parsed_options);
  auto* mediatek_opts = request.options.get();

  // An environment override may enable secure mode for development runs.
  bool secure_option = false;
  LrtGetMediatekOptionsSecureInference(mediatek_opts, &secure_option);
  const char* secure_env = getenv("LITERT_MTK_SECURE");
  const bool secure_inference =
      secure_option || (secure_env != nullptr && strcmp(secure_env, "1") == 0);

  int64_t secure_context_id = 0;
  LrtGetMediatekOptionsSecureContextId(mediatek_opts,
                                       &secure_context_id);
  if (secure_inference && secure_context_id == 0) {
    const char* context_env = getenv("NPS_CA_CONTEXT_ID");
    if (context_env != nullptr) {
      char* end = nullptr;
      errno = 0;
      const long long parsed = strtoll(context_env, &end, 10);
      if (errno == ERANGE || end == context_env || *end != '\0' ||
          parsed <= 0) {
        LITERT_LOG(LITERT_ERROR,
                   "Invalid NPS_CA_CONTEXT_ID; expected a positive integer");
        return litert::Error(kLiteRtStatusErrorInvalidArgument,
                             "Invalid NPS_CA_CONTEXT_ID");
      }
      secure_context_id = static_cast<int64_t>(parsed);
    }
  }
  LITERT_LOG(LITERT_INFO, "MediaTek dispatch: secure_inference = %s",
             secure_inference ? "true" : "false");
  if (secure_inference && secure_context_id <= 0) {
    LITERT_LOG(LITERT_ERROR,
               "Secure dispatch requires a loaded model context_id");
    return litert::Error(kLiteRtStatusErrorInvalidArgument,
                         "Secure dispatch requires a loaded model context_id");
  }

  request.secure_inference = secure_inference;
  request.context_id = secure_context_id;
  return request;
}

LiteRtStatus LiteRtInitialize(const LiteRtRuntimeContext* runtime_context,
                              LiteRtEnvironment environment,
                              LiteRtOptions options) {
  LiteRtEnvironmentOptions environment_options = nullptr;
  const auto environment_status = runtime_context->get_environment_options(
      environment, &environment_options);
  if (environment_status != kLiteRtStatusOk) {
    return environment_status;
  }
  LiteRtPropagateMinLoggerSeverityWithRuntimeContext(runtime_context,
                                                     environment_options);

  LITERT_ASSIGN_OR_RETURN(auto request,
                          ResolveDispatchRequest(runtime_context, options));
  auto* mediatek_opts = request.options.get();
  const bool secure_inference = request.secure_inference;
  auto shared_library_dir_opt =
      GetSharedLibraryDir(runtime_context, environment_options);

  if (secure_inference) {
    // Secure mode uses the NP Security C ABI and skips REE initialization.
    snprintf(BuildId, sizeof(BuildId),
             "MediaTek Dispatch API version %d.%d.%d, NP Security secure path",
             LITERT_API_VERSION_MAJOR, LITERT_API_VERSION_MINOR,
             LITERT_API_VERSION_PATCH);
  } else {
    if (auto neuron_adapter_api = litert::mediatek::NeuronAdapterApi::Create(
            shared_library_dir_opt, mediatek_opts);
        neuron_adapter_api) {
      static_neuron_adapter = std::move(*neuron_adapter_api);
    } else {
      LITERT_LOG(LITERT_INFO, "Initialization failure: %s",
                 neuron_adapter_api.Error().Message().c_str());
      return neuron_adapter_api.Error().Status();
    }
    // Get cached Neuron SDK version (populated during Create)
    const auto& version = static_neuron_adapter->RuntimeVersion();
    LITERT_LOG(LITERT_INFO, "Neuron SDK version: %d.%d.%d", version.major,
               version.minor, version.patch);

    snprintf(
        BuildId, sizeof(BuildId),
        "MediaTek Dispatch API version %d.%d.%d, NeuronAdaptor API version "
        "%d.%d.%d",
        LITERT_API_VERSION_MAJOR, LITERT_API_VERSION_MINOR,
        LITERT_API_VERSION_PATCH, version.major, version.minor, version.patch);
  }
  BuildId[sizeof(BuildId) - 1] = 0;
  static_shared_library_dir = std::move(shared_library_dir_opt);
  static_dispatch_initialized = true;

  return kLiteRtStatusOk;
}

LiteRtStatus LiteRtGetVendorId(const char** vendor_id) {
  *vendor_id = "MediaTek";
  return kLiteRtStatusOk;
}

LiteRtStatus LiteRtGetBuildId(const char** build_id) {
  *build_id = BuildId;
  return kLiteRtStatusOk;
}

LiteRtStatus LiteRtGetCapabilities(int* capabilities) {
  *capabilities = kLiteRtDispatchCapabilitiesBasic;
  return kLiteRtStatusOk;
}

LiteRtStatus LiteRtDeviceContextCreate(
    const LiteRtRuntimeContext* runtime_context, LiteRtOptions options,
    LiteRtDispatchDeviceContext* device_context) {
  if (device_context == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  *device_context = nullptr;
  if (!static_dispatch_initialized) {
    return kLiteRtStatusErrorRuntimeFailure;
  }
  LITERT_ASSIGN_OR_RETURN(auto request,
                          ResolveDispatchRequest(runtime_context, options));
  if (request.secure_inference) {
    return dispatch_handles.CreateSecureDevice(request.context_id,
                                               device_context);
  }
  if (static_neuron_adapter == nullptr) {
    LITERT_ASSIGN_OR_RETURN(
        auto adapter, litert::mediatek::NeuronAdapterApi::Create(
                          static_shared_library_dir, request.options.get()));
    static_neuron_adapter = std::move(adapter);
    const auto& version = static_neuron_adapter->RuntimeVersion();
    snprintf(BuildId, sizeof(BuildId),
             "MediaTek Dispatch API version %d.%d.%d, NeuronAdaptor API version "
             "%d.%d.%d",
             LITERT_API_VERSION_MAJOR, LITERT_API_VERSION_MINOR,
             LITERT_API_VERSION_PATCH, version.major, version.minor,
             version.patch);
  }
  if (auto context = LiteRtDispatchDeviceContextT::Create(
          runtime_context, *static_neuron_adapter);
      context) {
    *device_context = context->release();
    dispatch_handles.AddNormalDevice(*device_context, static_neuron_adapter);
    return kLiteRtStatusOk;
  } else {
    LITERT_LOG(LITERT_ERROR, "Failed to create device context: %s",
               context.Error().Message().c_str());
    return context.Error().Status();
  }
}

LiteRtStatus LiteRtDeviceContextDestroy(
    LiteRtDispatchDeviceContext device_context) {
  if (dispatch_handles.DestroySecureDevice(device_context)) {
    return kLiteRtStatusOk;
  }
  if (!dispatch_handles.DestroyNormalDevice(device_context)) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  return kLiteRtStatusOk;
}

LiteRtStatus LiteRtGetInputRequirements(
    LiteRtDispatchInvocationContext invocation_context, int input_index,
    const LiteRtRankedTensorType* tensor_type,
    LiteRtTensorBufferRequirements* tensor_buffer_requirements) {
  return dispatch_handles.RouteInvocation(
      invocation_context,
      [&](nps::SecureInvocation* invocation) {
        return nps::BuildInputRequirements(invocation, input_index, tensor_type,
                                           tensor_buffer_requirements);
      },
      [&](LiteRtDispatchInvocationContext invocation_context) {
        if (auto requirements = invocation_context->GetInputRequirements(
                input_index, *tensor_type);
            requirements) {
          *tensor_buffer_requirements = *requirements;
          return kLiteRtStatusOk;
        } else {
          LITERT_LOG(LITERT_ERROR,
                     "Failed to get tensor buffer requirements: %s",
                     requirements.Error().Message().c_str());
          return requirements.Error().Status();
        }
      });
}

LiteRtStatus LiteRtGetOutputRequirements(
    LiteRtDispatchInvocationContext invocation_context, int output_index,
    const LiteRtRankedTensorType* tensor_type,
    LiteRtTensorBufferRequirements* tensor_buffer_requirements) {
  return dispatch_handles.RouteInvocation(
      invocation_context,
      [&](nps::SecureInvocation* invocation) {
        return nps::BuildOutputRequirements(invocation, output_index, tensor_type,
                                            tensor_buffer_requirements);
      },
      [&](LiteRtDispatchInvocationContext invocation_context) {
        if (auto requirements = invocation_context->GetOutputRequirements(
                output_index, *tensor_type);
            requirements) {
          *tensor_buffer_requirements = *requirements;
          return kLiteRtStatusOk;
        } else {
          LITERT_LOG(LITERT_ERROR,
                     "Failed to get tensor buffer requirements: %s",
                     requirements.Error().Message().c_str());
          return requirements.Error().Status();
        }
      });
}

LiteRtStatus LiteRtRegisterTensorBuffer(
    LiteRtDispatchDeviceContext device_context,
    LiteRtTensorBuffer tensor_buffer,
    LiteRtTensorBufferHandle* tensor_buffer_handle) {
  return dispatch_handles.RouteDevice(
      device_context,
      [&](int64_t) {
        return nps::StashBuffer(tensor_buffer, tensor_buffer_handle);
      },
      [&](LiteRtDispatchDeviceContext device_context) {
        if (auto result = device_context->RegisterTensorBuffer(tensor_buffer);
            result) {
          *tensor_buffer_handle = *result;
          return kLiteRtStatusOk;
        } else {
          LITERT_LOG(LITERT_ERROR, "Failed to register tensor buffer: %s",
                     result.Error().Message().c_str());
          return result.Error().Status();
        }
      });
}

LiteRtStatus LiteRtUnregisterTensorBuffer(
    LiteRtDispatchDeviceContext device_context,
    LiteRtTensorBufferHandle tensor_buffer_handle) {
  return dispatch_handles.RouteDevice(
      device_context,
      [&](int64_t) { return nps::UnstashBuffer(tensor_buffer_handle); },
      [&](LiteRtDispatchDeviceContext device_context) {
        if (auto status =
                device_context->UnregisterTensorBuffer(tensor_buffer_handle);
            !status) {
          LITERT_LOG(LITERT_ERROR, "Failed to unregister tensor buffer: %s",
                     status.Error().Message().c_str());
          return status.Error().Status();
        }
        return kLiteRtStatusOk;
      });
}

LiteRtStatus LiteRtInvocationContextCreate(
    const LiteRtRuntimeContext* runtime_context,
    LiteRtDispatchDeviceContext device_context,
    LiteRtDispatchExecutableType exec_type,
    const LiteRtMemBuffer* exec_bytecode_buffer, const char* function_name,
    int num_inputs, int num_outputs,
    LiteRtDispatchInvocationContext* invocation_context) {
  if (invocation_context == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  *invocation_context = nullptr;
  if (device_context == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  // Secure mode borrows the app-provisioned context and leaves model/session
  // lifetime to the app.
  const auto secure_context_id =
      dispatch_handles.SecureContextId(device_context);
  if (secure_context_id.has_value()) {
    nps::SecureInvocation* sec = nps::CreateInvocation(
        runtime_context, num_inputs, num_outputs,
        *secure_context_id);
    if (sec == nullptr) {
      return kLiteRtStatusErrorRuntimeFailure;
    }
    *invocation_context =
        reinterpret_cast<LiteRtDispatchInvocationContext>(sec);
    dispatch_handles.AddSecureInvocation(*invocation_context);
    return kLiteRtStatusOk;
  }

  // Neuron SDK version compatibility check is performed during context
  // creation. Returns kLiteRtStatusErrorIncompatibleByteCodeVersion if major
  // version mismatch.
  const auto adapter = dispatch_handles.GetNormalAdapter(device_context);
  if (adapter == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  auto context = LiteRtDispatchInvocationContextT::Create(
      *adapter, device_context, exec_type, exec_bytecode_buffer,
      function_name, num_inputs, num_outputs);
  if (!context) {
    LITERT_LOG(LITERT_ERROR, "Failed to create context from context binary: %s",
               context.Error().Message().c_str());
    return context.Error().Status();
  }

  *invocation_context = context->release();
  dispatch_handles.AddNormalInvocation(*invocation_context);
  return kLiteRtStatusOk;
}

LiteRtStatus LiteRtInvocationContextDestroy(
    LiteRtDispatchInvocationContext invocation_context) {
  if (dispatch_handles.DestroySecureInvocation(invocation_context)) {
    return kLiteRtStatusOk;
  }
  return dispatch_handles.DestroyNormalInvocation(invocation_context)
             ? kLiteRtStatusOk
             : kLiteRtStatusErrorInvalidArgument;
}

LiteRtStatus LiteRtInvocationContextSetSchedulingInfo(
    LiteRtDispatchInvocationContext invocation_context,
    const LiteRtSchedulingInfo* scheduling_info) {
  return dispatch_handles.RouteInvocation(
      invocation_context,
      [](nps::SecureInvocation*) { return kLiteRtStatusOk; },
      [&](LiteRtDispatchInvocationContext invocation) {
        if (auto status = invocation->SetSchedulingInfo(scheduling_info);
            !status) {
          LITERT_LOG(LITERT_ERROR, "Failed to set Scheduling Info: %s",
                     status.Error().Message().c_str());
          return status.Error().Status();
        }
        return kLiteRtStatusOk;
      });
}

LiteRtStatus LiteRtAttachInput(
    LiteRtDispatchInvocationContext invocation_context, int graph_input_index,
    LiteRtTensorBufferHandle tensor_buffer_handle) {
  return dispatch_handles.RouteInvocation(
      invocation_context,
      [&](nps::SecureInvocation* invocation) {
        return nps::AttachInput(invocation, graph_input_index,
                                 tensor_buffer_handle);
      },
      [&](LiteRtDispatchInvocationContext invocation_context) {
        if (auto status = invocation_context->AttachInput(
                graph_input_index, tensor_buffer_handle);
            !status) {
          LITERT_LOG(LITERT_ERROR, "Failed to attach input: %s",
                     status.Error().Message().c_str());
          return status.Error().Status();
        }
        return kLiteRtStatusOk;
      });
}

LiteRtStatus LiteRtAttachOutput(
    LiteRtDispatchInvocationContext invocation_context, int graph_output_index,
    LiteRtTensorBufferHandle tensor_buffer_handle) {
  return dispatch_handles.RouteInvocation(
      invocation_context,
      [&](nps::SecureInvocation* invocation) {
        return nps::AttachOutput(invocation, graph_output_index,
                                 tensor_buffer_handle);
      },
      [&](LiteRtDispatchInvocationContext invocation_context) {
        if (auto status = invocation_context->AttachOutput(
                graph_output_index, tensor_buffer_handle);
            !status) {
          LITERT_LOG(LITERT_ERROR, "Failed to attach output: %s",
                     status.Error().Message().c_str());
          return status.Error().Status();
        }
        return kLiteRtStatusOk;
      });
}

LiteRtStatus LiteRtDetachInput(
    LiteRtDispatchInvocationContext invocation_context, int graph_input_index,
    LiteRtTensorBufferHandle tensor_buffer_handle) {
  return dispatch_handles.RouteInvocation(
      invocation_context,
      [&](nps::SecureInvocation* invocation) {
        return nps::DetachInput(invocation, graph_input_index,
                                 tensor_buffer_handle);
      },
      [&](LiteRtDispatchInvocationContext invocation_context) {
        if (auto status = invocation_context->DetachInput(
                graph_input_index, tensor_buffer_handle);
            !status) {
          LITERT_LOG(LITERT_ERROR, "Failed to detach input: %s",
                     status.Error().Message().c_str());
          return status.Error().Status();
        }
        return kLiteRtStatusOk;
      });
}

LiteRtStatus LiteRtDetachOutput(
    LiteRtDispatchInvocationContext invocation_context, int graph_output_index,
    LiteRtTensorBufferHandle tensor_buffer_handle) {
  return dispatch_handles.RouteInvocation(
      invocation_context,
      [&](nps::SecureInvocation* invocation) {
        return nps::DetachOutput(invocation, graph_output_index,
                                 tensor_buffer_handle);
      },
      [&](LiteRtDispatchInvocationContext invocation_context) {
        if (auto status = invocation_context->DetachOutput(
                graph_output_index, tensor_buffer_handle);
            !status) {
          LITERT_LOG(LITERT_ERROR, "Failed to detach output: %s",
                     status.Error().Message().c_str());
          return status.Error().Status();
        }
        return kLiteRtStatusOk;
      });
}

LiteRtStatus LiteRtInvoke(LiteRtDispatchInvocationContext invocation_context) {
  return dispatch_handles.RouteInvocation(
      invocation_context,
      [](nps::SecureInvocation* invocation) {
        const int status = nps::Invoke(invocation);
        if (status == 0) {
          return kLiteRtStatusOk;
        }
        LITERT_LOG(LITERT_ERROR,
                   "[NPS-SECURE] secure invoke failed: status=%d", status);
        return kLiteRtStatusErrorRuntimeFailure;
      },
      [](LiteRtDispatchInvocationContext invocation) {
        if (auto status = invocation->Invoke(); !status) {
          LITERT_LOG(LITERT_ERROR, "Failed to invoke context: %s",
                     status.Error().Message().c_str());
          return status.Error().Status();
        }
        return kLiteRtStatusOk;
      });
}

LiteRtStatus CheckRuntimeCompatibility(LiteRtApiVersion api_version,
                                       LiteRtEnvironmentOptions env,
                                       LiteRtOptions options) {
  static constexpr LiteRtApiVersion kApiVersion{LITERT_API_VERSION_MAJOR,
                                                LITERT_API_VERSION_MINOR,
                                                LITERT_API_VERSION_PATCH};
  if (LiteRtCompareApiVersion(api_version, kApiVersion) > 0) {
    LITERT_LOG(LITERT_ERROR,
               "LiteRT API version too new for dispatch runtime. Caller "
               "version %d.%d.%d "
               "requires runtime version <= %d.%d.%d.",
               api_version.major, api_version.minor, api_version.patch,
               kApiVersion.major, kApiVersion.minor, kApiVersion.patch);
    return kLiteRtStatusErrorUnsupportedRuntimeVersion;
  }

  // Log Neuron SDK version for diagnostic purposes.
  if (static_neuron_adapter != nullptr) {
    const auto& version = static_neuron_adapter->RuntimeVersion();
    LITERT_LOG(LITERT_INFO,
               "Runtime compatibility check: Neuron SDK version %u.%u.%u",
               version.major, version.minor, version.patch);
  }

  return kLiteRtStatusOk;
}

}  // namespace mediatek
}  // namespace litert

// /////////////////////////////////////////////////////////////////////////////

namespace {

static const LiteRtDispatchInterface_V1 TheInterface = {
    .abi_header =
        {
            .struct_size = sizeof(LiteRtDispatchInterface_V1),
            .major_version = 1,
            .minor_version = 0,
            .reserved = 0,
        },
    .initialize = litert::mediatek::LiteRtInitialize,
    .get_vendor_id = litert::mediatek::LiteRtGetVendorId,
    .get_build_id = litert::mediatek::LiteRtGetBuildId,
    .get_capabilities = litert::mediatek::LiteRtGetCapabilities,
    .device_context_create = litert::mediatek::LiteRtDeviceContextCreate,
    .device_context_destroy = litert::mediatek::LiteRtDeviceContextDestroy,
    .get_input_requirements = litert::mediatek::LiteRtGetInputRequirements,
    .get_output_requirements = litert::mediatek::LiteRtGetOutputRequirements,
    .register_tensor_buffer = litert::mediatek::LiteRtRegisterTensorBuffer,
    .unregister_tensor_buffer = litert::mediatek::LiteRtUnregisterTensorBuffer,
    .invocation_context_create =
        litert::mediatek::LiteRtInvocationContextCreate,
    .invocation_context_destroy =
        litert::mediatek::LiteRtInvocationContextDestroy,
    .invocation_context_set_scheduling_info =
        litert::mediatek::LiteRtInvocationContextSetSchedulingInfo,
    .attach_input = litert::mediatek::LiteRtAttachInput,
    .attach_output = litert::mediatek::LiteRtAttachOutput,
    .detach_input = litert::mediatek::LiteRtDetachInput,
    .detach_output = litert::mediatek::LiteRtDetachOutput,
    .invoke = litert::mediatek::LiteRtInvoke,
    .start_metrics_collection = nullptr,
    .stop_metrics_collection = nullptr,
    .get_num_metrics = nullptr,
    .get_metric = nullptr,
    .destroy_metrics = nullptr,
    .check_runtime_compatibility = litert::mediatek::CheckRuntimeCompatibility,
};

}  // namespace

extern "C" LITERT_CAPI_EXPORT LiteRtStatus LiteRtDispatchQueryInterface(
    LiteRtDispatchInterfaceId interface_id,
    LiteRtApiVersion litert_runtime_version, LiteRtInterface* out_interface) {
  if (out_interface == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  if (litert_runtime_version.major >= 1) {
    if (interface_id == kLiteRtInterfaceBasic) {
      *out_interface = &TheInterface;
      return kLiteRtStatusOk;
    }
    if (interface_id == kLiteRtInterfaceCustomTensorBufferHandlers) {
      *out_interface = nps::HandlersDef();
      return kLiteRtStatusOk;
    }
  }
  return kLiteRtStatusErrorUnsupported;
}
