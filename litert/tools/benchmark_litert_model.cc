/* Copyright 2025 The TensorFlow Authors. All Rights Reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/
#include "litert/tools/benchmark_litert_model.h"

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "absl/cleanup/cleanup.h"
#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/strings/numbers.h"  // from @com_google_absl
#include "absl/strings/str_split.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/c/internal/litert_logging.h"
#include "litert/c/litert_common.h"
#include "litert/cc/internal/litert_compiled_model_next.h"
#include "litert/cc/internal/litert_tflite_error_status_builder.h"
#include "litert/cc/litert_common.h"
#include "litert/cc/litert_compiled_model.h"
#include "litert/cc/litert_environment.h"
#include "litert/cc/litert_environment_options.h"
#include "litert/cc/litert_expected.h"
#include "litert/cc/litert_macros.h"
#include "litert/cc/litert_model.h"
#include "litert/cc/litert_options.h"
#include "litert/cc/litert_profiler.h"
#include "litert/cc/litert_tensor_buffer.h"
#include "litert/cc/options/litert_cpu_options.h"
#include "litert/cc/options/litert_google_tensor_options.h"
#include "litert/cc/options/litert_gpu_options.h"
#include "litert/cc/options/litert_mediatek_options.h"
#include "litert/cc/options/litert_qualcomm_options.h"
#include "litert/cc/options/litert_runtime_options.h"
#include "litert/core/util/perfetto_profiling.h"
#include "litert/runtime/compiled_model.h"
#include "litert/tools/flags/options_parser_registry.h"
#include "litert/tools/nps_secure_benchmark_support.h"
#include "tflite/c/c_api_types.h"
#include "tflite/c/common.h"
#include "tflite/interpreter.h"

namespace litert::benchmark {
namespace {
using ::litert::CompiledModelNext;
using ::litert::Options;
using ::litert::RuntimeOptions;
using ::litert::TensorBuffer;

HwAcceleratorSet GetRequestedHardwareAccelerators(
    const BenchmarkParams& params) {
  HwAcceleratorSet hardware_accelerators(HwAccelerators::kNone);
  if (params.Get<bool>("use_npu")) {
    hardware_accelerators |= HwAccelerators::kNpu;
  }
  if (params.Get<bool>("use_gpu")) {
    hardware_accelerators |= HwAccelerators::kGpu;
  }
  if (params.Get<bool>("use_cpu") ||
      !params.Get<bool>("require_full_delegation")) {
    hardware_accelerators |= HwAccelerators::kCpu;
  }
  return hardware_accelerators;
}

}  // namespace

Options BenchmarkLiteRtModel::CreateCompiledModelOptions(
    const BenchmarkParams& params, int64_t secure_context_id) {
  auto use_gpu = params.Get<bool>("use_gpu");
  auto use_npu = params.Get<bool>("use_npu");
  auto use_cpu = params.Get<bool>("use_cpu");
  auto gpu_backend = params.Get<std::string>("gpu_backend");
  auto gpu_precision = params.Get<std::string>("gpu-precision");
  auto gpu_low_priority = params.Get<bool>("gpu_low_priority");
  auto use_profiler = params.Get<bool>("use_profiler");
  auto require_full_delegation = params.Get<bool>("require_full_delegation");
  auto num_threads = params.Get<int>("num_threads");
  auto enable_weight_sharing = params.Get<bool>("enable_weight_sharing");
  auto convert_weights_on_gpu = params.Get<bool>("convert_weights_on_gpu");
  auto gpu_serialization_dir =
      params.Get<std::string>("gpu_serialization_dir");
  auto gpu_model_cache_key =
      params.Get<std::string>("gpu_model_cache_key");
  auto gpu_serialize_external_tensors =
      params.Get<bool>("gpu_serialize_external_tensors");
  auto gpu_prefer_texture_weights =
      params.Get<bool>("gpu_prefer_texture_weights");
  auto gpu_wait_for_weights_conversion_complete =
      params.Get<bool>("gpu_wait_for_weights_conversion_complete");
  auto gpu_cache_compiled_programs_only =
      params.Get<bool>("gpu_cache_compiled_programs_only");
  auto gpu_madvise_original_shared_tensors =
      params.Get<bool>("gpu_madvise_original_shared_tensors");
  auto gpu_use_ir_model = params.Get<std::string>("gpu_use_ir_model");
  auto xnnpack_weight_cache_file_path =
      params.Get<std::string>("xnnpack_weight_cache_file_path");
  auto mediatek_nerun_pilot_version =
      params.Get<std::string>("mediatek_nerun_pilot_version");
  auto mediatek_secure_inference =
      params.Get<bool>("mediatek_secure_inference");
  LITERT_ASSIGN_OR_ABORT(Options compilation_options,
                         litert::Options::Create());

  if (use_cpu && require_full_delegation) {
    LITERT_LOG(
        LITERT_ERROR,
        "Requesting full delegation and CPU acceleration are incompatible.");
    std::abort();
  }

  HwAcceleratorSet hardware_accelerators =
      GetRequestedHardwareAccelerators(params);

  if (use_npu) {
    // Set default QNN options
    LITERT_ASSIGN_OR_ABORT(
        auto& qnn_opts,
        compilation_options.GetOptions<litert::qualcomm::QualcommOptions>());
    qnn_opts.SetLogLevel(litert::qualcomm::QualcommOptions::LogLevel::kOff);
    qnn_opts.SetHtpPerformanceMode(
        litert::qualcomm::QualcommOptions::HtpPerformanceMode::kBurst);
    qnn_opts.SetUseFoldReLU(false);
    qnn_opts.SetUseConvHMX(true);
    qnn_opts.SetOptimizationLevel(
        litert::qualcomm::QualcommOptions::OptimizationLevel::
            kOptimizeForInferenceO3);

    // Set default MTK options
    LITERT_ASSIGN_OR_ABORT(
        auto& mtk_opts,
        compilation_options.GetOptions<litert::mediatek::MediatekOptions>());
    if (mediatek_nerun_pilot_version == "version9") {
      mtk_opts.SetNeronSDKVersionType(
          litert::mediatek::MediatekOptions::NeronSDKVersion::kVersion9);
    }
    mtk_opts.SetPerformanceMode(
        litert::mediatek::MediatekOptions::PerformanceMode::kTurboBoost);
    mtk_opts.SetEnableL1CacheOptimizations(true);
    // Selects the secure dispatch path for this run.
    mtk_opts.SetSecureInference(mediatek_secure_inference);
    if (secure_context_id > 0) {
      mtk_opts.SetSecureContextId(secure_context_id);
    }

    // Google Tensor options
    LITERT_ASSIGN_OR_ABORT(
        auto& google_tensor_opts,
        compilation_options
            .GetOptions<litert::google_tensor::GoogleTensorOptions>());
    google_tensor_opts.SetPerformanceMode(
        google_tensor::GoogleTensorOptions::PerformanceMode::kBurst);

    // Parser user provided NPU options
    auto status = tools::OptionsParserRegistry::GetInstance().RunAllParsers(
        compilation_options);
    if (!status) {
      LITERT_LOG(LITERT_ERROR, "Failed to run options parsers: %s",
                 status.Error().Message().c_str());
      std::abort();
    }
  }

  if (use_gpu) {
    LITERT_ASSIGN_OR_ABORT(auto& gpu_options,
                           compilation_options.GetGpuOptions());
    // Enable benchmark mode to run clFinish() after each inference.
    gpu_options.EnableBenchmarkMode(/*enabled=*/true);
    if (gpu_backend == "webgpu") {
      gpu_options.SetBackend(GpuOptions::Backend::kWebGpu);
    } else if (gpu_backend == "opengl" || gpu_backend == "gl") {
      gpu_options.SetBackend(GpuOptions::Backend::kOpenGl);
    } else if (gpu_backend == "opencl" || gpu_backend == "cl") {
      gpu_options.SetBackend(GpuOptions::Backend::kOpenCl);
    }
    if (gpu_precision == "fp32") {
      gpu_options.SetPrecision(GpuOptions::Precision::kFp32);
    } else if (gpu_precision == "fp16") {
      gpu_options.SetPrecision(GpuOptions::Precision::kFp16);
    } else if (gpu_precision == "auto") {
      gpu_options.SetPrecision(GpuOptions::Precision::kDefault);
    } else {
      LITERT_LOG(LITERT_ERROR, "Invalid gpu-precision: %s",
                 gpu_precision.c_str());
      std::abort();
    }
    if (gpu_low_priority) {
      gpu_options.SetPriority(GpuOptions::Priority::kLow);
    }
    if (enable_weight_sharing) {
      gpu_options.EnableConstantTensorSharing(true);
    }
    if (convert_weights_on_gpu) {
      gpu_options.SetConvertWeightsOnGpu(true);
    }
    if (!gpu_serialization_dir.empty()) {
      gpu_options.SetSerializationDir(gpu_serialization_dir.c_str());
    }
    if (!gpu_model_cache_key.empty()) {
      gpu_options.SetModelCacheKey(gpu_model_cache_key.c_str());
    }
    if (!gpu_serialization_dir.empty() && !gpu_model_cache_key.empty()) {
      gpu_options.SetSerializeProgramCache(true);
    }
    if (gpu_serialize_external_tensors) {
      gpu_options.SetSerializeExternalTensors(true);
    }
    if (gpu_prefer_texture_weights) {
      gpu_options.SetPreferTextureWeights(true);
    }
    if (gpu_wait_for_weights_conversion_complete) {
      gpu_options.WaitForWeightsConversionComplete(true);
    }
    if (gpu_cache_compiled_programs_only) {
      gpu_options.CacheCompiledProgramsOnly(true);
    }
    if (gpu_use_ir_model == "true" || gpu_use_ir_model == "1") {
      gpu_options.SetUseIrModel(true);
    } else if (gpu_use_ir_model == "false" || gpu_use_ir_model == "0") {
      gpu_options.SetUseIrModel(false);
    } else if (!gpu_use_ir_model.empty() && gpu_use_ir_model != "default") {
      LITERT_LOG(LITERT_ERROR, "Invalid gpu_use_ir_model: %s",
                 gpu_use_ir_model.c_str());
    }
    gpu_options.SetMadviseOriginalSharedTensors(
        gpu_madvise_original_shared_tensors);

    auto use_profiler = params.Get<bool>("use_profiler");
    if (use_profiler) {
      gpu_options.SetPriority(GpuOptions::Priority::kLow);
    }
  }

  if (hardware_accelerators & HwAccelerators::kCpu) {
    const bool has_xnnpack_weight_cache_file_path =
        !xnnpack_weight_cache_file_path.empty();
    if (num_threads > 0 || has_xnnpack_weight_cache_file_path) {
      auto abort_on_error = [](Expected<void> result, const char* option_name) {
        if (!result.HasValue()) {
          LITERT_LOG(LITERT_ERROR, "Failed to set %s: %s", option_name,
                     result.Error().Message().c_str());
          std::abort();
        }
      };
      LITERT_ASSIGN_OR_ABORT(auto& cpu_options,
                             compilation_options.GetCpuOptions());
      if (num_threads > 0) {
        abort_on_error(cpu_options.SetNumThreads(num_threads), "num_threads");
      }
      if (has_xnnpack_weight_cache_file_path) {
        abort_on_error(cpu_options.SetXNNPackWeightCachePath(
                           xnnpack_weight_cache_file_path.c_str()),
                       "xnnpack_weight_cache_file_path");
      }
    }
  }

  compilation_options.SetHardwareAccelerators(hardware_accelerators);

  if (use_profiler) {
    LITERT_ASSIGN_OR_ABORT(auto& runtime_options,
                           compilation_options.GetRuntimeOptions());
    runtime_options.SetEnableProfiling(/*enabled=*/true);
  }

  return compilation_options;
}

namespace {

litert::Expected<Environment> CreateDefaultEnvironment(
    const BenchmarkParams& params) {
  const int64_t requested_hardware_accelerators =
      GetRequestedHardwareAccelerators(params).value;
  if (!params.Get<bool>("use_npu")) {
    // Only auto-register accelerators required by the selected benchmark path.
    const std::vector<litert::EnvironmentOptions::Option> environment_options =
        {
            litert::EnvironmentOptions::Option{
                litert::EnvironmentOptions::Tag::kAutoRegisterAccelerators,
                requested_hardware_accelerators,
            },
        };
    return litert::Environment::Create(
        litert::EnvironmentOptions(absl::MakeConstSpan(environment_options)));
  }
  auto dispatch_library_path = params.Get<std::string>("dispatch_library_path");
  LITERT_LOG(LITERT_INFO, "dispatch_library_path: %s",
             dispatch_library_path.c_str());
  auto compiler_plugin_library_path =
      params.Get<std::string>("compiler_plugin_library_path");
  LITERT_LOG(LITERT_INFO, "compiler_plugin_library_path: %s",
             compiler_plugin_library_path.c_str());
  auto compiler_cache_path = params.Get<std::string>("compiler_cache_path");
  LITERT_LOG(LITERT_INFO, "compiler_cache_path: %s",
             compiler_cache_path.c_str());

  const std::vector<litert::EnvironmentOptions::Option> environment_options = {
      litert::EnvironmentOptions::Option{
          litert::EnvironmentOptions::Tag::kDispatchLibraryDir,
          dispatch_library_path.c_str(),
      },
      litert::EnvironmentOptions::Option{
          litert::EnvironmentOptions::Tag::kCompilerPluginLibraryDir,
          compiler_plugin_library_path.c_str(),
      },
      litert::EnvironmentOptions::Option{
          litert::EnvironmentOptions::Tag::kCompilerCacheDir,
          compiler_cache_path.c_str(),
      },
      litert::EnvironmentOptions::Option{
          litert::EnvironmentOptions::Tag::kAutoRegisterAccelerators,
          requested_hardware_accelerators,
      },
  };
  return litert::Environment::Create(
      litert::EnvironmentOptions(absl::MakeConstSpan(environment_options)));
}
}  // namespace

TfLiteStatus BenchmarkLiteRtModel::LoadModel() {
  std::string fd_or_graph_path = params_.Get<std::string>("graph");
  LITERT_LOG(LITERT_INFO, "Loading model from: %s", fd_or_graph_path.c_str());
  LITERT_ASSIGN_OR_RETURN(
      auto model_result,
      litert::Model::CreateFromFile(*environment_, fd_or_graph_path),
      AsTfLiteStatus(_ << "Failed to load model."));
  model_ = std::make_unique<litert::Model>(std::move(model_result));
  return kTfLiteOk;
}

TfLiteStatus PopulateInputValueRanges(
    const std::string& value_ranges_string,
    absl::flat_hash_map<std::string, BenchmarkLiteRtModel::ValueRange>*
        input_layer_value_range) {
  std::vector<std::string> value_ranges =
      absl::StrSplit(value_ranges_string, ':');
  for (const auto& val : value_ranges) {
    std::vector<std::string> name_range = absl::StrSplit(val, ',');
    if (name_range.size() != 3) {
      LITERT_LOG(LITERT_ERROR, "Wrong input value range item specified: %s",
                 val.c_str());
      return kTfLiteError;
    }

    // Parse the range value.
    float low, high;
    bool has_low = absl::SimpleAtof(name_range[1], &low);
    bool has_high = absl::SimpleAtof(name_range[2], &high);
    if (!has_low || !has_high || low > high) {
      LITERT_LOG(
          LITERT_ERROR,
          "Wrong low and high value of the input value range specified: %s",
          val.c_str());
      return kTfLiteError;
    }
    (*input_layer_value_range)[name_range[0]] = {low, high};
  }
  return kTfLiteOk;
}

BenchmarkLiteRtModel::BenchmarkLiteRtModel(BenchmarkParams params)
    : BenchmarkModel(std::move(params)),
      nps_secure_support_(std::make_unique<NpsSecureBenchmarkSupport>()) {}

BenchmarkLiteRtModel::~BenchmarkLiteRtModel() = default;

TfLiteStatus BenchmarkLiteRtModel::Init() {
  const char* secure_env = std::getenv("LITERT_MTK_SECURE");
  const bool secure_requested =
      params_.Get<bool>("mediatek_secure_inference") ||
      (secure_env != nullptr && std::strcmp(secure_env, "1") == 0);
  if (nps_init_locked_) {
    LITERT_LOG(LITERT_ERROR, "Secure benchmark initialization cannot be repeated");
    return kTfLiteError;
  }
  if (secure_requested && compilation_started_) {
    LITERT_LOG(LITERT_ERROR, "Secure inference requires a fresh benchmark instance");
    return kTfLiteError;
  }
  nps_output_actual_.clear();
  nps_input_change_run_ = 0;
  nps_changed_input_.clear();
  nps_changed_output_.clear();
  const char* verify_input_changes = std::getenv("NPS_BENCH_VERIFY_INPUT_CHANGES");
  nps_verify_input_changes_ =
      verify_input_changes != nullptr && std::strcmp(verify_input_changes, "1") == 0;

  const bool secure_option = params_.Get<bool>("mediatek_secure_inference");
  params_.Set<bool>("mediatek_secure_inference", secure_requested);
  absl::Cleanup cleanup_before_compile = [this, secure_requested, secure_option] {
    if (secure_requested) {
      model_.reset();
      environment_.reset();
      nps_secure_support_->Reset();
      params_.Set<bool>("mediatek_secure_inference", secure_option);
    }
  };
  if (secure_requested && !params_.Get<bool>("use_npu")) {
    LITERT_LOG(LITERT_ERROR, "Secure inference requires --use_npu=true");
    return kTfLiteError;
  }

  const std::string requested_context_id =
      params_.Get<std::string>("mediatek_secure_context_id");
  int64_t secure_context_id = 0;
  if (!requested_context_id.empty()) {
    if (!secure_requested) {
      LITERT_LOG(LITERT_ERROR,
                 "--mediatek_secure_context_id requires secure inference");
      return kTfLiteError;
    }
    if (!absl::SimpleAtoi(requested_context_id, &secure_context_id) ||
        secure_context_id <= 0) {
      LITERT_LOG(LITERT_ERROR, "Invalid --mediatek_secure_context_id: %s",
                 requested_context_id.c_str());
      return kTfLiteError;
    }
  }
  if (!requested_context_id.empty() &&
      std::getenv("NPS_BENCH_ENCRYPTED_MODEL") != nullptr) {
    LITERT_LOG(LITERT_ERROR,
               "Specify either --mediatek_secure_context_id or "
               "NPS_BENCH_ENCRYPTED_MODEL, not both");
    return kTfLiteError;
  }

  std::string nps_setup_error;
  if (!nps_secure_support_->Initialize(secure_requested, &nps_setup_error)) {
    LITERT_LOG(LITERT_ERROR, "NPS secure benchmark setup failed: %s",
               nps_setup_error.c_str());
    return kTfLiteError;
  }
  if (nps_verify_input_changes_) {
    if (!secure_requested || nps_secure_support_->input_data().empty() ||
        nps_secure_support_->output_golden().empty()) {
      LITERT_LOG(LITERT_ERROR, "Input-change verification requires secure input and golden fixtures");
      return kTfLiteError;
    }
    nps_changed_input_ = nps_secure_support_->input_data();
    for (auto& byte : nps_changed_input_) {
      byte ^= 0xff;
    }
  }
  if (nps_secure_support_->context_id() > 0) {
    secure_context_id = nps_secure_support_->context_id();
    LITERT_LOG(LITERT_INFO, "NPS_LITERT_CONTEXT_ID=%lld",
               static_cast<long long>(secure_context_id));
  }

  auto value_ranges_string =
      params_.Get<std::string>("input_layer_value_range");
  if (!value_ranges_string.empty()) {
    TF_LITE_ENSURE_STATUS(PopulateInputValueRanges(value_ranges_string,
                                                   &input_layer_value_range_));
  }

  if (params_.Get<bool>("enable_perfetto")) {
    litert::internal::InitializePerfetto();
  }

  LITERT_ASSIGN_OR_RETURN(
      auto env_result, CreateDefaultEnvironment(params_),
      AsTfLiteStatus(_ << "Failed to create litert environment."));
  environment_ = std::make_unique<litert::Environment>(std::move(env_result));

  TF_LITE_ENSURE_STATUS(LoadModel());

  auto compilation_options =
      CreateCompiledModelOptions(params_, secure_context_id);
  nps_init_locked_ = secure_requested;
  compilation_started_ = true;
  std::move(cleanup_before_compile).Cancel();
  LITERT_ASSIGN_OR_RETURN(auto compiled_model_result,
                          litert::CompiledModelNext::Create(
                              *environment_, *model_, compilation_options),
                          AsTfLiteStatus(_ << "Failed to compile model."));

  compiled_model_ = std::make_unique<litert::CompiledModelNext>(
      std::move(compiled_model_result));

  LiteRtCompiledModelT* compiled_model_ptr = compiled_model_->Get();
  if (compiled_model_ptr == nullptr) {
    LITERT_LOG(LITERT_ERROR, "Compiled model is null");
    return kTfLiteError;
  }
  LITERT_ASSIGN_OR_RETURN(interpreter_, GetInterpreter(compiled_model_ptr),
                          AsTfLiteStatus(_ << "Failed to get interpreter."));

  if (!params_.Get<std::string>("model_runtime_info_output_file").empty()) {
    model_runtime_info_listener_ =
        std::make_unique<ModelRuntimeInfoListener>(interpreter_);
    AddListener(model_runtime_info_listener_.get());
  }

  auto use_profiler = params_.Get<bool>("use_profiler");
  if (use_profiler) {
    LITERT_ASSIGN_OR_ABORT(profiler_, compiled_model_->GetProfiler());
    profiler_.StartProfiling();
  }
  LITERT_ASSIGN_OR_RETURN(
      std::string signature, GetCurrentSignatureKey(),
      AsTfLiteStatus(_ << "Failed to get current signature key."));

  log_output_ = std::make_unique<BenchmarkLoggingListener>([this]() {
    if (profiler_) {
      auto res = profiler_.GetProfileSummary();
      if (res.HasValue()) {
        return res.Value();
      }
    }
    return std::string("");
  });
  log_output_->SetBenchmarkSubgraph(signature);
  AddListener(log_output_.get());
  LITERT_ASSIGN_OR_RETURN(
      auto input_buffers_result, compiled_model_->CreateInputBuffers(signature),
      AsTfLiteStatus(_ << "Failed to create input buffer."));
  input_buffers_ = std::make_unique<std::vector<litert::TensorBuffer>>(
      std::move(input_buffers_result));

  LITERT_ASSIGN_OR_RETURN(
      auto output_buffers_result,
      compiled_model_->CreateOutputBuffers(signature),
      AsTfLiteStatus(_ << "Failed to create output buffer."));
  output_buffers_ = std::make_unique<std::vector<litert::TensorBuffer>>(
      std::move(output_buffers_result));
  const auto& output_golden = nps_secure_support_->output_golden();
  if (!output_golden.empty()) {
    if (output_buffers_->size() != 1) {
      LITERT_LOG(LITERT_ERROR, "Expected one LiteRT output tensor");
      return kTfLiteError;
    }
    auto output_size = output_buffers_->front().PackedSize();
    if (!output_size.HasValue() || *output_size != output_golden.size()) {
      LITERT_LOG(LITERT_ERROR, "LiteRT output tensor size mismatch");
      return kTfLiteError;
    }
    nps_output_actual_.resize(output_golden.size());
  }

  nps_initialized_ = secure_requested;
  return kTfLiteOk;
}

TfLiteStatus BenchmarkLiteRtModel::RunImpl() {
  if (nps_init_locked_ && !nps_initialized_) {
    LITERT_LOG(LITERT_ERROR, "Secure benchmark initialization did not complete");
    return kTfLiteError;
  }
  if (!compiled_model_) {
    LITERT_LOG(LITERT_ERROR, "Compiled model not initialized");
    return kTfLiteError;
  }
  const auto signature = params_.Get<std::string>("signature_to_run_for");
  const bool changed_input = nps_input_change_run_ % 3 == 1;
  if (nps_verify_input_changes_) {
    if (input_buffers_ == nullptr || input_buffers_->size() != 1) {
      return kTfLiteError;
    }
    const auto& input = changed_input ? nps_changed_input_
                                     : nps_secure_support_->input_data();
    if (auto result = input_buffers_->front().Write<uint8_t>(absl::MakeSpan(input));
        !result) {
      LITERT_LOG(LITERT_ERROR, "Input-change tensor write failed: %s",
                 result.Error().Message().c_str());
      return kTfLiteError;
    }
  }
  if (auto result =
          compiled_model_->Run(signature, *input_buffers_, *output_buffers_);
      !result) {
    LITERT_LOG(LITERT_ERROR, "Run failed: %s",
               result.Error().Message().c_str());
    return kTfLiteError;
  }
  const auto& output_golden = nps_secure_support_->output_golden();
  if (output_golden.empty()) {
    return kTfLiteOk;
  }
  if (output_buffers_ == nullptr || output_buffers_->size() != 1 ||
      nps_output_actual_.size() != output_golden.size()) {
    LITERT_LOG(LITERT_ERROR, "NPS output buffer contract changed");
    return kTfLiteError;
  }
  if (auto result = output_buffers_->front().Read<uint8_t>(
          absl::MakeSpan(nps_output_actual_));
      !result) {
    LITERT_LOG(LITERT_ERROR, "LiteRT output tensor read failed: %s",
               result.Error().Message().c_str());
    return kTfLiteError;
  }
  if (nps_verify_input_changes_ && changed_input) {
    if (nps_output_actual_ == output_golden ||
        (!nps_changed_output_.empty() &&
         nps_output_actual_ != nps_changed_output_)) {
      LITERT_LOG(LITERT_ERROR, "Changed input output must differ from A and remain repeatable");
      return kTfLiteError;
    }
    if (nps_changed_output_.empty()) {
      nps_changed_output_ = nps_output_actual_;
    }
  } else if (nps_output_actual_ != output_golden) {
    LITERT_LOG(LITERT_ERROR, "LiteRT output tensor did not match golden");
    return kTfLiteError;
  }
  if (nps_verify_input_changes_) {
    ++nps_input_change_run_;
    LITERT_LOG(LITERT_INFO,
               "NPS_LITERT_INPUT_CHANGE_CHECK=true run=%zu input=%s",
               nps_input_change_run_, changed_input ? "B" : "A");
  } else {
    LITERT_LOG(LITERT_INFO, "NPS_LITERT_OUTPUT_MATCH=true");
  }
  return kTfLiteOk;
}

TfLiteStatus BenchmarkLiteRtModel::PrepareInputData() {
  if (nps_init_locked_ && !nps_initialized_) {
    LITERT_LOG(LITERT_ERROR, "Secure benchmark initialization did not complete");
    return kTfLiteError;
  }
  const auto& input_data = nps_secure_support_->input_data();
  auto signature = params_.Get<std::string>("signature_to_run_for");
  LITERT_ASSIGN_OR_RETURN(auto input_names,
                          compiled_model_->GetSignatureInputNames(signature),
                          AsTfLiteStatus(_ << "Failed to get input names."));

  if (input_names.size() != input_buffers_->size()) {
    LITERT_LOG(LITERT_ERROR,
               "Input names count %zu does not match input buffers count %zu",
               input_names.size(), input_buffers_->size());
    return kTfLiteError;
  }
  if (!input_data.empty() && input_buffers_->size() != 1) {
    LITERT_LOG(LITERT_ERROR,
               "NPS_BENCH_INPUT supports exactly one input tensor");
    return kTfLiteError;
  }

  int index = 0;
  for (auto& buffer : *input_buffers_) {
    std::string name(input_names[index]);
    float low = 0.0f;
    float high = 0.0f;
    if (auto it = input_layer_value_range_.find(name);
        it != input_layer_value_range_.end()) {
      low = it->second.low;
      high = it->second.high;
    }

    if (index == 0 && !input_data.empty()) {
      const auto packed_size = buffer.PackedSize();
      if (!packed_size.HasValue() || *packed_size != input_data.size()) {
        LITERT_LOG(LITERT_ERROR,
                   "NPS benchmark input size does not match tensor '%s'",
                   name.c_str());
        return kTfLiteError;
      }
      if (auto result = buffer.Write<uint8_t>(absl::MakeSpan(input_data));
          !result) {
        LITERT_LOG(LITERT_ERROR, "PrepareInputData '%s' failed: %s",
                   name.c_str(), result.Error().Message().c_str());
        return kTfLiteError;
      }
      LITERT_LOG(LITERT_INFO,
                 "[NPS-SECURE] benchmark input[0] fixture loaded (%zu B)",
                 input_data.size());
    } else {
      auto t_data = CreateRandomTensorData(buffer, name, low, high);
      if (auto result = buffer.Write<char>(absl::MakeSpan(
              reinterpret_cast<char*>(t_data.data.get()), t_data.bytes));
          !result) {
        LITERT_LOG(LITERT_ERROR, "PrepareInputData '%s' failed: %s",
                   name.c_str(), result.Error().Message().c_str());
        return kTfLiteError;
      }
    }

    ++index;
  }
  return kTfLiteOk;
}

namespace {

// Assumes each registered accelerator sets a single hardware bit in
// LiteRtHwAcceleratorSet (as all current accelerators do). If a multi-backend
// accelerator sets multiple bits in the future, logs a warning and skips it
// until per-backend attribution is supported.
bool MatchesHardwareCategory(
    const CompiledModel::AcceleratorDelegationMetrics& acc,
    LiteRtHwAccelerators category) {
  const LiteRtHwAcceleratorSet hw = acc.hardware_type;
  if (hw > 0 && (hw & (hw - 1)) != 0) {
    LITERT_LOG(
        LITERT_WARNING,
        "Accelerator '%s' reports multiple hardware types (0x%x); "
        "per-backend delegation metrics are not supported for multi-backend "
        "accelerators.",
        acc.accelerator_name.c_str(), hw);
    return false;
  }
  return hw == category;
}

int SumDelegatedNodeCount(const CompiledModel::DelegationMetrics& metrics,
                          LiteRtHwAccelerators hardware_type) {
  int count = 0;
  for (const auto& acc : metrics.accelerators) {
    if (MatchesHardwareCategory(acc, hardware_type)) {
      count += acc.delegated_node_count;
    }
  }
  return count;
}

int SumPartitionCount(const CompiledModel::DelegationMetrics& metrics,
                      LiteRtHwAccelerators hardware_type) {
  int count = 0;
  for (const auto& acc : metrics.accelerators) {
    if (MatchesHardwareCategory(acc, hardware_type)) {
      count += acc.partition_count;
    }
  }
  return count;
}

}  // namespace

int BenchmarkLiteRtModel::TotalNodeCount() const {
  if (!compiled_model_) return 0;
  auto metrics = compiled_model_->GetDelegationMetrics();
  return metrics ? metrics->total_node_count : 0;
}

int BenchmarkLiteRtModel::NpuDelegatedNodeCount() const {
  if (!compiled_model_) return 0;
  auto metrics = compiled_model_->GetDelegationMetrics();
  return metrics ? SumDelegatedNodeCount(*metrics, kLiteRtHwAcceleratorNpu) : 0;
}

int BenchmarkLiteRtModel::NpuPartitionCount() const {
  if (!compiled_model_) return 0;
  auto metrics = compiled_model_->GetDelegationMetrics();
  return metrics ? SumPartitionCount(*metrics, kLiteRtHwAcceleratorNpu) : 0;
}

int BenchmarkLiteRtModel::GpuDelegatedNodeCount() const {
  if (!compiled_model_) return 0;
  auto metrics = compiled_model_->GetDelegationMetrics();
  return metrics ? SumDelegatedNodeCount(*metrics, kLiteRtHwAcceleratorGpu) : 0;
}

int BenchmarkLiteRtModel::GpuPartitionCount() const {
  if (!compiled_model_) return 0;
  auto metrics = compiled_model_->GetDelegationMetrics();
  return metrics ? SumPartitionCount(*metrics, kLiteRtHwAcceleratorGpu) : 0;
}

int BenchmarkLiteRtModel::CpuDelegatedNodeCount() const {
  if (!compiled_model_) return 0;
  auto metrics = compiled_model_->GetDelegationMetrics();
  return metrics ? SumDelegatedNodeCount(*metrics, kLiteRtHwAcceleratorCpu) : 0;
}

int BenchmarkLiteRtModel::CpuPartitionCount() const {
  if (!compiled_model_) return 0;
  auto metrics = compiled_model_->GetDelegationMetrics();
  return metrics ? SumPartitionCount(*metrics, kLiteRtHwAcceleratorCpu) : 0;
}

}  // namespace litert::benchmark
