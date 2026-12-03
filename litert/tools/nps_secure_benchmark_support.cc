/* Copyright 2026 The TensorFlow Authors. All Rights Reserved.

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

#include "litert/tools/nps_secure_benchmark_support.h"

#include <dlfcn.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

#include "litert/vendors/mediatek/nps_ca_api.h"

#include <cstring>

namespace litert::benchmark {
namespace {

class ScopedFd final {
 public:
  explicit ScopedFd(int fd) : fd_(fd) {}
  ~ScopedFd() {
    if (fd_ >= 0) {
      close(fd_);
    }
  }

  ScopedFd(const ScopedFd&) = delete;
  ScopedFd& operator=(const ScopedFd&) = delete;

  int get() const { return fd_; }

 private:
  int fd_;
};

bool ReadBinaryFile(const char* path, std::vector<uint8_t>* data) {
  if (path == nullptr || path[0] == '\0' || data == nullptr) {
    return false;
  }

  std::ifstream file(path, std::ios::binary | std::ios::ate);
  if (!file) {
    return false;
  }

  const std::streamoff file_size = file.tellg();
  if (file_size <= 0 ||
      static_cast<std::uintmax_t>(file_size) >
          std::numeric_limits<size_t>::max() ||
      static_cast<std::uintmax_t>(file_size) >
          std::numeric_limits<std::streamsize>::max()) {
    return false;
  }

  std::vector<uint8_t> bytes(static_cast<size_t>(file_size));
  file.seekg(0, std::ios::beg);
  if (!file.read(reinterpret_cast<char*>(bytes.data()),
                 static_cast<std::streamsize>(bytes.size())) ||
      file.gcount() != static_cast<std::streamsize>(bytes.size())) {
    return false;
  }

  data->swap(bytes);
  return true;
}

}  // namespace

struct NpsSecureBenchmarkSupport::ModelLoadState {
  using OpenFn = NpsCaOpenFn;
  using FreeFn = NpsCaFreeFn;
  using CreateSessionFn = NpsCaCreateSessionFn;
  using CloseSessionFn = NpsCaCloseSessionFn;
  using LoadEncryptedModelFdFn = NpsCaLoadEncryptedModelFdFn;
  using GetInputSizeFn = NpsCaGetTensorSizeFn;
  using GetOutputSizeFn = NpsCaGetTensorSizeFn;
  using SetInputFn = NpsCaSetInputFn;
  using PrepareFn = NpsCaPrepareFn;

  ~ModelLoadState() {
    if (ca_ != nullptr && session_id_ > 0 && close_session_ != nullptr) {
      close_session_(ca_, session_id_);
    }
    if (ca_ != nullptr && free_ca_ != nullptr) {
      free_ca_(ca_);
    }
    if (library_ != nullptr) {
      dlclose(library_);
    }
  }

  bool Initialize(const char* encrypted_model_path,
                  const std::vector<uint8_t>& input,
                  const std::vector<uint8_t>& output_golden,
                  std::string* error_message) {
    if (encrypted_model_path == nullptr || input.empty() ||
        error_message == nullptr) {
      return false;
    }

    const auto fail = [error_message](const char* message) {
      *error_message = message;
      return false;
    };

    const char* library_path = std::getenv("NPS_CA_LIB");
    if (library_path == nullptr || library_path[0] == '\0') {
      library_path = "libnpsecurity_ca.so";
    }
    library_ = dlopen(library_path, RTLD_NOW | RTLD_LOCAL);
    if (library_ == nullptr) {
      const char* load_error = dlerror();
      *error_message =
          load_error == nullptr ? "CA library load failed" : load_error;
      return false;
    }

    open_ = LoadSymbol<OpenFn>("nps_ca_open");
    free_ca_ = LoadSymbol<FreeFn>("nps_ca_free");
    create_session_ = LoadSymbol<CreateSessionFn>("nps_ca_create_session");
    close_session_ = LoadSymbol<CloseSessionFn>("nps_ca_close_session");
    load_encrypted_model_fd_ =
        LoadSymbol<LoadEncryptedModelFdFn>("nps_ca_load_encrypted_model_fd");
    get_input_size_ = LoadSymbol<GetInputSizeFn>("nps_ca_get_input_size");
    get_output_size_ = LoadSymbol<GetOutputSizeFn>("nps_ca_get_output_size");
    set_input_ = LoadSymbol<SetInputFn>("nps_ca_set_input");
    prepare_ = LoadSymbol<PrepareFn>("nps_ca_prepare");
    if (open_ == nullptr || free_ca_ == nullptr || create_session_ == nullptr ||
        close_session_ == nullptr || load_encrypted_model_fd_ == nullptr ||
        get_input_size_ == nullptr ||
        get_output_size_ == nullptr || set_input_ == nullptr ||
        prepare_ == nullptr) {
      return fail("required nps_ca_* symbol missing");
    }

    ca_ = open_();
    if (ca_ == nullptr) {
      return fail("nps_ca_open failed");
    }
    session_id_ = create_session_(ca_);
    if (session_id_ <= 0) {
      return fail("nps_ca_create_session failed");
    }

    ScopedFd model_fd(open(encrypted_model_path, O_RDONLY | O_CLOEXEC));
    if (model_fd.get() < 0) {
      return fail("encrypted model open failed");
    }

    struct stat model_stat {};
    if (fstat(model_fd.get(), &model_stat) != 0 || model_stat.st_size <= 0 ||
        static_cast<std::uintmax_t>(model_stat.st_size) >
            std::numeric_limits<size_t>::max()) {
      return fail("encrypted model size invalid");
    }

    const size_t model_size = static_cast<size_t>(model_stat.st_size);
    const char* aad = getenv("NPS_CA_AAD");
    if (aad == nullptr) {
      return fail("NPS_CA_AAD must be set for the test ciphertext");
    }
    NpsCaModelKeyConfig key_config{};
    key_config.key_source = NPS_CA_KEY_TEST_IKM;
    key_config.aad = reinterpret_cast<const uint8_t*>(aad);
    key_config.aad_size = strlen(aad);
    if (load_encrypted_model_fd_(ca_, session_id_, model_fd.get(), model_size,
                                 &key_config) != 0) {
      return fail("nps_ca_load_encrypted_model_fd failed");
    }

    const int64_t expected_input =
        get_input_size_(ca_, session_id_, /*index=*/0);
    if (expected_input <= 0 ||
        static_cast<uint64_t>(expected_input) != input.size()) {
      return fail("benchmark input size mismatch");
    }
    if (set_input_(ca_, session_id_, input.data(), input.size(),
                   /*index=*/0) != 0) {
      return fail("nps_ca_set_input failed");
    }

    if (!output_golden.empty()) {
      const int64_t expected_output =
          get_output_size_(ca_, session_id_, /*index=*/0);
      if (expected_output <= 0 ||
          static_cast<uint64_t>(expected_output) != output_golden.size()) {
        return fail("benchmark output golden size mismatch");
      }
    }

    if (prepare_(ca_, session_id_) != 0) {
      return fail("nps_ca_prepare failed");
    }
    return true;
  }

  int64_t context_id() const { return session_id_; }

 private:
  template <typename Function>
  Function LoadSymbol(const char* name) const {
    dlerror();
    Function function = reinterpret_cast<Function>(dlsym(library_, name));
    return dlerror() == nullptr ? function : nullptr;
  }

  void* library_ = nullptr;
  NpsCa* ca_ = nullptr;
  int64_t session_id_ = 0;
  OpenFn open_ = nullptr;
  FreeFn free_ca_ = nullptr;
  CreateSessionFn create_session_ = nullptr;
  CloseSessionFn close_session_ = nullptr;
  LoadEncryptedModelFdFn load_encrypted_model_fd_ = nullptr;
  GetInputSizeFn get_input_size_ = nullptr;
  GetOutputSizeFn get_output_size_ = nullptr;
  SetInputFn set_input_ = nullptr;
  PrepareFn prepare_ = nullptr;
};

NpsSecureBenchmarkSupport::NpsSecureBenchmarkSupport() = default;

NpsSecureBenchmarkSupport::~NpsSecureBenchmarkSupport() = default;

void NpsSecureBenchmarkSupport::Reset() {
  model_load_.reset();
  input_data_.clear();
  output_golden_.clear();
}

bool NpsSecureBenchmarkSupport::Initialize(bool secure_requested,
                                           std::string* error_message) {
  if (error_message == nullptr) {
    return false;
  }
  error_message->clear();
  Reset();

  const char* input_path = std::getenv("NPS_BENCH_INPUT");
  if (input_path != nullptr && !ReadBinaryFile(input_path, &input_data_)) {
    *error_message = "NPS benchmark input read failed";
    return false;
  }

  const char* encrypted_model = std::getenv("NPS_BENCH_ENCRYPTED_MODEL");
  const char* output_golden_path = std::getenv("NPS_BENCH_OUTPUT_GOLDEN");
  if (output_golden_path != nullptr) {
    if (encrypted_model == nullptr) {
      *error_message =
          "NPS_BENCH_OUTPUT_GOLDEN requires same-process model loading";
      return false;
    }
    if (!ReadBinaryFile(output_golden_path, &output_golden_)) {
      *error_message = "NPS output golden read failed";
      return false;
    }
  }

  if (encrypted_model == nullptr) {
    return true;
  }
  if (std::getenv("NPS_CA_CONTEXT_ID") != nullptr) {
    *error_message =
        "NPS_CA_CONTEXT_ID cannot be combined with local model loading";
    return false;
  }
  if (!secure_requested) {
    *error_message = "NPS_BENCH_ENCRYPTED_MODEL requires secure inference";
    return false;
  }
  if (input_data_.empty()) {
    *error_message =
        "NPS_BENCH_INPUT is required for same-process model loading";
    return false;
  }

  model_load_ = std::make_unique<ModelLoadState>();
  if (!model_load_->Initialize(encrypted_model, input_data_, output_golden_,
                                 error_message)) {
    model_load_.reset();
    return false;
  }
  return true;
}

int64_t NpsSecureBenchmarkSupport::context_id() const {
  return model_load_ == nullptr ? 0 : model_load_->context_id();
}

}  // namespace litert::benchmark
