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

#ifndef ODML_LITERT_LITERT_TOOLS_NPS_SECURE_BENCHMARK_SUPPORT_H_
#define ODML_LITERT_LITERT_TOOLS_NPS_SECURE_BENCHMARK_SUPPORT_H_

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace litert::benchmark {

class NpsSecureBenchmarkSupport final {
 public:
  NpsSecureBenchmarkSupport();
  ~NpsSecureBenchmarkSupport();

  NpsSecureBenchmarkSupport(const NpsSecureBenchmarkSupport&) = delete;
  NpsSecureBenchmarkSupport& operator=(const NpsSecureBenchmarkSupport&) =
      delete;

  bool Initialize(bool secure_requested, std::string* error_message);
  void Reset();

  const std::vector<uint8_t>& input_data() const { return input_data_; }
  const std::vector<uint8_t>& output_golden() const { return output_golden_; }
  int64_t context_id() const;

 private:
  struct ModelLoadState;

  std::vector<uint8_t> input_data_;
  std::vector<uint8_t> output_golden_;
  std::unique_ptr<ModelLoadState> model_load_;
};

}  // namespace litert::benchmark

#endif  // ODML_LITERT_LITERT_TOOLS_NPS_SECURE_BENCHMARK_SUPPORT_H_
