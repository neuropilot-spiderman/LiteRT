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

#ifndef ODML_LITERT_LITERT_VENDORS_MEDIATEK_NPS_CA_API_H_
#define ODML_LITERT_LITERT_VENDORS_MEDIATEK_NPS_CA_API_H_

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct NpsCa NpsCa;

enum NpsCaKeySource {
  NPS_CA_KEY_TEST_IKM = 1,
  NPS_CA_KEY_PROVISIONED = 2,
};
typedef struct NpsCaModelKeyConfig {
  enum NpsCaKeySource key_source;
  const uint8_t* key_reference;
  size_t key_reference_size;
  const uint8_t* aad;
  size_t aad_size;
} NpsCaModelKeyConfig;
typedef int (*NpsCaLoadEncryptedModelFdFn)(
    NpsCa*, int64_t, int, size_t, const NpsCaModelKeyConfig*);

typedef NpsCa* (*NpsCaOpenFn)(void);
typedef void (*NpsCaFreeFn)(NpsCa*);
typedef int64_t (*NpsCaCreateSessionFn)(NpsCa*);
typedef void (*NpsCaCloseSessionFn)(NpsCa*, int64_t);
typedef int64_t (*NpsCaGetTensorSizeFn)(NpsCa*, int64_t, int);
typedef int (*NpsCaSetInputFn)(NpsCa*, int64_t, const void*, size_t, int);
typedef int (*NpsCaSetInputFdFn)(NpsCa*, int64_t, int, size_t, int);
typedef int (*NpsCaPrepareFn)(NpsCa*, int64_t);
typedef int (*NpsCaInvokeFn)(NpsCa*, int64_t);
typedef int (*NpsCaAllocIoBufferFn)(NpsCa*, size_t, int*, void**);
typedef int (*NpsCaAllocSessionBufferFn)(NpsCa*, int64_t, size_t, int*, void**);
typedef void (*NpsCaFreeIoBufferFn)(void*);
typedef int (*NpsCaLockIoBufferFn)(void*, int, void**);
typedef int (*NpsCaUnlockIoBufferFn)(void*);

#ifdef __cplusplus
}
#endif

#endif  // ODML_LITERT_LITERT_VENDORS_MEDIATEK_NPS_CA_API_H_
