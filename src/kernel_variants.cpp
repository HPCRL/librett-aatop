// kernel_variants.cpp
//
// Variant selection + per-method dispatch (Hopper-only build of librett-aatop).
// Calls per-arch launchers from the corresponding .cu files.

#include "kernel_variants.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>

namespace {

LibrettVariant computeVariant() {
  // 1. Env override.
  if (const char* env = std::getenv("LIBRETT_FORCE_VARIANT")) {
    if (*env) {
      if (std::strcmp(env, "stock") == 0) return LIBRETT_VARIANT_STOCK;
      if (std::strcmp(env, "sm90")  == 0) return LIBRETT_VARIANT_SM90;
      std::fprintf(stderr, "librett: unknown LIBRETT_FORCE_VARIANT='%s' — falling back to auto\n", env);
    }
  }

  // 2. Auto-detect.
  int dev = -1;
  if (cudaGetDevice(&dev) != cudaSuccess) return LIBRETT_VARIANT_STOCK;
  cudaDeviceProp prop;
  if (cudaGetDeviceProperties(&prop, dev) != cudaSuccess) return LIBRETT_VARIANT_STOCK;
  if (prop.major == 9) return LIBRETT_VARIANT_SM90;
  return LIBRETT_VARIANT_STOCK;
}

LibrettVariant cachedVariant = LIBRETT_NUM_VARIANTS;
bool cachedSet = false;

}  // namespace

LibrettVariant librettSelectVariant() {
  if (!cachedSet) {
    cachedVariant = computeVariant();
    cachedSet = true;
  }
  return cachedVariant;
}

void librettMaybePrintVariant() {
  if (std::getenv("LIBRETT_PRINT_VARIANT") == nullptr) return;
  static const char* names[LIBRETT_NUM_VARIANTS] = { "STOCK", "SM90" };
  std::fprintf(stderr, "librett: variant = %s\n", names[(int)librettSelectVariant()]);
}

#define DISPATCH(NAME)                                                                    \
bool librettLaunch##NAME##_variant(LibrettVariant v, librettPlan_t &plan,                 \
                                   void *dataIn, void *dataOut) {                         \
  switch (v) {                                                                            \
    case LIBRETT_VARIANT_SM90: return librettLaunch##NAME##_sm90(plan, dataIn, dataOut);  \
    default:                   return false;  /* fall through to stock kernel */          \
  }                                                                                       \
}

DISPATCH(Tiled)
DISPATCH(TiledCopy)
DISPATCH(Packed)
DISPATCH(PackedSplit)

#undef DISPATCH
