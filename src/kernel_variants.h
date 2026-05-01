// kernel_variants.h
//
// Hopper (sm_90) variant dispatch for librett.
//
// On a Hopper-class device the sm_90 variant provides a wide-tile cp.async
// transpose (TILEDIM=128, TILEROWS=8, ~132 KB dynamic shared memory) that
// captures bandwidth left on the table by the upstream Tiled kernel
// (TILEDIM=32). On non-Hopper devices the dispatcher falls through to the
// upstream kernel — the variant kernel cannot run on smaller-shmem GPUs
// because the 132 KB tile exceeds Ampere's 96 KB and consumer-Blackwell's
// 100 KB caps.
//
// Selection priority:
//   1. LIBRETT_FORCE_VARIANT={stock,sm90} env var (for testing)
//   2. deviceProp-based auto-detect (prop.major == 9 → sm_90)
//   3. fall back to STOCK (upstream kernel.cpp templates)

#ifndef LIBRETT_KERNEL_VARIANTS_H
#define LIBRETT_KERNEL_VARIANTS_H

#include "plan.h"

enum LibrettVariant {
  LIBRETT_VARIANT_STOCK = 0,   // unmodified upstream kernel (regression oracle)
  LIBRETT_VARIANT_SM90,        // Hopper — TILEDIM=128 cp.async + dynamic shmem
  LIBRETT_NUM_VARIANTS
};

// Resolve once per process; reads LIBRETT_FORCE_VARIANT or auto-detects.
LibrettVariant librettSelectVariant();

// Optional debug print (gated by LIBRETT_PRINT_VARIANT env).
void librettMaybePrintVariant();

// Per-method dispatchers. Returns true if the variant launched, false to
// fall through to the stock upstream kernel in kernel.cpp.
bool librettLaunchTiled_variant      (LibrettVariant v, librettPlan_t &plan, void *dataIn, void *dataOut);
bool librettLaunchTiledCopy_variant  (LibrettVariant v, librettPlan_t &plan, void *dataIn, void *dataOut);
bool librettLaunchPacked_variant     (LibrettVariant v, librettPlan_t &plan, void *dataIn, void *dataOut);
bool librettLaunchPackedSplit_variant(LibrettVariant v, librettPlan_t &plan, void *dataIn, void *dataOut);

// sm_90 (Hopper) launchers — defined in kernel_sm90.cu.
bool librettLaunchTiled_sm90      (librettPlan_t &plan, void *dataIn, void *dataOut);
bool librettLaunchTiledCopy_sm90  (librettPlan_t &plan, void *dataIn, void *dataOut);
bool librettLaunchPacked_sm90     (librettPlan_t &plan, void *dataIn, void *dataOut);
bool librettLaunchPackedSplit_sm90(librettPlan_t &plan, void *dataIn, void *dataOut);

#endif  // LIBRETT_KERNEL_VARIANTS_H
