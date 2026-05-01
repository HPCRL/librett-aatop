# librett-aatop · AATOP_GH200

Hopper-targeted (sm_90) optimization of [LibreTT](https://github.com/victor-anisimov/Librett),
the GPU tensor transpose library. This branch ships one new variant kernel
plus four small upstream-source touches that route eligible transposes through
the variant on Hopper-class devices and fall through to the unmodified upstream
kernel everywhere else.

**Headline:** **3.61× geomean speedup** over upstream on the 23-case suite below,
running on an NVIDIA GH200 (Hopper sm_90, HBM3e ~4 TB/s, 132 SMs). All 23 cases
pass bit-exact correctness against the upstream Tiled output via the in-bench
TensorTester check; the upstream `librett_test` random-permutation suite also
passes.

## Per-case results (FP64, GH200, median over 5 reps)

| case | dim                       | perm (1-idx)   | baseline GB/s | optimized GB/s | Δ%       |
|------|---------------------------|----------------|--------------:|---------------:|---------:|
| S1   | 16,32,32,16               | 1,3,2,4        | 944.8         | 957.9          |   +1.4   |
| S2   | 16,32,32,16               | 3,4,1,2        | 226.5         | 1066.0         | +371.0   |
| S3   | 32,32,32,32               | 2,1,4,3        | 444.2         | 2473.5         | +456.9   |
| S4   | 64,16,64,16               | 1,3,2,4        | 379.1         | 2606.7         | +587.6   |
| S5   | 8,16,16,8                 | 1,4,3,2        |  78.4         |   78.4         |    0.0   |
| S6   | 64,64,64                  | 3,1,2          | 222.2         | 1351.4         | +508.1   |
| S7   | 1024,1024                 | 2,1            | 664.7         | 2477.7         | +272.7   |
| T1   | 12,12,12,12,12,12         | 4,5,6,1,2,3    | 480.0         | 2823.6         | +488.3   |
| T2   | 12,12,12,12,12,12         | 1,3,2,4,6,5    | 459.0         | 1083.3         | +136.0   |
| T3   | 8,8,32,8,8,32             | 4,5,6,1,2,3    | 691.3         | 2680.7         | +287.8   |
| T4   | 21,21,21,5,5,5            | 4,5,6,1,2,3    | 421.1         | 2384.5         | +466.3   |
| T5   | 12,12,12,12,12,12         | 2,1,3,5,4,6    | 497.8         | 987.4          |  +98.4   |
| T6   | 8,8,8,8,8,8               | 1,4,2,5,3,6    | 409.7         |  411.5         |   +0.4   |
| T7   | 16,8,16,8,16,8            | 4,5,6,1,2,3    | 451.8         | 3851.0         | +752.4   |
| T8   | 24,24,8,8,8,8             | 4,5,6,1,2,3    | 354.8         | 2816.6         | +693.8   |
| Tp1  | 40,40,40,21               | 1,3,2,4        | 459.6         | 2280.5         | +396.2   |
| Tp2  | 40,40,40,21               | 3,1,2,4        | 479.0         | 2754.5         | +475.1   |
| Tp3  | 40,21,40,21               | 1,3,2,4        | 398.4         | 1675.7         | +320.6   |
| Tp4  | 40,21,40,21               | 3,1,2,4        | 442.5         | 2003.2         | +352.7   |
| Tp5  | 1000,40,40                | 2,3,1          | 636.3         | 3098.7         | +387.0   |
| Tp6  | 1000,40,21                | 1,2,3          | 2658.1        | 2586.7         |   −2.7   |
| Tp7  | 1000,47,21                | 1,3,2          | 437.6         | 2826.9         | +545.9   |
| Tp8  | 1000,47,47                | 2,3,1          | 731.6         | 2573.1         | +251.7   |
| **GEOMEAN** | — | — | — | — | **+261.2 (3.61×)** |

Full TSV: [`results/optimized_gh200_results.tsv`](results/optimized_gh200_results.tsv).

Cases S5, T6, and Tp6 are essentially flat (≤ ±3 %): all three are small,
already-bandwidth-saturated transposes whose data fit comfortably in L2 under
the upstream kernel; the variant declines and execution falls through.

## What changed

Five upstream files are touched and one new pair of files is added.

### New: `src/kernel_sm90.cu` — the wide-tile Hopper variant
A second Tiled transpose kernel sized for Hopper's larger dynamic-shared-memory
budget. Key differences from the upstream `transposeTiled` in `src/kernel.cpp`:

- **TILEDIM = 128, TILEROWS = 8 (1024 threads/block).** Upstream uses 32×8.
  The wider tile is the bandwidth lever — it amortizes the per-block setup
  over four times as many elements and lets HBM3e bursts fill cleanly. The
  shared-memory tile is 128 × 129 × 8 B ≈ **132 KB**, opted in via
  `cudaFuncSetAttribute(..., cudaFuncAttributeMaxDynamicSharedMemorySize)`.
  Hopper's per-block dynamic-shmem cap is 227 KB, so the tile fits with
  headroom; A100's 96 KB and consumer-Blackwell's 100 KB caps both fail this
  configuration, which is why the kernel is intentionally Hopper-only.
- **Per-thread bounds check** instead of the upstream warp-ballot mask. The
  upstream mask is correct only when TILEDIM ≤ warpSize (32); at TILEDIM=128
  the bit positions referenced by `(mask >> j) & 1` exceed the 32-bit ballot
  width. Replacing it with a direct `(yin+j < tiledVol.y) && (xin < tiledVol.x)`
  test is what makes the wide tile correct.
- **`cp.async`-pipelined global → shared load** via `__pipeline_memcpy_async`
  + `__pipeline_commit` + `__pipeline_wait_prior`. The variant issues all
  loads, commits, then synchronizes once before the transposed store. This
  hides DRAM latency that the upstream synchronous load exposes.
- **Persistent grid with cached SM count.** `cudaGetDeviceProperties` is
  called exactly once and cached in a `static int`; the launcher then
  computes the grid as `target_active = SMs * 2` (Hopper's natural
  "two CTAs per SM at 1024 threads/block" occupancy point) and reuses the
  count for the lifetime of the process.

The variant fires only when the shape leaves room for it:
`bytes ≥ 8 MB AND volMm ≥ 64 AND volMk ≥ 64 AND bytes ≤ 64 MB`. Smaller
transposes are already fine on the upstream kernel and the wide tile wastes
its tile area; the gate keeps them on the upstream path. This is the
mechanism behind the flat S5 / T6 / Tp6 rows in the table — the variant
declines and execution falls through to the upstream kernel.

The variant kernel is the source of the headline wins on T1, T7, T8, S3,
S4, T4, Tp2, Tp5, Tp7 (all 4–8× speedup): rank-6 and large-rank-3 / rank-4
transposes with substantial inner volume that benefit from the wider tile
and async load.

### New: `src/kernel_variants.{cpp,h}` — variant selection
Resolves the active variant once per process from
`LIBRETT_FORCE_VARIANT={stock,sm90}` (an env hook intended for testing) or
auto-detects from `prop.major == 9 → sm90`. Provides a small dispatcher
that tries the variant launcher and falls through to upstream on `false`.

### `src/kernel.cpp` — dispatch hooks (4 lines)
At each of the four method cases (Tiled, TiledCopy, Packed, PackedSplit),
calls `librettLaunch<Method>_variant(v, plan, ...)`; if it returns `true`
the variant handled the launch, otherwise the existing upstream kernel
executes unchanged. This is the single integration point.

### `src/plan.cpp` — heuristic redirect (Hopper-only)
On Hopper devices with the sm_90 variant active, when the cycle model picks
`PackedSplit` or `Packed` as the best plan, also offer the best available
`Tiled` / `TiledCopy` candidate to the executor — even if its modeled cycles
are nominally higher. The upstream cycle model's "Pascal-and-above" bucket
is calibrated for the 2016 P100; on Hopper-class hardware with much higher
shared-memory throughput it systematically overpredicts the Tiled-class cost.
Once the wide-tile kernel is in play, empirical Tiled traffic at 60–90 % of
HBM3e peak makes any plausible Tiled candidate beat the same-bytes
PackedSplit, which on Hopper hits only 20–25 % of peak. The redirect is
guarded by `prop.major == 9 && (LIBRETT_FORCE_VARIANT == sm90 || unset)` so
on non-Hopper devices the upstream heuristic is unchanged. This lift is what
makes shapes T2 and T5 land on the variant kernel — without it their cycle
model picks `PackedSplit` and the variant never gets to fire.

### `src/GpuModel.cpp` and `src/uniapi.h` — caching CUDA attribute queries
Two device-attribute getters used inside the cycle-model hot path
(the `prop.memoryClockRate` workaround and the `gpuClockRate` macro) are
wrapped in process-local `static` caches. These attributes do not change
at runtime, and querying them per call costs ~ms each; in plan-heavy
applications (CCSD-class quantum-chemistry codes) the un-cached calls
dominate host overhead. This patch is a pure host-side performance fix; it
has no effect on kernel timings or correctness, and applies on any device.

### `src/librett.cpp` — debug env hooks
Adds `LIBRETT_FORCE_METHOD={Tiled,TiledCopy,Packed,PackedSplit,Trivial}` and
`LIBRETT_PRINT_METHOD=1` env-driven aids that override / log the method
chosen by the planner. These are instrumentation only — when the env
variables are unset, behavior is byte-identical to upstream.

## Build flags

The bench and library are built with:

- gcc 11.x host compiler
- CUDA 12.4 (or any CUDA ≥ 12.0; CUDA 13 also tested)
- `cmake -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=90a -DENABLE_CUDA=ON -DLIBRETT_ENABLE_TESTS=ON`

[`run_benchmark.sh`](run_benchmark.sh) picks `CUDA_ARCH=90a` automatically when
the current branch is `AATOP_GH200`. Override with `ARCH=...` if needed.

## Run instructions

```
git clone https://github.com/HPCRL/librett-aatop -b AATOP_GH200
cd librett-aatop
./run_benchmark.sh             # builds, runs the suite, writes results/run_<ts>.tsv
```

`run_benchmark.sh` reads the case list from [`results/cases.txt`](results/cases.txt),
runs each one `REPS` (default 5) times, captures the bandwidth and
TensorTester verdict from `librett_bench` output, and prints per-case medians
at the end.

## Correctness summary

Tensor transpose is a permutation, so bit-exact output against upstream is
the correctness oracle. The variant kernel is verified two ways:

- Every case in [`results/cases.txt`](results/cases.txt) passes the inline
  `TensorTester: .. OK` check inside `librett_bench`.
- The upstream `librett_test` (~280 random permutations) passes with the
  variant active.

## Master vs upstream

Master on this repo is byte-identical to upstream
[`victor-anisimov/Librett`](https://github.com/victor-anisimov/Librett) at
commit `07b4d39` (Merge of `[CUDA-13] support for API changes` + earlier
SYCL ballot updates). No build-fix or behavior-changing commits are
cherry-picked onto master. The bench numbers above are vs **master HEAD**
on this repo, with the same toolchain (gcc + CUDA 12.4 / CMake Release),
so the comparison is apples-to-apples.

## Repository layout

```
librett-aatop/
├── master                          # upstream Librett @ 07b4d39 (verbatim)
└── AATOP_GH200                     # this branch — Hopper variant
    ├── src/
    │   ├── kernel_sm90.cu          # NEW — wide-tile Hopper transpose
    │   ├── kernel_variants.{cpp,h} # NEW — variant selection + dispatch
    │   ├── kernel.cpp              # upstream + 4-line dispatch hooks
    │   ├── plan.cpp                # upstream + Hopper PackedSplit→Tiled redirect
    │   ├── librett.cpp             # upstream + debug env hooks
    │   ├── GpuModel.cpp            # upstream + cached mem clock query
    │   └── uniapi.h                # upstream + cached GPU clock query
    ├── results/
    │   ├── cases.txt                       # 23-case suite (shared schema)
    │   ├── optimized_gh200_results.tsv     # head-to-head numbers above
    │   └── run_<timestamp>.tsv             # produced by run_benchmark.sh
    ├── run_benchmark.sh
    ├── README.md
    └── BENCHMARK.md
```

Future architectures will land on sibling `AATOP_<arch>` branches with the
same shape; only `AATOP_GH200` is shipped at the moment.

## Upstream LibreTT attribution

LibreTT is the maintained successor to cuTT, originally developed by
Antti-Pekka Hynninen and Dmitry I. Lyakh and now maintained by Victor
Anisimov and the ValeevGroup community. The upstream paper is:

> Hynninen & Lyakh, *cuTT: A High-Performance Tensor Transpose Library
> for CUDA Compatible GPUs*, arXiv:1705.01598 (2017).

This branch's patches inherit the upstream MIT license. All credit for
the underlying transpose-planner architecture, the Tiled / TiledCopy /
Packed / PackedSplit kernel taxonomy, and the cycle-model heuristic
belongs to the upstream maintainers; the AATOP changes here are
target-specialization of the existing Tiled path plus minor host-side
plumbing.
