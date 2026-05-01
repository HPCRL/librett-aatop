# Benchmark methodology — AATOP_GH200

## Hardware

- NVIDIA GH200 Grace-Hopper Superchip, Hopper sm_90, HBM3e ~4 TB/s, 132 SMs.
- Single-GPU runs; no multi-GPU or NVLink-C2C effects in the suite.

## Toolchain

- gcc 11.x host compiler
- CUDA 12.4 (CUDA 13 also tested; numbers do not move outside ±2 %)
- CMake Release
- `-DCMAKE_CUDA_ARCHITECTURES=90a`

The same toolchain is used for both `master` (upstream verbatim) and
`AATOP_GH200` to make the numbers comparable.

## Workload

The 23-case suite is defined in [`results/cases.txt`](results/cases.txt).
It mixes:

- **S1–S7** — power-of-two rank-2 / rank-3 / rank-4 transposes covering
  classic 2D matrix-transpose, cube permutations, and inner-pair swaps.
- **T1–T8** — rank-6 transposes patterned after coupled-cluster (T)-style
  T3[a,b,c,i,j,k] reshuffles: block half-swap, adjacent-pair-within-block,
  asymmetric, antisymmetrizer interleave, and cyclic permutations.
- **Tp1–Tp8** — rank-3 / rank-4 shapes with batched leading dim 1000 and
  occupied / virtual sub-blocks of 21 / 40 / 47, drawn from the dominant
  patterns observed in a real CCSD / CCSD(T) trace on Hopper.

All cases run FP64 (`elemsize=8`) end-to-end through `librett_bench`.

## Measurement

Each case runs `REPS=5` times. The reported number per case is the
**median GB/s** computed by `librett_bench` from the kernel-only timing
window:

```
bandwidth = 2 × volume × elemsize / kernel_time
```

(2× because the kernel reads then writes the whole tensor; matches the
upstream bench convention.)

For the head-to-head numbers in [`results/optimized_gh200_results.tsv`](results/optimized_gh200_results.tsv)
the same case list was run on `master` (variant inactive — auto-detect
selects STOCK, kernel falls through to upstream) and on `AATOP_GH200`
(variant active — auto-detect selects sm_90, eligible cases routed to
the wide-tile kernel) on the same node back-to-back.

## Geomean

The reported geomean is the geometric mean of per-case
`baseline_ms / optimized_ms` ratios across all 23 cases (a pure speedup
geomean — equivalent to taking the geomean of the bandwidth ratios since
the bandwidth formula is invertible in time).

## Correctness gate

Tensor transpose is a permutation, so the correctness oracle is bit-exact
output equality with upstream. Two checks:

1. **In-bench TensorTester.** `librett_bench` runs an output-vs-reference
   comparator after each kernel launch and prints `TensorTester: .. OK`
   or `FAIL` on the same line. Every row in [`results/cases.txt`](results/cases.txt)
   prints OK on `AATOP_GH200`.

2. **Upstream `librett_test`.** Builds and passes against the variant —
   ~280 random permutations of varying rank, all bit-exact.

## Reproducing

```
git clone https://github.com/HPCRL/librett-aatop -b AATOP_GH200
cd librett-aatop
./run_benchmark.sh           # uses CUDA_ARCH=90a from branch name
```

The script writes a fresh `results/run_<UTC-timestamp>.tsv` per invocation
and prints per-case medians to stdout.

To compare side-by-side against upstream master, repeat the same
`./run_benchmark.sh` on the `master` branch in the same shell session and
diff the two TSVs.
