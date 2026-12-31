# HOUSHO Port & Optimization for NVIDIA GX10 / DGX Spark (GB10, `sm_121`, ARM64)

This document summarizes the portability fixes and Blackwell (`sm_121`) + Unified Memory optimizations added so HOUSHO (`glimmer-native-port`: both **Muse Glimmer 1.5 30B** and **Qwen3.8 Flash Next** native CUDA engines) builds and runs natively on GX10 while preserving bitwise-identical A100 (`sm_80`) behavior.

## Hardware Profile: A100 80GB (`sm_80`) vs GX10 / GB10 (`sm_121`)

| Property | A100 80GB PCIe (`sm_80`) | GX10 / GB10 (`sm_121`) | Impact on HOUSHO |
|---|---|---|---|
| Host CPU | x86_64 | 20-core ARM64 Grace (`Cortex-X925` + `Cortex-A725`, `aarch64`) | `char` is unsigned by default on ARM64; page size may be 4 KB or 64 KB; `-mcpu=native` |
| Compute Capability | `sm_80` | `sm_121` (Blackwell) | Hardcoded `CUDA_ARCHITECTURES 80` failed with `cudaErrorNoKernelImageForDevice` |
| SM Count | 108 SMs | 48 SMs | Wave quantization thresholds (`2 * num_sms`) and split-K/split-key counts |
| Max Dynamic SMEM/SM | 164 KiB | 100 KiB (`101,376 B` opt-in / blk) | `glimmer_i4` `n=33..64` (`KP=4`, 72 KiB) dropped to 1 block/SM on GB10 |
| L2 Cache | 40 MiB | 24 MiB | Tighter activation reuse budget |
| Memory Architecture | 80 GiB discrete HBM2e (~1,935 GB/s) | 121.63 GiB unified LPDDR5X (~273 GB/s) | Heavily bandwidth-bound; NVML `nvmlDeviceGetMemoryInfo` returns `NOT_SUPPORTED`; host KV tier copies LPDDR5X→LPDDR5X |

## Changes Implemented

### 1. Build System & ARM64 Portability ([CMakeLists.txt](file:///mnt/ssd/housho/CMakeLists.txt))
- Replaced hardcoded `CUDA_ARCHITECTURES 80` with configurable `HOUSHO_CUDA_ARCH` (defaults to `native` on CMake >= 3.24, or `121` via `-DHOUSHO_TARGET_GX10=ON`, or multi-arch `"80;121"`).
- Added `-fsigned-char` across C++ and CUDA host compilers so `char` semantics match x86_64 on ARM64 Linux.
- Switched `src/native/glimmer_ref.cpp` to `-O3 -mcpu=native` on `aarch64`/`arm64`.
- Added `/usr/lib/aarch64-linux-gnu` and CUDA stub hints for `find_library(NVML_LIB nvidia-ml)`.

### 2. Device Capability Detection & Unified Memory Policy
- Added [device_info.h](file:///mnt/ssd/housho/include/housho/native/cuda/device_info.h) caching `sm_major`, `num_sms`, `max_smem_optin`, `integrated`, `can_map_host_memory`, `l2_bytes`, and `total_global_mem`.
- **[telemetry.cpp](file:///mnt/ssd/housho/src/telemetry/telemetry.cpp)**: Falls back to `/proc/meminfo` (`MemTotal` / `MemAvailable`) and `/proc/self/status` (`VmRSS`) when `nvmlDeviceGetMemoryInfo` or process VRAM queries return unsupported/zero on GB10 unified memory.
- **[engine_native.cpp](file:///mnt/ssd/housho/src/inference/engine_native.cpp)**: Scales default `HOUSHO_NATIVE_KV_GIB` from `8.0` to `16.0` GiB on 128 GiB unified-memory GX10 (while keeping OS headroom) and keeps host KV tiering off by default on unified memory.
- **[model.cu](file:///mnt/ssd/housho/src/native/cuda/model.cu)**: Uses `sysconf(_SC_PAGESIZE)` instead of hardcoded `4096` for `madvise`/`mincore` (safe on 64 KB ARM64 kernels), and uses `cudaHostAllocMapped` on integrated GPUs.

### 3. GB10 Blackwell (`sm_121`) Kernel Optimizations (Bitwise-Identical FP32 Math)
- **[glimmer_i4.cu](file:///mnt/ssd/housho/src/native/cuda/glimmer_i4.cu)**:
  - Rewrote `k_dequant` to use bank-conflict-free shared-memory transpose (`DQ_STRIDE = 72`) and 128-bit (`uint4`) coalesced cache-line writes (bitwise identical to host decode, **0 mismatches**): **3.05x faster on A100** (`158.67 ms` → **`52.09 ms [52.04–53.23]`, 1,382 GB/s**) and **`319.82 ms [316.55–321.57]` (225.1 GB/s / 82% peak) on GB10**.
  - Added `ldmatrix.sync.aligned.m8n8.x4.shared.b16` inside `k_gemm` (4x fewer SMEM load instructions for even `NT`) and a dedicated `group == 128` fused kernel `k_gemm_g128` (halving scale/zero loads, `acc` FMAs, and `__syncthreads()` barriers), accelerating A100 `n=64` to **`39.95 ms [39.90–40.01]` (1,601.9 tok/s — +11.8% faster than `cuBLAS` BF16 alone `44.66 ms [42.56–44.75]` in the same interleaved run)** and boosting GX10 `glimmer_i4_check` `n=64` to **`76.40 ms` (837.7 tok/s)**.
  - Guarded the shared-memory `KP` reduction with `if constexpr (KP > 1)` and added dedicated GB10 (`sm_121`, 48 SMs, 100 KiB SMEM) kernel dispatch (0 register spills on all active kernels verified via `ptxas -v`).
  - Added `__ldg` read-only cache loads for INT4 weights, scales, and zero points, and per-device `cudaFuncSetAttribute` caching.
  - Added `in % 512 == 0` (`in512`), `out % 32 == 0` (`out32`), and `out % 64 == 0` (`out64`) dispatch guards with `KP*U=4` and `R=1` fallbacks so every matrix accepted by `i4_alloc` (`out % 16 == 0 && in % 256 == 0`, including odd-dimension architectures like Gemma2 `3088×2304`) executes without shape exceptions across both `group=128` and `group=64`.
- **[glimmer_gpu.cu](file:///mnt/ssd/housho/src/native/cuda/glimmer_gpu.cu)**:
  - Vectorized `k_attn` KV cache reads using 64-bit `uint2` (`load_w4`) loads (4x fewer LDG instructions) and vectorized `k_argmax` using 128-bit `float4` loads across `V=262,144`.
  - SM-aware split-key count `S` in `k_attn` (`2/4/8` on <=64 SMs vs `4/8/16` on 108 SMs, overridable via `HOUSHO_GLIMMER_ATTN_SPLIT`), halving `pacc`/`pml` DRAM traffic on GB10.
  - Pre-allocated pinned (`cudaHostAllocMapped` on integrated) host staging buffers in `GlimmerGpu::Impl` removing per-step pageable host allocations and bounce copies.
  - Bandwidth-aware INT4 dequantization crossover (`HOUSHO_I4_DEQUANT_THRESHOLD`): default **`512`** on GX10 and **`160`** on A100 (verified via 11-rep interleaved sweep across `n=96/128/160/192`: on A100, fused wins at `n=96` `68.0 vs 100.8 ms`, `n=128` `81.1 vs 101.4 ms`, `n=160` `109.1 vs 119.9 ms`, and `deq+cuBLAS` takes over at `n=192` `120.6 vs 122.7 ms`).
- **[dense.cu](file:///mnt/ssd/housho/src/native/cuda/dense.cu)**:
  - Defaults `q8_forward` warp split to `4` on `<= 64` SMs (doubling occupancy & halving SMEM reduction on GB10) while keeping `8` on A100 (`HOUSHO_Q8_SPLIT` overrides).
- **[moe.cu](file:///mnt/ssd/housho/src/native/cuda/moe.cu)**:
  - Defaults `HOUSHO_MOE_GROUP` to `16` on GX10 (reading active expert weights half as often for multi-token groups, bitwise identical) while keeping `8` on discrete GPUs.

## Quick Start on GX10 (`gx10-b872-1`)

```bash
# Sync source tree from tsuginosuke (excluding x86_64 build directories)
rsync -avz --exclude 'build*' shi3z@100.126.237.55:/mnt/ssd/housho/ ~/housho/
cd ~/housho

# Build natively for sm_121 + ARM64 and run standalone CUDA kernel checks
chmod +x scripts/build_gx10.sh
./scripts/build_gx10.sh
```

## Runtime Tuning Variables on GX10

| Env Var | Default on GX10 | Description |
|---|---|---|
| `HOUSHO_NATIVE_KV_GIB` | `16.0` | Qwen3.8 unified KV pool size in GiB |
| `HOUSHO_MOE_GROUP` | `16` | Tokens per expert group (`8` or `16`) |
| `HOUSHO_Q8_SPLIT` | `4` | Warps per tile in `q8_dense` (`4`–`16`) |
| `HOUSHO_I4_DEQUANT_THRESHOLD` | `512` (A100: `160`) | Token count above which Glimmer INT4 expands to BF16 cuBLAS |
| `HOUSHO_GLIMMER_ATTN_SPLIT` | auto (`2`/`4`/`8`) | Override split-key count in Glimmer `k_attn` |

## Measured Benchmarks (11-rep Interleaved Median `[p25–p75]` IQR, 2026-12-28)

### 1. Standalone `glimmer_i4_check` (Compact Shapes: `FF=19968`, `V=202048`, Cold L2) — GX10 (`gx10-b872`, idle)

| Batch `n` | Initial port (A100 defaults) | Stage A (GB10 `KP=1`) | **Stage B (`+ ldmatrix.x4`)** | Speedup | Throughput |
|---:|---:|---:|---:|---:|---:|
| 1 | 58.93 ms | 58.73 ms | **59.54 ms** | 0.99x | 16.8 tok/s |
| 8 | 59.64 ms | 59.59 ms | **58.24 ms** | +2.4% | 137.4 tok/s |
| 16 | 60.92 ms | 60.02 ms | **58.69 ms** | +3.8% | 272.6 tok/s |
| 32 | 73.65 ms | 64.59 ms | **63.37 ms** | **+16.2%** | **505.0 tok/s** |
| 64 | 128.97 ms | 80.60 ms | **76.40 ms** | **+68.8% (1.69x)** | **837.7 tok/s** |

*(All shapes verified `rel L2 ~1e-7`, 0 mismatches on `k_dequant` and determinism, 0 B register spills on all active GB10 kernels.)*

### 2. Full Glimmer 30B Real Projection Shapes (14.92 GB, `FF=21504`, `V=262144`) — 11-rep Interleaved Median `[IQR]`

- **GX10 (`gx10-b872`, idle, 64 MiB L2 flush):** `k_dequant` = `319.82 [316.55–321.57] ms` (`225.1 GB/s`).
- **A100 (`tsuginosuke` GPU 6, shared 90–100% util / 1410 MHz / 78 °C / 295 W, 128 MiB L2 flush):** `k_dequant` = `52.09 [52.04–53.23] ms` (`1,382.2 GB/s`, 3.05x faster than pre-opt `158.67 ms`).

| Tokens `n` | GX10 `i4_gemm` | A100 `i4_gemm` | A100 `deq+cuBLAS` | A100 `cuBLAS` BF16 only |
|---:|---:|---:|---:|---:|
| 1 | `75.14 [74.93–75.69]` (13.3) | `17.25 [17.20–17.31]` (58.0) | `90.74` (11.0) | `38.49 [38.43–40.69]` (26.0) |
| 8 | `76.17 [75.98–76.25]` (105.0) | `17.75 [17.69–17.76]` (450.7) | `91.19` (87.7) | `39.09 [38.88–39.69]` (204.7) |
| 16 | `76.67 [76.49–76.81]` (208.7) | `20.03 [19.92–20.08]` (798.8) | `91.61` (174.6) | `39.99 [39.46–41.48]` (400.1) |
| 32 | `80.69 [80.55–80.92]` (396.6) | `26.74 [26.68–26.74]` (1,196.9) | `93.11` (343.7) | `42.12 [42.07–42.12]` (759.7) |
| **64** | `90.11 [89.68–90.84]` (**710.3**) | **`39.95 [39.90–40.01]` (1,601.9)** | `97.92` (653.6) | `44.66 [42.56–44.75]` (1,433.0) |
| **96** | `157.98 [157.44–158.60]` (607.7) | **`68.01 [67.98–68.05]` (1,411.6)** | `100.79 [100.34–100.85]` (952.5) | `47.41` (2,024.8) |
| **128** | `169.27 [168.73–170.73]` (**756.2**) | **`81.14 [81.06–81.25]` (1,577.6)** | `101.38 [101.26–101.45]` (1,262.6) | `48.20` (2,655.6) |
| **160** | `238.29 [237.11–257.87]` (671.5) | **`109.09 [108.68–109.14]` (1,466.6)** | `119.92 [119.41–120.05]` (1,334.2) | `64.11` (2,495.7) |
| **192** | `250.89 [249.09–260.96]` (**765.3**) | `122.68 [122.46–123.79]` (1,565.1) | **`120.64 [120.10–121.02]` (1,591.5)** | `64.96` (2,955.6) |
| 256 | `328.95 [328.43–329.80]` (**778.2**) | `157.27 [156.85–164.45]` (1,627.8) | **`117.01 [116.63–123.99]` (2,187.9)** | `66.19 [66.03–68.57]` (3,867.7) |
| 384 | `516.54 [494.64–520.95]` (743.4) | `247.10 [234.52–377.38]` (1,554.0) | **`142.80 [135.62–143.18]` (2,689.0)** | `84.75 [84.64–89.61]` (4,531.0) |
| **512** | `649.34 [648.01–654.69]` (**788.5**) | `327.36 [312.35–455.49]` (1,564.0) | **`167.47 [167.19–177.35]` (3,057.3)** | `118.40 [116.17–123.73]` (4,324.3) |

*(Times in ms; tok/s in parentheses. A100 `n=256/384/512` from 57–79% shared GPU 6 11-rep sweep.)*

#### GX10 High-`n` Crossover Verification (`n=448..768`, 11-rep Median `[IQR]`, idle GB10)

| Tokens `n` | GX10 `i4_gemm` | GX10 `deq+cuBLAS` | GX10 `cuBLAS` BF16 only | Winner |
|---:|---:|---:|---:|---|
| 448 | **`566.98 [565.71–569.40]` (790.1)** | `714.66 [709.38–735.24]` (626.9) | `395.97` | Fused (`+26.0%`) |
| 512 | **`649.34 [648.01–654.69]` (788.5)** | `716.66 [715.45–721.72]` (714.4) | `402.51` | Fused (`+10.4%`, default threshold) |
| 576 | **`726.68 [725.48–732.99]` (792.6)** | `749.49 [744.04–754.85]` (768.5) | `430.13` | Fused (`+3.1%`) |
| 640 | **`806.18 [803.97–812.20]` (793.9)** | `814.04 [813.03–830.93]` (786.2) | `499.60` | Boundary (`+1.0%`) |
| 768 | `966.24 [964.25–967.48]` (794.8) | **`853.34 [850.54–864.49]` (900.0)** | `535.77` | `deq+cuBLAS` (`+13.2%`) |

### 3. Generality Verification: Qwen3.8 Matrix Shapes & Non-64 Fallback (A100 & GX10)

All 6 non-Glimmer shapes (`10240×4096`, `4096×4096`, `12288×4096`, `4096×6144`, `151936×4096`, and `3088×4096` fallback) passed on **both A100 and GX10** with `k_dequant` **0 mismatches** vs host decode (`1,181–1,378 GB/s` A100; `195–230 GB/s` GX10), **0 determinism mismatches**, and `rel L2 = 7.9e-8..9.9e-8` (A100) / `1.1e-7..1.8e-7` (GX10).

### 4. Qwen3.8 Flash Next `q8_dense` (`HOUSHO_Q8_SPLIT=8` vs GB10 default `4`, 64 MiB L2 flush)

| Matrix Shape | `T=1` (split=8 → **4**) | `T=8` (split=8 → **4**) | `T=16` (split=8 → **4**) |
|---|---|---|---|
| `qkv` `10240×4096` (44.6 MB) | 0.228 ms → **0.210 ms (+8.6%, 212.4 GB/s)** | 0.235 ms → **0.219 ms (+7.3%)** | 0.245 ms → **0.231 ms (+6.1%)** |
| `ffn` `12288×4096` (53.5 MB) | 0.277 ms → **0.262 ms (+5.7%, 204.1 GB/s)** | 0.281 ms → **0.267 ms (+5.2%)** | 0.378 ms → **0.279 ms (+35.5%)** |

## Follow-up Verification (2026-12-29): Generality, Thermal Stability, Multi-Unit, `yata` Integration & Non-GEMM Roofline

### 5. Cross-Architecture & Quantization Generality (`group=128` & `group=64`)

Testing non-Glimmer/non-Qwen shapes across both `group=128` and `group=64` caught a real dispatch bug in `glimmer_i4.cu`: `i4_alloc` allowed `in % 256 == 0` and `out % 16 == 0`, while `i4_gemm` previously launched `KP*U=8` (requiring `in % 512 == 0`) and `R>=2` (requiring `out % 32 == 0`), throwing an exception on `Gemma2-odd (3088×2304)`. After adding `in512`/`out32`/`out64` guards with `KP*U=4` and `R=1` fallbacks, **all 16 `(architecture × group)` cases passed on both A100 (`sm_80`) and GX10 (`sm_121`)**:

- Architectures verified: **Llama3-70B** (`10240×8192`, `8192×28672`), **DeepSeek-V3/4** (`1536×7168`, `576×7168`, `4096×7168`), **Mistral-24B** (`14336×5120`), **Gemma2-odd** (`3088×2304`, `6192×4096`), each at both `group=128` and `group=64`.
- Numerical integrity: `k_dequant` **0 mismatches**, determinism **0 mismatches**, `rel L2 = 8.3e-8..4.0e-7` across all 16 cases on both GPUs.
- Highlight (A100 `Llama3-70B ffn_down 8192×28672`): `k_dequant` reaches **`1,411 GB/s`**, `n=64` runs in `0.408 ms` (`group=128`) vs `0.581 ms` (`group=64`, **+42.4%** from `k_gemm_g128`).

### 6. 90-Second Continuous-Load Thermal Check (Full 14.92 GB `n=64` Loop)

| Platform & Condition | Iterations (90s) | Temp (`T=0→90s`) | SM Clock | Power | First 15s Med | Last 15s Med | Throughput Drift (`tok/s`) |
|---|---:|---|---|---|---:|---:|---:|
| **GX10 / GB10** (idle start, Driver `580.159.03`, CUDA `13.0.88`) | 12,047 | `29 → 53 °C` (still rising) | `2.59 → 2.57 GHz` | `51.9–54.5 W` | `90.55 ms` (706.8 tok/s) | `90.70 ms` (705.6 tok/s) | **`-0.17%`** |
| **A100 GPU 4** (shared load, Driver `580.178.04`, CUDA `12.9.86`) | 6,725 | `70 → 71 °C` | `1.26–1.41 GHz` | `171–309 W` | `40.24 ms` (1,590.6 tok/s) | `39.84 ms` (1,606.2 tok/s) | **`+0.98%`** |

*Scope note:* Neither GPU showed throttling signs within 90 s (staying within `<1%` of short 11-rep cold-L2 medians `710.3` and `1,601.9 tok/s`). However, GX10 temperature was still rising at `T=90s` (`29→53 °C`) and A100 GPU 4 ran under shared load with fluctuating clock/power, so claiming true thermal steady state requires a longer soak until temperature plateaus (~10 min) or matched starting temperatures on an idle GPU.

![90-Second Continuous-Load Thermal Check](fig_sustained_90s.png)

### 7. Second Physical GPU Unit Spot-Check (`A100 GPU 4` PCI `0000:AB:00.0` vs `GPU 6` `0000:CF:00.0`)

7-rep interleaved median `[p25–p75]` on A100 GPU 4 (`66 °C`, `155 W`, Driver `580.178.04`, full 14.92 GB shapes):

| Tokens `n` | GPU 4 `i4_gemm` | GPU 4 `deq+cuBLAS` | GPU 4 `cuBLAS` BF16 only | Winner |
|---:|---:|---:|---:|---|
| 64 | **`40.07 [39.90–41.12] ms`** (1,597) | — | `45.15 ms` (1,417) | Fused (`+12.7%` vs cuBLAS BF16) |
| 128 | **`81.86 [81.17–83.60] ms`** (1,564) | `102.55 [101.92–103.52] ms` | — | Fused (`+25.3%`) |
| 160 | **`110.33 [109.30–114.29] ms`** (1,450) | `120.85 [120.36–121.99] ms` | — | Fused (`+9.5%`) |
| **192** | `123.76 [122.61–125.78] ms` (1,551) | **`121.76 [121.20–122.37] ms`** (1,577) | — | **`deq+cuBLAS` (exact `160→192` crossover)** |
| 256 | `165.63 ms` | **`125.19 [124.77–127.10] ms`** (2,045) | — | `deq+cuBLAS` |
| 512 | `470.71 ms` | **`178.77 [177.78–183.50] ms`** (2,864) | — | `deq+cuBLAS` |

### 8. `yata` Distributed Harness Parallel Integration (Functional Verification)

Using live `yatad` (`tsuginosuke:8090`), acquired resource leases (`gpu:a100:4`, `gpu:gx10:0`), spawned parallel panes (`tsuginosuke:bench-a100:0`, `tsuginosuke:bench-gx10:0`), and ran `glimmer_i4_check` concurrently across both nodes:
- Wall-clock completion: **`4.56 s`** (`RC=0` on both panes), **0 mismatches** (`rel L2 9.7e-8` on A100, `1.8e-7` on GX10).
- Verified automatic OSC 133 `CommandBlock` + Tantivy artifact capture, `yata record` persistence, instant `yata search` retrieval, and clean lease release. *(Note: A100 GPU 4 was ~78% shared with other workloads during this check, so this run is treated strictly as functional/correctness verification rather than a performance benchmark.)*

### 9. Non-GEMM E2E Bottleneck Breakdown (All 52 Layers, 11-rep Median) & Optimization Priority

Measured per-kernel CUDA events across all 52 layers (`13 full-attn + 39 SWA-1024`) + `tail` (`k_softcap + k_argmax`) on both A100 GPU 4 and GX10 GB10:

| Regime | Platform | INT4 GEMM | `k_attn` (52L) | `norms` (52L) | `swiglu` (52L) | `qkprep`+`tail` | Total Step | `k_attn` Share |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `prefill_n512_c0` | A100 | 167.47 ms | 42.97 ms | 3.73 ms | 5.27 ms | 2.14 ms | 221.58 ms | 19.4% |
| `prefill_n512_c0` | GX10 | 649.34 ms | 54.35 ms | 19.33 ms | 21.68 ms | 2.21 ms | 746.91 ms | 7.3% |
| **`prefill_n512_c2560`** | **A100** | 167.47 ms | **621.58 ms** | 3.73 ms | 5.64 ms | 2.14 ms | **800.56 ms** | **77.6%** |
| **`prefill_n512_c2560`** | **GX10** | 649.34 ms | **442.45 ms** | 19.36 ms | 21.10 ms | 2.17 ms | **1,134.42 ms** | **39.0%** |
| `decode_B32_c100` | A100 | 26.74 ms | 2.02 ms | 1.17 ms | 0.69 ms | 0.62 ms | 31.24 ms | 6.5% |
| `decode_B32_c100` | GX10 | 80.69 ms | 2.13 ms | 0.67 ms | 0.44 ms | 0.53 ms | 84.46 ms | 2.5% |
| `decode_B16_c3000` | A100 | 20.03 ms | **14.92 ms** | 1.17 ms | 0.53 ms | 0.52 ms | 37.17 ms | **40.1%** |
| `decode_B16_c3000` | GX10 | 76.67 ms | **22.09 ms** | 0.74 ms | 0.39 ms | 0.36 ms | 100.25 ms | **22.0%** |
| **`decode_B32_c3000`** | **A100** | 26.74 ms | **23.31 ms** | 1.28 ms | 0.75 ms | 0.63 ms | **52.71 ms** | **44.2%** |
| **`decode_B32_c3000`** | **GX10** | 80.69 ms | **47.23 ms** | 0.50 ms | 0.45 ms | 0.43 ms | **129.30 ms** | **36.5%** |

**Roofline-based Next Optimization Priority:**
1. **P0 (CRITICAL) — FlashAttention-2 style tiled prefill attention:** `k_attn` currently runs the scalar warp-dot decode kernel independently per query token with zero K/V tile reuse across `512` queries and no Tensor Core MMA. Tiling `64×64` Q×KV blocks on Tensor Cores reduces `prefill_n512_c2560` attention by ~10–20× (A100 `800 ms → ~210 ms`, >3.8× E2E speedup).
2. **P1 (HIGH) — GQA 16:1 KV-group sharing in decode `k_attn`:** Glimmer uses `NH=32, NKV=2` (16 query heads share 1 KV head), yet `k_attn` currently reads the same KV cache vector 16× from DRAM/L2. Grouping 16 Q-heads per KV-head block cuts decode KV traffic up to 16× (`decode_B32_c3000`: +55% E2E on A100, +45% on GX10).
3. **P2 (MEDIUM) — Vectorized `k_swiglu` (`float4`/`uint2`) & reduced-pass `k_post_add_norm` on GX10:** On 273 GB/s LPDDR5X, `norms+swiglu` consume `41.0 ms` per `n=512` prefill step (vs `9.0 ms` on A100); vectorizing and avoiding extra FP32 round-trips saves ~15–20 ms on GX10 prefill.
4. **P3 (LOW):** `k_qkprep` (`0.3–2.2 ms`) and `tail` (`0.02–0.19 ms`) are `<1%` of total latency.

![GEMM vs Non-GEMM Bottleneck Breakdown](fig_nongemm_bottlenecks.png)

### 10. Mechanical Boundary Property Test (`i4_alloc` ↔ `i4_gemm`) & P0 Tiled Prefill FlashAttention-2

#### `i4_alloc` ↔ `launch` Boundary Contract Property Test (`glimmer_i4_check`)
- Hardened `i4_alloc` (`out <= 0 || in <= 0` rejection) and `launch`/`launch_g128` (explicit `m.out % (16 * R) == 0` guard against silent row truncation).
- Added a mechanical enumerator in `tests/glimmer_i4_check.cpp` testing all combinations around `16/32/64/128/256/512` (`21 out × 12 in × 4 group` = **96 accepted + 912 rejected shapes**, **768 `i4_gemm` launches** across `n ∈ {1, 8, 9, 16, 17, 32, 33, 64}`): **0 dequant mismatches, 0 determinism mismatches, max `rel L2 = 9.554e-8`** on both A100 and GX10.

#### P0: Tiled Tensor Core Prefill FlashAttention-2 (`include/housho/native/cuda/glimmer_attn.h`, `src/native/cuda/glimmer_gpu.cu`)
- **Kernel architecture:** `k_attn_prefill_fa2<FULL>` (`BM=64, BN=64, HD=128`, 4 warps = 128 threads, 48 KiB XOR-swizzled SMEM `sQ+sK+sV`, `cp.async` overlapping `sV` with `Q@K^T`, `ldmatrix.x4` + `ldmatrix.x4.trans` + `mma.m16n8k16`, register-resident `P` with zero SMEM round-trip, division-free incremental SWA ring-buffer slot update, **0 B register spills** on `sm_80` and `sm_121`). Enabled by default for contiguous prefill runs `len >= 16` (`HOUSHO_GLIMMER_PREFILL_FA2=0` forces scalar fallback).
- **Correctness locked separately for Full-Attention (13L) & SWA-1024 (39L) in `tests/glimmer_attn_check.cpp`:** All **22 boundary cases** (12 FULL + 10 SWA-1024 including `n=1/16/17/63/64/65/129/512`, `ctx=1023→1024`, mid-warp/mid-CTA window transitions, SWA ring-buffer wrap at `1536` and `3072`, non-zero `seq`/`run_start` offsets, and out-of-bounds sentinel checks) pass on **both A100 and GX10**: **0 NaN/Inf, 0 determinism mismatches**, worst `rel L2 = 2.776e-3` (FULL) / `2.899e-3` (SWA) vs scalar FP32-Q reference & CPU FP64 reference.

| Prefill Regime (11-rep Median `[IQR]`) | A100 GPU 7 (idle 0%) 52L Scalar → **FA2** | GX10 / GB10 (idle 0%) 52L Scalar → **FA2** |
|---|---:|---:|
| `prefill_n512_c0` (`ctx 0→512`) | `42.5` → **`4.30 [4.26–4.35] ms` (9.9x)** | `54.6` → **`8.58 [8.49–8.73] ms` (6.4x)** |
| **`prefill_n512_c2560` (`ctx 2560→3072`)** | `321.5` → **`12.45 [12.38–12.46] ms` (25.8x)** | `442.4` → **`19.89 [19.70–19.99] ms` (22.2x)** |
| `prefill_n256_c2560` (`ctx 2560→2816`) | `158.3` → **`9.15 [9.08–9.27] ms` (17.3x)** | `220.2` → **`10.11 [10.08–10.13] ms` (21.8x)** |
| `prefill_n128_c2560` (`ctx 2560→2688`) | `79.5` → **`6.44 [6.40–6.44] ms` (12.3x)** | `110.8` → **`5.61 [5.53–5.62] ms` (19.7x)** |
| `prefill_n64_c2560` (`ctx 2560→2624`) | `40.5` → **`6.34 [6.30–6.35] ms` (6.4x)** | `55.4` → **`3.99 [3.98–3.99] ms` (13.9x)** |

- **Empirically calibrated small-`n` crossover (`n=16..64`, `ctx=0, 64, 128, 192, 256, 384, 512, 2560`, 11-rep median `[IQR]` on idle A100 GPU 7 & idle GX10):**
  - At `ctx=0..64`: scalar beats FA2 for `n=16..32` on A100 (`0.43x–0.91x`) and `n=16` on GX10 (`0.58x–0.89x`); FA2 wins from `n=64` (`1.10x` A100, `1.53x` GX10).
  - At `ctx=128..256`: A100 `n=16` still loses at `ctx=128/192` (`1.45→1.90 ms [0.76x]`, `1.76→2.04 ms [0.86x]`) and ties at `ctx=256` (`2.13→2.18 ms [0.98x]`), whereas `n=32` wins from `ctx=128` (`2.24→1.93 ms [1.16x]` A100; `2.31→1.21 ms [1.92x]` GX10).
  - At `ctx >= 384`: FA2 wins unconditionally at every `n >= 16` (`ctx=384 n=16`: `2.77→2.49 ms [1.11x]` A100; `3.31→1.60 ms [2.07x]` GX10).
  - **Dispatch rule (conservatively tightened from 100-point off-grid sweep `rlen=15..64 × pos=64..448` on idle GX10 & 56%-shared A100):** Under 56%-shared A100 contention, losses appeared at `rlen=32, pos=128` (`0.93x`) and `rlen=16, pos=384` (`0.98x`), while `rlen=32, pos>=192` (`1.36x`) and `rlen=16, pos>=448` (`1.18x`) did not lose under that shared-load condition (shared-load ratios depend on co-resident workload and are not universal thresholds). Tightened to **`rlen >= 64 || (rlen >= 32 && pos >= 192) || (rlen >= 16 && pos >= 448)`** (0 losses across all 100 boundary points on both idle GX10 and 56%-shared A100; **idle-GX10 trade-off**: foregoes `1.06–3.75 ms` of 52L attention savings in the dropped band where idle GX10 already won `1.89x–3.67x`, e.g. `rlen=32 pos=128`: `2.26→1.20 ms`, `rlen=48 pos=128`: `3.38→1.20 ms`, `rlen=63 pos=128`: `4.39→1.20 ms`, `rlen=16 pos=384`: `3.29→1.53 ms`, `rlen=31 pos=384`: `5.41→1.66 ms`).
- **Real `Muse-Glimmer-1.5-30B` INT4 E2E A/B on IDLE A100 GPU 7 (`0% util`, `FA2=0` vs `FA2=1`):**
  - Multi-turn `n=512` prefill: `ctx=0→512` `216.97 → 177.33 ms (2,887.3 tok/s, 1.22x)` through **`ctx=2560→3072` `511.60 ms (1,000.8 tok/s)` → `187.42 ms (2,731.8 tok/s)` (`2.73x` idle E2E)**; total 3,072-token prefill: `2,335.7 ms → 1,100.3 ms` (`2.12x`, `2,792 tok/s`).
  - Logit fidelity across all 6 chunks (`ctx=0→3072`): `max_logit_diff = 0.0379–0.0671`, `rel L2 = 1.46e-3–4.48e-3`, `top5 = 5/5`, `top10 = 10/10` on all 6 chunks; on this single prompt, `256 / 256` greedy tokens matched from `ctx=3072` (see Section 15 for long-form real-text divergence behavior).

![P0 Prefill FlashAttention-2 52-Layer Speedup](fig_p0_fa2_prefill.png)

![Real 30B Idle A100 E2E Multi-Turn Prefill Curve](fig_p0_e2e_prefill_curve.png)

### 11. P1: Tensor Core GQA 16:1 KV-Shared Decode Attention (`HOUSHO_GLIMMER_DECODE_GQA`, default `1`)

- **Kernel design (`k_attn_decode_gqa<FULL>` in `src/native/cuda/glimmer_gpu.cu`):**
  - Exploits Glimmer's exact `NH/NKV = 16` GQA group size matching `mma.m16n8k16`'s `M=16` dimension: 1 CTA (`4 warps = 128 threads`, `36 KiB` XOR-swizzled SMEM, `0 B` register spills, `161 regs/thread`) holds `Q[16][128]` permanently in registers, cooperatively streams `BN=64` KV vectors once via `cp.async` (16× less KV DRAM traffic), computes `Q@K^T` and `P@V` on Tensor Cores (16 keys/warp), reduces the 4 warps in-place reusing `sK`/`sV`, and reuses `k_attn_merge` for deterministic split-K reduction (100% CUDA-graph safe).
- **Correctness locked separately for Full-Attention (13L) & SWA-1024 (39L) in `tests/glimmer_attn_check.cpp`:**
  - All **16 decode boundary cases** (`B=1..64`, `ctx=0..3000`, `ctx=31/32`, exact SWA `1023→1024`, ring-buffer wrap `1535→1536`, heterogeneous per-sequence positions `0..2999` in one batch) pass on **both A100 and GX10**: `0` NaN/Inf, `0` determinism mismatches, worst `rel L2 = 2.759e-3` (FULL) / `2.739e-3` (SWA).

| Decode Regime (11-rep Median `[IQR]`, idle 0% GPUs) | A100 GPU 7 (`sm_80`) 52L Scalar → **P1 GQA** | GX10 / GB10 (`sm_121`) 52L Scalar → **P1 GQA** |
|---|---:|---:|
| `decode_B1_c3000` (`B=1, ctx=3000`) | `1.78` → **`1.13 [1.13–1.14] ms` (1.6x)** | `1.91` → **`0.64 [0.64–0.64] ms` (3.0x)** |
| `decode_B16_c100` (`B=16, ctx=100`) | `1.29` → **`1.06 [1.06–1.08] ms` (1.2x)** | `1.30` → **`0.82 [0.80–0.82] ms` (1.6x)** |
| `decode_B16_c3000` (`B=16, ctx=3000`) | `14.10` → **`1.92 [1.86–1.92] ms` (7.4x)** | `23.01` → **`4.34 [4.30–4.39] ms` (5.3x)** |
| `decode_B32_c100` (`B=32, ctx=100`) | `1.85` → **`1.06 [1.05–1.06] ms` (1.7x)** | `2.02` → **`0.86 [0.82–0.86] ms` (2.4x)** |
| **`decode_B32_c3000` (`B=32, ctx=3000`)** | `23.68` → **`3.05 [3.05–3.10] ms` (7.8x)** | `48.58` → **`14.48 [14.43–14.54] ms` (3.4x)** |
| `decode_B64_c3000` (`B=64, ctx=3000`) | `45.19` → **`6.18 [6.16–6.22] ms` (7.3x)** | `103.96` → **`31.90 [31.82–31.99] ms` (3.3x)** |

- **Real `Muse-Glimmer-1.5-30B` INT4 E2E Single-Step Decode on IDLE A100 GPU 7 (CUDA Graphs, 11-rep median — attribution: P1 alone, FA2 does not run during decode):**
  - **Empirically calibrated short-`ctx`/small-`B` gate (72+ off-grid boundary points `B=1..16 × ctx=32..1024`, 11-rep median `[IQR]`):** Under 56%-shared A100 contention, losses appeared at `B=16, ctx=32` (`0.84x`), `B=4, ctx=256` (`0.95x`), and `B=1, ctx=512/640` (`0.86x/0.92x`), while `B=16, ctx>=100` (`1.18x`), `B=4, ctx>=384` (`1.18x`), and `B=1, ctx>=1024` (`1.11x`) did not lose under that shared-load condition (shared-load ratios depend on co-resident workload and are not universal thresholds). Tightened to **`(n >= 16 && max_pos >= 100) || (n >= 4 && max_pos >= 384) || max_pos >= 1024`** (separate CUDA graph key bit; **idle-GX10 trade-off**: foregoes `0.51–1.30 ms` of 52L attention savings in the dropped band where idle GX10 already won `1.88x–2.32x`, e.g. `B=4 ctx=256`: `1.07→0.56 ms`, `B=12 ctx=256`: `1.89→0.88 ms`, `B=15 ctx=256`: `2.29→0.99 ms`, `B=3 ctx=512`: `1.20→0.64 ms`, `<1.7%` of a ~`76 ms` GX10 decode step).
  - `B=1, ctx=100` (gated to scalar): `15.85 [15.72–15.86] ms` (zero regression); `B=1, ctx=3000`: `17.16 → 16.24 ms` (`1.06x`).
  - `B=16, ctx=100`: `20.29 → 20.16 ms` (`1.01x`); `B=16, ctx=3000`: **`32.73 ms (488.9 tok/s)` → `21.45 ms (746.0 tok/s)` (`1.53x` E2E)**.
  - `B=32, ctx=100`: `27.06 ms (1,182.5 tok/s)` → **`26.36 ms (1,214.1 tok/s)` (`1.03x`)**; **`B=32, ctx=3000`: `48.28 ms (662.8 tok/s)` → `28.70 [28.43–28.71] ms (1,115.0 tok/s)` (`1.68x` E2E)**.

![P1 Decode GQA 16:1 KV-Shared Tensor Core Speedup](fig_p1_decode_gqa.png)

### 12. P2: Prefill-Only Half-Traffic BF16-Intermediate `SwiGLU` / `post_add_norm` + L2-Hot Chunked `wgu` (`HOUSHO_GLIMMER_P2_OPT`, default `1`)

- **Scope:** P2 accelerates **prefill only**. On decode (`B=32 c3000`, Section 13), adding P2 produces `-0.10 ms` on A100 (`27.62 → 27.52 ms`) and `+0.13 ms` on GX10 (`83.32 → 83.45 ms`), both within measurement noise; decode speedup comes from P1 alone.
- **Roofline diagnosis:** On GX10 (273 GB/s LPDDR5X), `k_swiglu` (`21.68 ms`) and `k_post_add_norm` (`19.33 ms`) were already hitting 94–97% of peak LPDDR5X bandwidth, so vectorizing FP32 alone saved `<1 ms` at `n=512` cold L2. Cutting intermediate `gu` (`81.8 MB`) and `tmp` (`13.6 MB`) DRAM bytes in half via `i4_gemm_bf16` / `cublasGemmEx(..., CUDA_R_16BF)` + `k_swiglu_bf16` + `k_post_add_norm_bf16` (while keeping residual stream `x` and MMA accumulation strictly FP32) plus L2-hot 64-token chunking for `wgu+SwiGLU` (keeping `wo`/`wdown` unchunked so their weights stay L2-warm) delivered direct DRAM savings:
  - **GX10 / GB10 (idle, 11-rep median `[IQR]`):**
    - `SwiGLU 52L n=512 (cold L2)`: `23.15 → 15.05 [14.95–15.11] ms` (**1.54x, -8.10 ms**)
    - `104× post_add_norm n=512 (cold L2)`: `23.61 → 20.63 ms` (**1.14x, -2.98 ms**)
    - `52L wgu+SwiGLU`: `n=128` `79.75 → 75.01 ms` (**-4.74 ms**); `n=256` `162.71 → 148.44 ms` (**-14.27 ms**); **`n=512` `313.41 → 294.07 [292.74–294.55] ms` (`-19.34 ms`)**.
  - **A100 GPU 7 (idle, real 30B E2E, short burst):** `prefill n=512 c0` `176.73 [176.56–177.51]` → **`173.12 [172.33–173.18] ms` (`2,957.5 tok/s`, -3.61 ms, non-overlapping IQR)**; `P2_long_1536` (`3×512`) `543.9 → 530.4 ms` (**-13.5 ms**).
- **3-prompt × 256-token permanent regression (`tests/glimmer_e2e_regression.cpp`, P0+P1+P2 combined vs scalar baseline, idle A100 GPU 7 — regression check on 3 fixed prompts, not a general greedy-match guarantee):**
  - `P0_short_128`: `max_diff = 0.0726`, `rel L2 = 5.05e-3`, `Top5 = 5/5`, `Top10 = 10/10`, `256/256` (`first_div = -1`).
  - `P1_med_512`: `max_diff = 0.0508`, `rel L2 = 2.44e-3`, `Top5 = 5/5`, `Top10 = 9/10`, `256/256` (`first_div = -1`).
  - `P2_long_1536 (SWA+ring)`: `max_diff = 0.0550`, `rel L2 = 2.29e-3`, `Top5 = 5/5`, `Top10 = 10/10`, `256/256` (`first_div = -1`).

![P1 Gate Calibration & P2 GX10 Half-Traffic Savings](fig_p2_and_gates.png)

### 13. Full 52-Layer E2E Separated P0 / P1 / P2 Ablation (A100 GPU 7 & GX10, Idle 0%, Short-Burst Reference)

Measured through the exact production `GlimmerGpu::step` engine (`GlimmerGpu::create_synthetic`, short-burst cold-start 7-rep median `[IQR]`, CUDA Graphs enabled for decode, idle 0% GPUs). **Use Section 14's 10-minute thermal steady-state throughput (`A100 3,024 / 1,123 tok/s`, `GX10 826 / 381 tok/s`) as the representative headline numbers.**

| Platform & Config | `prefill n=512 c0` | `3×512 (1,536 tok)` | `prefill n=512 c2560` | `B=1 c100` | `B=16 c3000` | `B=32 c3000` |
|---|---:|---:|---:|---:|---:|---:|
| **A100** Baseline `(0,0,0)` | `199.34 ms` (2,568) | `821.78 ms` | `482.83 [482.79–482.84] ms` (1,060) | `15.86 ms` | `32.59 ms` (491) | `47.50 [47.49–47.51] ms` (674) |
| **A100** `+P0 (1,0,0)` | `161.68 ms` (**-37.7**) | `491.70 ms` (**-330.1**) | `169.87 [169.85–169.89] ms` (**-313.0**) | `15.82 ms` | `32.64 ms` | `47.46 ms` (0) |
| **A100** `+P0+P1 (1,1,0)` | `161.73 ms` | `491.91 ms` | `170.04 ms` | `15.81 ms` | **`20.99 ms` (-11.7)** | **`27.62 [27.62–27.62] ms` (-19.8, 1.72x)** |
| **A100** `+P0+P1+P2 (1,1,1)` | **`157.47 ms` (-4.3, 3,251)** | **`481.19 ms` (-10.7)** | **`166.75 [166.71–166.76] ms` (-3.3, 3,071)** | `15.83 ms` | `20.94 ms` (noise) | `27.52 [27.51–27.52] ms` (-0.10, noise) |
| **GX10** Baseline `(0,0,0)` | `681.95 ms` (751) | `2,372.25 ms` | `1,081.02 [1,078.5–1,081.3] ms` (474) | `59.20 ms` | `88.81 ms` (180) | `119.50 [119.48–119.58] ms` (268) |
| **GX10** `+P0 (1,0,0)` | `632.38 ms` (**-49.6**) | `1,900.54 ms` (**-471.7**) | `641.37 [641.20–642.02] ms` (**-439.7, 1.69x**) | `58.61 ms` | `88.78 ms` | `119.74 ms` (0) |
| **GX10** `+P0+P1 (1,1,0)` | `632.12 ms` | `1,902.74 ms` | `643.73 ms` | `58.61 ms` | **`69.22 ms` (-19.6)** | **`83.32 [83.30–83.39] ms` (-36.4, 1.43x)** |
| **GX10** `+P0+P1+P2 (1,1,1)` | **`605.79 ms` (-26.3, 845)** | **`1,825.84 ms` (-76.9)** | **`617.06 [616.78–617.15] ms` (-26.7, 830)** | `58.70 ms` | `69.25 ms` (noise) | `83.45 [83.35–83.46] ms` (+0.13, noise) |

- **Contribution attribution:** P0 accelerates **prefill** (`-313.0 ms` A100 / `-439.7 ms` GX10 at `c2560`), P1 accelerates **decode** (`-19.8 ms` A100 / `-36.4 ms` GX10 at `B=32 c3000`), and P2 accelerates **prefill only** (`-3.3 ms` A100 / `-26.7 ms` GX10 at `c2560`; decode deltas `-0.10 ms` / `+0.13 ms` are within noise).
- **Mechanical gate regression check:** `glimmer_use_prefill_fa2` and `glimmer_use_decode_gqa` in `glimmer_attn.h` are verified across **104 measured boundary points** (52 P0 + 52 P1, 0 fail on both A100 and GX10) in `glimmer_attn_check`. This is a regression check on those 104 measured points and does not guarantee optimal dispatch for unmeasured shapes or context lengths.

![Full 52-Layer Separated P0/P1/P2 E2E Ablation](fig_e2e_ablation.png)

### 14. 10-Minute (600s) Full-Model Thermal Steady-State Soak (A100 GPU 7 & GX10, Idle Start — Representative Numbers)

Continuous full-model loop (`1× prefill n=512 c2560` + `4× decode B=32 c3000` per cycle, `P0+P1+P2` all enabled), sampling speed + `nvidia-smi` (temp, SM clock, power, util) every 30 s from `T=0` to `T=600 s`. **All `%` values are unified on throughput (`tok/s`) basis** (`-` = slower, `+` = faster):

| Platform (Idle Start) | Cycles (600s) | Temp (`T=0 → Plateau`) | SM Clock (`T=0 → 600s`) | Power | Prefill (`first60 → last60` steady-state) | Decode (`first60 → last60` steady-state) |
|---|---:|---|---|---|---|---|
| **A100 GPU 7** (`sm_80`, Driver `580.178.04`, CUDA `12.9.86`) | 2,107 | `47 °C → 76–78 °C` (plateau `T~210s`) | `1410 → 1380–1410 MHz` | `279–294 W` (pre) / `130–170 W` (dec) | `3,094 →` **`3,024 tok/s`** (`-2.26%`; `165.47 → 169.29 ms`) | `1,141 →` **`1,123 tok/s`** (`-1.61%`; `28.04 → 28.50 ms`) |
| **GX10 / GB10** (`sm_121`, Driver `580.159.03`, CUDA `13.0.88`) | 627 | `49 °C → 68–71 °C` (plateau `T~330s`) | `2574 → 2528–2509 MHz` | `62.4–67.0 W` | `826.7 →` **`825.9 tok/s`** (`-0.10%`; `619.32 → 619.95 ms`) | `380.3 →` **`380.5 tok/s`** (`+0.06%`; `84.15 → 84.10 ms`) |

Both GPUs reached true thermal steady state well before `T=600s` (A100 at ~3.5 min, GX10 at ~5.5 min) with zero thermal throttling; after reaching plateau, A100 held completely flat (`3,024 tok/s` / `169.2–169.3 ms` prefill, `1,123 tok/s` / `28.34–28.43 ms` decode across `T=330..600s`) and GX10 held within `±0.1%` (`826 / 381 tok/s`) across all 10 minutes.

![10-Minute Full-Model Thermal Steady-State Soak](fig_thermal_600s.png)

### 15. Real-Text Long-Form Generation Numerical Check (`1,024` Prompt Tokens → `512` Greedy Tokens — No Greedy-Match Guarantee)

Using a real tokenized technical document (`GETTING_STARTED.md + README.md`, 1,024 tokens, outside the 3 regression prompts) on the real `Muse-Glimmer-1.5-30B` INT4 checkpoint (A100 GPU 7):

| Comparison | `MaxLogitDiff` | `Rel L2` | `Top5` / `Top10` | `512`-Token Greedy Match (`first_div`) |
|---|---:|---:|---:|---:|
| `P0+P1 (P2=0)` vs `Baseline (0,0,0)` | `0.2373` | `3.524e-3` | `4/5` / `10/10` | `218 / 512` (`first_div = 213`) |
| `P0+P1+P2 (1,1,1)` vs `Baseline (0,0,0)` | `0.2765` | `4.039e-3` | `5/5` / `9/10` | `512 / 512` (`first_div = -1`, same tie side by chance) |
| `P0+P1+P2 (1,1,1)` vs `P0+P1 (1,1,0)` (P2 isolated) | `0.3940` | `4.475e-3` | `4/5` / `9/10` | `218 / 512` (`first_div = 213`) |

*Finding:* Neither `P0+P1` nor `P0+P1+P2` guarantees exact greedy-token equivalence on long generations. On real natural text, both BF16-MMA attention (`P0/P1`, `MaxDiff=0.2373`) and BF16-intermediate `P2` (`MaxDiff=0.3940` vs `P0+P1`) stay within BF16 rounding (`RelL2 ~ 3.5–4.5e-3`, `Top10 9–10/10`), yet can flip a close top-1 tie over 512-token greedy rollouts (`P0+P1` flipped at step 213; `P0+P1+P2`'s `512/512` match on this prompt is on the chance side of that tie, not exact equivalence). Runtime switches `HOUSHO_GLIMMER_{PREFILL_FA2,DECODE_GQA,P2_OPT}=0` remain available whenever strict FP32-path reproducibility is required.

### 16. Multi-Prompt P2 BF16 Logit & Top-k Distribution Study (8 Diverse Real Prompts × 512 Greedy Tokens = 4,096 Tokens)

Expanded beyond the single prompt above to **8 diverse real prompts** (`01_en_docs`, `02_cuda_src`, `03_rust_src`, `04_python_src`, `05_md_tables`, `06_json_spec`, `07_ja_tech`, `08_math_reason`; `768–1,152` prompt tokens, with 4 prompts >1,024 tokens exercising SWA-1024 ring wrap) × `512` greedy decode tokens on the real `Muse-Glimmer-1.5-30B` INT4 checkpoint (A100 GPU 6).

**Headline caveat (compounding of stacked BF16 approximations):** Looking at P2 isolated (`3,318 / 4,096` = `81.0%`) understates the cumulative effect; when P2 is stacked on top of P0+P1, **`P0+P1+P2` vs `Baseline` greedy token agreement drops to `2,721 / 4,096` (`66.4%`, `Full512 = 3/8`)** (compared to `3,289 / 4,096` [`80.3%`] for `P0+P1` alone).

| Comparison (8 Prompts × 512 Tok = 4,096 Tok) | `MaxDiff` (med / p90 / max) | `Rel L2` (med / max) | `KL(P\|\|Q)` nats (med / max) | `Top1` / `Top5` / `Top10` (min–med) | `Full512` (`TokMatch`) | `Margin@first_div` (min–max) |
|---|---:|---:|---:|---:|---:|---:|
| **`P0+P1+P2 (1,1,1)` vs `Baseline (0,0,0)` (full stack)** | `0.264` / `0.437` / `0.593` | `3.42e-3` / `5.13e-3` | `8.25e-6` / `1.02e-3` | `8/8` / `5/5` / `9–10/10` | **`3/8` (`2,721/4,096`, `66.4%`)** | `0.0068–0.0605` (med `0.021`) |
| `P0+P1 (1,1,0)` vs `Baseline (0,0,0)` | `0.199` / `0.288` / `0.340` | `3.04e-3` / `5.06e-3` | `7.14e-6` / `2.15e-4` | `8/8` / `5/5` / `9–10/10` | `4/8` (`3,289/4,096`, `80.3%`) | `0.0068–0.0605` (med `0.021`) |
| `P0+P1+P2` vs `P0+P1` (P2 isolated) | `0.247` / `0.402` / `0.603` | `3.16e-3` / `4.95e-3` | `8.93e-6` / `3.16e-4` | `8/8` / `5/5` / `9–10/10` | `5/8` (`3,318/4,096`, `81.0%`) | `0.0068–0.0917` (med `0.064`) |

- **Key statistical finding:** Approximations compound when stacked (`80.3%` → `66.4%` exact greedy token match vs Baseline), even though each layer individually stays at `RelL2 ~ 3.1e-3` and `KL < 9e-6` nats (`Top5 = 5/5` on all 8/8 prompts). Across all 4,096 generated tokens and all 3 comparisons, **no token with top-1/top-2 margin `> 0.092` ever flipped** (vs typical per-step median logit margin `3.58–12.67`, ~100–300× larger); every divergence occurred exclusively at near-50/50 ties (`0.0068–0.0917`).

### 17. Cross-Architecture Applicability vs Speedup of P0 / P1 / P2 (Correctness-First)

Locked a strict FP32-intermediate SwiGLU reference first, then verified P2 (`i4_gemm_bf16 + SwiGLU-BF16`) across **4 non-Glimmer/non-Qwen3.8 architectures × 2 group sizes (`128, 64`) = 8 cases** on both idle GX10 and A100. **Shape applicability (runs correctly) and actual speedup (runs faster) are tracked separately below:**

| Architecture (`H / FF`, `wgu` out×in) | Group | P2 Applicable? (`Rel L2` GX10 / A100, NaN/Det) | P2 Faster on Idle GX10? (`1L n=512 FP32→P2`) | P2 Faster on A100 fused? (`1L n=512`) | P0 (FA2) Applicability | P1 (GQA-16:1) Applicability |
|---|---:|---|---|---|---|---|
| **Gemma2-odd** (`2304 / 9216`, `18432×2304`) | `128 / 64` | **Yes** (`3.35e-3 / 3.38e-3`, `0/0`) | **Yes**: `1.02→0.74 ms` (**+37.5%**) / `1.05→0.79` (**+33.1%**) | No (`-1.6%` / `+1.6%`, compute-bound) | Needs `HD=256` template | Needs `HD=256` + M-pack (`GQA=2:1`) |
| **Mistral-24B** (`5120 / 14336`, `28672×5120`) | `128 / 64` | **Yes** (`3.39e-3 / 3.39e-3`, `0/0`) | **Yes**: `3.27→2.93 ms` (**+11.4%**) / `3.47→3.14` (**+10.6%**) | No (`+0.0%` / `-0.7%`, compute-bound) | **Direct** (`HD=128`, GQA-agnostic) | Needs 4-tok M-pack (`GQA=4:1`) |
| **DeepSeek-V3** (`7168 / 18432`, `36864×7168`) | `128 / 64` | **Yes** (`3.41e-3 / 3.41e-3`, `0/0`) | **Modest**: `5.32→4.95 ms` (**+7.6%**) / `5.52→5.13` (**+7.6%**) | No (`+0.5%` / `-0.2%`, compute-bound) | MLA (non-GQA attention) | MLA (non-GQA attention) |
| **Llama3-70B** (`8192 / 28672`, `57344×8192`) | `128 / 64` | **Yes** (`3.42e-3 / 3.43e-3`, `0/0`) | **No gain at `g=128`** (`9.48→9.48 ms`, **`+0.0%`**) / `+5.5%` (`9.67→9.17`) at `g=64` | `+10.8%` (`g=128`) / `+0.2%` (`g=64`) | **Direct** (`HD=128`, GQA-agnostic) | Needs 2-tok M-pack (`GQA=8:1`) |

- **Takeaway (Applicable ≠ Faster):** P2's BF16-intermediate path is **applicable and numerically sound** across all 8 `(architecture × group)` cases (`0` NaN, `0` determinism diff, `Rel L2 ~ 3.4e-3`), but **only speeds up layers where intermediate activation traffic is a substantial share of DRAM bytes** (idle GX10: Gemma2 `+37.5%`, Mistral `+11.4%`, DeepSeek-V3 `+7.6%`; **no speedup `+0.0%` on weight-dominated `Llama3-70B g=128`** where 235 MB weights dwarf L2, and mostly flat on compute-bound A100 fused `i4_gemm`).
- **Automated doc verification:** `scripts/check_doc_claims.py` mechanically verifies throughput-sign arithmetic, P2 prefill-only attribution, absence of unconditional greedy-match claims, and gate-scope caveats across `README.md` and `docs/gx10-port.md`.

![P2 BF16 Precision Distribution & Cross-Architecture Generality](fig_p2_logit_dist.png)

### 18. Teacher-Forced 4,096-Position Flip Decomposition & 52-Layer Residual Drift

To separate genuine per-step flips from autoregressive downstream cascade in Section 16's `2,721 / 4,096 (66.4%)` full-stack result, we re-ran all 8 diverse real prompts (`4,096` next-token predictions) **teacher-forced** on Baseline's exact token trajectory on the real `Muse-Glimmer-1.5-30B` INT4 checkpoint (A100 GPU 6) and captured all 52 residual layers on `05_md_tables` (`pos=1151`, SWA-1024 active):

| Teacher-Forced Comparison (4,096 Independent Positions) | Total Flips (`/ 4,096`) | Exact Agree | `top1↔top2` Swaps | Position Buckets (`0..127 / 128..255 / 256..383 / 384..511`) | Flip Margin (`med / p90 / max`) | Non-Tie Flips (`m > 0.2` / `> 0.5`) |
|---|---:|---:|---:|---|---|---:|
| `P0+P1 (1,1,0)` vs `Baseline` | **`11 / 4,096` (`0.27%`)** | `99.73%` | `11 / 11` | `1 / 1 / 3 / 6` | `0.0288 / 0.0858 / 0.1106` | **`0 / 0`** |
| **`P0+P1+P2 (1,1,1)` vs `Baseline`** | **`11 / 4,096` (`0.27%`)** | `99.73%` | `10 / 11` | `3 / 0 / 3 / 5` | `0.0288 / 0.0661 / 0.1106` | **`0 / 0`** |
| `P0+P1+P2` vs `P0+P1` (P2 isolated) | **`7 / 4,096` (`0.17%`)** | `99.83%` | `6 / 7` | `2 / 1 / 3 / 1` | `0.0240 / 0.0691 / 0.0917` | **`0 / 0`** |

- **Zero non-tie flips across all 4,096 positions:** Every single flip had `margin <= 0.1106` (vs typical median margin `3.58–12.67`). Autoregressive `P0+P1+P2` dropped to `66.4%` (`2,721/4,096`) solely because one early tie flip on `05_md_tables` (step 19, `margin=0.0293`) cascaded across 483 trailing tokens, even though per-step teacher-forced accuracy (`99.73%`) is identical to `P0+P1`.
- **52-layer residual stream drift (`05_md_tables`, prefill `pos=1151` & actual flipped decode step 19):** Smooth sub-linear (`~√L`) growth with no spike at Full-Attn (`L03, L07, ..., L51`) or SWA-1024 layers (`pos=1151`: `L00 1.43e-3` → `L51 7.78e-3`). Capturing all 52 layers right at **decode step 19** (`L51`: `5.54e-3` `P0+P1` / `5.90e-3` `P0+P1+P2` / `5.93e-3` `P2-only`) confirms:
  - **By layer type (net `ΔRelL2`):** `P0+P1+P2` = `13 FULL` `+1.09e-3` (`+8.39e-5/L`) vs `39 SWA` `+4.81e-3` (`+1.23e-4/L`); `P2-only` = `FULL +1.07e-3` (`+8.19e-5/L`) vs `SWA +4.87e-3` (`+1.25e-4/L`) — proportionate to 3:1 layer count, with zero Full-Attn instability.
  - **By depth band (net `ΔRelL2`):** `P0+P1+P2` = `Early L0–15 +2.92e-3` (**49%**) / `Mid L16–35 +1.45e-3` (25%) / `Late L36–51 +1.53e-3` (26%); diminishing increments prove zero exponential error amplification across 52 blocks.

### 19. A100 Gate Sensitivity Across 4 Co-Resident Contention Profiles & Next-JST-Day (+7.5h) Thermal Repeatability

- **Gate sensitivity (11-rep median `[IQR]` across 4 distinct 100%-contention A100 profiles + idle GPU 4):**
  - Across **all 4 distinct 100%-contention profiles** (`GPU 4 mixed llama+kc+vLLM`, `GPU 5 vLLM`, `GPU 6 housho-site`, `GPU 7 housho+Haru`), `rlen=64, pos=0` (`0.82–0.83x`) and `rlen=64, pos=16` (`0.90–0.91x`) lost identically, `rlen=64, pos=32` tied (`1.01–1.02x`), while `rlen=64, pos>=48` (`1.13–1.14x`), `rlen=96, pos=0` (`1.23–1.26x`), and `rlen=128, pos=0` (`1.68–1.73x`) won cleanly across all 4.
  - **Decision:** Finalized P0 gate to **`rlen >= 96 || (rlen >= 64 && pos >= 48) || (rlen >= 32 && pos >= 192) || (rlen >= 16 && pos >= 448)`** (111 mechanical gate points: 59 P0 + 52 P1, 0 fail on A100; foregone idle A100 gain on `rlen=64 pos=0` is only `0.14 ms`). P1 gate had **0/9 losses across all contention profiles** (`B=1 ctx=1024` rose from `1.09x` idle to `1.19–1.20x` under 100% memory contention).
- **Next-JST-day repeatability (`2026-12-30 04:27–04:37 JST` / `2026-12-29 19:27–19:37 UTC`, +7.5h from Run #1):**
  - **104-pt gate test:** `P0 52/52 PASS, P1 52/52 PASS` (`0 fail`) on both A100 GPU 4 and GX10.
  - **GX10 / GB10 (idle 0%, cold `27 °C` start → `38 °C` at `T=0s`, 624 cycles):** Temperature ramped `38 → 68–70 °C` plateau (`T~390s`), SM clock locked at `2528 MHz` (zero throttling), power `58.3 → 67.0–68.0 W`. Steady-state (`last60`): prefill `827.5 →` **`823.7 tok/s`** (`-0.46%`; within `0.27%` of Run #1 `825.9 tok/s`), decode `378.3 →` **`378.2 tok/s`** (`-0.03%`; within `0.60%` of Run #1 `380.5 tok/s`).
  - **A100 GPU 4 (invalid as idle repeatability due to co-resident load):** Started at `1%` util, but co-resident `llama-server` workloads became active during the 10-min window (`74%` util / `179 W` remained right after soak exit at `T=600s`), yielding shared throughput `1,711.8 → 1,682.1 tok/s (-1.74%)` / `627.7 → 612.4 tok/s (-2.44%)` at `69–70 °C` / `1410 MHz` (zero throttling). Not comparable to idle Run #1 (`3,024 / 1,123 tok/s`).
  - **A100 GPU 5 (`0000:BD:00.0`, Independent Day +43h: `2026-12-31 07:24–07:34 UTC`, 2,014 cycles):**
    - **111-pt gate & 38 correctness cases + 5 SwiGLU bitwise checks:** `P0 59/59 PASS, P1 52/52 PASS (0 fail)`, `0 NaN/Inf`, `0 Det`, worst FULL `rel_L2 = 2.776e-3` / SWA `2.899e-3`.
    - **10-min thermal steady-state soak (`40 °C` cold idle start → `75 °C` flat plateau `T=270..600s`, SM clock `1335–1395 MHz`, `259–339 W`, zero throttling):**
      - *Isolation audit (`other_apps` sampled every 30 s):* `T=0..120s` ran with `other_apps = 0` (`first60 = 3,125.9 tok/s` prefill / `1,140.1 tok/s` decode). Between `T=150..240s`, a brief external benchmark (`muse_gemm_bench`, `618–1,024 MiB`, `other_apps = 1`) transiently overlapped; from **`T=270..600s` (full 5+ min steady-state plateau, 10 consecutive 30 s buckets + `T=END_POST`)**, isolation returned strictly to **`other_apps = 0`** (`0%` external load).
      - **Steady-state throughput (`last60` / `T=330..600s`, `other_apps = 0`):** prefill `3,125.9 →` **`3,071.9 tok/s`** (`-1.73%`; `T=300..600s` flat at `166.65–166.73 ms` = `3,070.8–3,072.4 tok/s`, **`+1.58%` vs Day 1 GPU 7 `3,024 tok/s`**), decode `1,140.1 →` **`1,130.5 tok/s`** (`-0.85%`; `T=330..600s` flat at `28.31–28.32 ms`, **`+0.67%` vs Day 1 GPU 7 `1,123 tok/s`**). Confirms cross-day, cross-GPU-unit (`GPU 7` vs `GPU 5`) thermal steady-state repeatability within `< 1.6%` with zero thermal throttling.
- **P1 `GQA=4:1 / 8:1` M-packing extension design & correctness-first verification plan:** See [p1-gqa-mpack-design.md](p1-gqa-mpack-design.md).

### 20. Exact Reproduction Procedures (Sections 18–19)

1. **111-Point Mechanical P0/P1 Gate Regression & Attention Correctness (`A100` / `GX10`):**
   ```bash
   # On A100 (tsuginosuke):
   cmake --build build-a100 --target glimmer_attn_check -j8
   CUDA_VISIBLE_DEVICES=6 ./build-a100/glimmer_attn_check
   # Expected tail: P0 gate points: 59 checked (0 fail) | P1 gate points: 52 checked (0 fail) -> ok

   # Add --bench to re-run the 52-layer scalar vs FA2/GQA micro-benchmarks (11-rep median [IQR]):
   CUDA_VISIBLE_DEVICES=6 ./build-a100/glimmer_attn_check --bench

   # On GX10 / DGX Spark (sm_121):
   cmake --build build-gx10 --target glimmer_attn_check -j8
   ./build-gx10/glimmer_attn_check
   ```
2. **3-Prompt × 256-Token E2E Regression & FP32 Fallback Switches (`Muse-Glimmer-1.5-30B` INT4):**
   ```bash
   cmake --build build-a100 --target glimmer_e2e_regression -j8
   CUDA_VISIBLE_DEVICES=6 ./build-a100/glimmer_e2e_regression /mnt/raid6/models/muse-glimmer-1.5-30b-i4 --gen 256
   # Strict FP32 fallback verification (switches off P0/P1/P2 individually or together):
   HOUSHO_GLIMMER_PREFILL_FA2=0 HOUSHO_GLIMMER_DECODE_GQA=0 HOUSHO_GLIMMER_P2_OPT=0 \
     ./build-a100/glimmer_engine /mnt/raid6/models/muse-glimmer-1.5-30b-i4
   ```
3. **52-Layer Step-19 Residual Drift Attribution (`05_md_tables`, `FULL` 13L vs `SWA` 39L & Depth Bands):**
   - Run `GlimmerGpu::step` through `Muse-Glimmer-1.5-30B` INT4 on prompt `05_md_tables` (`1,152` prompt tokens, exercising SWA-1024 ring wrap) for `19` teacher-forced decode steps on Baseline's trajectory (`HOUSHO_GLIMMER_{PREFILL_FA2,DECODE_GQA,P2_OPT}=0`), comparing against `P0+P1` `(1,1,0)` and `P0+P1+P2` `(1,1,1)` by copying `x_buf` (`4,096` FP32 elements) after each of the 52 transformer blocks (`FULL` layers `{3,7,11,...,51}`, `SWA` all others) and computing layer-wise `RelL2(x_opt, x_ref)` and band deltas `ΔRelL2` over `Early L0–15`, `Mid L16–35`, and `Late L36–51`.
4. **Automated Documentation Claim Lint:**
   ```bash
   python3 scripts/check_doc_claims.py
   # Expected: [doc-lint] PASS (2 files, 16 throughput pairs, all caveats verified)
   ```

![4,096-Pos Flip Decomposition, Contention Sensitivity & GX10 Repeatability](fig_followup_deepdive.png)
