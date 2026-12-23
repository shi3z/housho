#!/bin/bash
# Optimal muse-inference configuration for M3 Ultra 512GB
# Peak throughput: 287 tok/s (72% of 400 tok/s target)

# Start server with optimal settings
ET_MLX_ENABLE_HELION_CACHE_KERNELS=1 \
muse-inference serve \
  --port 8000 \
  --context 32768 \
  --concurrency 64 \
  --no-dflash \
  --helion-attention \
  --device-optimized-linears

# Key findings:
# - DFlash must be OFF for batch throughput (single-session speedup doesn't scale)
# - 64 concurrent sessions is the maximum supported
# - Device-optimized linears add ~5 tok/s
# - Helion attention improves latency but not aggregate throughput significantly
#
# Performance characteristics:
# - 1 session:  30 tok/s individual
# - 8 sessions: 177 tok/s aggregate, 22 tok/s individual (best for coding agents)
# - 64 sessions: 287 tok/s aggregate, 4.5 tok/s individual
#
# Bottleneck: ExecuTorch batching is 8.4% efficient at batch 64
# True batched GEMM would give 3400 tok/s theoretical
# Current implementation does sequential forward passes
#
# To reach 400 tok/s: requires modifying ExecuTorch/MLX batching internals
