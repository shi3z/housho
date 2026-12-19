# Native CUDA kernels: measurements (A100 80GB, cold GPU, 60-67 C)

Kernel micro-benchmarks of the from-scratch engine. No model throughput is claimed here:
these are single operations on one real tensor (`blk.0.ffn_up_exps.weight`, 512 experts of
640 x 2560, IQ3_S in the file, N4 layout on the GPU).

## One expert matrix, B tokens (`n4_single_matrix.txt`)

`fused_v0` decodes N4 inside the kernel (float32, one block per output row). The cuBLAS
columns use weights decoded beforehand to float32 or float16, which the full model cannot
afford: its 4-bit weights expanded to float16 would not fit in 80 GB. They show what a
well-tuned dense product costs, as a target for fused kernels.

* `fused_v0` is correct (relative error 5e-7 against float64 on the CPU) and 10 to 160
  times slower than cuBLAS: 70 us at B=1, 1.95 ms at B=128, against about 10 us for the
  float16 Tensor Core product at every B up to 128.
* float16 weights and inputs with float32 accumulation differ from float64 by 2-3e-4
  relative on this matrix.

## All experts of a layer in one launch (`n4_grouped_v1_v2.txt`)

T tokens x 10 experts each, grouped by expert, one launch for all pairs; routing is
uniform random here (the real distribution is still to be measured).

* `grouped_v1`: float32, one thread per output row, up to 4 tokens of an expert per block.
* `grouped_v2`: Tensor Cores (`mma.sync` m16n8k16, float32 accumulation), up to 8 tokens of
  an expert per block. The weight operand is the integer table value, which float16 holds
  exactly; the float32 scale of each group of 32 columns multiplies the float32 partial
  sum. Weights are therefore not rounded; the error against float64 (2-3e-4 relative) is
  that of rounding the activations to float16.

| tokens | pairs | distinct experts | v1 float32, ms | v2 Tensor Core, ms | v2 us per pair | v2 max rel. error |
|---|---|---|---|---|---|---|
| 1 | 10 | 10 | 0.22 | 0.07 | 6.87 | 2.49e-04 |
| 2 | 20 | 20 | 0.23 | 0.07 | 3.61 | 2.44e-04 |
| 4 | 40 | 38 | 0.35 | 0.14 | 3.50 | 2.55e-04 |
| 8 | 80 | 76 | 0.62 | 0.27 | 3.39 | 2.31e-04 |
| 16 | 160 | 140 | 0.88 | 0.47 | 2.92 | 2.10e-04 |
| 32 | 320 | 246 | 1.57 | 0.79 | 2.47 | 3.09e-04 |
| 64 | 640 | 359 | 2.37 | 1.12 | 1.74 | 3.05e-04 |
| 128 | 1280 | 484 | 3.86 | 1.51 | 1.18 | 2.36e-04 |

Reading of these numbers: the model applies three expert matrices in each of 48 layers
(this benchmark covers one of the two shapes; the down projection is 2560 x 640). If all
three cost what this one does, `grouped_v2` spends about 0.16 s per decode step on expert
products at 64 tokens and 0.22 s at 128, which by itself caps throughput near 400 and 590
tok/s. That is an extrapolation from one kernel, not a measurement of the model, and it
says the kernel is not yet fast enough for the 800 and 1000 targets: it reads weights at
about 330 GB/s, well below the card's memory bandwidth. Not yet profiled with Nsight.
