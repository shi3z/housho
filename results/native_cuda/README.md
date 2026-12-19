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

## All experts of a layer in one launch (`n4_grouped_v1.txt`)

T tokens x 10 experts each, grouped by expert, one launch for all pairs; routing is
uniform random here (the real distribution is still to be measured).

| tokens | pairs | distinct experts | ms per launch | us per pair |
|---|---|---|---|---|
| 1 | 10 | 10 | 0.22 | 21.7 |
| 8 | 80 | 76 | 0.62 | 7.7 |
| 32 | 320 | 246 | 1.56 | 4.9 |
| 64 | 640 | 359 | 2.37 | 3.7 |
| 128 | 1280 | 484 | 3.86 | 3.0 |

Reading of these numbers: the model applies three expert matrices in each of 48 layers.
At 2.4 ms per matrix launch for 64 tokens, the expert products alone would take roughly
0.34 s per decode step, i.e. below 200 tok/s before anything else is computed. `grouped_v1`
is therefore a correct baseline, not a fast kernel; it reads weights at about 160 GB/s,
far below the memory bandwidth of the card. The next version moves the products to Tensor
Cores (decode to float16 tiles in shared memory, `mma.sync`, float32 accumulation).
