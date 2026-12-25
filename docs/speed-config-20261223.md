# Saved configuration: kernel switches of 2026-12-23

The state of the branch `speed` whose switches gave bit-identical logits in all 54 runs of
`results/native_cuda/e2e_switches_run2` (six batch sizes, nine variants each). Tag: `speed-switches-20261223`.

| Item | Value |
|---|---|
| Source | commit `986ee91` (code), `c333f29` (results); this file and the reproduction script are added on top without code changes |
| Binaries, kept in `build-switches-1223/` (not in git; built 2026-12-23 13:50, CUDA release 12.9) | `native_cuda_profile` sha256 `01fb72a35d23fb6e9e7db5047e1f9cb6eff5c600a93e54b9771f38af65c1f4cb`; `housho-serve` sha256 `6279df44a10b6835035428f08d72ed45dcf10038be8fecc576a9840823332e47` |
| Model | Qwen3.8 Flash Next UD-IQ4_XS (unchanged weights) |
| GPU | A100 80GB PCIe, 1,410 MHz in every run, 57-71 °C |

## Switches (all off by default, each separate)

| Environment variable | What it does | Measured alone (step time, pure decode at 8,192 positions) |
|---|---|---|
| `HOUSHO_ROUTER_NT=auto` | MoE router sums fused for steps of up to four tokens | -3.9 % at 1 sequence, -1.4 % at 4, 0 from 8 |
| `HOUSHO_MOE_GROUP_SCAN=1` | expert grouping offsets by a parallel scan | -2.1 % at 1, -0.7 % at 32 |
| `HOUSHO_Q8_NB=auto` | 8-bit dense products without surplus blocks | with the next one: -13.5 % at 1 to 8, -2.4 % at 16, -2.8 % at 32 |
| `HOUSHO_GDN_DIRECT=4` | recurrent state updated in place for steps of four sequences or more | (measured together with the previous one in run 2; alone in `e2e_switches_run1`) |
| `HOUSHO_IDX_BUCKET=64` | indexer grids rounded up to 64 position blocks (so that a captured step stays valid for 64 blocks) | +0.1 % or less: within the run-to-run difference of 0.3 % |

All five together with one step captured as a CUDA graph and launched again (`HOUSHO_STREAM=1`, profiler option
`--graph 1`): 81.578 ms per step at 32 sequences, **392 tok/s**; default engine 94.46 ms, 339 tok/s; switches
without the graph 90.94 ms, 352 tok/s.

**What the 392 tok/s is and is not.** It is the replay of one captured step in the profiler: the same sequences,
the same positions, launched 60 times. The engine has no graph path for real decoding yet, so no generation runs at
this speed. No switch has been measured under agent load.

## Reproduce

```
scripts/repro_decode_switches.sh <model.gguf>            # default, all switches, all + graph replay at 32 sequences
scripts/e2e_switches2.sh <model.gguf> build-switches-1223 <out dir>   # the whole table
```

The reproduction has not been run yet (the GPU is in use by the registered queue); it is queued.
