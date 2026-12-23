# VCM3 milestone, 2026-12-24: 256 logical agents on 32 physical state buffers

Everything below is **measured** on one A100 80 GB (run of 2026-12-23, 21:15–22:12 JST), source commit `e161613`
(branch `vcm2`), result directory `results/native_cuda/vcm3_engine_run2`. Pure engine-level agent load of
`tests/vcm3_engine_check.cpp` (generation turns with prompts; no real tools, no task solving).

## What is established

| logical agents | agent-turns identical to the reference | reference tok/s (waves of 32, no seat limit) | 32 seats tok/s | kept | state evictions / reloads | prompt tokens evaluated (ref = seats) | max park wait | max first-token wait |
|---|---|---|---|---|---|---|---|---|
| 64 | 256 / 256 | 193.7 | 191.9 | 99.0 % | 223 / 205 | 23,894 | 15.9 s | 22.9 s |
| 128 | 512 / 512 | 180.5 | 172.7 | 95.6 % | 530 / 458 | 47,804 | 50.0 s | 54.2 s |
| 256 | 1,024 / 1,024 | 169.9 | 158.8 | 93.5 % | 1,344 / 1,126 | 95,663 | 123.7 s | 124.6 s |

* Identity = generated tokens and the 8 largest logits of every generated position, compared bitwise.
* The number of prompt tokens evaluated equals the reference in every case: no re-prefill is caused by eviction.
* Errors: 0. Decoding rows per step with 32 seats: 27.5 – 28.6.
* Transfers waited for at their start (`HOUSHO_STATE_XFER_SYNC=1`) or overlapped, lazy or idle eviction: all 384
  token sequences identical in 5 runs, 192.6 – 199.0 tok/s (no measurable difference).
* State and KV page eviction together (64 agents, long prompts): 192 / 192 agent-turns identical, 41.1 vs 41.4 tok/s.
* Temperature: 69–77 °C at 64 agents, 83 °C from 128 on, 1,410 MHz in all runs. Reference and seat runs of one
  agent count ran at the same temperature; the difference between agent counts is confounded with temperature.

## The failure that preceded it, and the fix

Run 1 failed at 64 agents in 1 of 256 agent-turns with "no recurrent state buffer can be freed". Cause:
`Scheduler::defragment()` moves a sequence to another id with `copy_seq` (a fork: both ids share one state buffer)
and the source is removed only after the next pass. In that pass the moved sequence needs a private buffer, all
buffers are in use, and the only eviction candidate is the source, whose eviction frees nothing.
Fix (`HOUSHO_STATE_SHARER_FIX`, default on; 0 = old behaviour): slots outside the step that share the buffer are
evicted first, which drops their reference, so the step keeps the buffer without a copy. No retry, no wait.
Minimal test: `tests/vcm3_share_check.cpp` (2 buffers, 4 slots): old behaviour reproduces the error (exit 3), fixed
behaviour gives bit-identical logits in 8 steps including three slots on one buffer
(`results/native_cuda/vcm3_share_check2`).

## Reproduce

    cmake --build build --target vcm3_engine_check vcm3_share_check
    HOUSHO_STATE_SHARER_FIX=0 build/vcm3_share_check <model.gguf>   # expect REPRODUCED, exit 3
    build/vcm3_share_check <model.gguf>                             # expect PASSED
    scripts/vcm3_engine.sh build <model.gguf> <out dir>             # 64 -> 128 -> 256, stops at the first mismatch

Binaries of this run are kept (untracked) in `build-vcm3-1224/`:

    bd04210d5d6cf0ceaebe43e31a49650efa9ddc10f43c691545d8210359d70a3e  build-vcm3-1224/native_cuda_profile
    79b5be5206a6aba524bbe1e2530ccb6a195b9c206accf0a559ac970e655382ca  build-vcm3-1224/vcm3_engine_check
    56c800079d66030fcbbd57ed781b48bbd40f2405e6d516b6dbd75d58790307a1  build-vcm3-1224/vcm3_share_check

## Not established

* Fairness: the longest wait at 256 agents is 124 s; no bound is guaranteed (110 forced rotations, 18 steps blocked
  on seats).
* Long runs, forks, cancellation, tool waits combined with KV eviction under seats: not tested yet.
* Real agent load (tools, task solving) with seats: not measured.
* The kernel switches of branch `speed` are not in this branch; nothing here is measured with them.
