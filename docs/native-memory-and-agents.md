# Native engine: quantized weights in place, recurrent state, prefill, many agents

Measurements of 2026-12-19 on one A100 80GB PCIe with the from-scratch engine in
`src/native` (no llama.cpp or GGML in the library). This document continues
[native-cuda-engine.md](native-cuda-engine.md); the numbers there describe the first
whole-model version (68.27 GiB, float32 state). Results of the old llama.cpp-based backend
are not mixed in. Targets that are not met are listed as not met.

## Summary

| | first version | now |
|---|---|---|
| engine allocation with one sequence | 68.272 GiB | 60.210 GiB |
| expert matrices | 63.477 GiB | 55.444 GiB (IQ3_S kept at 3.4375 bits/weight) |
| recurrent state per sequence | 112.2 MiB (float32) | 58.6 MiB (float16 matrices, float32 update) |
| prompt evaluation, one sequence | 25.7 tok/s (token by token) | 626 tok/s in runs of 128, 746 tok/s in runs of 1,024 |
| attention layer, 2,300 positions, 1 / 64 tokens | 2.78 / 6.25 ms | 1.15 / 5.70 ms |
| tokenizer, chat template | reference backend's | native |
| agent runtime | old backend only | builds and links on the native engine |

The whole model against the native CPU reference with the new defaults (96 tokens of
code, free running): top-1 equal 96/96, mean KL 1.2e-3, perplexity 2.0607 (CPU) vs 2.0720
(ratio 1.0055). `results/native_cuda/v2/check_code.txt`.

## 1. IQ3_S decoded in the kernel

The first version expanded IQ3_S expert matrices to 4-bit codes (4.3125 bits/weight). The
kernel now reads the fields of the file format directly. A tile is 16 rows x 32 columns:

| field | bytes per tile | read by a lane as |
|---|---|---|
| grid indexes, low 8 bits (2 per lane and row) | 128 | one 32-bit word |
| signs (8 per lane and row) | 64 | one 16-bit word |
| grid indexes, high bit | 16 | one 16-bit word per row pair |
| scale nibbles | 8 | one byte per row pair |

Eight tiles and the 16 float16 scales of the 256-column block make 1,760 bytes: 3.4375
bits per weight, exactly the size in the file; nothing is requantized. In the
`mma.sync m16n8k16` kernel a lane's 8 columns of a row are two grid entries; each is one
64-bit lookup in a shared-memory copy of the 512-entry grid stored as four float16
magnitudes, and the sign bits are XORed into the float16 sign positions in registers.
Operands, their order and the float32 scale are those of the expanded layout.

Measured on layer 0 with 477 real router inputs (`results/native_cuda/moe_block_iq3s_*.txt`):

| | expanded (4.3125 bpw) | decoded in the kernel (3.4375 bpw) |
|---|---|---|
| block outputs, 477 single tokens + one batch of 128 | reference | bitwise equal (6,195,200 bytes compared) |
| expert matrix on the GPU | 431.2 MiB | 343.8 MiB |
| layer weights | 1.287 GiB | 1.116 GiB |
| weight bytes read by up+gate, 64 tokens (283 expert groups) | 477 MiB | 380 MiB |
| up+gate kernels, 1 / 64 / 128 tokens | 101 / 565 / 814 us | 120 / 620 / 837 us |
| whole expert block, 1 / 64 / 128 tokens | 0.229 / 1.046 / 1.548 ms | 0.246 / 1.106 / 1.579 ms |
| upload time of the layer | 3.8 s | 1.4 s |

Decoding costs 3-19% in the two kernels (2-7% of the block) and saves 8.03 GiB over the
model. Reading through `cp.async` into shared memory was tried earlier for the 4-bit
kernel (v3 in `n4_grouped_bench.cu`) and was slower than reading global memory directly,
so the kernel keeps direct reads.

## 2. What the recurrent state is

Per sequence, all layers (`QwenGpu` state buffer):

| part | per layer | layers | float32 | now |
|---|---|---|---|---|
| delta-net matrix, 48 heads x 128 x 128 | 3.00 MiB | 36 | 108.0 MiB | 54.0 MiB (float16) |
| convolution window, 3 x 10,240 | 0.117 MiB | 36 | 4.2 MiB | 4.2 MiB (float32) |
| per-layer-embedding history, 8 x 10,240 | 0.31 MiB | 1 | 0.3 MiB | 0.3 MiB (float32) |
| padding to 256-byte boundaries | | | 0 | < 0.02 MiB |
| total | | | 112.5 MiB | 58.6 MiB |

There are no temporaries, duplicates or per-sequence allocator overhead in it: the first
version allocated 73 arrays for all sequences together, the current one a single arena.
96% of the state is the delta-net matrix, every element of which is rewritten at every
token. Nothing in it can be dropped; only its precision can change.

## 3. Precision of the stored state

`tests/native_cuda_state_study.cpp` runs one text teacher-forced in several slots of one
batch. Slot 0 keeps the state in float32; each other slot rounds its stored matrices,
either after every update or only every 64 steps ("at save": what a sequence would see if
it ran in float32 and were compressed only when suspended). The update itself is always
float32. Batch invariance makes the slots independent, so each differs from slot 0 only
by its rounding. 6,144 tokens each of source code, English (a licence text) and Japanese
prose. A control clears only the last mantissa bit of the float32 state (4,096 tokens).

![State precision](figures/native_state_precision.png)

Over all positions (top-1 agreement with the float32 state / mean KL in nats / perplexity ratio):

| stored state | code (ppl 1.78) | English (ppl 1.004) | Japanese (ppl 14.27) |
|---|---|---|---|
| control: float32, last bit cleared | 98.49% / 5.5e-3 / 0.9984 | 99.98% / 6.4e-4 / 1.0002 | 97.05% / 5.1e-3 / 0.9983 |
| float16, every step | 98.32% / 6.4e-3 / 1.0016 | 99.90% / 2.6e-3 / 1.0016 | 95.98% / 9.8e-3 / 0.9962 |
| bfloat16, every step | 97.79% / 1.3e-2 / 1.0004 | 99.90% / 1.7e-3 / 1.0005 | 94.37% / 2.4e-2 / 1.0253 |
| int8, one scale per 128 values, every step | 95.93% / 3.4e-2 / 0.9989 | 99.87% / 1.9e-3 / 1.0004 | 92.12% / 3.4e-2 / 1.0006 |
| int8, one scale per 16 values, every step | 96.63% / 2.3e-2 / 1.0013 | 99.95% / 1.6e-3 / 0.9999 | 93.33% / 2.5e-2 / 1.0089 |
| float16, at save | 98.57% / 3.9e-3 / 0.9977 | 99.97% / 6.0e-4 / 1.0007 | 96.96% / 5.7e-3 / 0.9989 |
| int8 / 16, at save | 97.93% / 7.6e-3 / 0.9995 | 99.92% / 1.4e-3 / 1.0014 | 95.59% / 1.1e-2 / 0.9948 |

(The control rows are from the 4,096-token runs; the float16 rows of those runs are 98.22%,
99.88% and 96.36%.)

What this shows:

* A one-bit change of the float32 state already moves 1.5-3% of the top-1 tokens on code
  and Japanese. The model amplifies any perturbation (through expert selection, as in
  [precision-sensitivity.md](precision-sensitivity.md)), so agreement with the float32
  run cannot by itself separate a harmless format from a harmful one.
* float16 storage is 1.2 to 4 times the control in KL and within 0.4% in perplexity, in
  both directions. bfloat16 and int8 are further away (Japanese: bfloat16 +2.5%
  perplexity) and are not adopted.
* On code and English the divergence does not grow with position. On Japanese it does:
  float16 goes from 4e-3 (first 256 positions) to 1.2e-2 (positions 4,096-6,144), the
  control from 3e-3 to 6e-3 over 4,096.
* Rounding only at save is closer to float32 than rounding every step, as expected.

### Tasks with known answers

`tests/native_cuda_quality_probe.cpp`: 240 synthetic records per case (badge numbers,
rooms, who reports to whom) in random order, about 3,700 tokens, and one question whose
answer is a number; greedy, reasoning disabled, 24 generated tokens at most. The same
cases with both state formats (`results/native_cuda/quality/`):

| | float32 state | float16 state |
|---|---|---|
| retrieval (badge of a named person), seed 1 / seed 2 | 16/16, 16/16 | 16/16, 16/16 |
| two-hop (badge of the person someone reports to) | 14/16, 13/16 | 14/16, 14/16 |
| three-hop (room of the manager's manager) | 0/16, 1/16 | 0/16, 0/16 |
| total of 96 | 60 | 60 |
| answers with the same text as the float32 run | | 47/48, 45/48 |

Retrieval at 3,700 tokens is at the ceiling and the three-hop question, without
reasoning and within 24 tokens, at the floor for both formats; only the two-hop row can
show a difference, and it shows none beyond one case in either direction.

Decision: float16 matrices with float32 updates stay the default (`HOUSHO_GDN_STATE=f32`
restores float32). Evidence so far: perplexity and KL on three texts against a one-bit
control, the two probes above on two seeds, and the runtime's exactness tests
(section 9). Not yet compared between the formats: code generation and hidden-test pass
rate on the software benchmark, and contexts longer than 6,144 tokens. Until then the
default is provisional.

## 4. Virtual recurrent state and fork

* A sequence's state is one contiguous buffer. A slot's state is in one of `n_state_bufs`
  GPU buffers, in pinned host memory, or does not exist yet.
* `evict` copies a buffer to pinned memory on a transfer stream after an event recorded
  on the compute stream; the buffer may be reused by the compute stream only after the
  copy's event. `prefetch` copies back the same way. Compute and transfers overlap.
* `fork` copies nothing on the GPU: the child gets the parent's page table (K/V and
  indexer pages are shared, copy on write per page) and a reference to the parent's state
  buffer, an immutable snapshot while shared. The first of the two that steps gets a
  private copy before its update.
* `AgentScheduler` (`src/native/cuda/agents.cpp`) holds the agent control blocks
  (READY, RUNNING, WAIT_IO, WAIT_CHILD, SUSPENDED). State changes are calls made by the
  runtime; the model is never used to poll. Waiting states stay on the GPU for
  `evict_after` seconds and leave only while buffers are scarce; an announced wake-up is
  prefetched `prefetch_ahead` seconds before it.

Correctness: the whole-model fork test (fork, nested fork, parent continuing after its
children) gives logits bitwise equal to the unforked run with shared snapshots and
float16 state: 189 vectors, 0 differ (`results/native_cuda/state/fork_test_f16_shared.txt`).

Fork cost, parent with 1,024 positions (`results/native_cuda/state/fork_latency.txt`):

| children | fork calls | first step of the children | second step | copied at the first step | a by-value fork would copy |
|---|---|---|---|---|---|
| 1 | 0.03 ms | 47.3 ms | 47.2 ms | 58.6 MiB | 85.6 MiB |
| 8 | 0.18 ms | 56.0 ms | 55.5 ms | 468.6 MiB | 684.6 MiB |
| 64 | 1.44 ms | 148.1 ms | 143.5 ms | 3,748.5 MiB | 5,476.5 MiB |

A fork call takes 23-32 us. The state copies of 64 children add 4.6 ms to their first
step. (The parent's last page was full in this test, so no page was copied.)

### Many agents

`tests/native_cuda_agent_bench.cpp`: every logical agent has a 32-token prompt, generates
bursts of 32-96 tokens greedily and waits for a simulated tool between bursts
(exponential, mean 8 s; half of the waits announce their duration), until its context
reaches 768 positions; then a new agent takes its place. 128 state buffers on the GPU, up
to 128 tokens per step. Generated tokens/s excludes prompt tokens. 90 s per row; the GPU
reached 83-84 C in every row and the driver's thermal slowdown flag was set in all rows
but the first.

| logical agents | decoding per step | in a tool wait | ready, no turn | generated tok/s | evictions | reloads | step p50 / p95 | engine allocation |
|---|---|---|---|---|---|---|---|---|
| 64 | 26.3 | 37.7 | 0 | 313.0 | 0 | 0 | 78 / 112 ms | 65.0 GiB |
| 96 | 49.9 | 46.1 | 0 | 416.0 | 0 | 0 | 106 / 153 ms | 67.6 GiB |
| 128 | 72.9 | 55.1 | 0 | 475.8 | 0 | 0 | 138 / 191 ms | 70.5 GiB |
| 192 | 117.7 | 51.4 | 22.9 | 507.9 | 656 | 592 | 204 / 233 ms | 71.6 GiB |
| 256 | 125.7 | 52.8 | 77.5 | 493.6 | 816 | 688 | 213 / 243 ms | 73.0 GiB |

Six minutes with 128 logical agents (`results/native_cuda/agents/sustained128.txt`,
`sustained128_gpu.log`): **416.8 generated tokens/s** with 75.7 agents decoding per step
on average, step p50 183 ms, GPU at 84 C with the slowdown flag set in 58 of 84 samples
(power 173-185 W instead of about 300 W). This is the first sustained result above 400
generated tokens/s. Its limits: the agents are synthetic, their contexts stay below 768
positions, and generation is greedy. It is not a measurement of real agent work.

With 192 and 256 logical agents the 128 buffers are oversubscribed. Agents whose state is
on the GPU keep running; an agent that has waited two seconds for a buffer takes the place
of one that waits for a tool, at most two exchanges per step. 256 logical agents run at
the throughput of 128 with 7.4 GiB of pinned host memory for the states that are out.

Two scheduling mistakes were measured on the way and are kept
(`results/native_cuda/agents/bench_roundrobin_v1.txt`, `bench_lru.txt`, `superseded/`):

* Round robin over all ready agents when they outnumber the buffers moved a state in and
  out for every token: 6-7 GiB/s over PCIe each way, 114.6 generated tok/s at 192 agents
  and none at 256.
* Evicting every state that had waited two seconds, whether or not a buffer was needed,
  caused 85 evictions and 41 stalls at 64 agents where none were necessary. Evictions now
  happen only when the next step or a due wake-up needs a buffer.


## 5. Embedding rows

The 26.8 GiB per-layer embedding table stays in host memory (100% in the page cache
during these runs). A token needs 16 rows of it (2- and 3-gram hashes, 8 heads each).

`results/native_cuda/ple/row_reuse.txt`, `emb_compare.txt`:

| | value |
|---|---|
| bytes per token as stored (16 rows x 90 bytes, IQ4_NL) | 1,440 |
| bytes per token decoded to float32 (first version) | 10,240 |
| distinct rows among all references: code / English / Japanese | 31.5% / 72.6% / 74.6% |
| hit rate of a direct-mapped GPU cache of 2^18 rows: code / English / Japanese | 66.1% / 26.3% / 23.3% |
| distinct rows in one step of 64 agents on different texts | 98.8% |

| mode (64 sequences, greedy) | logits | host time per step | upload per step | step |
|---|---|---|---|---|
| 0: decoded on the host, pageable upload | reference | 0.428 ms | 1,280 KiB | 111.2 ms |
| 1: stored rows from pinned memory, decoded on the GPU | bitwise equal | 0.050 ms | 264 KiB | 110.7 ms |
| 2: as 1 + GPU row cache, one upload per distinct row | bitwise equal | 0.135 ms | 234 KiB (38.6% hits) | 110.8 ms |

Embedding transfer was 0.4% of a step and is now 0.05%. The cache saves 11% of an already
small upload and costs more host time than it saves; agents share almost no rows. Mode 1
is the default; the cache stays as an option. This is not a bottleneck.

## 6. Attention at long context

Nsight Systems kernel summary of one attention layer with 2,300 positions of context
(`results/native_cuda/attn/nsys_kernels_*.csv`): the weighted sum of value rows took 55%
of the layer's GPU time (1.07 ms per launch): one block per KV head and token walked all
2,048 attended positions serially and resolved the page of each row in every thread.
The kernel now splits the attended positions into chunks of 256 (one block each),
resolves row addresses once per position, and a second kernel adds the partial sums in
chunk order. Rows are still read directly from the shared pages; there is no gather buffer.

| tokens in the step | 1 | 8 | 32 | 64 | 128 |
|---|---|---|---|---|---|
| layer time, serial sum | 2.78 ms | 2.96 | 4.44 | 6.25 | 11.09 |
| layer time, chunked sum | 1.15 ms | 1.48 | 3.51 | 5.70 | 10.46 |

Against the CPU reference the layer is unchanged (mean error 5.2e-4, attended lists
identical at 247/249 positions beyond the budget), batch invariance 11,500/11,500 and the
fork test 400/400 bitwise. At 64 and more tokens the layer is now limited by the score
and indexer kernels and the expert block, not by this sum.

## 7. Prompt evaluation in runs

`QwenGpu::decode` accepts several consecutive tokens of one sequence in a step, mixed
with single tokens of decoding sequences. Per-token work (mixers, dense products, expert
block, attention queries) is batched over the tokens of the run. The three recurrences
(delta rule, the two causal convolutions) walk the run in order inside one kernel launch,
holding the state column in the thread, with the same per-token arithmetic as single
steps, including the float16 rounding of the stored column after every token. Only tokens
whose output is wanted go through the head and the 248,320-wide output projection.

`results/native_cuda/prefill/prefill_test.txt`, 2,200 tokens of code, one sequence:

| run length | 1 | 7 | 64 | 128 | 256 | 512 | 1,024 |
|---|---|---|---|---|---|---|---|
| tokens/s | 25.7 | 152 | 521 | 626 | 694 | 730 | 746 |

Logits at run ends, for all run lengths and for steps that mix a run of one sequence with
single tokens and runs of others, are bitwise equal to token-by-token evaluation: 391
vectors compared, 0 differ.

Not done: a chunkwise or parallel-scan formulation of the delta rule (the sequential
walk is exact and already leaves the delta rule a minor part of a run), runs of 2,048
tokens (workspace sized for 1,024 in the test), reuse of K/V reads across the queries of
a run.

## 8. Tokenizer and chat template

`src/native/tokenizer.cpp`: byte-level BPE from the vocabulary and merges of the model
file, the split pattern of the model's tokenizer written as a hand-coded matcher with
Unicode tables generated from Unicode 15.0, special tokens, and the chat template of the
model file written directly in C++ (system merging, reasoning effort, tools, tool calls,
tool responses, thinking blocks).

`results/native_cuda/tokenizer/check.txt`:

| text | tokens | differing from the reference tokenizer | decode(encode(x)) == x |
|---|---|---|---|
| source code | 33,483 | 0 | yes |
| English | 7,637 | 0 | yes |
| Japanese (short, in the repository) | 157 | 0 | yes |
| Japanese prose (private text, not in the repository) | 23,641 | 0 | yes |
| stress file: contractions, digits of several scripts, whitespace runs, combining marks, emoji sequences, special-token strings, 3,000 random code points | 19,759 / 19,734 with special tokens parsed | 0 | yes |
| invalid UTF-8 | 14 | 12 | yes |

Invalid UTF-8 is the one intended difference: the reference replaces invalid bytes by
U+FFFD, the native tokenizer keeps the bytes (byte-level BPE can represent them), so its
round trip is exact. The chat template gives prompts identical to Jinja2 rendering the
model's template in 12 of 12 conversations (system/developer merging, thinking on/off,
reasoning efforts, tools, multiple tool calls with non-string arguments, tool responses,
`preserve_thinking`). Not verified: the original tokenizer.json is not available locally,
so whether it applies a Unicode normalization that the model file does not record is unknown.

## 9. Agent runtime on the native engine

`src/inference/engine_native.cpp` implements the `housho::Engine` interface of the
existing runtime on `QwenGpu` and the native tokenizer. Scheduler, agent control,
persistent memory and tools are the same sources as before; the library
`housho_rt_native` and the binaries `bench_swe_native`, `housho-agent-native` and
`test_agent_native` contain no llama.cpp or GGML symbol (`nm`), and link libcudart,
libnvidia-ml (telemetry), libgomp and the C++ runtime. A decode call of the scheduler is
one native step that carries the decoding agents' tokens and prompt runs of others;
greedy choices are made on the GPU and logits are read back only when a job samples or
captures them. `seq_copy` is a native fork (shared pages, shared state snapshot).

Run with the real model (`results/native_cuda/agent_runtime/`):

* `test_correctness_native`: all checks pass. Fork, nested fork, prefix snapshots and 12
  concurrent forks give logits identical to clean runs (0 top-1 mismatches, maximum
  logit difference 0.0000 at every compared position); a fork evaluates no tokens and
  allocates no K/V storage (2,149 tokens held once for 14,341 logical tokens).
* `test_agent_native` (file tools, persistent memory across agents, context compaction,
  six concurrent subagents, lead with forked workers and WAIT_CHILD, token budget,
  cancel): all checks pass in the third run.
  * Runs 1 and 2 failed three to four checks. One worker of three ended with
    `decode failed (-3)`: the scheduler hands a sequence's prompt out in two parts of one
    batch when several prompts share a step, and the adapter required a sequence's tokens
    to be adjacent. The adapter now groups a batch by sequence. This was an adapter bug,
    not a model or state-format effect (the float32-state run failed the same way).
  * The compaction scenario (a fact must survive context compaction through memory) failed
    in run 1 (float16), in the float32 run, and passed in runs 2 and 3 (float16). With
    one sample each this says nothing about the state format; the scenario depends on
    the path the model takes.
* The same test on the old backend passes after the shared-source edits.

Not done: the software-development benchmark on the native engine (running at the time of writing), sampling
on the GPU (sampled jobs read 248,320 logits back per token), a host tier for K/V pages,
graceful degradation when K/V pages run out (a job is ended with "KV cache is full"),
and the Engramer page predictor on native page tables. The old backend therefore remains
in the repository until the benchmark has been repeated.

## 10. Prompt and generation in one step: the runtime scheduler on the native engine

The runtime's scheduler builds every step from all runnable agents: one token for each
agent that generates, and the prompts of the others in runs, up to `prefill_chunk` prompt
tokens per step while anybody generates. On the native engine a step is one
`QwenGpu::decode` call. `bench_scaling_native`, 256 generated tokens per agent; decode
rates count generated tokens only (`results/native_cuda/sched/`).

Agents forked from a shared 1,047-token prefix (evaluated once, 748 tok/s):

| agents | generated tok/s (steady) | end to end | inter-token latency p50 / p95 / max | time to first token p50 | GPU max |
|---|---|---|---|---|---|
| 1 | 25.9 | 25.7 | 38.6 / 38.6 / 39 ms | 0.13 s | 62 C |
| 2 | 50.5 | 49.7 | 39.6 / 39.6 / 86 ms | 0.18 s | 64 C |
| 4 | 94.8 | 92.7 | 42.2 / 42.4 / 165 ms | 0.30 s | 65 C |
| 8 | 162.9 | 158.1 | 49.0 / 50.3 / 198 ms | 0.34 s | 68 C |
| 16 | 252.4 | 240.8 | 64.5 / 66.9 / 360 ms | 0.84 s | 70 C |
| 32 | 337.5 | 317.0 | 95.1 / 98.4 / 363 ms | 1.58 s | 73 C |
| 64 | 454.4 | 418.3 | 140.6 / 146.5 / 374 ms | 3.33 s | 80 C |

No thermal slowdown in these rows; each is a burst of about 40 s, not a sustained result.

Agents that each evaluate their own 2,107-token prompt (nothing shared), by prompt tokens
admitted per step while others generate:

| prefill chunk | agents | prompt tok/s | time to first token p50 | inter-token latency p50 / p99 / max | steps mixing prompt and generation (mean time) |
|---|---|---|---|---|---|
| 128 | 8 | 760 | 22.3 s | 53.5 / 241 / 253 ms | 23 (228 ms) |
| 256 | 8 | 751 | 22.7 s | 53.5 / 392 / 458 ms | 29 (394 ms) |
| 512 | 8 | 772 | 22.2 s | 53.5 / 54 / 856 ms | 15 (721 ms) |
| 1,024 | 8 | 782 | 21.8 s | 53.5 / 54 / 1,647 ms | 8 (1,316 ms) |
| 128 | 32 | 592 | 115.7 s | 118 / 340 / 351 ms | 330 (261 ms) |
| 256 | 32 | 648 | 105.8 s | 119 / 582 / 603 ms | 165 (462 ms) |
| 512 | 32 | 680 | 100.8 s | 120 / 891 / 1,108 ms | 83 (857 ms) |
| 1,024 | 32 | 705 | 97.2 s | 122 / 127 / 2,130 ms | 20 (1,893 ms) |

The rows with 32 agents ran at 85 C with the slowdown flag in 78-86% of the samples.

* Larger chunks evaluate prompts 19% faster at 32 agents (592 -> 705 tok/s) and bring the
  first token 18 s earlier, and they stall the agents that are generating for up to 2.1 s
  per step instead of 0.35 s. The chunk is the knob between the two; 128-256 keeps the
  worst stall under 0.6 s.
* Prompt evaluation is the bottleneck for agents that do not share a prefix: 32 agents
  wait 97-116 s for their first token, because 67,000 prompt tokens pass at 600-780
  tok/s. Sharing the prefix (fork or snapshot) removes that wait (3.3 s for 64 agents
  above). A token costs about 1.3 ms in a large step whether it is a prompt token or a
  generated one; the expert blocks, 10 experts per token and layer, set that cost.

Not measured: GPU idle time between steps (utilisation as reported by NVML was 96-100%),
expert weight reuse between prompt and generation tokens of a step, grouping prompt and
generation tokens by expert beyond what the grouped expert kernel already does within a
step.
