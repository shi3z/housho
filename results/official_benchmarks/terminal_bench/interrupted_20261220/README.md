# Interrupted on 2026-12-20 10:50 JST: smoke run 2 and baseline attempt 1 (modes B and D)

Stopped by the operator on the user's request. **These trials are neither failures nor completions and are not
counted in any result.** Reason: with 17 sessions on one server 86 % of the evaluated rows were prompt tokens
and each agent generated about 3 tokens per second (`docs/useful-throughput.md`); the two baseline conditions
would have taken days. The structural cause is fixed first.

* Code: commit `10dee52` plus the uncommitted fixed-budget changes of that moment for the server binary; adapter
  and scripts as of `22e02b3`. Configuration: modes B and D, thinking budget 3,000 fixed, 4,000 tokens per turn,
  500 turns, six tasks at once per mode, smoke run 2 with five; one server (48 sequences x 32,768).
* No trial had finished. Harbor recorded all 17 as cancelled (`exception.txt` in each trial directory).
* Kept here: every session as it stood at the stop (`sessions/`, with its command trace; not committed, like all
  traces), the server's counters, telemetry summary. Kept in the job directories: Harbor's files, the server's
  per-session memory, `telemetry.csv`.

Server at the stop: 214,332 generated tokens, 794,078 prompt tokens evaluated, 3708 s busy of 3722 s.

| Session | Job | Seconds | Generated (turns completed) | Commands |
|---|---|---|---|---|
| s1 | smoke run 2 (D) | 3,711 | 29,658 | 278 |
| s2 | smoke run 2 (D) | 3,711 | 32,880 | 36 |
| s3 | smoke run 2 (D) | 3,711 | 33,027 | 19 |
| s4 | smoke run 2 (D) | 3,711 | 31,002 | 69 |
| s5 | smoke run 2 (D) | 3,711 | 31,690 | 46 |
| s6 | baseline B | 1,471 | 4,458 | 19 |
| s7 | baseline B | 1,468 | 4,358 | 17 |
| s8 | baseline B | 1,468 | 3,811 | 17 |
| s9 | baseline B | 1,468 | 4,119 | 64 |
| s10 | baseline B | 1,453 | 4,256 | 14 |
| s11 | baseline B | 1,451 | 3,944 | 8 |
| s12 | baseline D | 1,451 | 1,512 | 46 |
| s13 | baseline D | 1,451 | 4,268 | 22 |
| s14 | baseline D | 1,451 | 3,809 | 54 |
| s15 | baseline D | 1,450 | 3,392 | 239 |
| s16 | baseline D | 1,385 | 2,716 | 15 |
| s17 | baseline D | 1,385 | 4,124 | 8 |
