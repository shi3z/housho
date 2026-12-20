# First run of the 17-agent load test: not a valid measurement (kept)

Stopped after the first setting. The 120 s window (after a 20 s warm-up) lay inside the initial prompt evaluation of
the 17 contexts (72,000 tokens at about 490 tok/s take 147 s): 1.2 turns per agent, 27 prompt tokens per generated
token instead of the roughly 6 of the real load. The load test was changed to start measuring only once every
agent has finished its first turn, with rebuilds spread over time, and to run 300 s.
