# Reproducibility check: same task, same options, same seed, four runs

Development check in a throw-away container (not a benchmark). Options: working memory, file pages, thinking
budget 3,000, temperature 0.7, seeds derived from agent number and turn. Runs `a` and `b` one after the other,
`c` and `d` started together and batched together on the GPU.

| Run | Turns | Generated | Commands | Check | Trace hash |
|---|---|---|---|---|---|
| a | 5 | 2,144 | 15 | pass | 05de32281644 |
| b | 13 | 4,382 | 33 | pass | d92352f84b89 |
| c | 10 | 3,150 | 26 | pass | d847e5ef59c4 |
| d | 10 | 3,150 | 26 | pass | d847e5ef59c4 |

* `c` and `d` received identical tool outputs and are identical in all 26 commands (which contain every file the
  model wrote) although they shared GPU batches with each other. Same input and seed gave the same run.
* `a`, `b` and `c` differ from the third command on. Their inputs were not the same: the first tool output, the
  model's own `ls -la /app`, shows the container's directory time (`00:36`, `00:37`, `00:40`). That time belongs
  to the task environment, not to the runtime, and is left as it is: masking tool output would change what a
  task shows the agent.

What the runtime itself put into prompts and has been removed: elapsed seconds in worker results and lock
messages, the process number in branch directories, the word "GPU" in a refusal. Still run-dependent in
multi-agent conditions: memory addresses of concurrently writing agents.
