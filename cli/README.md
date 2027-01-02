# housho-code — a coding agent for the terminal, and a way to take over other agents' sessions

`cli/housho-code` talks to a running `housho-serve` (OpenAI-compatible `/v1/chat/completions`, tool calling, a session id
so the conversation stays on the GPU). Python 3, standard library only.

```
housho-code "fix the failing test"            # interactive
housho-code -p "list the TODOs"               # one answer on stdout (stdin also works); --output-format json
housho-code -c                                # continue the latest session of this directory
housho-code -r                                # pick a session of this directory from a list
housho-code -r <id|prefix|claude:<id>|codex:<id>|antigravity:<id>|path-to-session>
housho-code --list-sessions [--all]
housho-code --dangerously-skip-permissions …  # run every tool without asking
```

Server: `--url` or `$HOUSHO_URL` (default `http://127.0.0.1:8400`). Our own sessions: `~/.housho/sessions/<id>.jsonl` (`$HOUSHO_HOME`).

## Taking over sessions of other agents

| Agent | Where it is read from | Notes |
|---|---|---|
| Claude Code | `~/.claude/projects/<dir>/<uuid>.jsonl` (`$CLAUDE_CONFIG_DIR`) | sub-agent (sidechain) and meta lines, and thinking, are skipped |
| Codex | `~/.codex/sessions/Y/M/D/rollout-*.jsonl` (`$CODEX_HOME`) | developer messages, environment blocks and reasoning are skipped |
| Antigravity | `~/.gemini/antigravity-cli/conversations/*.db` (`$ANTIGRAVITY_HOME`) | SQLite; every step is a protobuf blob that `sessions.py` decodes without a schema (step 14 user, 15 model, 132 tool result) |

`-r <session>` reads the session, turns tool calls and results into text (the model need not know the other agent's tool
names), fits it into `--context-budget` tokens (default 60,000, `$HOUSHO_IMPORT_BUDGET`: the newest turns word for word, the older ones as a digest of
requests, answers, touched files and commands) and continues it under a new id. The original is never changed. It also
starts in the directory where that agent worked. `--dry-run-import` prints what would be carried over.
The server's `--ctx-per-seq` bounds the conversation. Muse Glimmer supports 1,048,576 tokens; see "1M-token contexts" below.
During a run `--ctx-limit` (default 900,000, `$HOUSHO_CTX_LIMIT`) makes the oldest part a digest in the same way; set it to the
server's `--ctx-per-seq` minus ~10,000 (16,384 server: 6,000).

## Choosing a session to take over

`housho-code -r` (no argument) opens an **arrow-key picker** over the sessions of **this directory**, from housho-code, Claude Code,
Codex and Antigravity together, newest first. `↑` `↓` (or `j` `k`) move the highlight, `PgUp` `PgDn` `Home` `End` jump, `Enter` takes the
session over, `Esc` or `q` cancels. `a` switches to **every directory**; `c` `x` `g` `h` show only Claude Code / Codex / Antigravity /
housho-code (press again for all); `/` starts a filter on title, directory or id (type, `Enter`; `Esc` clears). Inside a running
session `/resume` opens the same picker and switches to the chosen one. Without a terminal, or with `HOUSHO_PICK_LINES=1`, the picker
is the typed-number list instead (number, `a`, `c/x/g/h`, `/words`, `n` `p`, `q`). The list reads only the
head of each file (hundreds of sessions in well under a second); the chosen one is read in full and carried over (below), and housho-code
continues in the directory where that agent worked.

The list shows what each session was **for**, not ids: `2時間前  Claude  zelpm  <the first real request, cleaned of pasted-content
tags and markdown>` and, below it, `└ 直近: <the last substantial request>`. A session that continues an earlier one shows its stated
request (`(続き) …`). Titles come from the head of each file and the last request from its tail, so the list stays fast.

## Resuming is instant

Taking a session over (or `/resume`) starts reading it into housho **in the background at once** (`"warm": true`, a prefill-only
request the server keeps as the conversation so far), with the live bar showing the progress; `✓ 会話の読み込み完了` appears when done.
The first question then starts from the cache: measured on a taken-over session of 25.2k tokens, warm-up 27 s while the prompt is
shown, then first output 0.2 s with 25.2k of 25.3k tokens cached (without it: ~25 s of prefill after the question). If the server still
holds the conversation (same session id) it answers `already` at once. `--no-warm` turns it off. With the server's `--session-dir` the conversation is also kept on **disk**: after a server restart the first question reads it back (measured: 12.7k tokens, first token 0.06 s) instead of evaluating it again. Needs a housho-serve with `warm`
(housho >= this commit); an older server just makes the first question pay the prefill.

## Sub-agents (`task`)

The model can start sub-agents: `task(description, prompt)` runs an independent worker with its own conversation (session id
`<parent>-sub<n>`, visible as its own row in the live web UI), the same tools and the same permissions, and returns a short report. It does
not see the parent's conversation, so the prompt must be complete. Several `task` calls in one turn run **in parallel** (at most
`HOUSHO_MAX_SUBAGENTS`, default 4, at a time; the rest wait). A sub-agent cannot start sub-agents or escalate, is limited to 25 turns, and
leaves no session file. The system prompt tells the model to split independent work this way. Tried with the real model: asked to count the
lines of three files, it started three tasks at once (all done in 8 s) and combined the answers. `--no-task` turns it off.

## Live status

While a request runs, a bar on the bottom row of the terminal (`--no-status` hides it) shows, from the server's `/v1/live`:
`▸ プリフィル 12.3k/57.0k tok (21%)  1.5k tok/s  8 s  残り約 30 s`, then `▸ 生成 123 tok  38.0 tok/s`, or `順番待ち` / `メモリ待ち` while
it waits, and `ほか N 本が実行中` for the other contexts on the server. When the turn ends a line gives the time to the first output,
input tokens (and how many came from the cache) and the generation speed.

## Streaming

Replies are streamed (server-sent events of housho-serve): the model's **thinking** appears dimmed with a `∴` as it is written,
the answer follows on stdout, and every tool call is shown (`▶ bash <command>`) with the command's **output line by line while it
runs** (`│ …`, at most 40 lines on screen; the model gets all of it) and a closing line (`└ exit 0`). Thinking, tool calls and output go
to stderr, so `-p` keeps stdout clean. `--hide-thinking` hides the thinking, `--no-stream` waits for whole replies.
`--output-format stream-json` prints one JSON event per line instead (`thinking`, `text`, `tool_use`, `tool_output`, `tool_result`,
`result`) for programs; `--output-format json` prints only the final `{"session_id", "result"}`.

## Escalation to agy

housho-code offers an `escalate` tool: when the model has tried and cannot solve the task, it hands a self-contained task to
Antigravity (`agy --dangerously-skip-permissions --print "<task>"`, in the working directory) and continues from the answer.
It always runs with full permissions (the owner's standing instruction), except in `plan` mode; `--no-escalate` removes the tool.
`$HOUSHO_ESCALATE_CMD` / `$HOUSHO_ESCALATE_TIMEOUT` (default 1,800 s) change the command and the time limit.

## Permissions

Reading (`read`, `glob`, `grep`) never asks. `bash`, `write`, `edit` ask `[y]es / [n]o / [a]lways` on a terminal and are
refused without one, unless:

- `--dangerously-skip-permissions` (= `--permission-mode bypassPermissions`): nothing is asked. Use it in a sandbox.
- `--permission-mode acceptEdits`: `write` and `edit` pass, `bash` asks. `plan`: read-only tools only.
- `--allowedTools 'bash(git status:*),write'`: matching calls pass.

Tests: `python3 -m pytest tests/test_cli_sessions.py` (synthetic sessions of the three agents, hand-over budget, tools,
permissions, resume flow; no server needed).

## 1M-token contexts

The model's own limit is 1,048,576 tokens. Start the server with `--ctx-per-seq 1048576` and these environment variables
(zelpm-home's `scripts/run_llm.sh` does): `HOUSHO_MUSE_KV_GLOBAL_PAGES=17000` (17,000 pages x 64 = 1.09M positions of
global-attention K/V, about 14 GB), `HOUSHO_MUSE_KV_REF_CTX=32768` (size the window pools for many ~32k conversations),
and **no host tier** (`HOUSHO_KV_HOST_GIB` unset: with one the server reports free room as the smaller pool and refuses prompts over ~53k).
Since a72fb2a the sliding-window pool is no longer asked to hold the whole prompt. Measured: a 77k-token prompt, 157 s
prefill (~490 tokens/s: attention grows with the length), the next turn 3 s from the cache, a question about the middle answered correctly.


## Claude Code skills

`housho-code` loads Claude Code's skill library by default: `~/.claude/skills/*/SKILL.md` plus every
`skills/` directory under `~/.claude/plugins/`. The system prompt carries a compact index (name + one-line
description), and the model loads a skill's full instructions with the read-only `skill` tool (allowed even in
plan mode) before starting work that matches it. `--no-skills` disables this, `--skills-dir DIR` (repeatable)
and `HOUSHO_SKILLS_DIRS` add directories; the first directory containing a skill wins.

## Memory and sleep

- **Shared instructions, layered.** `$HOUSHO_HOME/prompt/common.md`, then one file per level of `HOUSHO_ORG` (`dept/section` reads
  `prompt/dept.md` and `prompt/dept/section.md`), go into the system prompt. Agents of the same unit send an identical system
  prompt, so the server can share its prefix. The CLI also sends `cache_marks` (where each layer ends) and the server parks
  one snapshot at each, so agents of different units re-use the layers they have in common. Measured with three layers:
  same section 99% of the prompt re-used, same department 88%, same company 83%, and the replies equalled the cold ones.
  Snapshots take places from `--seqs`; with many units raise `--snapshots` (and `--seqs` by the same amount).
- **Personal part**, after the system prompt: working directory, date, own notes and an index of own memories (per day: how many
  conversations, how big, how much was forgotten). It is rebuilt at the start of a conversation and after sleep.
- **Notes**: the `note` tool, or `/note text`. `HOUSHO_NOTES_DIR` (or a file `$HOUSHO_HOME/notes_dir`) shares them with an outside tool.
  Notes are written by the model and come back in later conversations: text a tool printed could end up in them.
- **Sleep**: old tool output moves to files (reversible, never a digest) when the conversation passes `HOUSHO_SLEEP_AT` tokens
  (100000; 0 turns sleep off), or every `HOUSHO_SLEEP_HOURS` (6) once it passes `HOUSHO_SLEEP_MIN` (30000). `/sleep` does it now,
  `/new` starts a fresh conversation with the notes and the index, `/status` shows the size. Recall accuracy after sleep has only
  been measured on the small synthetic benchmark at the top of the main README, not at these sizes.

## A VM per session

`housho-code --vm` (or `HOUSHO_VM=1`) gives the session a QEMU/KVM machine of its own: tools `vm_run` (asks permission like
`bash`) and `vm` (status, save), and `/vm [status|save|creds]`. It needs docker and `/dev/kvm`, no root and no change to the host.

```sh
docker build -t housho-vm-host cli/vm_host
python3 cli/vm.py prepare noble-server-cloudimg-amd64.img     # once; a verified Ubuntu cloud image
python3 cli/vm_ui.py                                          # the page for people: http://127.0.0.1:8477/
```

- **Save / restore.** Saving writes memory and devices to a file and QEMU exits; restoring continues where it was. Measured
  with a 2 GB machine: about 17 s to create and boot, 2 s to save (450 MB), 2 s to restore. A session saves its VM on exit;
  the UI saves VMs unused for 15 minutes; when running VMs would pass `HOUSHO_VM_MAX_GB` (32) the longest unused are saved.
- **Credentials.** `python3 cli/vm.py cred-add <user> <file> <path-in-home>` puts a copy into that user's vault; `/vm creds` or the
  button in the UI copies the vault into one VM. Only a person does this: the model has no tool for it.
- **Limits.** Anything inside a VM can read what was copied into it, and the network is on, so it can also send it away.
  Saved memory is on disk unencrypted (owner-only files). The VM cannot reach the host's loopback, but it can reach services
  the host offers on its other addresses. Whoever can open the UI's port on this machine can run commands in the VMs. The VM
  protects the host from what runs inside it; it does not protect the vault from agents that run commands on the host.

## Images

The text model reads images through a second, small process that runs the checkpoint's vision encoder:

    CUDA_VISIBLE_DEVICES=N python3 tools/vision_serve.py            # port 8479; without a GPU it runs on the CPU (slow)
    HOUSHO_VISION_URL=http://127.0.0.1:8479 housho-serve ...

* API: a user or tool message may carry `{"type": "image_url", "image_url": {"url": "data:image/png;base64,..."}}`.
  Only data: URIs are taken; the server fetches nothing. Images come after the message's text.
* CLI: name a file as `@screen.png` in what you type, or let the model `read` it. A server without images is told apart
  by `GET /v1/vision`; the model is then told it cannot read them.
* An image's tokens are numbered from its bytes, so the prompt cache never takes one image for another.
* Limits: at most 20 MB a file, scaled down to 2048 tokens (`--max-image-tokens`). Video is not supported.

## A VM with a screen

    python3 vm.py prepare-desktop            # once, after prepare: the base plus a desktop and Google Chrome
    housho-code --vm-desktop ...             # the model gets vm_screen (needs a server that reads images)
    python3 vm_desk.py                       # the screen for a person, port 8478, 127.0.0.1 only
    python3 vm.py url <owner> <name>         # that VM's secret address: http://127.0.0.1:8478<path>

* `vm_screen` returns a screenshot after every action. Looking is allowed without asking; every click and keystroke is asked
  about like a command.
* The web address is the only key: whoever has it can use the screen and whatever is logged in there. `--new` replaces it.
  Putting the page on a network needs its own decision (and TLS: the connection is not encrypted).
* What a page on the screen says can mislead the model into using a logged-in account. Keep approvals on for posting,
  buying and deleting; do not run `--vm-desktop` with `--dangerously-skip-permissions` on a logged-in VM.
* Keys typed in the web page reach the guest as on a US keyboard.
