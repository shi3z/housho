"""Test-time scaling arms on top of housho-serve sessions (design: docs/test-time-scaling.md).

One trial of a task = one budget (wall-clock seconds, optionally generated tokens and GPU seconds) and one of six arms:

    A   one session in the task's environment (what HoushoAgent does without this module), under the same budget
    B   k attempts in parallel, each a session of its own in a sandbox of its own (branch_sandbox.py), then a
        SELECTION that uses nothing but what an agent in the task's environment may see, then the selected
        sandbox is merged into the environment
    C   a solver session in the environment, then a verifier session with a fresh context in a copy of the
        environment that writes and runs its own checks; its concrete failures go to a further solver session;
        bounded rounds
    D   an attempt in a sandbox; when it is stopped (the runtime's own stall verdicts, its share of the time, or it
        ends without finishing), a new attempt starts in a fresh sandbox made from the UNTOUCHED environment, told
        briefly what failed and to take a different approach; the first attempt that finishes is merged
    F   flat sharing: a scout session surveys a copy of the environment once; k attempts (as in B) all start from
        system prompt + request + the scout's report (ONE shared level), each in a sandbox of its own
    H   hierarchical: the scout's report is the root level; `groups` lead sessions each write a plan for one fixed line
        of attack (a second shared level per group); the k attempts are the groups' workers and start from
        root + their group's plan. With `select=verify` and `retry` > 0: independent verification of the candidates
        and one further session that is told the verifier's failures, in a copy of the chosen candidate. With `rebut`:
        between the two a critic session examines the chosen candidate and the verifier's verdict and may overrule it
        in either direction; the retry is told the defects the critic confirmed

The shared levels of F and H are the session option `shared_notes` (user messages between the request and the note;
the snapshot boundary is declared after the last of them). The first session of a level is opened alone and its
siblings when it has evaluated the level, so that they start from its snapshot (a session that starts from the
system prompt's snapshot is not held back by the scheduler's own single flight, which acts on empty contexts only).
A worker of a group starts from the group's snapshot, which was made from the root's, which was made from the
request's: forks of forks, by the engine's existing snapshot reuse. No agent talks to another: what is shared is text
that the runtime carries, and nothing of the official verifier is in it.

Every session of a trial is opened with the same system prompt and the same request; what differs (a line of attack,
the verifier's job, what failed before) is the session option `attempt_note`, a second user message. With
`task_snapshot` the server keeps a snapshot after the request, so that the request is evaluated once per trial and
every further session evaluates only its note (AgentConfig::task_snapshot).

Nothing here runs or reads an official verifier, a hidden test or a solution. A verifier session sees the task
statement, the candidate's changes and the environment, exactly as an agent working on the task would.

The module has no dependency on Harbor: `Tts(...).run()` needs an async `execute(command, timeout_s)` for the
environment and a factory for the sandboxes. tests/tts_test.py drives it with a scripted server."""
import asyncio
import base64
import hashlib
import json
import re
import time

from housho_client import _call, run_session_async

SCHEMA = "housho-tts-1"

BTF_KEYS = ("btf_forks", "btf_branches", "btf_rungs", "btf_eliminated", "btf_hard_stops", "btf_adopt_solved", "btf_adopt_partial", "btf_findings_only", "btf_generated", "btf_plan_tokens",
            "btf_report_tokens", "btf_cap", "btf_inherited", "btf_prompt_evaluated", "btf_skipped_no_budget", "btf_skipped_no_plan", "btf_skipped_no_room", "btf_skipped_live_state",
            "btf_skipped_no_isolation", "btf_s", "branch_state_adopted")

def fork_numbers(res, led):
    """Forks inside one session (adaptive fork / budgeted fork): what the session's result and its ledger record say,
    numbers and outcome kinds only. `wasted_*`: generated tokens and attributed GPU seconds of branches whose state was
    not adopted (their findings may still have been used). The ledger part exists also for a session that was stopped."""
    out = {"af": (res or {}).get("af"), "btf": {k: res.get(k) for k in BTF_KEYS if k in (res or {})}, "ledger": (led or {}).get("thought_fork"), "branches": [], "roles": {}}
    for b in (res or {}).get("btf_branch_log") or []:
        o = str(b.get("outcome", ""))
        out["branches"].append({"fork": b.get("fork"), "branch": b.get("branch"), "generated": b.get("generated"), "prompt_evaluated": b.get("prompt_evaluated"), "inherited": b.get("inherited"),
                                "rungs": b.get("rungs"), "verdict": b.get("verdict"), "status": b.get("status"), "adopted": o.startswith("adopted"), "outcome": o.split(":")[0][:40]})
    if out["branches"]:
        out["wasted_generated"] = sum(int(b["generated"] or 0) for b in out["branches"] if not b["adopted"])
    per = []                                                 # the branches of the ledger, in the order they were made
    for e in (led or {}).get("branches") or []:
        r = out["roles"].setdefault(e.get("role", "?"), {"agents": 0, "generated_tokens": 0, "prompt_rows": 0, "gpu_row_share_s": 0.0})
        r["agents"] += 1
        g = p_ = 0; q = 0.0
        for a in (e.get("scheduler") or {}).values():          # conversation, probe, fork plan
            if not isinstance(a, dict): continue
            g += int(a.get("generated_tokens") or 0); p_ += int(a.get("prefill_tokens") or 0); q += float(a.get("gpu_row_share_s") or 0)
        r["generated_tokens"] += g; r["prompt_rows"] += p_; r["gpu_row_share_s"] = round(r["gpu_row_share_s"] + q, 3)
        if e.get("role") == "branch": per.append(round(q, 3))
    if out["branches"] and len(per) == len(out["branches"]):   # measured per branch: attributed GPU seconds of those not adopted
        for b, q in zip(out["branches"], per): b["gpu_row_share_s"] = q
        out["wasted_gpu_s"] = round(sum(b["gpu_row_share_s"] for b in out["branches"] if not b["adopted"]), 3)
    return out
DEFAULTS = dict(
    arm="A",
    k=4,                    # B: attempts
    wall_s=0.0,             # the trial's wall-clock budget; 0: none (then token_budget or gpu_budget_s must bound it)
    token_budget=0,         # generated tokens of ALL sessions of the trial together; 0: not bounded
    gpu_budget_s=0.0,       # GPU seconds (the ledger's gpu_row_share_s) of all sessions together; 0: not bounded
    seed=0,                 # base of the sessions' random streams; 0: derived from the trial's name by the adapter
    attempt_share=0.70,     # B: attempts end at this share of the wall budget ...
    verify_share=0.22,      # ... selection (verifiers, cross checks, judge) at attempt_share + verify_share; the rest: merge, finalize
    select="verify",        # B: verify | self | judge
    cross=True,             # B, select=verify: every verifier's check suite is also run on the other candidates
    strategies=False,       # B: attempts 2..k are given a different generic line of attack (STRATEGIES); False: seeds only
    rounds=2,               # C: solver rounds after the first (= verification rounds whose failures are acted on)
    verify_reserve=0.15,    # C: share of the wall budget kept for each verification
    switches=2,             # D: restarts at most
    stall_limit=2,          # D: stall verdicts of the runtime at which an attempt is stopped (0: never by this)
    slice=0.5,              # D: an attempt that is not the last may use this share of the time that is left (0: all of it)
    min_attempt_s=120.0,    # D, C: no further attempt or round with less time than this
    net="shared",           # network of the sandboxes: shared (the environment's, as a single agent has it) | none
    finalize=True,          # B, D: after the merge, a short session in the environment when the merged work had processes running
    finalize_tokens=3000,
    verifier_tokens=12000,  # most generated tokens of one verifier or judge session (0: what the trial's budget leaves)
    task_snapshot=True,     # every session declares the snapshot boundary after the request
    patch_chars=12000,      # of a candidate's diff shown to a verifier or judge
    copy_max_mb=2048,       # a candidate with more changed bytes than this is verified in place (no copy)
    cross_timeout_s=300,
    check_dir="/tmp/tts_checks",
    poll_s=10,              # how often budgets and stall verdicts are looked at
    groups=2,               # H: strategy groups; the k attempts are split evenly among them (k must be a multiple)
    scout_share=0.15,       # F, H: the scout ends at this share of the wall budget ...
    plan_share=0.10,        # H: ... the leads at scout_share + plan_share
    scout_tokens=6000,      # F, H: most generated tokens of the scout
    plan_tokens=2500,       # H: most generated tokens of one lead
    report_chars=6000,      # F, H: of a scout's report or a lead's plan carried into a shared level
    retry=0,                # B, F, H with select=verify: further sessions told the verifier's failures, in a copy of the chosen candidate
    retry_share=0.15,       # ... which end at attempt_share + verify_share + retry_share
    rebut=False,            # B, F, H with select=verify: a critic session examines the chosen candidate AND its verifier's verdict before any retry
    rebut_share=0.10,       # ... and ends at attempt_share + verify_share + rebut_share (the retry then at + retry_share)
    lead_reasoning="",      # H: reasoning strength of the lead sessions (low | medium | high | xhigh); empty: the server's default
    level_wait_s=120.0,     # F, H: longest wait for the first session of a level before its siblings are opened anyway
)
# Generic lines of attack (strategies=True). Fixed before any task was run; they name no task, tool or language.
STRATEGIES = [
    "",
    "Work check-first: before you change anything, write a check from the task statement that fails now and will pass when the task is done; run it after every change.",
    "Take the most literal reading of the task statement and build the smallest thing that satisfies every sentence of it; add nothing the statement does not ask for.",
    "Survey first: look at everything the environment already provides (files, data, tools, documentation) before you decide how to do the task; prefer what is already there to writing something new.",
    "Before you start, state two different ways to do this task and what could go wrong with each; choose the one whose result you can check most directly.",
    "Work in small verified steps: after each step, run something that shows the step did what you meant before you go on.",
    "Read the task statement twice and list every output, path, format and constraint it names; check each of them explicitly at the end.",
    "Assume your first idea is wrong: look for the reason it would fail before you build it, then build the version that survives.",
]
NOISE = re.compile(r"^/(tmp|proc|sys|dev|run|var/(cache|log|tmp|lib/(apt|dpkg))|root/\.(cache|npm|cargo/registry)|home/[^/]+/\.cache)(/|$)|(^|/)(__pycache__|\.pytest_cache|node_modules|\.git)(/|$)|\.pyc$")

VERIFY_NOTE = (
    "[Runtime: you are NOT asked to do the task above. Another agent has already worked on it; you did not write that work and you owe it nothing. "
    "Your job is to find out whether the task is really complete. Do not fix, complete or improve anything.\n"
    "You are in a private copy of the environment with that work applied; nothing you do here reaches the original.\n"
    "{evidence}\n"
    "Derive from the task statement alone what must hold. Write your own checks (commands, small scripts, tests) under {check_dir}, run them, and read the "
    "outputs the task names. The other agent's own claims and its own tests are not evidence; a check you did not run is not evidence either.\n"
    "Leave an executable {check_dir}/run.sh that repeats your checks without network access and exits with status 0 only if all of them pass.\n"
    "End your final message with exactly these lines:\n"
    "VERDICT: PASS   or   VERDICT: FAIL\n"
    "FAILURES:\n"
    "- <one line per requirement of the task that is not met: what, and the command or file that shows it>   (write `- none` after PASS)]")
JUDGE_NOTE = (
    "[Runtime: you are NOT asked to do the task above. {n} independent attempts at it are finished; you wrote none of them. "
    "Decide which one most probably completes the task as stated. Judge against the task statement only; length and confidence of a report are not evidence.\n"
    "{evidence}\n"
    "You may inspect the environment you are in (it is the state BEFORE any attempt), but do not do the task.\n"
    "End your final message with exactly this line:\n"
    "CHOICE: <number of the attempt>]")
RETRY_NOTE = (
    "[Runtime: an earlier attempt at this task was stopped without finishing. It worked in a separate copy of the environment; nothing of it is in yours.\n"
    "What it did and where it stopped:\n{summary}\n"
    "Do not repeat that approach. Choose a materially different approach to the task, and say in one sentence what is different before you start.]")
FIX_NOTE = (
    "[Runtime: work on this task has already been done in this environment by an earlier session; its files are in place. "
    "An independent check of that work reported these failures:\n{failures}\n"
    "Examine each of them yourself first (the check may be wrong). Fix what is really wrong, keep what is right, and end when the task is complete.]")
SCOUT_NOTE = (
    "[Runtime: you are the scout of a team that will work on the task above. You are NOT asked to do the task, and you must not change anything outside /tmp. "
    "Several other agents will each start from your report; they cannot ask you anything.\n"
    "Find out what all of them need to know: what the environment already holds (files, data, tools and their versions, documentation), what exactly the task "
    "statement requires (outputs, paths, formats, constraints), and the pitfalls you can see. You have a small budget: use at most about 8 commands, then stop.\n"
    "End with a final message that IS the report: short, facts you observed with the command or file that shows each; mark a guess as a guess.]")
SHARED_NOTE = (
    "[Runtime: a scout looked at this environment before you and reports what follows. It worked in a separate copy: nothing it did is in your environment. "
    "The report is a starting point, not evidence that anything of the task is done.\n{report}]")
PLAN_NOTE = (
    "[Runtime: you lead group {n} of {g} groups that will work on the task above. You are NOT asked to do the task now, and you must not change anything outside /tmp.\n"
    "Your group's line of attack: {strategy}\n"
    "Write the plan your group's workers will follow: the approach in concrete steps, the files and commands involved, how the result is to be checked against "
    "the task statement, and what to do if the first step fails. Do not run any command: what the scout reported above is what you know about the environment. "
    "Write the plan now, in one message.\n"
    "End with a final message that IS the plan of group {n}.]")
GROUP_NOTE = (
    "[Runtime: the plan of your group, written by its lead. Follow it unless what you observe contradicts it; then say so in one sentence and adapt.\n{plan}]")
REBUT_NOTE = (
    "[Runtime: you are NOT asked to do the task above. Another agent worked on it and a checker examined that work; you wrote neither and you owe neither anything. "
    "You are the critic: decide whether the work really completes the task as stated. Do not fix, complete or improve anything.\n"
    "You are in a private copy of the environment with that work applied; nothing you do here reaches the original.\n"
    "{evidence}\n"
    "The checker's verdict: {verdict}\n{failures}\n"
    "Argue against whichever side is wrong. If the checker found failures, test each one yourself: is it a real requirement of the task statement and is it really not met? "
    "If the checker found none, look for what it missed: a requirement of the task statement that the work does not meet. Run what you need; a claim you did not test is not a defect.\n"
    "End your final message with exactly these lines:\n"
    "REBUTTAL: HOLDS   or   REBUTTAL: DEFECTS\n"
    "DEFECTS:\n"
    "- <one line per requirement of the task that is really not met: what, and the command or file that shows it>   (write `- none` after HOLDS)]")
FINAL_NOTE = (
    "[Runtime: the work on this task is already done and its files are in place in this environment. Processes that were running while it was done "
    "are NOT running any more:\n{procs}\n"
    "If the task requires something to be running when it is checked, start it again exactly as the finished work needs it. Change nothing else, "
    "do not redo the work, and end.]")


class Budget:
    """Wall clock, generated tokens and GPU seconds of one trial. Tokens are granted to a session before it starts and
    settled with what it really generated when it ends, so that sessions running at once can never overdraw together."""

    def __init__(self, wall_s=0.0, tokens=0, gpu_s=0.0, clock=time.monotonic):
        self.clock, self.t0 = clock, clock()
        self.wall_s, self.tokens, self.gpu_s = float(wall_s), int(tokens), float(gpu_s)
        self.granted = 0            # tokens out with running sessions
        self.used = 0               # tokens generated by sessions that have ended
        self.gpu_done = 0.0         # GPU seconds of sessions that have ended
        self.gpu_live = {}          # session id -> GPU seconds so far
        self.stops = []             # what a budget stopped: {"what", "role", "n", "t"}

    def elapsed(self):
        return self.clock() - self.t0

    def left_s(self, until_share=1.0):
        return float("inf") if self.wall_s <= 0 else self.wall_s * until_share - self.elapsed()

    def tokens_left(self):
        return None if self.tokens <= 0 else max(0, self.tokens - self.used - self.granted)

    def grant(self, want=0):
        """Tokens a new session may generate: `want` (0: all that is left), never more than is left. None: the trial has
        no token budget and the session is not asked for one. 0: nothing is left, the session must not start."""
        left = self.tokens_left()
        if left is None:
            return int(want) if want else None
        g = min(left, int(want)) if want else left
        self.granted += g
        return g

    def settle(self, granted, used):
        if self.tokens > 0 and granted is not None:
            self.granted -= granted
        self.used += int(used)

    def gpu_used(self):
        return self.gpu_done + sum(self.gpu_live.values())

    def gpu_over(self):
        return self.gpu_s > 0 and self.gpu_used() >= self.gpu_s

    def record(self):
        return {"wall_budget_s": self.wall_s, "wall_used_s": round(self.elapsed(), 3), "token_budget": self.tokens, "tokens_used": self.used,
                "gpu_budget_s": self.gpu_s, "gpu_used_s": round(self.gpu_used(), 6), "stops": self.stops}


def ledger_numbers(led):
    """What one session cost, from the server's ledger record (GET /v1/ledger/<id>). Missing parts count as 0."""
    led = led or {}
    g, p, u, c = (led.get(k) or {} for k in ("generated", "prefill", "gpu", "counters_through"))
    ne = p.get("not_evaluated") or {}
    stalls = 0
    for b in led.get("branches") or []:
        cc = b.get("counters") or {}
        stalls += int(cc.get("stalls", 0) or 0) + int(cc.get("stall_appends", 0) or 0)
    return {"generated_tokens": int(g.get("total", 0) or 0), "prompt_rows": int(p.get("total", 0) or 0), "cached_tokens": int(ne.get("snapshot_cached", 0) or 0),
            "rows": int(u.get("rows", 0) or 0), "gpu_row_share_s": float(u.get("gpu_row_share_s", 0) or 0), "gpu_step_s": float(u.get("gpu_step_s", 0) or 0),
            "turns": int(c.get("turns", 0) or 0), "tool_calls": int(c.get("tool_calls", 0) or 0), "stalls": stalls}


def changes_of(diff, workdir):
    """A candidate's changes as the selection sees them: the entries of the sandbox's diff that are not caches or
    temporary files; inside the working directory first."""
    ch = [c for c in (diff or {}).get("changes", []) if not NOISE.search(c.get("path", ""))]
    wd = workdir.rstrip("/") + "/"
    ch.sort(key=lambda c: (not c["path"].startswith(wd), c["path"]))
    return ch


def patch_of(diff, keep_paths):
    """The unified diff restricted to the kept paths (sbx_core writes one `--- a/<path>` section per text file)."""
    out = []
    for part in re.split(r"(?m)^(?=--- a/)", (diff or {}).get("patch", "")):
        m = re.match(r"--- a/(\S+)", part)
        if m and "/" + m.group(1) in keep_paths:
            out.append(part)
    return "".join(out)


def signature(changes, patch, hashes):
    """Two candidates with the same signature made the same changes (paths, kinds, sizes, text diffs, content hashes)."""
    h = hashlib.sha256()
    h.update(json.dumps([[c["path"], c["change"], c.get("kind"), c.get("bytes")] for c in changes], sort_keys=True).encode())
    h.update(patch.encode("utf-8", "replace"))
    h.update(json.dumps(sorted(hashes.items())).encode())
    return h.hexdigest()[:16]


def evidence_text(changes, patch, report, patch_chars):
    lines = [f"  {c['change']:8s} {c['path']}" + (f"  ({c['bytes']} bytes)" if c.get("bytes") is not None else "") for c in changes[:200]]
    if len(changes) > 200:
        lines.append(f"  ... and {len(changes) - 200} more paths")
    t = "What that work changed (paths):\n" + ("\n".join(lines) if lines else "  nothing outside temporary files")
    if patch:
        cut = patch[:patch_chars]
        t += "\nDiff of the text files" + (f" (first {patch_chars} characters of {len(patch)})" if len(patch) > patch_chars else "") + ":\n" + cut
    if report:
        t += "\nIts own closing report (a claim, not evidence):\n" + report[:2000]
    return t


def parse_verdict(text):
    """(PASS | FAIL | unknown, failure lines). Only the LAST verdict line counts; anything else is unknown."""
    m = list(re.finditer(r"(?mi)^\s*VERDICT:\s*(PASS|FAIL)\b[^\n]*$", text or ""))
    if not m:
        return "unknown", []
    v = m[-1].group(1).upper()
    fails = []
    f = re.search(r"(?mis)^\s*FAILURES:\s*\n(.*)\Z", text[m[-1].end():])
    if f:
        for ln in f.group(1).splitlines():
            ln = ln.strip()
            if ln.startswith("-") and ln.lstrip("- ").strip().lower() not in ("none", "none.", ""):
                fails.append(ln.lstrip("- ").strip()[:400])
    if v == "PASS" and fails:
        return "unknown", fails            # says PASS and lists failures: not a readable verdict
    return v, fails[:20]


def parse_rebuttal(text):
    """(HOLDS | DEFECTS | unknown, defect lines). Only the LAST line counts; DEFECTS without a defect line, or HOLDS
    with listed defects, is unknown."""
    m = list(re.finditer(r"(?mi)^\s*REBUTTAL:\s*(HOLDS|DEFECTS)\b[^\n]*$", text or ""))
    if not m:
        return "unknown", []
    v = m[-1].group(1).upper()
    out = []
    f = re.search(r"(?mis)^\s*DEFECTS:\s*\n(.*)\Z", text[m[-1].end():])
    if f:
        for ln in f.group(1).splitlines():
            ln = ln.strip()
            if ln.startswith("-") and ln.lstrip("- ").strip().lower() not in ("none", "none.", ""):
                out.append(ln.lstrip("- ").strip()[:400])
    if (v == "HOLDS") == bool(out):
        return "unknown", out[:20]
    return v, out[:20]


def parse_choice(text, n):
    m = list(re.finditer(r"(?mi)^\s*CHOICE:\s*#?(\d+)\s*$", text or ""))
    if not m:
        return None
    c = int(m[-1].group(1))
    return c if 1 <= c <= n else None


def rank(cands, use_verdicts=True):
    """Order of the candidates, best first. Deterministic; every component is recorded with the candidate.
      1. verdict of its verifier: PASS 2, unknown / inconsistent 1, FAIL 0            (select=verify only)
      2. cross checks: suites of OTHER candidates' verifiers that pass on it minus those that fail  (cross only)
      3. the attempt ended by itself (status done)
      4. number of attempts that made exactly the same changes (agreement)
      5. fewer generated tokens; 6. lower attempt number"""
    def key(c):
        v = {"PASS": 2, "FAIL": 0}.get(c.get("verdict"), 1) if use_verdicts else 0
        return (-v, -(c.get("cross_pass", 0) - c.get("cross_fail", 0)) if use_verdicts else 0, -int(c["status"] == "done"), -c["agreement"], c["generated_tokens"], c["n"])
    order = sorted(cands, key=key)
    for c in order:
        c["rank_key"] = list(key(c))
    return order


def failure_summary(status, result, trace, changes, max_chars=1500):
    """What a stopped attempt did, without generating anything: how it ended, its first commands (the approach), its
    last failing commands and the errors the runtime recorded."""
    out = [f"- it ended with status `{status}` after {result.get('turns', 0)} turns and {result.get('tool_calls', 0)} tool calls"]
    cmds = [t for t in trace or [] if t.get("command") and not t.get("op")]
    if cmds:
        out.append("- how it began: " + "; ".join(str(t["command"]).strip().splitlines()[0][:90] for t in cmds[:4]))
    bad = [t for t in cmds if t.get("exit_code", 0) not in (0, None)][-4:]
    for t in bad:
        head = (str(t.get("output_head", "")).strip().splitlines() or [""])[-1][:160]
        out.append(f"- failed (exit {t['exit_code']}): {str(t['command']).strip().splitlines()[0][:100]} -> {head}")
    for e in (result.get("errors") or [])[-4:]:
        out.append("- error met: " + str(e)[:160])
    if changes:
        out.append("- files it had changed: " + ", ".join(c["path"] for c in changes[:8]))
    if result.get("final_text"):
        out.append("- its last words: " + str(result["final_text"]).strip()[:300])
    return "\n".join(out)[:max_chars]


def trace_digest(trace, max_chars=3000):
    """What a scout that did not end with a report had seen, without generating anything: its commands and the head
    of their outputs."""
    out = []
    for t in trace or []:
        if not t.get("command") or t.get("op"):
            continue
        head = " | ".join(ln.strip() for ln in str(t.get("output_head", "")).strip().splitlines()[:6])[:300]
        out.append(f"$ {str(t['command']).strip().splitlines()[0][:160]}  (exit {t.get('exit_code')})\n  {head}")
    return ("(the scout was stopped before it wrote a report; these are its commands and the head of their outputs)\n" + "\n".join(out))[:max_chars] if out else ""


class Tts:
    def __init__(self, server, instruction, execute, workdir, options, cfg, make_sandboxes=None, clock=time.monotonic, log=None, sandbox_op=None):
        """execute: `async def (command, timeout_s) -> (exit_code, output)` in the task's environment.
        options: the session options of the condition (HoushoAgent's), used unchanged for every session.
        make_sandboxes: `async def () -> sandboxes` (branch_sandbox.Sandboxes or the same interface); None or an
        exception: no sandboxes, arms B and D fall back to one attempt in the environment, C to no verification."""
        self.server, self.instruction, self.execute, self.workdir = server, instruction, execute, workdir
        self.options = {k: v for k, v in options.items() if k not in ("token_budget", "time_budget_s", "seed", "attempt_note", "task_snapshot", "shared_notes", "workspace", "instruction")}
        unknown = set(cfg) - set(DEFAULTS)
        if unknown:
            raise ValueError(f"unknown tts option(s) {sorted(unknown)}; known: {sorted(DEFAULTS)}")
        self.cfg = dict(DEFAULTS, **cfg)
        c = self.cfg
        if c["arm"] not in ("A", "B", "C", "D", "F", "H"):
            raise ValueError("tts arm must be A, B, C, D, F or H")
        if c["wall_s"] <= 0 and c["token_budget"] <= 0 and c["gpu_budget_s"] <= 0:
            raise ValueError("a tts trial needs a budget: wall_s, token_budget or gpu_budget_s")
        if not 0 < c["attempt_share"] < 1 or c["attempt_share"] + c["verify_share"] >= 1:
            raise ValueError("attempt_share + verify_share must leave room for the merge")
        if c["arm"] in ("B", "F", "H") and not 1 <= int(c["k"]) <= 16:
            raise ValueError("k must be 1..16")
        if c["arm"] == "H" and (int(c["groups"]) < 1 or int(c["k"]) % int(c["groups"])):
            raise ValueError("H: k must be a multiple of groups")
        if c["arm"] in ("F", "H") and not 0 < c["scout_share"] + (c["plan_share"] if c["arm"] == "H" else 0) < c["attempt_share"]:
            raise ValueError("scout_share (+ plan_share) must be below attempt_share")
        if int(c["retry"]) and c["attempt_share"] + c["verify_share"] + (c["rebut_share"] if c["rebut"] else 0) + c["retry_share"] >= 1:
            raise ValueError("attempt_share + verify_share + retry_share must leave room for the merge")
        self.budget = Budget(c["wall_s"], c["token_budget"], c["gpu_budget_s"], clock)
        self.make_sandboxes, self.sb = make_sandboxes, None
        # sandbox_op: the harness's relay for forks INSIDE a session (session option branch_isolation: adaptive fork,
        # budgeted fork). Given only to a session that runs in the environment itself; the arms' own sandboxes are apart.
        self.sandbox_op = sandbox_op
        self.sessions, self.traces, self.ops, self.selection = [], [], [], None
        self.fallback, self.next_box, self.live = None, 1, set()
        self.log = log or (lambda *a: None)
        self.counts = {"attempts": 0, "verification_rounds": 0, "switches": 0, "retries": 0, "rebuttals": 0}
        self.tree = None

    # ---- sandboxes -------------------------------------------------------------------------------------------------

    async def _sb(self, op, *a, **k):
        t0 = time.time()
        try:
            r = await asyncio.to_thread(getattr(self.sb, op), *a, **k)
            self.ops.append({"op": op, "args": [x for x in a if isinstance(x, (int, str))][:2], "ok": True, "s": round(time.time() - t0, 2)})
            return r
        except Exception as e:
            self.ops.append({"op": op, "args": [x for x in a if isinstance(x, (int, str))][:2], "ok": False, "s": round(time.time() - t0, 2), "error": str(e)[:300]})
            raise

    async def _open_sandboxes(self):
        """True when sandboxes can be used for this trial. Otherwise self.fallback says why."""
        if self.make_sandboxes is None:
            self.fallback = "no_isolation: the harness has no sandboxes"
            return False
        try:
            self.sb = await self.make_sandboxes()
            live = await self._sb("live_state")
        except Exception as e:
            self.fallback = f"no_isolation: {str(e)[:200]}"
            return False
        if live:
            # the existing rule of branch sandboxes: running state cannot be copied, so nothing is run in parallel copies
            self.fallback = "live_state: " + ", ".join(str(p.get("comm") or p.get("cmdline", "?"))[:30] for p in live[:5])
            return False
        return True

    async def _new_box(self, base=None):
        k = self.next_box
        self.next_box += 1
        await (self._sb("create", k, base) if base is not None else self._sb("create", k))
        return k

    def _exec_in(self, box):
        if box is None:
            return self.execute

        async def run(command, timeout_s):
            return await asyncio.to_thread(self.sb.exec, box, command, self.workdir, int(timeout_s))
        return run

    # ---- one session -----------------------------------------------------------------------------------------------

    async def _session(self, role, n, box, note="", seed=0, until_share=1.0, deadline_s=None, want_tokens=0, stall_limit=0, extra=None, shared=None, started=None):
        """Runs one session to its end, to its deadline or to the end of a budget. Returns its record (also appended
        to self.sessions) with `result` and `trace`. A session that may not start (no tokens, no time) has status
        `not_started`. shared: the shared levels (session option shared_notes). started: an asyncio.Event that is set
        when the session has generated its first token (its prompt, shared levels included, is evaluated and the
        snapshot after them parked) or cannot or does not get that far."""
        b, c = self.budget, self.cfg
        shared = [x for x in (shared or []) if x]
        go = started.set if started is not None else (lambda: None)
        rec = {"role": role, "n": n, "sandbox": box, "seed": seed, "note_chars": len(note), "shared_levels": len(shared), "shared_chars": sum(len(x) for x in shared), "sid": None, "status": "not_started", "stopped_by": None,
               "granted_tokens": None, "t_start_s": round(b.elapsed(), 3), "wall_s": 0.0, "generated_tokens": 0, "prompt_rows": 0, "cached_tokens": 0, "rows": 0,
               "gpu_row_share_s": 0.0, "gpu_step_s": 0.0, "turns": 0, "tool_calls": 0, "stalls": 0}
        self.sessions.append(rec)
        rec["result"], rec["trace"] = {}, []
        left = b.left_s(until_share)
        if deadline_s is not None:
            left = min(left, deadline_s)
        if left <= 1 or b.gpu_over():
            rec["stopped_by"] = "gpu_budget" if b.gpu_over() else "wall"
            b.stops.append({"what": rec["stopped_by"] + " (not started)", "role": role, "n": n, "t": round(b.elapsed(), 3)})
            go()
            return rec
        grant = b.grant(want_tokens)
        if grant == 0:
            rec["stopped_by"] = "token_budget"
            b.stops.append({"what": "token_budget (not started)", "role": role, "n": n, "t": round(b.elapsed(), 3)})
            go()
            return rec
        rec["granted_tokens"] = grant
        opts = dict(self.options)
        if seed:
            opts["seed"] = int(seed)
        if note:
            opts["attempt_note"] = note
        if shared:
            opts["shared_notes"] = shared
        if c["task_snapshot"]:
            opts["task_snapshot"] = True
        if grant is not None:
            opts["token_budget"] = int(grant)
        if left != float("inf"):
            opts["time_budget_s"] = round(left, 1)
        opts.update(extra or {})
        opts["tts_role"] = f"{role}{n}"            # a label in the ledger's options; no option of the agent reads it
        sid_box = {}

        async def watch(sid):
            try:
                num = ledger_numbers(await asyncio.to_thread(_call, self.server, "GET", f"/v1/ledger/{sid}"))
            except Exception:
                return None                        # no record yet
            b.gpu_live[sid] = num["gpu_row_share_s"]
            if num["generated_tokens"] > 0:
                go()
            if b.gpu_over():
                return "gpu_budget"
            if stall_limit and num["stalls"] >= stall_limit:
                return "stalled"
            return None

        t0 = b.clock()
        self.live.add(role + str(n))
        try:
            res, trace = await run_session_async(self.server, self.instruction, self._exec_in(box), deadline_s=None if left == float("inf") else left,
                                                 on_open=lambda sid: sid_box.setdefault("sid", sid), watch=watch, poll_wait=2 if started is not None else int(c["poll_s"]),
                                                 sandbox_op=self.sandbox_op if (not box and opts.get("branch_isolation")) else None, workspace=self.workdir, **opts)
        except asyncio.CancelledError:
            raise
        except Exception as e:
            res, trace = {"status": f"error: {str(e)[:200]}"}, []
        finally:
            self.live.discard(role + str(n))
            go()
        sid = sid_box.get("sid")
        num, led = {}, {}
        if sid:
            try:
                led = await asyncio.to_thread(_call, self.server, "GET", f"/v1/ledger/{sid}")
                num = ledger_numbers(led)
            except Exception:
                num = {}
        if not num:                                # a server without a ledger record: the session's own result
            num = {"generated_tokens": int(res.get("generated_tokens", 0) or 0), "prompt_rows": int(res.get("lead_prompt_tokens", 0) or 0),
                   "cached_tokens": int(res.get("lead_cached_tokens", 0) or 0), "rows": 0, "gpu_row_share_s": 0.0, "gpu_step_s": 0.0,
                   "turns": int(res.get("turns", 0) or 0), "tool_calls": int(res.get("tool_calls", 0) or 0), "stalls": int(res.get("stalls", 0) or 0)}
        rec.update(num)
        if opts.get("btf") or opts.get("adaptive_fork"):       # forks inside the session: counts and costs, no text
            rec["fork"] = fork_numbers(res, led)
        rec.update(sid=sid, status=res.get("status") or "unknown", wall_s=round(b.clock() - t0, 3), result=res, trace=trace)
        if rec["status"] in ("timeout", "gpu_budget", "stalled", "budget"):
            # the server's own stop ("budget") is the token grant when that was reached, otherwise the time it was given
            by_tokens = rec["status"] == "budget" and grant is not None and num["generated_tokens"] >= grant
            rec["stopped_by"] = "token_budget" if by_tokens else {"timeout": "wall", "budget": "wall"}.get(rec["status"], rec["status"])
            b.stops.append({"what": rec["stopped_by"], "role": role, "n": n, "t": round(b.elapsed(), 3)})
        b.gpu_live.pop(sid, None)
        b.gpu_done += num["gpu_row_share_s"]
        b.settle(grant, num["generated_tokens"])
        for t in trace:
            self.traces.append(dict(t, tts=f"{role}{n}"))
        self.log(f"tts {role}{n}: {rec['status']}, {rec['generated_tokens']} generated, {rec['wall_s']:.0f} s")
        return rec

    # ---- candidates ------------------------------------------------------------------------------------------------

    async def _candidate(self, rec):
        """What an attempt left in its sandbox, as the selection sees it."""
        box = rec["sandbox"]
        try:
            diff = await self._sb("diff", box)
        except Exception:
            diff = {"changes": [], "patch": ""}
        ch = changes_of(diff, self.workdir)
        keep = {c["path"] for c in ch}
        patch = patch_of(diff, keep)
        files = [c["path"] for c in ch if c.get("kind") == "file" and c["change"] != "deleted" and not c.get("in_patch")][:200]
        hashes = {}
        if files:
            try:
                code, out = await asyncio.to_thread(self.sb.exec, box, "sha256sum -- " + " ".join("'" + f.replace("'", "'\\''") + "'" for f in files) + " 2>/dev/null", "/", 120)
                for ln in out.splitlines():
                    p = ln.split(None, 1)
                    if len(p) == 2 and len(p[0]) == 64:
                        hashes[p[1].strip().lstrip("*")] = p[0]
            except Exception:
                pass
        return {"n": rec["n"], "sandbox": box, "status": rec["status"], "generated_tokens": rec["generated_tokens"], "changes": ch, "patch": patch,
                "n_changes": len(ch), "changed_bytes": sum(int(c.get("bytes") or 0) for c in ch), "signature": signature(ch, patch, hashes),
                "report": str(rec["result"].get("final_text") or ""), "agreement": 1}

    async def _verify(self, n, base_box, evidence, until_share, in_place=False):
        """A verifier session with a fresh context in a copy of sandbox `base_box` (None: a copy of the environment);
        in_place: in `base_box` itself (a candidate too large to copy; the verifier could then damage it).
        Returns (record, verdict, failures, the sandbox the verifier worked in or None)."""
        c = self.cfg
        try:
            box = base_box if in_place else await self._new_box(base_box)
        except Exception as e:
            self.log(f"tts verifier {n}: no copy ({e})")
            return None, "unknown", [], None
        note = VERIFY_NOTE.format(evidence=evidence, check_dir=c["check_dir"])
        rec = await self._session("verifier", n, box, note=note, seed=self.seed + 500_009 * n, until_share=until_share, want_tokens=c["verifier_tokens"])
        self.counts["verification_rounds"] += rec["status"] != "not_started"
        verdict, fails = parse_verdict(str(rec["result"].get("final_text") or "")) if rec["status"] == "done" else ("unknown", [])
        return rec, verdict, fails, box

    async def _run_suite(self, from_box, on_box):
        """Runs the check suite a verifier left in `from_box` on a fresh copy of candidate sandbox `on_box`.
        Exit status of run.sh, or None when the suite could not be carried over or there was no time."""
        c, d = self.cfg, self.cfg["check_dir"]
        left = self.budget.left_s(c["attempt_share"] + c["verify_share"])
        if left < 5:
            return None
        try:
            code, blob = await asyncio.to_thread(self.sb.exec, from_box, f"test -f {d}/run.sh && tar -C {d} -czf - . | base64 -w0", "/", 60)
            if code != 0 or not blob.strip() or len(blob) > 3_000_000:
                return None
            base64.b64decode(blob.strip(), validate=True)
            box = await self._new_box(on_box)
        except Exception:
            return None
        try:
            put = f"mkdir -p {d} && base64 -d > /tmp/.tts_suite.b64.tgz <<'TTS_EOF'\n{blob.strip()}\nTTS_EOF\ntar -C {d} -xzf /tmp/.tts_suite.b64.tgz"
            code, _ = await asyncio.to_thread(self.sb.exec, box, put, "/", 60)
            if code != 0:
                return None
            t = int(max(5, min(c["cross_timeout_s"], left)))
            code, _ = await asyncio.to_thread(self.sb.exec, box, f"bash {d}/run.sh", self.workdir, t)
            return code
        except Exception:
            return None
        finally:
            try:
                await self._sb("drop", box)
            except Exception:
                pass

    async def _select(self, attempts):
        """Arm B's selection. Returns the chosen candidate (or None: nothing to merge) and records every step."""
        c = self.cfg
        sel = {"method": c["select"], "candidates": [], "chosen": None, "reason": "", "matrix": None, "judge": None}
        self.selection = sel
        cands = [await self._candidate(r) for r in attempts if r["status"] != "not_started"]
        for x in cands:
            x["agreement"] = sum(1 for y in cands if y["signature"] == x["signature"])
        pool = [x for x in cands if x["n_changes"] > 0]
        sel["candidates"] = cands
        if not pool:
            sel["reason"] = "no attempt changed anything: nothing is merged"
            return None
        # one representative per group of identical changes (the first that ended by itself, else the first)
        reps = {}
        for x in sorted(pool, key=lambda x: (x["status"] != "done", x["n"])):
            reps.setdefault(x["signature"], x)
        reps = sorted(reps.values(), key=lambda x: x["n"])
        until = c["attempt_share"] + c["verify_share"]
        if c["select"] == "verify" and len(reps) >= 1:
            async def one(x):
                big = x["changed_bytes"] > c["copy_max_mb"] * 1048576
                ev = evidence_text(x["changes"], x["patch"], x["report"], c["patch_chars"])
                rec, verdict, fails, vbox = await self._verify(x["n"], x["sandbox"], ev, until, in_place=big)
                x.update(verdict=verdict, failures=fails, verifier_box=vbox, verified_in_place=big)
            await asyncio.gather(*(one(x) for x in reps))
            if c["cross"]:
                m = {}
                for v in reps:                                   # suites, one after the other: they only run commands
                    row = {}
                    for x in reps:
                        row[str(x["n"])] = (await self._run_suite(v["verifier_box"], x["sandbox"])) if v.get("verifier_box") is not None else None
                    m[str(v["n"])] = row
                sel["matrix"] = m
                for x in reps:
                    own = m[str(x["n"])][str(x["n"])]
                    x["suite_on_own"] = own
                    if x["verdict"] == "PASS" and own not in (0, None):
                        x["verdict"] = "inconsistent"            # said PASS, but its own suite fails on a clean copy of the candidate
                    # a suite is evidence about other candidates only if it passes on a clean copy of the one it was written for
                    others = [m[str(v["n"])][str(x["n"])] for v in reps if v["n"] != x["n"] and m[str(v["n"])][str(v["n"])] == 0]
                    x["cross_pass"] = sum(1 for e in others if e == 0)
                    x["cross_fail"] = sum(1 for e in others if e not in (0, None))
            for x in reps:
                if x.get("verifier_box") is not None and not x.get("verified_in_place"):
                    try:
                        await self._sb("drop", x["verifier_box"])
                    except Exception:
                        pass
        order = rank(reps, use_verdicts=c["select"] == "verify")
        top = [x for x in order if x["rank_key"][:2] == order[0]["rank_key"][:2]]
        chosen, why = order[0], "rank"
        if (c["select"] == "judge" and len(reps) > 1) or (c["select"] == "verify" and len(top) > 1):
            group = reps if c["select"] == "judge" else top
            ev = "\n\n".join(f"=== attempt {i + 1} ===\n" + evidence_text(x["changes"], x["patch"], x["report"], c["patch_chars"] // len(group)) +
                             (f"\nAn independent check said: {x['verdict']}" + ("; " + "; ".join(x.get("failures", [])[:5]) if x.get("failures") else "") if x.get("verdict") else "")
                             for i, x in enumerate(group))
            try:
                jbox = await self._new_box()
                rec = await self._session("judge", 1, jbox, note=JUDGE_NOTE.format(n=len(group), evidence=ev), seed=self.seed + 900_001, until_share=until,
                                          want_tokens=c["verifier_tokens"])
                pick = parse_choice(str(rec["result"].get("final_text") or ""), len(group)) if rec["status"] == "done" else None
                await self._sb("drop", jbox)
            except Exception:
                pick = None
            sel["judge"] = {"among": [x["n"] for x in group], "choice": group[pick - 1]["n"] if pick else None}
            if pick:
                chosen, why = group[pick - 1], "judge"
            else:
                why = "rank (the judge gave no readable choice)" if c["select"] == "judge" else "rank (tie; the judge gave no readable choice)"
        sel["chosen"], sel["reason"] = chosen["n"], why
        sel["chosen_verdict"] = chosen.get("verdict")
        self.chosen_evidence = evidence_text(chosen["changes"], chosen["patch"], chosen["report"], c["patch_chars"])
        for x in cands:                                          # the record keeps sizes, not texts
            x["patch_chars"] = len(x.pop("patch", ""))
            x["report_chars"] = len(x.pop("report", ""))
            x["changes"] = [c2["path"] for c2 in x["changes"][:50]]
        return chosen

    async def _merge(self, box):
        """The chosen sandbox becomes the environment; a short session restarts what the task needs running."""
        c = self.cfg
        try:
            procs = await self._sb("ps", box)
        except Exception:
            procs = []
        await self._sb("adopt", box)
        procs = [p for p in procs if p.get("cmdline")]
        if c["finalize"] and procs:
            note = FINAL_NOTE.format(procs="\n".join("- " + str(p["cmdline"])[:200] for p in procs[:20]))
            await self._session("finalize", 1, None, note=note, seed=self.seed + 700_001, want_tokens=c["finalize_tokens"])
        return len(procs)

    # ---- arms ------------------------------------------------------------------------------------------------------

    async def _arm_a(self, why=None):
        if why:
            self.log(f"tts: falling back to one attempt in the environment ({why})")
        self.counts["attempts"] += 1
        return await self._session("attempt", 1, None, seed=self.seed + 1_000_003)

    async def _arm_b(self):
        c = self.cfg
        k = int(c["k"])
        if not await self._open_sandboxes():
            return await self._arm_a(self.fallback)
        boxes = []
        for _ in range(k):
            boxes.append(await self._new_box())
        left = self.budget.tokens_left()
        # every attempt gets the same share of the tokens that the attempt phase may spend
        each = None if left is None else max(1, int(left * c["attempt_share"]) // k)

        async def attempt(i):
            self.counts["attempts"] += 1
            note = STRATEGIES[i % len(STRATEGIES)] if c["strategies"] else ""
            return await self._session("attempt", i + 1, boxes[i], note=("[Runtime: " + note + "]") if note else "", seed=self.seed + 1_000_003 * (i + 1),
                                       until_share=c["attempt_share"], want_tokens=each or 0)
        attempts = await asyncio.gather(*(attempt(i) for i in range(k)))
        return await self._finish(list(attempts))

    async def _finish(self, attempts):
        """B, F, H after the attempts: selection, the retry (if asked for and the verifier named failures), merge."""
        c = self.cfg
        chosen = await self._select(attempts)
        if chosen is None:
            return max(attempts, key=lambda r: (r["status"] == "done", -r["n"]))
        final, box = next(r for r in attempts if r["n"] == chosen["n"]), chosen["sandbox"]
        until = c["attempt_share"] + c["verify_share"]
        failed, fails = chosen.get("verdict") == "FAIL", chosen.get("failures") or []
        if c["rebut"] and c["select"] == "verify":
            # the critic: a fresh context in a copy of the chosen candidate, given the candidate's changes and the verifier's verdict.
            # DEFECTS (with lines): the candidate counts as failed with THESE defects, whatever the verifier said. HOLDS: it counts as
            # accepted, also against the verifier's failures. Unreadable or not ended: the verifier's verdict stands.
            until += c["rebut_share"]
            reb = {"verifier_verdict": chosen.get("verdict"), "result": None, "defects": 0, "overruled_verifier": False}
            self.selection["rebuttal"] = reb
            try:
                cbox = await self._new_box(box)
            except Exception as e:
                cbox, reb["result"] = None, f"no copy: {str(e)[:100]}"
            if cbox is not None:
                note = REBUT_NOTE.format(evidence=self.chosen_evidence, verdict=chosen.get("verdict") or "none (the checker gave no readable verdict)",
                                         failures=("The failures it listed:\n" + "\n".join("- " + f for f in fails)) if fails else "It listed no failures.")
                rec = await self._session("critic", 1, cbox, note=note, seed=self.seed + 800_003, until_share=until, want_tokens=c["verifier_tokens"])
                self.counts["rebuttals"] += rec["status"] != "not_started"
                res, defects = parse_rebuttal(str(rec["result"].get("final_text") or "")) if rec["status"] == "done" else ("unknown", [])
                reb.update(result=res, defects=len(defects))
                if res == "DEFECTS":
                    reb["overruled_verifier"] = not failed
                    failed, fails = True, defects
                elif res == "HOLDS":
                    reb["overruled_verifier"] = failed
                    failed, fails = False, []
                try:
                    await self._sb("drop", cbox)
                except Exception:
                    pass
        until += c["retry_share"]
        self.selection["retries"] = []
        for j in range(int(c["retry"]) if c["select"] == "verify" else 0):
            if not failed or not fails:
                break                                            # accepted, or nothing concrete to act on
            if self.budget.left_s(until) < c["min_attempt_s"]:
                self.selection["retries"].append({"n": j + 1, "skipped": "no time for a retry"})
                break
            try:
                rbox = await self._new_box(box)                  # a copy of the chosen candidate: the candidate itself stays as it was verified
            except Exception as e:
                self.selection["retries"].append({"n": j + 1, "skipped": f"no copy: {str(e)[:100]}"})
                break
            self.counts["retries"] += 1
            rec = await self._session("retry", j + 1, rbox, note=FIX_NOTE.format(failures="\n".join("- " + f for f in fails)), seed=self.seed + 600_011 * (j + 1), until_share=until)
            cand = await self._candidate(rec) if rec["status"] != "not_started" else {"n_changes": 0}
            # the retried copy replaces the candidate only if the session ended by itself; a stopped repair is not merged
            took = rec["status"] == "done" and cand["n_changes"] > 0
            self.selection["retries"].append({"n": j + 1, "status": rec["status"], "failures_given": len(fails), "merged": took})
            if not took:
                break
            final, box = rec, rbox
            break                                                # (not verified again: one retry; more would need a second verification inside the budget)
        self.selection["processes_at_merge"] = await self._merge(box)
        return final

    async def _staggered(self, starters):
        """Sessions of one shared level. starters: functions `(started event) -> coroutine`. The first is opened alone;
        the others when it has evaluated the level (or after level_wait_s), so that they start from its snapshot."""
        if not starters:
            return []
        ev = asyncio.Event()
        first = asyncio.ensure_future(starters[0](ev))
        try:
            await asyncio.wait_for(ev.wait(), timeout=self.cfg["level_wait_s"])
        except asyncio.TimeoutError:
            pass
        return list(await asyncio.gather(first, *(f(None) for f in starters[1:])))

    async def _aside(self, role, n, note, seed, until_share, want, shared, started, extra=None):
        """A session that only reads (scout, lead): in a sandbox of its own that is dropped afterwards. Returns its
        final text when it ended by itself, and its record."""
        try:
            box = await self._new_box()
        except Exception as e:
            self.log(f"tts {role}{n}: no sandbox ({e})")
            if started is not None:
                started.set()
            return "", None
        rec = await self._session(role, n, box, note=note, seed=seed, until_share=until_share, want_tokens=want, shared=shared, started=started, extra=extra)
        try:
            await self._sb("drop", box)
        except Exception:
            pass
        return (str(rec["result"].get("final_text") or "").strip() if rec["status"] == "done" else ""), rec

    async def _arm_fh(self):
        """F: scout, then k attempts that share its report. H: scout, a lead per group that writes the group's plan,
        then the groups' workers, which share root + plan. Selection, retry and merge as in B."""
        c = self.cfg
        k, hier = int(c["k"]), c["arm"] == "H"
        if not await self._open_sandboxes():
            return await self._arm_a(self.fallback)
        text, rec = await self._aside("scout", 1, SCOUT_NOTE, self.seed + 300_007, c["scout_share"], c["scout_tokens"], None, None)
        how = "report" if text else None
        if not text and rec is not None:
            text = trace_digest(rec["trace"])
            how = "commands" if text else None
        root = SHARED_NOTE.format(report=text[:int(c["report_chars"])]) if text else ""
        self.tree = {"root": how, "root_chars": len(root), "groups": []}
        levels, notes, group_of = [[root] if root else [] for _ in range(k)], [""] * k, [0] * k
        if hier:
            G = int(c["groups"])
            lines = [STRATEGIES[g % (len(STRATEGIES) - 1) + 1] for g in range(G)]
            plans = await self._staggered([
                (lambda ev, g=g: self._aside("lead", g + 1, PLAN_NOTE.format(n=g + 1, g=G, strategy=lines[g]), self.seed + 400_009 * (g + 1), c["scout_share"] + c["plan_share"],
                                             c["plan_tokens"], [root], ev, extra={"reasoning": c["lead_reasoning"]} if c["lead_reasoning"] else None)) for g in range(G)])
            for i in range(k):
                g = group_of[i] = i * G // k
                plan = plans[g][0]
                if plan:
                    levels[i] = levels[i] + [GROUP_NOTE.format(plan=plan[:int(c["report_chars"])])]
                else:
                    notes[i] = "[Runtime: " + lines[g] + "]"      # a group whose lead wrote no plan still has its line of attack
            self.tree["groups"] = [{"group": g + 1, "line": g % (len(STRATEGIES) - 1) + 1, "plan": bool(plans[g][0]), "plan_chars": len(plans[g][0]),
                                    "workers": [i + 1 for i in range(k) if group_of[i] == g]} for g in range(G)]
        boxes = []
        for _ in range(k):
            boxes.append(await self._new_box())
        left = self.budget.tokens_left()
        each = None if left is None else max(1, int(left * c["attempt_share"]) // k)

        def worker(i):
            def start(ev):
                self.counts["attempts"] += 1
                return self._session("attempt", i + 1, boxes[i], note=notes[i], seed=self.seed + 1_000_003 * (i + 1), until_share=c["attempt_share"], want_tokens=each or 0,
                                     shared=levels[i], started=ev)
            return start
        # one stagger per set of workers with the same levels (F: all k; H: each group), the sets side by side
        sets = [[i for i in range(k) if group_of[i] == g] for g in sorted(set(group_of))]
        done = await asyncio.gather(*(self._staggered([worker(i) for i in grp]) for grp in sets))
        attempts = sorted((r for grp in done for r in grp), key=lambda r: r["n"])
        return await self._finish(attempts)

    async def _arm_c(self):
        c = self.cfg
        have_boxes = await self._open_sandboxes_for_verify()
        reserve = c["verify_reserve"] if have_boxes else 0.0
        note, last = "", None
        self.selection = {"method": "generator/verifier", "rounds": []}
        for r in range(int(c["rounds"]) + 1):
            # the solver may use the time that is left minus one verification
            left = self.budget.left_s(1.0 - reserve)
            if r > 0 and left < c["min_attempt_s"]:
                self.selection["rounds"].append({"round": r, "skipped": "no time for a further solver round"})
                break
            self.counts["attempts"] += 1
            sol = await self._session("solver", r + 1, None, note=note, seed=self.seed + 1_000_003 * (r + 1), until_share=1.0 - reserve)
            if sol["status"] == "not_started":
                break
            last = sol
            if not have_boxes or sol["status"] != "done":
                self.selection["rounds"].append({"round": r, "solver_status": sol["status"], "verdict": None,
                                                 "why": "no sandboxes: not verified" if not have_boxes else "the solver did not end by itself: no time to act on a verdict"})
                break
            ev = "Its own closing report (a claim, not evidence):\n" + str(sol["result"].get("final_text") or "(none)")[:3000]
            rec, verdict, fails, vbox = await self._verify(r + 1, None, ev, 1.0)
            if vbox is not None:
                try:
                    await self._sb("drop", vbox)
                except Exception:
                    pass
            self.selection["rounds"].append({"round": r, "solver_status": sol["status"], "verdict": verdict, "failures": fails})
            if verdict != "FAIL" or not fails:
                break                                            # accepted, or nothing concrete to act on
            note = FIX_NOTE.format(failures="\n".join("- " + f for f in fails))
        return last or self.sessions[-1]

    async def _open_sandboxes_for_verify(self):
        """C verifies in a copy of the environment's file system. Running processes are not copied, but with the shared
        network the verifier can reach the services the solver left running, which is what it has to judge."""
        if self.make_sandboxes is None:
            self.fallback = "no_isolation: the harness has no sandboxes"
            return False
        try:
            self.sb = await self.make_sandboxes()
            return True
        except Exception as e:
            self.fallback = f"no_isolation: {str(e)[:200]}"
            return False

    async def _arm_d(self):
        c = self.cfg
        if not await self._open_sandboxes():
            return await self._arm_a(self.fallback)
        self.selection = {"method": "strategy switch", "attempts": []}
        note, recs = "", []
        for j in range(int(c["switches"]) + 1):
            last = j == int(c["switches"])
            left = self.budget.left_s(0.97)
            if j > 0 and left < c["min_attempt_s"]:
                self.selection["attempts"].append({"n": j + 1, "skipped": "no time for a further attempt"})
                break
            box = await self._new_box()                          # always from the untouched environment
            self.counts["attempts"] += 1
            share = None if (last or c["slice"] <= 0 or left == float("inf")) else left * c["slice"]
            tl = self.budget.tokens_left()
            want = 0 if (tl is None or last or c["slice"] <= 0) else max(1, int(tl * c["slice"]))
            rec = await self._session("attempt", j + 1, box, note=note, seed=self.seed + 1_000_003 * (j + 1), until_share=0.97, deadline_s=share,
                                      want_tokens=want, stall_limit=0 if last else int(c["stall_limit"]))
            recs.append(rec)
            if rec["status"] == "not_started":
                break
            cand = await self._candidate(rec)
            self.selection["attempts"].append({"n": j + 1, "status": rec["status"], "n_changes": cand["n_changes"], "signature": cand["signature"]})
            if rec["status"] == "done":
                break
            if not last:
                self.counts["switches"] += 1
                note = RETRY_NOTE.format(summary=failure_summary(rec["status"], rec["result"], rec["trace"], cand["changes"]))
        if recs and recs[-1]["status"] == "not_started":
            self.counts["switches"] = max(0, self.counts["switches"] - 1)
        ran = [r for r in recs if r["status"] != "not_started"]
        done = [r for r in ran if r["status"] == "done"]
        # the attempt that finished; otherwise the latest attempt that changed something (it was told what failed before)
        changed = {a["n"]: a.get("n_changes", 0) for a in self.selection["attempts"]}
        pick = done[-1] if done else next((r for r in reversed(ran) if changed.get(r["n"])), None)
        self.selection["chosen"] = pick["n"] if pick else None
        if pick is None:
            self.selection["reason"] = "no attempt changed anything: nothing is merged"
            return ran[-1] if ran else recs[-1]
        self.selection["reason"] = "ended by itself" if done else "none ended by itself: the latest with changes"
        self.selection["processes_at_merge"] = await self._merge(pick["sandbox"])
        return pick

    # ---- entry -----------------------------------------------------------------------------------------------------

    def record(self, final=None):
        keys = ("generated_tokens", "prompt_rows", "cached_tokens", "rows", "turns", "tool_calls")
        tot = {k: sum(int(s[k]) for s in self.sessions) for k in keys}
        tot["gpu_row_share_s"] = round(sum(s["gpu_row_share_s"] for s in self.sessions), 6)
        tot["gpu_step_s"] = round(sum(s["gpu_step_s"] for s in self.sessions), 6)
        by_role = {}
        for s in self.sessions:
            r = by_role.setdefault(s["role"], {"sessions": 0, "generated_tokens": 0, "prompt_rows": 0, "cached_tokens": 0, "gpu_row_share_s": 0.0})
            r["sessions"] += s["status"] != "not_started"
            for k in ("generated_tokens", "prompt_rows", "cached_tokens"):
                r[k] += int(s[k])
            r["gpu_row_share_s"] = round(r["gpu_row_share_s"] + s["gpu_row_share_s"], 6)
        tot.update(self.counts, sessions=sum(1 for s in self.sessions if s["status"] != "not_started"))
        return {"schema": SCHEMA, "arm": self.cfg["arm"], "config": self.cfg, "seed": self.seed, "fallback": self.fallback, "budget": self.budget.record(),
                "totals": tot, "by_role": by_role, "selection": self.selection, "tree": self.tree, "final_session": None if final is None else f"{final['role']}{final['n']}",
                "final_status": None if final is None else final["status"],
                "sessions": [{k: v for k, v in s.items() if k not in ("result", "trace")} for s in self.sessions], "sandbox_ops": self.ops}

    async def run(self):
        """Returns (result, trace, record): `result` has the fields HoushoAgent accounts (sums over all sessions, the
        final session's status and text), `record` is what is written as housho_tts.json."""
        self.seed = int(self.cfg["seed"]) or 1
        # A server that does not know `attempt_note` would ignore it: a verifier would then silently do the task instead
        # of checking it. Arm A sends no note; every other arm needs the option.
        feats = (await asyncio.to_thread(_call, self.server, "GET", "/v1/stats")).get("session_features") or []
        if self.cfg["arm"] != "A" and "attempt_note" not in feats:
            raise RuntimeError("this housho-serve does not report the session option attempt_note (/v1/stats session_features): arms B, C and D need it")
        if self.cfg["arm"] in ("F", "H") and "shared_notes" not in feats:
            raise RuntimeError("this housho-serve does not report the session option shared_notes (/v1/stats session_features): arms F and H need it")
        if self.options.get("adaptive_fork") and "adaptive_fork" not in feats:
            raise RuntimeError("this housho-serve does not report the session option adaptive_fork (/v1/stats session_features): it would run as the plain single agent")
        if "task_snapshot" not in feats:
            self.cfg["task_snapshot"] = False
        final = None
        try:
            final = await {"A": self._arm_a, "B": self._arm_b, "C": self._arm_c, "D": self._arm_d, "F": self._arm_fh, "H": self._arm_fh}[self.cfg["arm"]]()
        finally:
            if self.sb is not None:
                try:
                    await asyncio.shield(asyncio.to_thread(self.sb.close))
                except Exception:
                    pass
        rec = self.record(final)
        res = dict(final["result"]) if final else {}
        res.update(status=final["status"] if final else "not_started", generated_tokens=rec["totals"]["generated_tokens"],
                   lead_prompt_tokens=rec["totals"]["prompt_rows"], lead_cached_tokens=rec["totals"]["cached_tokens"], worker_prefill_tokens=0,
                   wall_s=rec["budget"]["wall_used_s"], tts=rec)
        return res, self.traces, rec

    def partial(self):
        """The accounting so far (for a harness that is about to be cancelled)."""
        rec = self.record(None)
        return {"status": "running", "generated_tokens": rec["totals"]["generated_tokens"] + 0, "lead_prompt_tokens": rec["totals"]["prompt_rows"],
                "lead_cached_tokens": rec["totals"]["cached_tokens"], "worker_prefill_tokens": 0, "tts": rec}
