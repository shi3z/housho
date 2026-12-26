"""Harbor agent that hands a task to HOUSHO (https://github.com/shi3z/housho).

Harbor is the evaluation harness only: it builds the task's environment, enforces the task's time limit and runs
the verifier. Inference and agent control happen in a running `housho-serve` process on the host (one copy of the
model for all trials). This class relays the commands HOUSHO's agents ask for to `environment.exec` and returns
their output; file reads and writes are commands too, so nothing of the task is mounted on the host and nothing of
the host is visible in the task.

    harbor run -d terminal-bench/terminal-bench@4.1.0 -a housho_harbor:HoushoAgent -m housho/muse-glimmer-1.5-30b-int4-q4_k \\
        --ak server=http://127.0.0.1:8088 --ak mode=D -n 4 -k 3

The model is whatever the server loaded (default since 2026-12-25: Muse Glimmer 1.5 30B; the earlier Qwen hybrid when
housho-serve was started with its file). `-m` is only the label Harbor records. Sampling, reasoning setting and
context budget that a session does not name are the server's defaults for its model family (`/v1/stats`:
default_sampling, default_reasoning, default_context_budget): Muse Glimmer 1.0 / 0.95 / 64, xhigh, 48,000; the earlier
model greedy, low, 12,000 as before. `think_budget` and the R* / RA / DYN* modes act on the earlier model only.

Modes (docs/benchmark-methodology.md):
    B      HOUSHO native, single agent, fixed context budget with plain compaction
    C      B + virtual context (runtime-kept working memory, file pages, adaptive budget, stall detection)
    D      C + agentic search over the archived context (mem_* tools)
    T2, T4, T8, T16   D + thought fork into that many branches (inference state inherited, one workspace copy each)
    V2, V4, V8, V16   T + verifier-guided search (branches without progress end early; restarts are told what failed)
    I2, I4, I8, I16   as T, but the branches start without the inherited state (control: independent agents)
    N2, N4, N8, N16   D + up to that many cooperating agents (task board);  NA: the runtime decides how many

Test-time scaling (docs/test-time-scaling.md; off unless `tts` is given, and then the mode's options are used unchanged
for every session of the trial):
    --ak mode=D --ak tts='{"arm":"B","k":4,"wall_s":3600}'
    arm A one session, B k parallel attempts in sandboxes + selection, C solver / verifier rounds, D restart with a
    different approach after a stall; all under one budget per trial (wall_s, token_budget, gpu_budget_s). The record of
    a trial is housho_tts.json beside housho_session.json.
"""
import asyncio
import hashlib
import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from harbor.agents.base import BaseAgent  # noqa: E402
from harbor.environments.base import BaseEnvironment  # noqa: E402
from harbor.models.agent.context import AgentContext  # noqa: E402

from housho_client import _call, run_session_async  # noqa: E402

VIRTUAL = dict(working_memory=True, file_pages=True, context_budget_max=24000, stall_turns=12, file_prefetch=True)
MODES = {
    "B": dict(agents=1, memory_tools=False),
    "C": dict(agents=1, memory_tools=False, **VIRTUAL),
    "D": dict(agents=1, memory_tools=True, **VIRTUAL),
    "NA": dict(agents=0, memory_tools=True, **VIRTUAL),
}
# Reasoning budget variants of D. D itself (think_budget 3000, fixed) is the frozen baseline configuration.
MODES["R8"] = dict(MODES["D"], think_budget=8000, max_tokens=12000)       # max_tokens bounds the whole turn in fixed mode
MODES["R16"] = dict(MODES["D"], think_budget=16000, max_tokens=20000)
MODES["RA"] = dict(MODES["D"], think_budget=2000, think_adaptive=True, think_budget_max=16000, answer_budget_max=12000)
# Prefill: rebuild to half the budget and keep an append-only prefix whose state is reused at the next compaction.
LEAN = dict(compact_target=0.5, stable_prefix=True, strip_thinking=True)
MODES["DP"] = dict(MODES["D"], **LEAN)
MODES["DP1"] = dict(MODES["D"], compact_target=0.5)                 # each part alone, to see what it is worth
MODES["DP2"] = dict(MODES["D"], stable_prefix=True)
MODES["DP3"] = dict(MODES["D"], strip_thinking=True)
# Thought fork with distinct lines of attack named by the model at the fork point; the agent continues in the adopted
# branch's state. TF<n>: fixed number of branches. TFA: as many as the scheduler has room for (at most 8).
FORK = dict(agents=1, memory_tools=True, branch_diversify=True, branch_adopt_state=True, **VIRTUAL)
for _n in (2, 4, 8, 16, 32):
    MODES[f"TF{_n}"] = dict(FORK, thought_branches=_n)
MODES["TFA"] = dict(FORK, thought_branches=-1, thought_branches_max=8)
MODES["VA"] = dict(MODES["TFA"], verifier_search=True)
MODES["GA"] = dict(MODES["VA"], experience="read", think_budget=2000, think_adaptive=True, think_budget_max=16000, answer_budget_max=12000, **LEAN)
# Dynamic thinking budget: a bound per turn chosen by the runtime (1,024 routine / 4,096 normal / 8,192 planning and
# cause analysis / 16,384 design decision when stuck / 32,768 hard problem), checked every 1,024 tokens: extended
# while the thinking brings new content, closed when it repeats itself on two checks in a row.
DYN = dict(think_budget=1024, think_adaptive=True, think_dynamic=True, think_budget_max=32768, answer_budget_max=12000)
MODES["DYN"] = dict(MODES["D"], **DYN)
# Adaptive intelligence runtime: the dynamic budget, and when the work stops moving the runtime escalates one step
# per turn (experience archive, design-tier thinking, thought fork into as many distinct branches as there is room
# for, 2 to 16, pruned and restarted by what the branches' own checks show, hard-problem tier) and returns to
# ordinary turns in the adopted branch's state.
AIR = dict(agents=1, memory_tools=True, adaptive_runtime=True, thought_branches=-1, thought_branches_max=16, branch_diversify=True,
           branch_adopt_state=True, verifier_search=True, **VIRTUAL, **DYN)
MODES["AIR"] = dict(AIR)                                  # without experience memory
MODES["AIRX"] = dict(AIR, experience="read")              # with the frozen experience store
MODES["AIRI"] = dict(AIR, branch_share_state=False, branch_adopt_state=False)   # control: branches start from scratch, nothing inherited
# comparison condition only: 512 on ordinary turns, 4,096 on the first turn and when stuck
MODES["AG"] = dict(MODES["D"], think_budget=512, think_action=True, think_action_long=4096)
MODES["AIR512"] = dict(AIR, think_budget=512, think_adaptive=False, think_dynamic=False, think_action=True, think_action_long=4096)
# Ablation of thinking control (docs/think-budget-protocol.md, plan 3). Added after DYN/AIR were registered; those are unchanged.
MODES["TM"] = dict(MODES["D"], think_budget=0, max_tokens=40000)          # the model alone decides when its thinking ends
MODES["DYNT"] = dict(MODES["DYN"], think_loop_detect=False, think_raise=False, think_answer_reserve=12288)    # tiers only
MODES["DYNR"] = dict(MODES["DYN"], think_answer_reserve=12288)            # tiers + n-gram repetition check + raising (DYN with the reserve)
MODES["DYNP"] = dict(MODES["DYN"], think_probe=True, think_answer_reserve=12288)   # tiers + productivity probe
MODES["AIRP"] = dict(AIR, think_probe=True, think_answer_reserve=12288)
# Budgeted thought fork (docs/budgeted-thought-fork.md): AIR's runtime with the fork replaced by hypothesis branches
# under successive halving, all forks of a task bounded by a share of the task's generated-token budget. The task's
# budget comes from the session's token_budget, or from btf_task_tokens when the run has none.
# Every branch in a sandbox of its own (branch_sandbox.py); a branch thinks under the lead's own configuration; a
# checkpoint every btf_rung_tokens (doubling); the fork's share of the task's generated-token budget is the bound.
BTF = dict(AIR, thought_branches=3, thought_branches_max=4, verifier_search=False, btf=True, btf_branches=3, btf_rung_tokens=3000, btf_think_budget=0,
           branch_isolation=True)
for _s in (10, 20, 30):
    MODES[f"BTFR{_s}"] = dict(BTF, btf_share=_s / 100, btf_eval="rule")          # control: branches ranked by the fixed rule
    MODES[f"BTFS{_s}"] = dict(BTF, btf_share=_s / 100, btf_eval="semantic")      # ranked by an evaluation generated from each branch's state
MODES["AIRN"] = dict(AIR, thought_branches=0)               # AIR's runtime without any fork (control of docs/btf-experiment-protocol.md)
MODES["AIRS"] = dict(AIR, branch_isolation=True)          # AIR with every branch in a sandbox of its own; nothing else changed
MODES["AIRPX"] = dict(MODES["AIRP"], experience="read")
MODES["AIRPI"] = dict(MODES["AIRP"], branch_share_state=False, branch_adopt_state=False)
MODES["EW"] = dict(MODES["D"], experience="write")    # training tasks only: a record of the attempt is added to the experience store
MODES["E"] = dict(MODES["D"], experience="read")      # D + experience memory (records of other tasks, searched by the agent)
for _n in (2, 4, 8, 16):
    MODES[f"F{_n}"] = dict(agents=1, memory_tools=True, thought_branches=_n, verifier_search=True, experience="read", **VIRTUAL)
    MODES[f"T{_n}"] = dict(agents=1, memory_tools=True, thought_branches=_n, **VIRTUAL)
    MODES[f"V{_n}"] = dict(agents=1, memory_tools=True, thought_branches=_n, verifier_search=True, **VIRTUAL)
    MODES[f"I{_n}"] = dict(agents=1, memory_tools=True, thought_branches=_n, branch_share_state=False, **VIRTUAL)
    MODES[f"N{_n}"] = dict(agents=_n, memory_tools=True, **VIRTUAL)


class HoushoAgent(BaseAgent):
    def __init__(self, logs_dir, model_name=None, server="http://127.0.0.1:8088", mode="D", max_turns=500, token_budget=0,
                 context_budget=None, think_budget=3000, options=None, tts=None, **kwargs):
        super().__init__(logs_dir, model_name, **kwargs)
        self.server = server
        self.mode = str(mode)
        if self.mode not in MODES:
            raise ValueError(f"unknown mode {mode}; one of {sorted(MODES)}")
        # think_budget is part of every condition: without it a turn whose thinking reaches the output limit is lost
        self.session_options = dict(dict(think_budget=int(think_budget)), **MODES[self.mode], max_turns=int(max_turns), token_budget=int(token_budget))
        # context_budget: None = the server's default for its model family (the earlier model 12,000, as this class
        # always sent; Muse Glimmer 48,000). It is resolved in run() so that housho_session.json records the value used.
        if context_budget is not None:
            self.session_options["context_budget"] = int(context_budget)
        if options:
            self.session_options.update(json.loads(options) if isinstance(options, str) else options)
        # test-time scaling (housho_tts.py): None = off, nothing of it is imported or run
        self.tts = (json.loads(tts) if isinstance(tts, str) else dict(tts)) if tts else None

    @staticmethod
    def name() -> str:
        return "housho"

    def version(self) -> str | None:
        return "native-" + self.mode + (f"+tts{self.tts.get('arm', 'A')}" if self.tts else "")

    async def setup(self, environment: BaseEnvironment) -> None:
        pass  # nothing is installed in the task environment

    async def run(self, instruction: str, environment: BaseEnvironment, context: AgentContext) -> None:
        r = await environment.exec("pwd")
        workdir = (r.stdout or "/").strip().splitlines()[-1] if r.return_code == 0 else "/"

        async def execute(command, timeout_s):
            r = await environment.exec(command, cwd=workdir, timeout_sec=int(timeout_s))
            out = (r.stdout or "") + (r.stderr or "")
            return r.return_code, out[-200000:]

        def account(res):
            gen = int(res.get("generated_tokens", 0) or 0)
            prompt = int(res.get("lead_prompt_tokens", 0) or 0) + int(res.get("worker_prefill_tokens", 0) or 0)
            cached = int(res.get("lead_cached_tokens", 0) or 0)
            context.n_input_tokens = prompt
            context.n_cache_tokens = cached
            context.n_output_tokens = gen
            context.cost_usd = 0.0
            context.metadata = {"housho": {k: v for k, v in res.items() if k != "final_text"}, "housho_mode": self.mode}

        if "context_budget" not in self.session_options:
            try:
                stats = await asyncio.to_thread(_call, self.server, "GET", "/v1/stats")
                self.session_options["context_budget"] = int(stats.get("default_context_budget", 12000))    # a server before the per-model default: 12,000
            except Exception:
                pass                                 # not sent: the server applies its default
        opts = dict(self.session_options)
        # Labels for the server's ledger (scripts/summarize_harbor_job.py joins on them). They are not part of the
        # prompt and no option of the agent reads them.
        trial = Path(self.logs_dir).parent.name
        opts.update(task_id=trial.split("__")[0], trial_id=trial, condition=self.mode)
        if opts.get("experience", "off") != "off":
            opts["experience_source"] = Path(self.logs_dir).parent.name.split("__")[0]    # the task's name: it never sees its own record
        # Branch sandboxes (only for sessions opened with branch_isolation): made on first use, for Docker environments
        # only. The helper is the harness's; the task container, its limits and its image are not changed.
        boxes = {"sb": None, "failed": None, "log": []}

        async def sandbox_op(op, sandbox, command, timeout_s):
            t0 = time.time()
            try:
                if boxes["sb"] is None and boxes["failed"] is None:
                    try:
                        from branch_sandbox import Sandboxes
                        r = await environment.exec("cat /etc/hostname")
                        cid = (r.stdout or "").strip().splitlines()[-1] if r.return_code == 0 and (r.stdout or "").strip() else ""
                        if not re.fullmatch(r"[0-9a-f]{12,64}", cid):
                            raise RuntimeError("the environment is not a Docker container this harness can address")
                        boxes["sb"] = await asyncio.to_thread(Sandboxes, cid, *([self.tts.get("net", "shared")] if self.tts else []))   # with tts: the arms' network rule
                    except Exception as e:
                        boxes["failed"] = str(e)[:300]
                sb = boxes["sb"]
                if sb is None:
                    code, out = -1, "no branch sandboxes: " + boxes["failed"]
                elif op == "probe":
                    live = await asyncio.to_thread(sb.live_state)
                    code, out = len(live), json.dumps(live[:20])
                elif op == "create":
                    await asyncio.to_thread(sb.create, sandbox); code, out = 0, ""
                elif op == "exec":
                    code, out = await asyncio.to_thread(sb.exec, sandbox, command, workdir, int(timeout_s))
                elif op == "diff":
                    code, out = 0, json.dumps(await asyncio.to_thread(sb.diff, sandbox))
                elif op == "adopt":
                    code, out = 0, json.dumps(await asyncio.to_thread(sb.adopt, sandbox))
                elif op == "drop":
                    code, out = 0, json.dumps(await asyncio.to_thread(sb.drop, sandbox))
                else:
                    code, out = -1, "unknown sandbox operation " + op
            except Exception as e:       # no sandbox, or the operation failed: the runtime does not fork, or the branch sees the error
                code, out = -1, f"sandbox error: {e}"
            if op != "exec":
                boxes["log"].append({"op": op, "sandbox": sandbox, "exit_code": code, "s": round(time.time() - t0, 2), "note": out[:200] if code != 0 else ""})
            return code, out

        if self.tts:
            from housho_tts import Tts

            async def make_sandboxes():
                from branch_sandbox import Sandboxes
                r = await environment.exec("cat /etc/hostname")
                cid = (r.stdout or "").strip().splitlines()[-1] if r.return_code == 0 and (r.stdout or "").strip() else ""
                if not re.fullmatch(r"[0-9a-f]{12,64}", cid):
                    raise RuntimeError("the environment is not a Docker container this harness can address")
                return await asyncio.to_thread(Sandboxes, cid, self.tts.get("net", "shared"))

            cfg = dict(self.tts)
            if not cfg.get("seed"):                  # a different random stream for every trial (repeat) of a task, recorded
                cfg["seed"] = int(hashlib.sha256(trial.encode()).hexdigest()[:8], 16) | 1
            t = Tts(self.server, instruction, execute, workdir, opts, cfg, make_sandboxes=make_sandboxes, sandbox_op=sandbox_op)
            result, trace = None, []
            try:
                result, trace, rec = await t.run()
            finally:
                if result is None:                   # cancelled by the harness (its time limit) or failed: what is known so far
                    result = t.partial()
                    result["status"] = "cancelled"
                account(result)
                (Path(self.logs_dir) / "housho_tts.json").write_text(json.dumps(result["tts"], indent=1))
                if boxes["sb"] is not None:
                    await asyncio.shield(asyncio.to_thread(boxes["sb"].close))
                if boxes["log"] or boxes["failed"]:
                    (Path(self.logs_dir) / "housho_sandboxes.json").write_text(json.dumps({"failed": boxes["failed"], "ops": boxes["log"]}, indent=1))
            (Path(self.logs_dir) / "housho_session.json").write_text(json.dumps({"mode": self.mode, "options": self.session_options, "tts": self.tts,
                                                                                 "result": {k: v for k, v in result.items() if k != "tts"}, "trace": trace}, indent=1))
            return
        try:
            result, trace = await run_session_async(self.server, instruction, execute, progress=account, workspace=workdir,
                                                    sandbox_op=sandbox_op if opts.get("branch_isolation") else None, **opts)
        finally:
            if boxes["sb"] is not None:
                await asyncio.shield(asyncio.to_thread(boxes["sb"].close))
            if boxes["log"] or boxes["failed"]:
                (Path(self.logs_dir) / "housho_sandboxes.json").write_text(json.dumps({"failed": boxes["failed"], "ops": boxes["log"]}, indent=1))
        account(result)
        (Path(self.logs_dir) / "housho_session.json").write_text(json.dumps({"mode": self.mode, "options": self.session_options, "result": result, "trace": trace}, indent=1))
