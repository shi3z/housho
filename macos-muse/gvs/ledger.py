"""Ledger-based zero-shot self-orchestration の最小版 (逐次実行のみ)。

手順とプロンプトは GVS5H (https://github.com/slee-persis/GVS5H, MIT, Persis Capital Inc.) の
codebase/v2-current/escalation/multiagent.py を移したもの。Manager と Worker は同じモデルで、
呼び出しのたびに新しいセッションを使い、plan / notes / tasks / solution のファイルだけを共有する。

本家との違い: 全役割の system を「共通の前置き + 問題文」にして、役割の指示と Ledger は user に置く
(共通プレフィックスの KV を再利用できる形にするため)。反復回数と総生成トークンに上限がある。
"""
import json
import os
import re
import time
import uuid

import agent  # macos-muse/agent.py (推論 API をそのまま使う)
import judge

SHARED = ("You are one member of a small team of expert competitive programmers. All members are the same model. "
          "You do not remember earlier work: everything you know is the problem below and the team's shared files, "
          "which you are shown in each message.\n\nPROBLEM:\n")
SOLVER = ("You are an elite competitive programmer. Solve the given problem in Python. "
          "Think carefully about algorithmic complexity and edge cases. "
          "Output EXACTLY ONE complete, self-contained Python program inside a single "
          "```python ...``` fenced block, and nothing else after it.")
MAX_TASKS = 12


def format_rule(first, *rest):
    others = "".join(f", then the literal line '### {r}'" for r in rest)
    return ("\n\nTHE FORMAT IS MANDATORY AND YOUR REPLY IS PARSED BY A PROGRAM. "
            f"Begin your reply with the literal line '### {first}'{others}. "
            "Write nothing before the first header and nothing outside these sections. "
            "Do NOT solve the problem and do NOT write code -- a later worker does that. "
            "A reply without these exact header lines is discarded.")


def sections(text):
    out, cur, buf = {}, None, []
    for line in re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).splitlines():
        s = line.strip()
        m = (re.match(r"^#{1,3}\s*([A-Za-z_]+)\s*$", s) or re.match(r"^\*\*([A-Za-z_]+)\*\*\s*:?\s*$", s)
             or re.match(r"^([A-Z_]{3,})\s*:\s*$", s))
        if m:
            if cur is not None:
                out[cur] = "\n".join(buf).strip()
            cur, buf = m.group(1).upper(), []
        else:
            buf.append(line)
    if cur is not None:
        out[cur] = "\n".join(buf).strip()
    return out


def bullets(text):
    return [m.group(1).strip() for m in (re.match(r"^\s*(?:[-*]|\d+[.)])\s+(.*\S)", x) for x in text.splitlines()) if m]


def extract_py(text):
    m = re.search(r"```(?:python)?\s*\n(.*?)```", text, re.DOTALL)
    return m.group(1).strip() if m else ""


def no_code(text):
    return re.sub(r"```.*?```", "[code omitted -- approach only]", text, flags=re.DOTALL).strip()


def parse_tasks(text):
    out = []
    for b in bullets(text):
        m = re.match(r"\[\s*([a-z_ ]+?)\s*\]\s*(.*)", b, re.I)
        desc, done = (m.group(2).strip(), m.group(1).lower() == "done") if m else (b, False)
        if desc:
            out.append({"id": len(out) + 1, "desc": desc, "status": "done" if done else "pending"})
    return out[:MAX_TASKS]


class Run:
    """1問ぶんの呼び出しと、トークン・時間の記録"""

    def __init__(self, server, ws, limits, seed):
        self.server, self.ws, self.limits, self.seed = server, ws, limits, seed
        self.calls = []
        os.makedirs(ws, exist_ok=True)
        for name in ("plan.md", "notes.md", "tasks.json", "solution.py", "transcript.jsonl"):
            self.write(name, "")

    def read(self, name):
        with open(os.path.join(self.ws, name), encoding="utf-8") as f:
            return f.read()

    def write(self, name, text, mode="w"):
        with open(os.path.join(self.ws, name), mode, encoding="utf-8") as f:
            f.write(text)

    def generated(self):
        return sum(c["completion"] for c in self.calls)

    def left(self):
        return self.limits["total"] - self.generated()

    def chat(self, role, system, user, temperature):
        """新しいセッションで1回生成する。(本文, 打ち切られたか)"""
        cap = min(self.limits["per_call"], self.left())
        if cap < 256:
            raise BudgetSpent()
        agent.SAMPLING.update(temperature=temperature, seed=self.seed * 1000 + len(self.calls))
        session = "gvs-" + uuid.uuid4().hex[:12]
        streamed = []
        start = time.monotonic()
        try:
            message, finish, usage, stats = self.server.chat(
                [{"role": "system", "content": system}, {"role": "user", "content": user}], cap,
                self.limits["effort"], session_id=session, on_delta=lambda k, t: streamed.append(t))
            text = message.get("content") or ""
        except agent.RepetitionLoop:  # 使用量が届かないので、受け取った断片の数を生成トークンとする
            text, finish, usage, stats = "", "repetition", {"completion_tokens": len(streamed)}, {"ttft": None}
        finally:
            closing = time.monotonic()
            self.server.close_session(session)
        call = {"role": role, "prompt": usage.get("prompt_tokens", 0),
                "cached": (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0),
                "completion": usage.get("completion_tokens", 0), "ttft": stats["ttft"],
                "close": time.monotonic() - closing, "sec": time.monotonic() - start, "finish": finish}
        self.calls.append(call)
        self.write("transcript.jsonl", json.dumps({**call, "system": system, "user": user, "reply": text},
                                                  ensure_ascii=False) + "\n", "a")
        return text, finish in ("length", "repetition")


class BudgetSpent(Exception):
    pass


def single(run, problem):
    """ベースライン: 問題を1回で解かせる"""
    text, _ = run.chat("single", SOLVER, problem["statement"], 0.2)
    return extract_py(text), {"iters": 0, "stop": "single"}


def single_retry(run, problem):
    """対照: 役割分担と Ledger なし。1回で解き、サンプルテストに落ちたら結果を見せて書き直させる。

    テスト結果の返し方と、書き直しの回数・総生成トークンの上限は Ledger 方式と同じ。
    最初の呼び出しは単発と同じ入力と seed。
    """
    code, iters, stop = "", 0, "max_iters"
    try:
        text, _ = run.chat("single", SOLVER, problem["statement"], 0.2)
        code = extract_py(text)
        while True:
            if code:
                passed, fail = judge.run_tests(code, problem["public"], stop_at_fail=False)
                if passed == len(problem["public"]):
                    stop = "done"
                    break
                feedback = (f"The program FAILED the sample tests: passed {passed}/{len(problem['public'])}. First failing "
                            f"case: input={fail['input']!r} expected={fail['expected']!r} got={fail['got']!r}.")
            else:
                feedback = "Your previous reply did not contain a complete program."
            if iters >= run.limits["iters"]:
                break
            iters += 1
            text, _ = run.chat("single:retry", SOLVER,
                               f"{problem['statement']}\n\nYOUR PREVIOUS PROGRAM:\n```python\n{code}\n```\n\n{feedback}\n"
                               "Fix the bug, or switch to a different approach if this one cannot work.", 0.2)
            code = extract_py(text) or code
    except BudgetSpent:
        stop = "budget"
    return code, {"iters": iters, "stop": stop}


def orchestrate(run, problem):
    system = SHARED + problem["statement"]

    def plan():
        reply, _ = run.chat("manager:plan", system,
                            "You are the PRIMARY orchestrator (manager). Produce a short overarching plan to solve the "
                            "problem, then a task list the workers can pick up. Respond with EXACTLY these sections:\n"
                            "### PLAN\n<3-6 sentence strategy>\n### TASKS\n<3-6 bullet tasks, each a concrete unit of work>"
                            + format_rule("PLAN", "TASKS"), 0.3)
        sec = sections(reply)
        run.write("plan.md", (sec.get("PLAN") or reply.strip())[:4000])
        return [{"id": i + 1, "desc": d, "status": "pending"} for i, d in enumerate(bullets(sec.get("TASKS", ""))[:MAX_TASKS])]

    def ideate():
        reply, _ = run.chat("worker:ideation", system,
                            "You are the FIRST WORKER. Do NOT solve the problem and do NOT write any code. Identify the "
                            "core difficulty, then list SEVERAL DISTINCT candidate approaches (genuinely different "
                            "algorithms / data structures / reductions), and note pitfalls for each, in prose only. "
                            "Respond with EXACTLY:\n### NOTES\n<your analysis>\n### NEXT\n<bullet list of distinct "
                            f"approaches to try next>\n\nPLAN:\n{run.read('plan.md')}" + format_rule("NOTES", "NEXT"), 0.4)
        sec = sections(reply)
        run.write("notes.md", f"\n## ideation\n{no_code(sec.get('NOTES') or reply.strip())[:8000]}\n", "a")
        return [no_code(p) for p in bullets(sec.get("NEXT", ""))]

    def manage(tasks, proposals, last):
        lines = "\n".join(f"- [{'done' if t['status'] == 'done' else 'todo'}] {t['desc']}" for t in tasks) or "(none)"
        props = "\n".join(f"- {p}" for p in proposals) or "(none)"
        cur = run.read("solution.py").strip()
        reply, _ = run.chat(
            "manager:manage", system,
            "You are the PRIMARY orchestrator and manager. You OWN the task list and decide when the problem is "
            "solved. Review the progress and the latest worker's result, then:\n"
            "- The LATEST WORKER RESULT may include a SAMPLE TESTS verdict from actually running the code. Treat it "
            "as ground truth: only set STATUS 'done' if the solution PASSED the sample tests; if it FAILED, you MUST "
            "set STATUS 'continue' and choose a task that fixes the failing case or switches to a different approach.\n"
            "- Otherwise CURATE the task list: merge duplicates, drop finished or irrelevant items, mark completed "
            "ones [done], fold in only genuinely new sub-tasks, then choose the single most valuable next task.\n"
            "- IMPORTANT: if the solution keeps failing, or the last worker made no real progress, do NOT keep "
            "refining the same idea. Switch to a DIFFERENT approach from the notes.\n"
            "Respond with EXACTLY these sections:\n### STATUS\n<done|continue>\n"
            "### NEXT\n<exact text of the ONE task to do next; omit if done>\n"
            "### TASKS\n<curated list, one per line, each '- [done] ...' or '- [todo] ...'>\n\n"
            f"CURRENT SOLUTION:\n{cur or '(none yet)'}\n\nNOTES:\n{run.read('notes.md')}\n\n"
            f"CURRENT TASK LIST:\n{lines}\n\nLATEST WORKER RESULT: {last}\n\nPROPOSED NEW STEPS:\n{props}"
            + format_rule("STATUS", "NEXT", "TASKS"), 0.2)
        sec = sections(reply)
        curated = parse_tasks(sec.get("TASKS", "")) or tasks
        done = sec.get("STATUS", "").strip().lower().startswith("done") and bool(cur)
        nxt = (bullets(sec.get("NEXT", ""))[:1] or [sec.get("NEXT", "").strip()])[0]
        if not done and not nxt:
            nxt = next((t["desc"] for t in curated if t["status"] != "done"), "")
        if not cur and not nxt:
            nxt = "Implement the full working solution for the most promising approach in the notes."
        return done, nxt, curated

    def worker(goal, role):
        reply, cut = run.chat(
            role, system,
            "You are a WORKER subagent. Build on the current work and notes where useful -- but if your task is to try "
            "a different approach, write a FRESH solution for that approach instead of patching the stuck one. "
            "Respond with EXACTLY these sections:\n"
            "### CODE\n```python\n<the FULL updated self-contained program>\n```\n"
            "### NOTES\n<the COMPLETE notes file, rewritten: fold your findings into the notes shown below, keep what "
            "still matters, delete what is superseded. This REPLACES the file. Use '- **Topic:** ...' bullets, under "
            "~800 words, no markdown headings.>\n### NEXT\n<bullet list of remaining steps, or 'none'>\n"
            "### STATUS\n<solved|continue>\n\n"
            f"PLAN:\n{run.read('plan.md')}\n\nNOTES:\n{run.read('notes.md')}\n\n"
            f"CURRENT WORK:\n{run.read('solution.py') or '(none yet)'}\n\nYOUR TASK: {goal}", 0.2)
        sec = sections(reply)
        code = extract_py(sec.get("CODE", "")) or extract_py(reply)
        if code:
            run.write("solution.py", code)
        if sec.get("NOTES") and not cut:
            run.write("notes.md", sec["NOTES"].strip()[:8000] + "\n")
        nexts = [b for b in bullets(sec.get("NEXT", "")) if b.lower() != "none"]
        if cut:
            return nexts, (f"worker EXCEEDED THE TOKEN LIMIT and was cut off on task: {goal[:80]}. No complete "
                           "solution was produced; prefer a simpler or different approach next."), bool(code)
        status = sec.get("STATUS", "continue").strip().lower()
        return nexts, f"worker reported '{status}' on: {goal[:80]}. {sec.get('NOTES', '')[:200]}", bool(code)

    def feedback():
        public = problem["public"]
        passed, fail = judge.run_tests(run.read("solution.py"), public, stop_at_fail=False)
        if passed == len(public):
            return True, f"[SAMPLE TESTS: PASSED all {passed} public samples.] "
        return False, (f"[SAMPLE TESTS: FAILED -- passed {passed}/{len(public)}. The current solution is WRONG. First "
                       f"failing case: input={fail['input']!r} expected={fail['expected']!r} got={fail['got']!r}. Fix "
                       "the bug or, if this approach keeps failing, switch to a DIFFERENT approach.] ")

    iters, stop, done = 0, "max_iters", False
    try:
        tasks = plan()
        proposals = ideate()
        done, nxt, tasks = manage(tasks, proposals, "ideation complete")
        run.write("tasks.json", json.dumps(tasks, ensure_ascii=False, indent=1))
        previous = None
        while not done and nxt and iters < run.limits["iters"]:
            if previous is not None and nxt.strip().lower() == previous.strip().lower():
                stop = "same_task"
                break
            previous = nxt
            iters += 1
            nexts, summary, wrote = worker(f"Complete this task: {nxt}", "worker:task")
            passed = None
            if wrote:
                passed, note = feedback()
                summary = note + summary
            done, nxt, tasks = manage(tasks, nexts, summary)
            if passed is False and done:  # テストが失敗したまま「完了」にはさせない
                done, nxt = False, nxt or "The solution fails the sample tests; fix it or try a different approach."
            run.write("tasks.json", json.dumps(tasks, ensure_ascii=False, indent=1))
        if done:
            stop = "done"
        elif not run.read("solution.py").strip():
            worker("Produce the DEFINITIVE final solution now, using all notes and current work.", "worker:finalize")
    except BudgetSpent:
        stop = "budget"
    return run.read("solution.py"), {"iters": iters, "stop": stop}
