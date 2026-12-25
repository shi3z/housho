"""Client side of a housho-serve agent session (standard library only).

The agents run in housho-serve; this side only executes the commands they ask for in the task's environment and
returns the output. `run_session` is synchronous, `run_session_async` is for harnesses whose environment API is
asynchronous (Harbor). Commands of parallel agents of one session are executed concurrently."""
import asyncio
import concurrent.futures
import json
import os
import time
import urllib.error
import urllib.request


def _call(base, method, path, body=None, timeout=180):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(base.rstrip("/") + path, data=data, method=method, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode() or "{}")


def open_session(base, instruction, **options):
    return _call(base, "POST", "/v1/sessions", dict(options, instruction=instruction))["id"]


def close_session(base, sid):
    try:
        _call(base, "DELETE", f"/v1/sessions/{sid}", timeout=200)
    except (urllib.error.URLError, OSError):
        pass


NO_SANDBOX = (-1, "this harness has no branch sandboxes")


def run_session(base, instruction, execute, deadline_s=None, sandbox_op=None, **options):
    """execute(command, timeout_s) -> (exit_code, output). Returns (result, trace); status "timeout" if the
    deadline passed first (the session is cancelled then).
    sandbox_op(op, sandbox, command, timeout_s) -> (exit_code, output) serves the events that carry "op" (sent only to
    sessions opened with branch_isolation): probe, create, exec, diff, adopt, drop."""
    sid = open_session(base, instruction, **options)
    t0 = time.time()
    try:
        while True:
            if deadline_s is not None and time.time() - t0 > deadline_s:
                info = _call(base, "GET", f"/v1/sessions/{sid}")
                res = info.get("result", {})
                res["status"] = "timeout"
                return res, info.get("trace", [])
            ev = _call(base, "GET", f"/v1/sessions/{sid}/next?wait=20")
            if ev["type"] == "exec":
                if ev.get("op"):
                    code, out = sandbox_op(ev["op"], ev.get("sandbox", 0), ev["command"], ev["timeout_s"]) if sandbox_op else NO_SANDBOX
                else:
                    code, out = execute(ev["command"], ev["timeout_s"])
                _call(base, "POST", f"/v1/sessions/{sid}/result", {"call_id": ev["call_id"], "exit_code": code, "output": out})
            elif ev["type"] == "done":
                return ev["result"], _call(base, "GET", f"/v1/sessions/{sid}").get("trace", [])
    finally:
        close_session(base, sid)


async def run_session_async(base, instruction, execute, deadline_s=None, progress=None, sandbox_op=None, on_open=None, watch=None, poll_wait=20,
                            **options):
    """execute is `async def (command, timeout_s) -> (exit_code, output)`. progress(result_so_far), if given, is
    called about once a minute so that a harness that cancels this coroutine still has the accounting.
    sandbox_op is `async def (op, sandbox, command, timeout_s)`, as in run_session.
    on_open(session id), if given, is called once the session exists. watch, if given, is `async def (session id) ->
    str | None`, called before every poll (every poll_wait seconds at most while the agent generates): a non-empty
    answer stops the session, and that answer is the status of the result (used by housho_tts.py for budgets)."""
    loop = asyncio.get_running_loop()
    # Threads of this session only. The long poll below parks one thread for up to 20 s at a time; on asyncio's
    # default executor (min(32, cores + 4) threads for the whole process) 28 or more live sessions would leave no
    # thread for anybody's POST /result. Threads are started on demand: an idle session holds one.
    # HOUSHO_CLIENT_THREADS=0 restores the shared default executor.
    nthreads = int(os.environ.get("HOUSHO_CLIENT_THREADS", "4"))
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=nthreads, thread_name_prefix="housho-session") if nthreads > 0 else None
    call = lambda *a, **k: loop.run_in_executor(pool, lambda: _call(base, *a, **k))
    sid = (await call("POST", "/v1/sessions", dict(options, instruction=instruction)))["id"]
    if on_open is not None:
        on_open(sid)
    t0 = time.time()
    last_progress = t0
    running = set()

    async def one(ev):
        try:
            if ev.get("op"):
                code, out = (await sandbox_op(ev["op"], ev.get("sandbox", 0), ev["command"], ev["timeout_s"])) if sandbox_op else NO_SANDBOX
            else:
                code, out = await execute(ev["command"], ev["timeout_s"])
        except Exception as e:  # the environment failed, not the command: the agent gets to see it
            code, out = -1, f"environment error: {e}"
        await call("POST", f"/v1/sessions/{sid}/result", {"call_id": ev["call_id"], "exit_code": code, "output": out})

    try:
        while True:
            if deadline_s is not None and time.time() - t0 > deadline_s:
                info = await call("GET", f"/v1/sessions/{sid}")
                res = info.get("result", {})
                res["status"] = "timeout"
                return res, info.get("trace", [])
            if progress is not None and time.time() - last_progress > 60:
                last_progress = time.time()
                progress((await call("GET", f"/v1/sessions/{sid}")).get("result", {}))
            why = (await watch(sid)) if watch is not None else None
            if why:
                info = await call("GET", f"/v1/sessions/{sid}")
                res = info.get("result", {})
                res["status"] = why
                return res, info.get("trace", [])
            wait = poll_wait if deadline_s is None else max(1, min(poll_wait, int(deadline_s - (time.time() - t0)) + 1))
            ev = await call("GET", f"/v1/sessions/{sid}/next?wait={wait}")
            if ev["type"] == "exec":
                t = asyncio.create_task(one(ev))
                running.add(t)
                t.add_done_callback(running.discard)
            elif ev["type"] == "done":
                info = await call("GET", f"/v1/sessions/{sid}")
                return ev["result"], info.get("trace", [])
    finally:
        for t in running:
            t.cancel()
        try:
            await loop.run_in_executor(pool, close_session, base, sid)
        finally:
            if pool is not None:
                pool.shutdown(wait=False)       # a poll still in flight ends by itself (wait=20) and its thread with it
