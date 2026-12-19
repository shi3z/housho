#!/usr/bin/env python3
"""Run one instruction with HOUSHO agents in a throw-away Docker container (development and smoke tests; this is
not an official benchmark harness).

    run_local_task.py --image python:3.12-slim --instruction "..." [--workdir /app] [--agents 1] [--out trace.json]

The container gets no host mounts, no Docker socket and, by default, no network."""
import argparse
import json
import subprocess
import sys
import uuid

from housho_client import run_session


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", default="http://127.0.0.1:8088")
    ap.add_argument("--image", required=True)
    ap.add_argument("--instruction", required=True)
    ap.add_argument("--workdir", default="/app")
    ap.add_argument("--network", default="none")
    ap.add_argument("--agents", type=int, default=1)
    ap.add_argument("--deadline", type=float, default=1800)
    ap.add_argument("--check", help="command run in the container afterwards; its exit status is the verdict")
    ap.add_argument("--out")
    ap.add_argument("--option", action="append", default=[], help="key=json, passed to the session (e.g. file_pages=true)")
    a = ap.parse_args()
    name = "housho-task-" + uuid.uuid4().hex[:10]
    subprocess.run(["docker", "run", "-d", "--rm", "--name", name, "--network", a.network, "--memory", "8g", "--cpus", "4", "--pids-limit", "2048",
                    a.image, "sh", "-c", f"mkdir -p {a.workdir} && sleep infinity"], check=True, stdout=subprocess.DEVNULL)

    def execute(command, timeout_s):
        try:
            r = subprocess.run(["docker", "exec", "-w", a.workdir, name, "timeout", "-s", "KILL", str(timeout_s), "bash", "-lc", command],
                               capture_output=True, timeout=timeout_s + 30)
            return r.returncode, (r.stdout + r.stderr).decode("utf-8", "replace")[-200000:]
        except subprocess.TimeoutExpired:
            return 124, "timed out"

    try:
        opts = {k: json.loads(v) for k, v in (o.split("=", 1) for o in a.option)}
        result, trace = run_session(a.server, a.instruction, execute, deadline_s=a.deadline, workspace=a.workdir, agents=a.agents, **opts)
        verdict = None
        if a.check:
            verdict = execute(a.check, 600)
            result["check_exit"] = verdict[0]
        print(json.dumps({k: v for k, v in result.items() if k != "final_text"}, indent=1))
        print(result.get("final_text", ""))
        if verdict:
            print("check:", verdict[0], verdict[1][-500:])
        if a.out:
            json.dump({"result": result, "trace": trace}, open(a.out, "w"), indent=1)
        return 0 if (verdict is None or verdict[0] == 0) else 1
    finally:
        subprocess.run(["docker", "kill", name], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


if __name__ == "__main__":
    sys.exit(main())
