"""Isolation regression test inside a trial container that Harbor itself created (its compose file, its network,
its limits). A Harbor agent that calls no model: it finds the trial's container the way the HOUSHO adapter does and
runs tests/sandbox_isolation_test.py against it, then checks through Harbor's own `environment.exec` that nothing
of the branches is visible. Run with verification disabled; no solution and no test of the task is read.

    PYTHONPATH=tests:benchmarks/harness harbor run -p <tasks> -i <task> -a harbor_isolation_agent:IsolationProbeAgent \
        -e docker -n 1 --disable-verification -o <out> --job-name <name>"""
import asyncio, json, os, re, subprocess, sys
from pathlib import Path

from harbor.agents.base import BaseAgent
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext

HERE = Path(__file__).resolve().parent


class IsolationProbeAgent(BaseAgent):
    @staticmethod
    def name() -> str:
        return "housho-isolation-probe"

    def version(self) -> str | None:
        return "1"

    async def setup(self, environment: BaseEnvironment) -> None:
        pass

    async def run(self, instruction: str, environment: BaseEnvironment, context: AgentContext) -> None:
        out = Path(self.logs_dir) / "isolation.json"
        r = await environment.exec("cat /etc/hostname")
        cid = (r.stdout or "").strip().splitlines()[-1] if r.return_code == 0 and (r.stdout or "").strip() else ""
        res = {"container": cid, "error": None}
        if not re.fullmatch(r"[0-9a-f]{12,64}", cid):
            res["error"] = "not a Docker container this harness can address"
        else:
            insp = json.loads(subprocess.run(["docker", "inspect", cid], capture_output=True, check=True).stdout)[0]
            res["created_by"] = {k: v for k, v in insp["Config"].get("Labels", {}).items() if k.startswith("com.docker.compose.") and k.split(".")[-1] in ("project", "service")}
            res["host_config"] = {k: insp["HostConfig"].get(k) for k in ("Privileged", "CapAdd", "CapDrop", "SecurityOpt", "NetworkMode", "Memory", "NanoCpus", "PidsLimit")}
            res["image"] = insp["Config"].get("Image")
            p = await asyncio.to_thread(lambda: subprocess.run([sys.executable, str(HERE / "sandbox_isolation_test.py"), str(out)], env=dict(os.environ, CONTAINER=cid),
                                                               capture_output=True, text=True, timeout=900))
            res["test_exit"] = p.returncode
            res["test_tail"] = p.stdout[-1500:]
            if out.exists(): res.update({k: v for k, v in json.loads(out.read_text()).items() if k in ("checks", "passed", "failed")})
            # through Harbor's own exec, afterwards: only what the adopted branch brought is there; nothing of a sandbox is left
            r = await environment.exec("cat /app/file.txt; ls /app/new_A.txt; ls -d /proc/s 2>&1 | tail -1")
            res["harbor_exec_after"] = (r.stdout or "") + (r.stderr or "")
        out.write_text(json.dumps(res, indent=1))
        context.n_input_tokens = 0; context.n_output_tokens = 0; context.cost_usd = 0.0
        context.metadata = {"isolation": {k: res.get(k) for k in ("container", "error", "passed", "failed", "test_exit")}}
