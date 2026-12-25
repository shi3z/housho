"""Host side of the branch sandboxes (see sbx_core.py for what a sandbox is).

    sb = Sandboxes(container_id)        # starts a privileged helper container for this task container
    sb.live_state()                     # processes running in the task container that a branch could not have a copy of
    sb.create(3); sb.exec(3, "make test", cwd="/app", timeout=120); sb.diff(3); sb.adopt(3); sb.drop(3)
    sb.create(4, base=3)                # a sandbox that starts as a copy of sandbox 3's file system (test-time scaling)
    sb.close()                          # drops every sandbox and removes the helper

The task container is not changed: nothing is installed in it, its limits and capabilities stay as they are, and
branch processes are placed in its cgroup. The helper container has no network and is not reachable from the task
container; it is the harness's, like the Docker socket the harness already uses."""
import json, os, re, shutil, subprocess, uuid

HELPER_IMAGE = os.environ.get("HOUSHO_SBX_IMAGE", "python:3.12-slim")
STORE = os.environ.get("HOUSHO_SBX_STORE", os.path.expanduser("~/.cache/housho-sbx"))      # must not be on overlayfs
CORE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sbx_core.py")
# PID 1 of a task container that only keeps it alive holds no state a branch would miss
# ... or a shell that only runs the keep-alive (`sh -c "sleep infinity"` below an init such as tini: not PID 1 then)
IDLE = re.compile(r"^(/bin/|/usr/bin/|/sbin/|/usr/sbin/)?(sleep|tail|tini|dumb-init|docker-init)\b|^(/bin/|/usr/bin/)?(sh|bash|dash) -c (exec )?(sleep|tail -f /dev/null)\b[^;&|]*$")
IDLE_PID1 = re.compile(r"^(/bin/|/usr/bin/)?(sh|bash|dash|cat|init)\b")

class SandboxError(RuntimeError): pass

class Sandboxes:
    def __init__(self, container, net="none"):
        info = json.loads(subprocess.run(["docker", "inspect", container], capture_output=True, check=True).stdout)[0]
        if not info["State"]["Running"]: raise SandboxError("the task container is not running")
        self.container, self.cpid, self.net = info["Id"], info["State"]["Pid"], net
        u = (info["Config"].get("User") or "").split(":")
        self.uid = int(u[0]) if u[0].isdigit() else None
        self.gid = int(u[1]) if len(u) > 1 and u[1].isdigit() else None
        self.tag = "sbx-" + self.container[:12] + "-" + uuid.uuid4().hex[:6]
        self.host_dir = os.path.join(STORE, self.tag); os.makedirs(self.host_dir, exist_ok=True)
        self.helper = "housho-" + self.tag
        subprocess.run(["docker", "run", "-d", "--rm", "--name", self.helper, "--privileged", "--pid=host", "--cgroupns=host", "--network", "none",
                        "-v", "/sys/fs/cgroup:/sys/fs/cgroup", "-v", f"{self.host_dir}:/sbx", "-v", f"{CORE}:/sbx_core.py:ro", HELPER_IMAGE, "sleep", "infinity"],
                       check=True, stdout=subprocess.DEVNULL)
        self.ids = set()

    def _core(self, *args, timeout=None):
        try:
            r = subprocess.run(["docker", "exec", self.helper, "python3", "/sbx_core.py", *[str(a) for a in args]], capture_output=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            raise SandboxError("the sandbox helper did not answer")
        try:
            out = json.loads(r.stdout.decode("utf-8", "replace").strip().splitlines()[-1])
        except Exception:
            raise SandboxError("sandbox helper: " + (r.stderr or r.stdout).decode("utf-8", "replace")[-400:])
        if not out.get("ok"): raise SandboxError(out.get("error", "failed"))
        return out

    def live_state(self):
        """Processes in the task container other than what only keeps it alive (sleep, tail, an init, a shell as PID 1)."""
        ps = self._core("probe", self.cpid, timeout=30)["processes"]
        idle = lambda p: IDLE.match(p["cmdline"] or p["comm"]) or (p["pid"] == 1 and IDLE_PID1.match(p["cmdline"] or p["comm"]))
        return [p for p in ps if not idle(p)]

    def create(self, k, base=None):
        """base: the number of an existing sandbox; the new one starts as a copy of its file system (not of its processes)."""
        extra = ["--from", f"/sbx/{int(base)}"] if base is not None else []
        r = self._core("create", self.cpid, f"/sbx/{int(k)}", "--net", self.net, *extra, timeout=60 if base is None else 600); self.ids.add(int(k)); return r

    def exec(self, k, command, cwd=None, timeout=120):
        a = ["exec", f"/sbx/{int(k)}", "--timeout", int(timeout)]
        if cwd: a += ["--cwd", cwd]
        if self.uid is not None: a += ["--uid", self.uid]
        if self.gid is not None: a += ["--gid", self.gid]
        r = self._core(*a, "--", command, timeout=timeout + 60)
        return r["exit_code"], r["output"]

    def ps(self, k): return self._core("ps", f"/sbx/{int(k)}", timeout=30)["processes"]
    def diff(self, k, max_bytes=200000): return self._core("diff", self.cpid, f"/sbx/{int(k)}", "--max-bytes", max_bytes, timeout=120)
    def adopt(self, k): return self._core("adopt", self.cpid, f"/sbx/{int(k)}", timeout=600)
    def drop(self, k):
        r = self._core("drop", f"/sbx/{int(k)}", timeout=120); self.ids.discard(int(k)); return r

    def close(self):
        for k in list(self.ids):
            try: self.drop(k)
            except Exception: pass
        subprocess.run(["docker", "rm", "-f", self.helper], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try: os.rmdir(self.host_dir)
        except OSError: pass
