"""One explicit small subnet per Harbor trial, so that concurrent trials are not bounded by the Docker daemon's
default address pools (31 networks with the stock configuration). docs/docker-network-scaling.md.

Opt-in. Nothing changes unless Harbor is started with this environment class:

    PYTHONPATH=benchmarks/harness harbor run ... -e housho_netpool:PooledDockerEnvironment

    HOUSHO_NET_POOL     range the subnets are cut from (default 10.213.0.0/16; must be private and unused on the host)
    HOUSHO_NET_PREFIX   prefix length of one trial's subnet (default 27: 30 addresses, 2,048 subnets in a /16)
    HOUSHO_NET_STATE    directory of the lock and the lease file (default ~/.local/state/housho/netpool)
    HOUSHO_NET_LABELS   optional k=v[,k=v] labels put on the trial networks (to find them with `docker network ls`)

PooledDockerEnvironment is Harbor's DockerEnvironment with one more Compose file appended at `up` time:

    networks: {default: {ipam: {config: [{subnet: <leased subnet>}]}}}

The trial still gets a bridge network of its own, created and removed by Compose with the trial's project, with the
daemon's default driver options; only the address range of that network is chosen here instead of by the daemon.
Services, images, limits, mounts, the task's own Compose file and the verifier are not touched. A task whose Compose
file declares top-level `networks` itself is left exactly as it is (no subnet injected, stock behaviour).

The allocator is safe across threads and across separate harness processes: a lease is taken under an exclusive
file lock, after scanning the subnets of all existing Docker networks and the host's routes, and it is recorded
with the owner's process id and start time, so the lease of a dead process expires by itself. A network left behind
by a crashed run keeps its subnet out of circulation through the scan, not through the lease."""
import asyncio
import concurrent.futures
import contextlib
import fcntl
import ipaddress
import json
import os
import subprocess
import tempfile
import time
from pathlib import Path

DEFAULT_POOL = "10.213.0.0/16"
DEFAULT_PREFIX = 27


def _proc_start(pid):
    """Start time of a process (clock ticks since boot), or None if it does not exist."""
    try:
        return int(Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[19])
    except (OSError, ValueError, IndexError):
        return None


def _nets(text):
    out = []
    for tok in text.split():
        try:
            n = ipaddress.ip_network(tok, strict=False)
        except ValueError:
            continue
        if n.version == 4:
            out.append(n)
    return out


def docker_subnets(docker="docker"):
    """Subnets of every network the daemon has now. Raises if the daemon cannot be asked: allocating blind could
    hand out a range that is in use."""
    ids = subprocess.run([docker, "network", "ls", "-q"], capture_output=True, text=True, timeout=60, check=True).stdout.split()
    if not ids:
        return []
    # a network removed between the two calls makes inspect return non-zero; the others are still printed
    r = subprocess.run([docker, "network", "inspect", "--format", "{{range .IPAM.Config}}{{.Subnet}} {{end}}", *ids],
                       capture_output=True, text=True, timeout=120)
    return _nets(r.stdout)


def host_subnets():
    """Destination ranges of the host's IPv4 routes (LAN, VPN, bridges), default route excluded."""
    try:
        r = subprocess.run(["ip", "-4", "-o", "route", "show"], capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return []
    return _nets(" ".join(line.split()[0] for line in r.stdout.splitlines() if line and not line.startswith("default")))


class SubnetPool:
    def __init__(self, pool=None, prefix=None, state_dir=None, used=None):
        self.pool = ipaddress.ip_network(pool or os.environ.get("HOUSHO_NET_POOL") or DEFAULT_POOL)
        self.prefix = int(prefix or os.environ.get("HOUSHO_NET_PREFIX") or DEFAULT_PREFIX)
        if self.pool.version != 4 or not self.pool.is_private:
            raise ValueError(f"HOUSHO_NET_POOL {self.pool} is not a private IPv4 range")
        if not self.pool.prefixlen <= self.prefix <= 29:
            raise ValueError(f"HOUSHO_NET_PREFIX {self.prefix} must be between the pool's prefix {self.pool.prefixlen} and 29")
        self.dir = Path(state_dir or os.environ.get("HOUSHO_NET_STATE") or Path(os.environ.get("XDG_STATE_HOME") or Path.home() / ".local/state") / "housho/netpool")
        self.dir.mkdir(parents=True, exist_ok=True)
        self._used = used or (lambda: docker_subnets() + host_subnets())      # replaceable in tests

    @contextlib.contextmanager
    def _locked(self):
        with open(self.dir / "lock", "a+") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            try:
                p = self.dir / "leases.json"
                try:
                    leases = json.loads(p.read_text())
                except (OSError, ValueError):
                    leases = {}
                before = json.dumps(leases, sort_keys=True)
                yield leases
                if json.dumps(leases, sort_keys=True) != before:
                    tmp = self.dir / f"leases.{os.getpid()}.tmp"
                    tmp.write_text(json.dumps(leases, indent=1, sort_keys=True))
                    os.replace(tmp, p)
            finally:
                fcntl.flock(f, fcntl.LOCK_UN)

    def acquire(self, owner=""):
        """A subnet of the pool that no Docker network, no host route and no live lease overlaps."""
        with self._locked() as leases:
            for s in [s for s, l in leases.items() if _proc_start(l.get("pid", -1)) != l.get("start")]:
                del leases[s]                                    # the process that held it is gone
            busy = list(self._used()) + _nets(" ".join(leases))
            for cand in self.pool.subnets(new_prefix=self.prefix):
                if not any(cand.overlaps(b) for b in busy):
                    leases[str(cand)] = {"pid": os.getpid(), "start": _proc_start(os.getpid()), "owner": owner, "t": round(time.time(), 1)}
                    return str(cand)
        raise RuntimeError(f"no free /{self.prefix} subnet left in {self.pool} ({len(busy)} ranges in use)")

    def release(self, subnet):
        with self._locked() as leases:
            l = leases.get(subnet)
            if l and l.get("pid") == os.getpid():
                del leases[subnet]

    def leases(self):
        with self._locked() as leases:
            return dict(leases)


try:
    import yaml
    from harbor.environments.docker.docker import DockerEnvironment
except ImportError:          # the allocator alone is usable (and testable) without Harbor
    DockerEnvironment = None

if DockerEnvironment is not None:
    # One thread for all allocator calls of this process: they block on a file lock and on the docker CLI, and
    # must use neither the event loop nor asyncio's default executor.
    _ALLOC = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="housho-netpool")

    class PooledDockerEnvironment(DockerEnvironment):
        """Harbor's Docker environment with the trial network's subnet leased from SubnetPool."""

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self._net_pool = None
            self._net_subnet = None
            self._net_tmp = None
            self._net_path = None

        @property
        def _docker_compose_paths(self):
            # Appended here and not through extra_docker_compose: that option makes Harbor treat a plain
            # Dockerfile task as a Compose task (other capabilities, other handling of [environment].env).
            paths = super()._docker_compose_paths
            if self._net_path is not None:
                paths.append(self._net_path)
            return paths

        def _task_declares_networks(self):
            for p in self._user_compose_paths():
                try:
                    doc = yaml.safe_load(Path(p).read_text())
                except (OSError, yaml.YAMLError):
                    return True                     # unreadable here: leave it to Compose, inject nothing
                if isinstance(doc, dict) and doc.get("networks"):
                    return True
            return False

        async def _lease(self):
            loop = asyncio.get_running_loop()
            if self._net_pool is None:
                self._net_pool = SubnetPool()
            self._net_subnet = await loop.run_in_executor(_ALLOC, self._net_pool.acquire, self.session_id)
            self._net_tmp = tempfile.TemporaryDirectory(prefix="housho-netpool-")
            path = Path(self._net_tmp.name) / "network.json"
            net = {"ipam": {"config": [{"subnet": self._net_subnet}]}}
            labels = dict(kv.split("=", 1) for kv in os.environ.get("HOUSHO_NET_LABELS", "").split(",") if "=" in kv)
            if labels:
                net["labels"] = labels
            path.write_text(json.dumps({"networks": {"default": net}}))
            self._net_path = path

        async def _unlease(self):
            subnet, self._net_subnet, self._net_path = self._net_subnet, None, None
            if self._net_tmp is not None:
                self._net_tmp.cleanup()
                self._net_tmp = None
            if subnet is not None:
                await asyncio.get_running_loop().run_in_executor(_ALLOC, self._net_pool.release, subnet)

        async def start(self, force_build: bool):
            if self._task_declares_networks():
                self.logger.warning("housho_netpool: the task's Compose file declares networks; no subnet injected")
                return await super().start(force_build)
            for attempt in range(3):
                await self._lease()
                try:
                    return await super().start(force_build)
                except BaseException as e:
                    # the network was never created, or Compose removes it with the project in stop()
                    await asyncio.shield(self._unlease())
                    # a network made outside this scheme took the range between the scan and `up`: take another
                    if attempt < 2 and isinstance(e, RuntimeError) and "Pool overlaps" in str(e):
                        continue
                    raise

        async def stop(self, delete: bool):
            try:
                # The subnet file stays in the command line until `down` has run. After a failed start it is gone
                # already: `down` finds the project's containers and network by their labels and needs no subnet.
                await super().stop(delete)
            finally:
                # If the network outlives stop (--no-delete, keep_containers), the scan of existing networks keeps
                # its subnet out of circulation; the lease is only for the time before the network exists.
                await asyncio.shield(self._unlease())
