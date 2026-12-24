# Docker networks for 128 / 256 concurrent trials

Status 2026-12-25. Host: 24 cores, 125.6 GiB RAM, 157 GB free disk, Docker 29.0.2 (Compose 2.40.3, iptables
backend, cgroup v2), Harbor 0.30.0. The daemon was not changed; every experiment used objects labelled
`housho-nettest=1`, all removed afterwards. Marks: MEASURED (here, today), READ (source or configuration),
INFERRED, UNVERIFIED.

## 1. Facts

* READ `docker info`: `DefaultAddressPools` is null and `/etc/docker/daemon.json` holds only the nvidia runtime, so
  the built-in pools apply: 172.17 - 172.31.0.0/16 (15 networks) and 192.168.0.0/16 in /20 (16 networks) = 31.
  `Live Restore Enabled: false`.
* READ existing networks: `bridge` 172.17.0.0/16, `styletts2-network` 172.18.0.0/16,
  `learndock-v2_learndock_network` 172.19.0.0/16, plus `host` and `none` (no subnet). The host's LAN
  192.168.120.0/24 lies inside the pool entry 192.168.112.0/20.
* INFERRED 31 - 3 used - 1 overlapping the LAN = 27 free. Consistent with the record: 5 of 32 trials in
  `load_default_p32` and 5 of 32 in `load_switches_p32` ended with "all predefined address pools have been fully
  subnetted" (32 - 27 = 5). The pools were not exhausted again on purpose (other jobs were running).
* READ Harbor (`harbor/environments/docker/docker.py`): one Compose project per environment, `--project-name` =
  session id (`<trial>__env`; a separate verifier environment is a second project `<trial>__verifier__...`); `-f`
  files = resources override, `docker-compose-build.yaml` or `-prebuilt.yaml`, the task's
  `environment/docker-compose.yaml` if any, `--extra-docker-compose` files, env and mounts overrides. None of
  Harbor's files declares a network: Compose creates `<project>_default` with a subnet chosen by the daemon.
* READ hooks in Harbor 0.30.0: `--extra-docker-compose <file>` (documented, but one static file per job, and it
  makes Harbor treat a Dockerfile task as a Compose task: other capabilities, other handling of
  `[environment].env`); `-e module:Class` (documented: custom environment class); no option or environment
  variable for networks.
* READ tasks. Terminal-Bench 4.1.0 (66 tasks): 11 have a `docker-compose.yaml` (2 to 7 services talking to each
  other by service name; two put `main` into another service's network namespace); none declares top-level
  `networks`, a subnet or a fixed IP; 6 have a separate verifier environment. Development pool (Terminal-Bench
  2.0, 89 tasks, the 8 pilot tasks among them): Dockerfile or prebuilt image only.

## 2. Options without a daemon change

| Option | Works | Isolation | Official task definition | Verdict |
|---|---|---|---|---|
| a. Explicit subnet per trial network, outside the default pools | yes, MEASURED | unchanged: one bridge per trial, traffic between trial networks dropped | unchanged (section 3) | **adopted, opt-in** |
| c. One bridge shared by several trials | yes | **broken**: containers of different trials reach each other by IP and name | changed: foreign hosts visible, service names of two trials collide | rejected |
| d. `network_mode: none` | only if a task declared it | n/a | no task declares it; setting it changes the environment | rejected |
| e. Container reuse / worker pool | technically | **broken** unless recreated from the image, which is what a trial does | changed: state of another trial in the container | rejected |
| Daemon `default-address-pools` | yes | unchanged | unchanged | not needed (section 7) |

**a. MEASURED.** The daemon accepts a client-chosen subnet from any private range. 600 networks
`docker network create --subnet 10.213.x.y/28` were created one after the other, no failure:

| existing networks | 0 - 10 | 100 | 200 | 300 | 500 | 600 |
|---|---|---|---|---|---|---|
| time to create one more | 0.025 s | 0.030 s | 0.039 s | 0.054 s | 0.085 s | 0.114 s |

Linear, about +0.15 ms per existing network; the first 300 took 11.5 s. A container started on network no. 600
in 0.32 s including an HTTP request. Removing 600 networks and 4 containers: 77 s. No kernel limit at 600 bridges.
Ceiling: the allocator's default pool (10.213.0.0/16 in /27) holds 2,048 networks; 256 trials with a separate
verifier environment each need 512. UNVERIFIED above 600 (extrapolated: about 0.33 s per creation at 2,048).
Connectivity and isolation (python:3.12-slim containers, 0.5 CPU / 256 MB):

* DNS + HTTP / HTTPS to example.com from networks no. 0 and no. 299: status 200. Same network, by IP and by
  container name: 200.
* Network A to a listening container of network B (no. 0 to no. 1, no. 0 to no. 299 and back): timeout in all
  three; B's container name does not resolve from A. Repeated with 600 networks: timeout.
* The host is reachable through any bridge gateway (port 22 open on 10.213.0.1, on the other network's gateway
  10.213.0.17 and on 172.17.0.1): Docker's stock behaviour for every bridge network, default pools included; the
  subnet choice neither adds nor removes it.

**c. Evidence.** Two containers on one user-defined bridge reached each other by IP and by name (200, same test).
The default `bridge` allows it too (READ: `icc` is not disabled). Blocking it per trial needs iptables rules (root)
or `icc=false` (daemon change, which would also cut the services of one multi-service task from each other).

**d. Report.** No task of either set declares no network. Two 4.1.0 tasks (`batched-eval-parity`, `lake-temp-glm`)
set `allow_internet = false` for their separate verifier environment only. Network commands in `tests/` (apt-get,
curl, wget, pip, uv, uvx, npm, git clone): all 8 pilot tasks, all 89 of the development pool, 59 of 66 in 4.1.0.
The 7 without: `ctr-optimization`, `fin-saccr-rwa`, `heat-pump-warranty`, `hof-topology-interpenetration`,
`kv-live-surgery`, `mp-checkpoint-consolidation`, `photonic-waveguide-routing` (three are multi-service and need
their network). The agent phase's need cannot be read from a task (agents install packages).

**e.** A trial's container holds the agent's files, processes and installed packages and the verifier's outputs.
Reuse breaks the independence of trials and can show one trial's files, or a verifier's tests, to another;
resetting it means recreating it from the image, which is a new trial container.

## 3. What is implemented (opt-in, default off)

`benchmarks/harness/housho_netpool.py`:

* `SubnetPool`: one /27 of `HOUSHO_NET_POOL` (default 10.213.0.0/16) per environment. Under an exclusive file lock
  (`~/.local/state/housho/netpool/`, shared by all harness processes of the user) it scans the subnets of all
  existing Docker networks and the host's routes, skips every overlap and every live lease, and records the lease
  with the owner's pid and process start time. Leases of ended processes expire; a network left behind by a crash
  stays excluded through the scan. Released at trial end.
* `PooledDockerEnvironment(DockerEnvironment)`: a subclass of Harbor's class, selected with Harbor's documented
  `-e module:Class`; Harbor is not patched. It appends one generated file to the `-f` list:
  `{"networks": {"default": {"ipam": {"config": [{"subnet": "<lease>"}]}}}}`. On Compose's "Pool overlaps" (a
  network made outside the scheme in between) it takes another subnet, up to 3 times. A task whose Compose file
  declares top-level `networks` gets no injection (stock behaviour, with a warning).

Why the official task definition is preserved: the file adds no service and changes no key of any service.
MEASURED on `heat-pump-warranty` (7 services): `docker compose config` with and without the file differs in three
lines, the `ipam` entry of the default network; image, command, limits, mounts, environment and health checks are
identical, and time limits and the verifier are not Compose matters. The trial keeps a bridge network of its own,
created and removed with its project, default driver options, NAT to the outside, embedded DNS, service names
resolving inside the project only. What differs is the address range (10.213.x.y/27 instead of 172.x.0.0/16 or
192.168.x.0/20), a value the daemon already varies from trial to trial and that no task fixes (no `ipv4_address`
or `subnet` anywhere; the only 172.x literals are log data in one test file). Not preserved literally: the size
of the network. A /27 has 29 container addresses; the largest task has 7 services. The job's `config.json`
records `environment.import_path = housho_netpool:PooledDockerEnvironment`, so pooled runs are distinguishable.

Enable:

    HOUSHO_NET_POOL=10.213.0.0/16 scripts/load_seats.sh <model> <bindir>      # also think_sweep.sh, load_compare.sh
    PYTHONPATH=benchmarks/harness harbor run ... -e housho_netpool:PooledDockerEnvironment      # directly

`scripts/run_terminal_bench.sh` and `scripts/load_seats.sh` pass `-e docker` as before unless `HOUSHO_NET_POOL` is
set. Also `HOUSHO_NET_PREFIX` (default 27), `HOUSHO_NET_STATE`, `HOUSHO_NET_LABELS` (labels on the trial
networks). Test, CPU only, no Docker: `python3 tests/netpool_test.py` (320 leases from 8 concurrent processes:
unique, no overlap; expiry; exhaustion).

## 4. End to end (MEASURED, no GPU, no model)

Harbor's `nop` agent (does nothing; nothing of it is a score), to exercise environment start and stop:

* 42 trials (`dna-assembly`, `large-scale-text-editing`, `mailman`, 14 attempts each), `-n 40`, verification
  disabled: 26 s, 0 exceptions, no "address pools" error; 40 pooled networks at once (45 in the daemon, above the
  31 of the default pools); afterwards 0 pooled networks, 0 leases, the 5 original networks. Load average below 2.
* 2 trials of `dna-assembly` with the verifier: its downloads worked on 10.213.0.0/27 and 10.213.0.32/27 (pytest
  ran; reward 0, as expected of an agent that does nothing).
* 1 trial of `freight-dispatch-shift` (4.1.0: two services, separate verifier environment): both projects
  (`..__env`, `..__verifier__trial`) got a pooled subnet, `main` started after `event-feed` was healthy, the
  verifier ran, everything was removed.

UNVERIFIED: 128 and 256 simultaneous `docker compose up` (40 was the test size allowed), and a run with the real
agent on the pool.

## 5. Harness limit fixed: executor threads

`housho_client.run_session_async` ran every HTTP call on asyncio's default executor (28 threads on this host), and
each live session parks one of them in its long poll. Fix: a thread pool per session (`HOUSHO_CLIENT_THREADS`,
default 4, threads started on demand; `0` = the old shared executor). Requests, their order and timeouts are
unchanged. MEASURED with a stub server (`python3 tests/client_executor_test.py [sessions]`; one command of 0.1 s
per session, stub poll wait 2 s):

| sessions | shared default executor: time per session | per-session threads |
|---|---|---|
| 40 | 2.08 - 2.10 s (every result waited for a poll to time out) | 0.15 - 0.19 s |
| 256 | 18.5 - 18.6 s | 0.57 - 0.65 s |

With the real server's 20 s poll the stall would be up to 20 s per round trip from the 28th session on. Not
changed: `housho_harbor.py` runs branch-sandbox operations with `asyncio.to_thread` (default executor); in
`branch_isolation` modes more than 28 sandbox commands at once would queue the same way.

## 6. Other limits before 128 / 256 trials

Declared limits (task.toml; Docker enforces them as ceilings per container and reserves nothing):

| Mix | per trial (mean) | 128 trials | 256 trials | host |
|---|---|---|---|---|
| light pilot, 5 tasks (`load_seats.sh`) | 1 CPU, 2 GB | 128 CPU, 256 GB | 256 CPU, 512 GB | 24 CPU, 125.6 GiB |
| pilot, 8 tasks | 1.5 CPU, 3.25 GB | 192 CPU, 416 GB | 384 CPU, 832 GB | |
| 4.1.0, 66 tasks (3 need a GPU) | 3.4 CPU, 7.2 GB | 434 CPU, 923 GB | 869 CPU, 1,846 GB | |
| storage, any task | 10 GB | 1.28 TB | 2.56 TB | 157 GB free |

* **Without oversubscription the ceiling is set by CPU, not by networks**: with about 4 cores left to
  `housho-serve`, the harness and dockerd (assumption), about 20 light trials (20 CPU, 40 GB), about 13 of the
  pilot mix, about 6 of the 4.1.0 mix. The 32-trial pilot jobs on record already declared 48 CPUs on 24 cores.
* 128 / 256 real agents are possible on this host **only as oversubscription**: for the light mix 5.3 / 10.7 times
  the cores and 2.0 / 4.1 times the RAM in declared limits. No container can exceed its own limit, but no trial is
  guaranteed its declared CPU, memory or storage: when the containers together ask for more than 24 cores,
  commands take longer while the official time limits stay fixed; when resident memory nears 125 GiB the host
  swaps (7 GiB) or its OOM killer acts instead of a container's limit. Scores of such runs are not scores under
  the official resource conditions and must be labelled so.
* Why it may still work as a load experiment: agents wait for the GPU most of the time. MEASURED earlier
  (`docs/tool-wait-analysis.md`): a command took 1.00 to 1.07 times as long with 27 containers as with 1 or 8.
  UNVERIFIED at 128 / 256; `load_seats.sh` logs load, available memory, disk and containers every 10 s and stops
  below 8 GB memory or 40 GB disk.
* READ kernel values: `fs.inotify.max_user_instances` = 128 and `max_user_watches` = 65,536 per user id, and root
  of every container is the same user id: processes using inotify (`tail -f`, file watchers, systemd) can fail
  once many containers run. UNVERIFIED whether the light tasks reach it; raising it needs root (`sysctl
  fs.inotify.max_user_instances=8192`, no restart). Not limiting: `pid_max` 4,194,304, `threads-max` 1,027,456,
  `nf_conntrack_max` 262,144, dockerd `TasksMax` infinity, `LimitNOFILE` 524,288, `ulimit -n` 1,048,576.
* Disk: images are shared between trials of a task (8 pilot images: 9.6 GB); writable layers are not limited by
  overlay2 here, so the declared 10 GB is neither enforced nor guaranteed. Build cache 80 GB (26.6 GB reclaimable).

Recommendation: enable the pool for every run above 24 trials; run 128 / 256 only with the light mix, as a load
experiment whose report states the oversubscription factor, the host log and the tool-time ratio against the
8-agent run; keep runs reported under official conditions at or below about 20 declared CPUs.

## 7. Daemon change: not needed

For the record. `"default-address-pools": [{"base": "172.16.0.0/12", "size": 24}]` in `/etc/docker/daemon.json`
would give 4,096 /24 networks to every Compose project of the host (new networks only; existing ones keep their
subnets). It is not reloadable: dockerd must be restarted, and with `live-restore` off, as here, that stops every
running container (`docker-model-runner`, running trials). Section 3 gives the same capacity without it.

## 8. Owner's decisions

1. Accept 128 / 256-agent runs with 5 to 11 times CPU oversubscription as load experiments (not official-condition
   scores), or keep the ceiling of about 20 declared CPUs.
2. Raise `fs.inotify.max_user_instances` (root, no restart) before such runs, or not.
3. Make the pool the default of the launch scripts after one real-agent run has confirmed it, or keep it opt-in.
