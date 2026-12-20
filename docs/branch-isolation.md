# Branch isolation: a sandbox per fork branch

Status 2026-12-21. Implemented in the harness (`benchmarks/harness/sbx_core.py`, `branch_sandbox.py`), wired to the
runtime behind a session option (`branch_isolation`, off by default), and tested without the GPU on every image of
the development task set. **The runtime path that uses it (the fork itself) has not run on the GPU yet**; see
[budgeted-thought-fork.md](budgeted-thought-fork.md) for that status. No registered condition uses it.

## Why

In the existing thought fork a branch gets a copy of the workspace *directory* inside the task's one container and
is told in its prompt to stay there. The analysis of the AIR run found 33 of 71 branches naming `/app` (the lead's
workspace) in 122 commands, and all 22 branches of one task driving the same virtual machine
([thought-fork-failure-analysis.md](thought-fork-failure-analysis.md)). An instruction in a prompt is not
isolation and is no longer described as such.

## What a sandbox is

A task container cannot isolate anything itself: with Docker's default capabilities and seccomp profile
`unshare -m`, `unshare -Urm` and an overlay mount all fail inside it, and the benchmark's container
configuration must not be changed. The sandboxes are therefore made from outside, by a helper container of the
harness (`--privileged --pid=host --network none`; the harness already holds the Docker socket, the task container
does not get it and cannot reach the helper). Nothing is installed in the task container; its image, limits,
capabilities and user stay as they are.

Per branch the helper creates:

| Resource | Branch gets | How |
|---|---|---|
| File system | The container's whole root, copy-on-write: `/app`, `/tmp`, `/etc`, ... at the same absolute paths | OverlayFS, lower = the container's root, upper = a directory of the branch on a host file system; mounted inside a new **mount namespace**, then `pivot_root` |
| Processes | Its own process tree; sees none of the lead's or other branches'; `kill -9 -1` reaches only itself | new **PID namespace**, fresh `/proc` |
| IPC | Its own POSIX shared memory (`/dev/shm`), message queues, System V segments, queues, semaphores | new **IPC namespace**, fresh tmpfs on `/dev/shm`, fresh mqueue |
| Local services, sockets | Its own loopback: the same port can serve a different service in every branch; abstract Unix sockets are per branch; path sockets live in the branch's file system | new **network namespace** with loopback only |
| Limits | The task container's CPU, memory and PID limits (shared with the lead, never more) | branch processes are placed in the container's cgroup |
| Privileges | The container's capability bounding set, its user, no mount or namespace rights | capabilities are dropped to the container's set before the command starts |

Commands of a branch run with `bash -c` in the task's working directory, as the lead's do. The runtime tags
every command of a branch with its sandbox; the harness routes it (`op` = `exec`). Other operations: `probe`,
`create`, `diff` (changed, added and deleted paths anywhere in the file system, with a unified diff of text
files), `adopt` (the branch's upper layer, deletions included, is merged into the container's root after the
branch's processes are ended), `drop` (ends every process, removes the files).

## Running state, virtual machines

A sandbox copies the file system. It does not copy running processes: a server, a database or a virtual machine
the lead started before the fork is not running in a branch, and a branch has no route to the lead's. Sharing it
would not be isolation, and copying it (checkpointing arbitrary process trees, or a VM with its devices) is not
available. Therefore: **when the environment has running processes at the fork point, there is no parallel
fork.** `probe` lists the container's processes; anything other than what merely keeps a container alive
(`sleep`, `tail`, an init, a shell as PID 1) counts. The runtime then goes on without forking and counts it
(`btf_skipped_live_state`, `fork_skipped_live_state`). A branch may start its own services or its own VM inside
its sandbox (own PID and network namespace, own disk image through the overlay); they end with the sandbox, and
on adoption the lead is told that processes of the adopted branch are not running any more.

If no sandbox can be had (an environment that is not a local Docker container, a failed helper), there is no
fork either (`btf_skipped_no_isolation`, `fork_skipped_no_isolation`). In a remote environment the budgeted fork
never runs branches unisolated.

## Limits, stated

* Branches have no outside network. Giving them one would need a route that bypasses the network policy of the
  task container. A branch that needs a download cannot do it; the lead can.
* The lower layer is the live root of the container. While branches run, the lead waits and executes nothing,
  so it does not change underneath them.
* Adoption merges files only. Processes of the adopted branch are ended first and are reported to the lead.
* Device nodes and `/sys` are those of the container. A task that relies on a host device shared by all
  processes (for example KVM state) is covered by the running-state rule only as far as a process holds it.
* Sandboxes need a helper with host privileges. That is a property of the test harness, not of the model's
  environment, and it is unavailable where the harness cannot run privileged containers.

## Regression tests (no GPU)

`tests/sandbox_isolation_test.py`: a throw-away container started the way the benchmark harness starts task
containers stands for the task, `docker exec` for the lead, two sandboxes for two branches. 36 checks, each a
command whose effect is looked for where it must not appear:

* absolute paths `/app`, `/tmp`, `/etc`: writes, new directories and deletions of a branch are invisible to the
  lead and to the other branch;
* background processes outlive their command inside the branch, are invisible elsewhere; `kill -9 -1` in a
  branch ends only that branch's processes;
* the same loopback port serves a different service in each branch and in the lead; a branch cannot reach the
  lead's or another branch's service;
* Unix sockets, by path in the workspace and abstract: unreachable across, reachable within;
* POSIX shared memory and System V shared memory, queues, semaphores exist only in their branch;
* branch processes are in the container's cgroup; capability bounding set equal to the container's; no mount,
  no new namespaces; no outside network; time limit enforced;
* diff, adoption (writes, new directories, deletions; other files untouched; the other branch unaffected; the
  lead's service still the lead's), drop (all processes ended, files removed, nothing left in the container's
  mount namespace), a dropped sandbox cannot be used;
* running processes of the container are reported as live state.

`tests/sandbox_relay_test.py`: the real Harbor adapter against a stub server that sends the events the runtime
sends. 16 checks: routing of branch commands, diff, adopt, drop; a command for a dropped sandbox fails and does
not fall through to the environment; live state is reported; no sandbox available means failure, not unisolated
execution; a condition without `branch_isolation` gets no sandbox operations; the helper is removed at the end.

Results (`results/btf/isolation/*.json`), 2026-12-21:

| Image | Isolation test |
|---|---|
| `python:3.12-slim` | 36 / 36 |
| `ubuntu:24.04` | 36 / 36 |
| the 8 task images of the development set (custom-memory-heap-crash, dna-assembly, fix-ocaml-gc, install-windows-3.11, large-scale-text-editing, mailman, qemu-startup, rstan-to-pystan) | 36 / 36 each |
| relay test (`ubuntu:24.04`) | 16 / 16 |

Not tested: containers created by Harbor's own compose file during a real trial (the test starts the same images
with the same command and default security settings, but not through Harbor); images without `bash` or `perl`
(the test's helpers are Perl; all images above have both); environments other than local Docker.
