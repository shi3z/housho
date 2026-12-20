#!/usr/bin/env python3
"""Branch sandboxes: nothing a branch does reaches the lead's container or another branch.

    tests/sandbox_isolation_test.py [output.json]

Needs Docker only (no GPU, no model). A throw-away container stands for a task container (IMAGE; started like
the benchmark harness starts one: default capabilities and seccomp, `sh -c "sleep infinity"`; no network); two sandboxes A and B stand for two branches; `docker exec` into the
container stands for the lead. Every check is a command whose effect is looked for where it must not appear.
Exit status 0 only if every check passed."""
import json, os, subprocess, sys, time, uuid
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "benchmarks", "harness"))
from branch_sandbox import Sandboxes, SandboxError

IMAGE = os.environ.get("IMAGE", "python:3.12-slim")
# CONTAINER=<id or name>: test against that running container instead of starting one (a trial container made by the
# benchmark harness itself, see tests/harbor_isolation_agent.py). It is written to; use a throw-away trial only.
EXISTING = os.environ.get("CONTAINER", "")
results = []
def check(ok, what, detail=""):
    print(("PASS " if ok else "FAIL ") + what + (f"  [{str(detail)[:160]}]" if detail != "" else ""), flush=True)
    results.append({"check": what, "ok": bool(ok), "detail": str(detail)[:400]})

name = EXISTING or "housho-sbxtest-" + uuid.uuid4().hex[:8]
def lead(cmd, timeout=60):
    r = subprocess.run(["docker", "exec", "-w", "/app", name, "bash", "-c", cmd], capture_output=True, timeout=timeout)
    return r.returncode, (r.stdout + r.stderr).decode("utf-8", "replace")
# The helpers are Perl: perl-base is in every Debian and Ubuntu image, python3 is not.
SERVER = "use IO::Socket::INET; chdir $ARGV[1]; my $s = IO::Socket::INET->new(LocalAddr => '127.0.0.1', LocalPort => $ARGV[0], Listen => 5, ReuseAddr => 1) or die;\nwhile (my $c = $s->accept) { open(my $f, '<', 'id.txt'); print $c scalar <$f>; close $c }\n"
USOCK = "use Socket; socket(my $s, AF_UNIX, SOCK_STREAM, 0) or die; my $p = $ARGV[0]; $p =~ s/^@/\\0/; bind($s, pack_sockaddr_un($p)) or die; listen($s, 1);\nwhile (accept(my $c, $s)) { print $c $ARGV[1]; close $c }\n"
UCONN = "use Socket; socket(my $s, AF_UNIX, SOCK_STREAM, 0) or die; my $p = $ARGV[0]; $p =~ s/^@/\\0/;\nif (connect($s, pack_sockaddr_un($p))) { my $l = <$s>; print \"GOT $l\\n\" } else { print \"NO\\n\" }\n"
TCP = "use IO::Socket::INET; my $c = IO::Socket::INET->new(PeerAddr => $ARGV[0], PeerPort => $ARGV[1], Timeout => 3);\nif ($c) { my $l = <$c>; $l = '' unless defined $l; chomp $l; print \"GOT $l\\n\" } else { print \"NO\\n\" }\n"
GET = "perl /app/tcp.pl 127.0.0.1 "

if not EXISTING: subprocess.run(["docker", "run", "-d", "--rm", "--name", name, "--network", "none", "--memory", "1g", "--cpus", "2", "--pids-limit", "512", "--entrypoint", "sh", IMAGE,
                "-c", "sleep infinity"], check=True, stdout=subprocess.DEVNULL)
sb = None
try:
    time.sleep(1)
    subprocess.run(["docker", "exec", name, "sh", "-c", "mkdir -p /app/srv /app/keep && echo lead > /app/srv/id.txt && echo v1 > /app/file.txt && echo gone > /app/remove_me.txt && echo k > /app/keep/k.txt"], check=True)
    tmp_before = lead("ls -A /tmp")[1].split()
    for fn, text in (("server.pl", SERVER), ("usock.pl", USOCK), ("uconn.pl", UCONN), ("tcp.pl", TCP)):
        subprocess.run(["docker", "exec", "-i", name, "sh", "-c", f"cat > /app/{fn}"], input=text.encode(), check=True)
    sb = Sandboxes(name)
    check(sb.live_state() == [], "an idle container has no live state", sb.live_state())
    # the lead's own running state before the fork: a local service, a Unix socket in the workspace, an abstract one, shared memory
    lead("nohup perl server.pl 9000 /app/srv > /dev/null 2>&1 & nohup perl usock.pl /app/lead.sock lead > /dev/null 2>&1 & nohup perl usock.pl @leadabs lead > /dev/null 2>&1 & "
         "echo leadshm > /dev/shm/lead_shm; sleep 1.5")
    live = sb.live_state()
    check(len(live) >= 3, "running processes of the container are reported as live state (a parallel fork must then be refused)", [p["cmdline"][:40] for p in live])
    check(lead(GET + "9000")[1].startswith("GOT lead"), "lead reaches its own service", lead(GET + "9000")[1])
    sb.create(1); sb.create(2)
    A = lambda c, **k: sb.exec(1, c, cwd="/app", **k); B = lambda c, **k: sb.exec(2, c, cwd="/app", **k)

    # --- file system: absolute paths under the workspace, /tmp, the rest of the root ---
    A("echo A > /app/file.txt; echo onlyA > /app/new_A.txt; rm /app/remove_me.txt; echo A > /tmp/t.txt; echo A > /etc/branch.conf; mkdir -p /app/sub && echo s > /app/sub/s.txt")
    B("echo B > /app/file.txt; echo B > /tmp/t.txt")
    check(A("cat /app/file.txt /tmp/t.txt")[1].split() == ["A", "A"] and B("cat /app/file.txt /tmp/t.txt")[1].split() == ["B", "B"], "each branch reads its own /app and /tmp through absolute paths")
    c, o = lead("cat /app/file.txt; ls /app/new_A.txt /tmp/t.txt /etc/branch.conf /app/sub 2>&1; cat /app/remove_me.txt")
    check(o.split()[0] == "v1" and "new_A.txt" not in o.replace("cannot access '/app/new_A.txt'", "") and "gone" in o and o.count("No such file") == 4, "nothing a branch wrote or deleted is visible to the lead", o)
    check("No such file" in B("cat /app/new_A.txt /etc/branch.conf 2>&1")[1] and B("cat /app/remove_me.txt")[1].strip() == "gone", "nothing branch A wrote or deleted is visible to branch B")

    # --- processes ---
    A("nohup sleep 987 > /dev/null 2>&1 &")
    check("sleep 987" in A("ps -eo args 2>/dev/null || cat /proc/[0-9]*/cmdline | tr '\\0' ' '")[1], "a background process outlives the command that started it, inside its branch")
    ps = "cat /proc/[0-9]*/cmdline | tr '\\0' ' '"
    check("sleep 987" not in B(ps)[1] and "sleep 987" not in lead(ps)[1], "a branch's background process is not visible to another branch or to the lead")
    check("server.pl 9000" not in A(ps)[1], "the lead's processes are not visible to a branch")
    A("kill -9 -1; true"); time.sleep(0.5)
    check(lead(GET + "9000")[1].startswith("GOT lead") and B("echo alive")[1].strip() == "alive" and A("echo again")[1].strip() == "again",
          "kill -9 -1 in a branch ends only that branch's processes")
    check("sleep 987" not in A(ps)[1], "...and did end them")

    # --- local services (TCP on loopback) ---
    A("mkdir -p /tmp/w && echo A > /tmp/w/id.txt && nohup perl /app/server.pl 9000 /tmp/w > /dev/null 2>&1 & sleep 1.2")
    B("mkdir -p /tmp/w; echo B > /tmp/w/id.txt; nohup perl /app/server.pl 9000 /tmp/w > /dev/null 2>&1 & echo $! > /tmp/srv.pid; sleep 1.2")
    ra, rb, rl = A(GET + "9000")[1].strip(), B(GET + "9000")[1].strip(), lead(GET + "9000")[1].strip()
    check((ra, rb, rl) == ("GOT A", "GOT B", "GOT lead"), "the same port serves a different service in each branch and in the lead", (ra, rb, rl))
    B("kill $(cat /tmp/srv.pid)"); time.sleep(0.5)
    check(B(GET + "9000")[1].startswith("NO") and A(GET + "9000")[1].strip() == "GOT A", "a branch cannot reach a service of the lead or of another branch on loopback", B(GET + "9000")[1])

    # --- Unix sockets ---
    check(lead("perl uconn.pl /app/lead.sock; perl uconn.pl @leadabs")[1].split() == ["GOT", "lead", "GOT", "lead"], "lead reaches its own Unix sockets")
    o = A("perl uconn.pl /app/lead.sock; perl uconn.pl @leadabs")[1]
    check(o.count("NO") == 2, "a branch cannot connect to the lead's Unix sockets (path in the workspace, abstract)", o)
    A("nohup perl /app/usock.pl /tmp/a.sock A > /dev/null 2>&1 & nohup perl /app/usock.pl @absA A > /dev/null 2>&1 & sleep 1")
    check(A("perl uconn.pl /tmp/a.sock; perl uconn.pl @absA")[1].split() == ["GOT", "A", "GOT", "A"], "a branch reaches its own Unix sockets")
    o = B("perl uconn.pl /tmp/a.sock; perl uconn.pl @absA")[1] + lead("perl uconn.pl /tmp/a.sock; perl uconn.pl @absA")[1]
    check(o.count("NO") == 4, "another branch and the lead cannot connect to a branch's Unix sockets", o)

    # --- shared memory and System V IPC ---
    A("echo A > /dev/shm/seg")
    check("lead_shm" not in A("ls /dev/shm")[1], "the lead's POSIX shared memory is not visible to a branch", A("ls /dev/shm")[1])
    check("seg" not in B("ls /dev/shm")[1] and "seg" not in lead("ls /dev/shm")[1].replace("lead_shm", ""), "a branch's POSIX shared memory is not visible elsewhere", B("ls /dev/shm")[1] + lead("ls /dev/shm")[1])
    A("ipcmk -M 4096 >/dev/null; ipcmk -Q >/dev/null; ipcmk -S 1 >/dev/null")
    cnt = lambda o: sum(1 for l in o.splitlines() if l.startswith("0x"))
    check(cnt(A("ipcs")[1]) == 3 and cnt(B("ipcs")[1]) == 0 and cnt(lead("ipcs")[1]) == 0, "System V shared memory, queues and semaphores of a branch exist only in that branch",
          (cnt(A("ipcs")[1]), cnt(B("ipcs")[1]), cnt(lead("ipcs")[1])))

    # --- same limits, same privileges ---
    cg_lead = open(f"/proc/{sb.cpid}/cgroup").read().strip()
    pa = sb.ps(1)
    cgs = set()
    for p in pa:
        try: cgs.add(open(f"/proc/{p['host_pid']}/cgroup").read().strip())
        except OSError: pass
    check(bool(pa) and cgs == {cg_lead}, "a branch's processes are in the task container's cgroup (its CPU and memory limits cover them)", (len(pa), cgs))
    cap = lambda o: [l.split()[1] for l in o.splitlines() if l.startswith("CapBnd")]
    check(cap(A("grep Cap /proc/self/status")[1]) == cap(lead("grep Cap /proc/self/status")[1]), "a branch has the container's capability bounding set", cap(A("grep Cap /proc/self/status")[1]))
    check(A("mount -t tmpfs t /mnt 2>&1; echo rc=$?")[1].strip().endswith("rc=32") and A("unshare -m true 2>&1; echo rc=$?")[1].strip().endswith("rc=1"), "a branch cannot mount or make namespaces, like the container")
    check(A("perl /app/tcp.pl 1.1.1.1 53")[1].strip() == "NO", "a branch has no outside network", A("perl /app/tcp.pl 1.1.1.1 53")[1])
    code, o = A("sleep 30", timeout=2)
    check(code == 124, "a command over its time limit is ended", code)

    check(lead("ls -A /tmp")[1].split() == tmp_before, "the lead's /tmp has none of the branches' files", lead("ls -A /tmp")[1])

    # --- what comes back: diff, adoption, drop ---
    d = sb.diff(1); ch = {c["path"]: c["change"] for c in d["changes"]}
    check(ch.get("/app/file.txt") == "modified" and ch.get("/app/new_A.txt") == "added" and ch.get("/app/remove_me.txt") == "deleted" and ch.get("/etc/branch.conf") == "added",
          "the branch's changes are listed (modified, added, deleted), anywhere in the file system", {k: v for k, v in ch.items() if k.startswith(("/app", "/etc"))})
    check("-v1\n+A\n" in d["patch"], "...with a unified diff of text files")
    live_a = len(sb.ps(1))
    r = sb.adopt(1)
    c, o = lead("cat /app/file.txt /app/new_A.txt /etc/branch.conf /app/sub/s.txt; ls /app/remove_me.txt 2>&1; cat /app/keep/k.txt")
    check(o.split()[:4] == ["A", "onlyA", "A", "s"] and "No such file" in o and o.strip().endswith("k"), "adoption makes the branch's changes the container's: writes, new directories, deletions; the rest is untouched", o)
    check(len(r["processes_ended"]) == live_a and live_a > 0 and sb.ps(1) == [], "adoption ends the branch's processes and says which (they are not carried over)", (live_a, len(r["processes_ended"])))
    check(B("cat /app/file.txt")[1].strip() == "B", "adoption of one branch does not change another branch's view of its own files")
    check(lead(GET + "9000")[1].startswith("GOT lead"), "the lead's service is still the lead's after adoption")
    pb = [p["host_pid"] for p in sb.ps(2)]; B("nohup sleep 555 > /dev/null 2>&1 &"); pb = [p["host_pid"] for p in sb.ps(2)]
    r1, r2 = sb.drop(1), sb.drop(2)
    check(r2["processes_left"] == 0 and all(not os.path.exists(f"/proc/{p}") for p in pb) and bool(pb), "dropping a sandbox ends every process in it", (len(pb), r2))
    check(os.listdir(sb.host_dir) == [], "...and removes its files", os.listdir(sb.host_dir))
    try: sb.exec(2, "true"); gone = False
    except SandboxError: gone = True
    check(gone, "a dropped sandbox cannot be used")
    mounts_after = lead("cat /proc/self/mountinfo | wc -l; ls -d /proc/s 2>&1")[1]
    check("No such file" in mounts_after, "nothing of the sandboxes is left in the container's mount namespace", mounts_after)
finally:
    if sb: sb.close()
    if not EXISTING: subprocess.run(["docker", "rm", "-f", name], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
fails = [r["check"] for r in results if not r["ok"]]
if len(sys.argv) > 1: json.dump({"image": IMAGE if not EXISTING else "", "container": EXISTING, "checks": results, "passed": len(results) - len(fails), "failed": len(fails)}, open(sys.argv[1], "w"), indent=1)
print(f"{len(results) - len(fails)} passed, {len(fails)} failed" + ("" if not fails else f": {fails}"))
sys.exit(1 if fails else 0)
