#!/usr/bin/env python3
"""Branch sandboxes for a task container: runs as root in a privileged helper container that shares the host's PID
namespace. Not run inside the task container, and nothing is installed there.

A sandbox gives one branch of a fork an execution environment of its own, derived from the task container:

  mount namespace   a copy of the container's, with an OverlayFS root: lower = the container's root as it is at the
                    fork, upper = a directory of the sandbox. Every path (/app, /tmp, /etc, ...) is the branch's own
                    copy-on-write view; nothing the branch writes reaches the container or another branch.
  PID namespace     the branch sees and can signal only its own processes; background processes it starts live
                    until the sandbox is dropped and are then killed by the kernel with the namespace.
  IPC namespace     System V IPC and POSIX message queues of its own; /dev/shm is a fresh tmpfs.
  network namespace of its own with loopback only (default): local services and abstract Unix sockets are not
                    shared, and there is no outside network. (net=shared keeps the container's network; local
                    services are then shared, and the caller must not treat the sandbox as isolated.)
  cgroup            the task container's: the task's CPU and memory limits cover the lead and all branches together.
  capabilities      the container's bounding set, nothing more.

What cannot be copied: processes running in the container at the fork (a virtual machine, a daemon). `probe`
lists them; the caller forbids a parallel fork when there are any.

Operations (JSON on stdout):
  probe  <container pid>
  create <container pid> <dir> [--net none|shared] [--from <dir of another sandbox>]
                    --from: the new sandbox starts as a copy of that sandbox's file system (its upper layer is
                    copied; its processes are not). The other sandbox is not changed and stays usable.
  exec   <dir> [--cwd D] [--timeout S] [--uid N] [--gid N] -- <shell command>
  ps     <dir>
  diff   <container pid> <dir> [--max-bytes N]
  adopt  <container pid> <dir>
  drop   <dir>
"""
import ctypes, ctypes.util, difflib, fcntl, json, os, select, shutil, signal, socket, stat, struct, sys, time   # all imports here: after a change of mount namespace nothing more can be loaded

libc = ctypes.CDLL(ctypes.util.find_library("c") or "libc.so.6", use_errno=True)
CLONE_NEWNS, CLONE_NEWUTS, CLONE_NEWIPC, CLONE_NEWPID, CLONE_NEWNET = 0x00020000, 0x04000000, 0x08000000, 0x20000000, 0x40000000
MS_RDONLY, MS_NOSUID, MS_NODEV, MS_NOEXEC, MS_BIND, MS_REC, MS_PRIVATE = 1, 2, 4, 8, 4096, 16384, 1 << 18
MNT_DETACH = 2
PR_CAPBSET_DROP, PR_SET_PDEATHSIG = 24, 1
SYS_pivot_root, SYS_capset, SYS_open_tree, SYS_move_mount = 155, 126, 428, 429          # x86_64
AT_FDCWD, OPEN_TREE_CLONE, MOVE_MOUNT_F_EMPTY_PATH = -100, 1, 4

def die(msg):
    print(json.dumps({"ok": False, "error": msg})); sys.exit(1)

def check(r, what):
    if r != 0:
        e = ctypes.get_errno(); raise OSError(e, f"{what}: {os.strerror(e)}")

def mount(src, dst, fstype, flags, data=None):
    check(libc.mount(src.encode() if src else None, dst.encode(), fstype.encode() if fstype else None, ctypes.c_ulong(flags), data.encode() if data else None), f"mount {fstype or 'bind'} on {dst}")

def setns(path, nstype):
    fd = os.open(path, os.O_RDONLY)
    try: check(libc.setns(fd, nstype), f"setns {path}")
    finally: os.close(fd)

def container_cgroup(cpid):
    for line in open(f"/proc/{cpid}/cgroup"):
        p = line.strip().split(":", 2)
        if p[0] == "0": return "/sys/fs/cgroup" + p[2]
    raise RuntimeError("no cgroup v2 entry")

def join_cgroup(path):
    with open(os.path.join(path, "cgroup.procs"), "w") as f: f.write(str(os.getpid()))

def procs_in_pidns(nslink):
    out = []
    for d in os.listdir("/proc"):
        if not d.isdigit(): continue
        try:
            if os.readlink(f"/proc/{d}/ns/pid") != nslink: continue
            cmd = open(f"/proc/{d}/cmdline", "rb").read().replace(b"\0", b" ").decode("utf-8", "replace").strip()
            st = open(f"/proc/{d}/status").read()
            ns = [l for l in st.splitlines() if l.startswith("NSpid:")]
            ppid = [l for l in st.splitlines() if l.startswith("PPid:")]
            out.append({"host_pid": int(d), "pid": int(ns[0].split()[-1]) if ns else None, "host_ppid": int(ppid[0].split()[1]) if ppid else None,
                        "comm": open(f"/proc/{d}/comm").read().strip(), "cmdline": cmd[:300]})
        except OSError:
            continue
    return sorted(out, key=lambda x: x["host_pid"])

def cap_mask(cpid):
    for l in open(f"/proc/{cpid}/status"):
        if l.startswith("CapBnd:"): return int(l.split()[1], 16)
    return 0

def drop_caps(mask):
    """Bounding set, permitted and effective = mask; inheritable and ambient empty."""
    last = int(open("/proc/sys/kernel/cap_last_cap").read())
    for c in range(last + 1):
        if not (mask >> c) & 1: libc.prctl(PR_CAPBSET_DROP, c, 0, 0, 0)
    class Hdr(ctypes.Structure): _fields_ = [("version", ctypes.c_uint32), ("pid", ctypes.c_int)]
    class Data(ctypes.Structure): _fields_ = [("effective", ctypes.c_uint32), ("permitted", ctypes.c_uint32), ("inheritable", ctypes.c_uint32)]
    h = Hdr(0x20080522, 0); d = (Data * 2)()
    d[0].effective = d[0].permitted = mask & 0xffffffff; d[1].effective = d[1].permitted = (mask >> 32) & 0xffffffff
    check(libc.syscall(SYS_capset, ctypes.byref(h), ctypes.byref(d)), "capset")

# ------------------------------------------------------------------------------------------------------------------

def op_probe(cpid):
    link = os.readlink(f"/proc/{cpid}/ns/pid")
    print(json.dumps({"ok": True, "processes": procs_in_pidns(link)}))

def copy_upper(src, dst):
    """A sandbox's upper layer copied into the (empty) upper layer of a new one: files, directories, symbolic links,
    deletions (whiteouts) and OverlayFS's own attributes (opaque directories), with owners, modes and times."""
    def xattrs(a, b):
        try:
            for x in os.listxattr(a, follow_symlinks=False):
                if x.startswith("trusted.overlay."): os.setxattr(b, x, os.getxattr(a, x, follow_symlinks=False), follow_symlinks=False)
        except OSError: pass
    dirs = []
    for rel, kind in walk_upper(src):
        a = os.path.join(src, rel); b = os.path.join(dst, rel); st = os.lstat(a)
        if kind == "deleted": os.mknod(b, stat.S_IFCHR | 0o000, os.makedev(0, 0))
        elif kind in ("dir", "opaque_dir"): os.mkdir(b); xattrs(a, b); dirs.append((a, b, st)); continue
        elif kind == "symlink": os.symlink(os.readlink(a), b)
        elif kind == "file": shutil.copyfile(a, b, follow_symlinks=False); xattrs(a, b)
        else: continue                                                   # sockets, pipes, device nodes: not carried over
        copy_meta(a, b, st)
    for a, b, st in reversed(dirs): copy_meta(a, b, st)                  # after their content: writing into them changed their times

def op_create(cpid, base, net, src=None):
    if src is not None and not os.path.isdir(os.path.join(src, "upper")): die("no such sandbox to copy from")
    os.makedirs(base, exist_ok=False)
    for d in ("upper", "work", "root"): os.mkdir(os.path.join(base, d))
    if src is not None:
        try: copy_upper(os.path.join(src, "upper"), os.path.join(base, "upper"))
        except OSError as e:
            shutil.rmtree(base, ignore_errors=True); die(f"copying the sandbox failed: {e}")
    cg = container_cgroup(cpid)
    mounts = []
    for line in open(f"/proc/{cpid}/mountinfo"):
        f = line.split(); mounts.append((f[4].replace("\\040", " "), line.split(" - ")[1].split()[0]))
    meta = {"container_pid": cpid, "cgroup": cg, "cap_bnd": cap_mask(cpid), "net": net,
            "environ": [e.decode("utf-8", "replace") for e in open(f"/proc/{cpid}/environ", "rb").read().split(b"\0") if b"=" in e],
            "container_pidns": os.readlink(f"/proc/{cpid}/ns/pid"), "container_mounts": [m[0] for m in mounts]}
    rp, wp = os.pipe()
    a = os.fork()
    if a == 0:
        try:
            os.close(rp)
            join_cgroup(cg)
            # the sandbox's directory (host file system) as a detached mount that can be attached in another namespace
            tfd = libc.syscall(SYS_open_tree, AT_FDCWD, base.encode(), OPEN_TREE_CLONE | os.O_CLOEXEC)
            if tfd < 0: check(-1, "open_tree")
            setns(f"/proc/{cpid}/ns/uts", CLONE_NEWUTS)
            if net == "shared": setns(f"/proc/{cpid}/ns/net", CLONE_NEWNET)
            setns(f"/proc/{cpid}/ns/mnt", CLONE_NEWNS)                    # from here on absolute paths are the container's
            check(libc.unshare(CLONE_NEWNS | CLONE_NEWIPC | CLONE_NEWPID | (0 if net == "shared" else CLONE_NEWNET)), "unshare")
            mount(None, "/", None, MS_REC | MS_PRIVATE)
            # a private staging place that exists in every container: /proc of this copy (the container's is untouched)
            mount("tmpfs", "/proc", "tmpfs", 0, "mode=755")
            os.mkdir("/proc/s")
            check(libc.syscall(SYS_move_mount, tfd, b"", AT_FDCWD, b"/proc/s", MOVE_MOUNT_F_EMPTY_PATH), "move_mount")
            os.close(tfd)
            mount("overlay", "/proc/s/root", "overlay", 0, "lowerdir=/,upperdir=/proc/s/upper,workdir=/proc/s/work")
            os.chdir("/proc/s")
            skipped = []
            for mp, fstype in mounts:
                if mp == "/": continue
                dst = "root" + mp
                try:
                    if mp == "/dev": mount("/dev", dst, None, MS_BIND | MS_REC)
                    elif mp.startswith("/dev/") or mp == "/proc" or mp.startswith("/proc/"): continue      # under the rbind, or replaced below
                    elif mp == "/sys": mount("/sys", dst, None, MS_BIND | MS_REC)
                    elif mp.startswith("/sys/"): continue
                    elif mp in ("/etc/resolv.conf", "/etc/hostname", "/etc/hosts"): mount(mp, dst, None, MS_BIND)
                    else: skipped.append(mp)                              # volumes of the harness: not given to branches
                except OSError as e:
                    skipped.append(f"{mp} ({e})")
            for sub, fst, data in (("root/dev/shm", "tmpfs", "mode=1777"), ("root/dev/mqueue", "mqueue", None)):
                try: mount(fst, sub, fst, MS_NOSUID | MS_NODEV | MS_NOEXEC, data)
                except OSError as e: skipped.append(f"{sub} ({e})")
            b = os.fork()
            if b == 0:
                try:                                                      # PID 1 of the sandbox
                    mount("proc", "root/proc", "proc", MS_NOSUID | MS_NODEV | MS_NOEXEC)
                    os.chdir("root")
                    check(libc.syscall(SYS_pivot_root, b".", b"."), "pivot_root")
                    check(libc.umount2(b".", MNT_DETACH), "umount old root")
                    os.chdir("/")
                    if net != "shared":
                        try: lo_up()
                        except OSError: pass
                    for fd in (0, 1, 2):
                        try: os.close(fd)
                        except OSError: pass
                    os.close(wp)
                    signal.signal(signal.SIGTERM, signal.SIG_DFL)
                    while True:                                           # reap what is re-parented to it
                        try: os.wait()
                        except ChildProcessError: time.sleep(0.2)
                        except InterruptedError: pass
                except BaseException as e:
                    try: os.write(wp, json.dumps({"error": f"sandbox init: {e}"}).encode())
                    except OSError: pass
                    os._exit(1)
            time.sleep(0.3)
            os.write(wp, json.dumps({"holder": b, "skipped_mounts": skipped}).encode())
            os._exit(0)
        except BaseException as e:
            try: os.write(wp, json.dumps({"error": str(e)}).encode())
            except OSError: pass
            os._exit(1)
    os.close(wp)
    msg = b""
    while True:
        c = os.read(rp, 65536)
        if not c: break
        msg += c
    os.waitpid(a, 0)
    r = json.JSONDecoder().raw_decode(msg.decode("utf-8", "replace"))[0] if msg else {"error": "no answer from the sandbox"}
    if "error" in r or not os.path.exists(f"/proc/{r.get('holder', 0)}"):
        shutil.rmtree(base, ignore_errors=True); die(r.get("error", "the sandbox's first process did not stay"))
    meta.update(r)
    meta["pidns"] = os.readlink(f"/proc/{r['holder']}/ns/pid")
    json.dump(meta, open(os.path.join(base, "meta.json"), "w"))
    print(json.dumps({"ok": True, "holder": r["holder"], "skipped_mounts": r["skipped_mounts"]}))

def lo_up():
    """Bring the loopback interface up without any tool of the task image (SIOCSIFFLAGS)."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        ifr = struct.pack("16sH14s", b"lo", 0, b"")
        flags = struct.unpack("16sH14s", fcntl.ioctl(s, 0x8913, ifr))[1]
        fcntl.ioctl(s, 0x8914, struct.pack("16sH14s", b"lo", flags | 1, b""))
    finally:
        s.close()

def load(base):
    try: return json.load(open(os.path.join(base, "meta.json")))
    except Exception: die("no such sandbox")

def op_exec(base, cwd, timeout, uid, gid, command):
    m = load(base); h = m["holder"]
    if not os.path.exists(f"/proc/{h}"): die("the sandbox is gone")
    rp, wp = os.pipe()
    pid = os.fork()
    if pid == 0:
        try:
            os.close(rp)
            join_cgroup(m["cgroup"])
            rootfd = os.open(f"/proc/{h}/root", os.O_RDONLY | os.O_DIRECTORY)
            fds = [(os.open(f"/proc/{h}/ns/{n}", os.O_RDONLY), t) for n, t in (("ipc", CLONE_NEWIPC), ("uts", CLONE_NEWUTS), ("net", CLONE_NEWNET), ("pid", CLONE_NEWPID), ("mnt", CLONE_NEWNS))]
            for fd, t in fds:
                check(libc.setns(fd, t), "setns"); os.close(fd)
            os.fchdir(rootfd); os.chroot("."); os.close(rootfd)
            c = os.fork()                                                 # the child is in the sandbox's PID namespace
            if c == 0:
                os.setsid()
                os.dup2(wp, 1); os.dup2(wp, 2)
                devnull = os.open("/dev/null", os.O_RDONLY); os.dup2(devnull, 0)
                try: os.chdir(cwd or "/")
                except OSError: os.chdir("/")
                env = dict(e.split("=", 1) for e in m["environ"])
                env.setdefault("PATH", "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"); env.setdefault("HOME", "/root")
                if gid is not None: os.setgid(gid); os.setgroups([gid])
                drop_caps(m["cap_bnd"])
                if uid: os.setuid(uid)
                os.closerange(3, 256)
                sh = "/bin/bash" if os.path.exists("/bin/bash") else "/bin/sh"
                os.execve(sh, [sh, "-c", command], env)
            os.close(wp)
            t0 = time.time(); status = None
            while True:
                w, st = os.waitpid(c, os.WNOHANG)
                if w: status = st; break
                if timeout and time.time() - t0 > timeout:
                    try: os.killpg(c, signal.SIGKILL)
                    except OSError: pass
                    os.waitpid(c, 0); os._exit(124)
                time.sleep(0.02)
            os._exit(os.waitstatus_to_exitcode(status) & 0xff if status is not None else 1)
        except BaseException as e:
            try: os.write(wp, f"sandbox exec: {e}\n".encode())
            except OSError: pass
            os._exit(125)
    os.close(wp)
    out = b""; deadline = time.time() + (timeout or 3600) + 5
    while True:
        r, _, _ = select.select([rp], [], [], 0.5)
        if r:
            c = os.read(rp, 65536)
            if not c: break
            out += c
            if len(out) > 4_000_000: out = out[-2_000_000:]
        w, st = os.waitpid(pid, os.WNOHANG)
        if w:
            # the command has ended; a background process it left may still hold the pipe: take what is there and go
            while select.select([rp], [], [], 0.2)[0]:
                c = os.read(rp, 65536)
                if not c: break
                out += c
            print(json.dumps({"ok": True, "exit_code": os.waitstatus_to_exitcode(st), "output": out.decode("utf-8", "replace")[-200000:]})); return
        if time.time() > deadline:
            try: os.kill(pid, signal.SIGKILL)
            except OSError: pass
            print(json.dumps({"ok": True, "exit_code": 124, "output": out.decode("utf-8", "replace")[-200000:] + "\ntimed out"})); return
    w, st = os.waitpid(pid, 0)
    print(json.dumps({"ok": True, "exit_code": os.waitstatus_to_exitcode(st), "output": out.decode("utf-8", "replace")[-200000:]}))

def op_ps(base):
    m = load(base)
    print(json.dumps({"ok": True, "processes": [p for p in procs_in_pidns(m["pidns"]) if p["host_pid"] != m["holder"]]}))

def is_whiteout(st): return stat.S_ISCHR(st.st_mode) and st.st_rdev == 0
def is_opaque(path):
    try: return os.getxattr(path, "trusted.overlay.opaque", follow_symlinks=False) == b"y"
    except OSError: return False

def walk_upper(upper):
    """(relative path, kind) with kind in deleted / dir / opaque_dir / file / symlink / other, parents first."""
    for root, dirs, files in os.walk(upper):
        for n in sorted(dirs + files):
            p = os.path.join(root, n); rel = os.path.relpath(p, upper); st = os.lstat(p)
            if is_whiteout(st): yield rel, "deleted"
            elif stat.S_ISDIR(st.st_mode): yield rel, "opaque_dir" if is_opaque(p) else "dir"
            elif stat.S_ISLNK(st.st_mode): yield rel, "symlink"
            elif stat.S_ISREG(st.st_mode): yield rel, "file"
            else: yield rel, "other"

def op_diff(cpid, base, max_bytes):
    upper = os.path.join(base, "upper"); lower = f"/proc/{cpid}/root"
    changes, patch, size = [], [], 0
    for rel, kind in walk_upper(upper):
        if kind == "dir": continue
        lp = os.path.join(lower, rel); existed = os.path.lexists(lp)
        what = "deleted" if kind == "deleted" else ("modified" if existed else "added")
        if kind == "deleted" and not existed: continue
        e = {"path": "/" + rel, "change": what, "kind": kind}
        if kind == "file":
            e["bytes"] = os.path.getsize(os.path.join(upper, rel))
            try:
                new = open(os.path.join(upper, rel), "rb").read(262144) if e["bytes"] <= 262144 else None
                old = open(lp, "rb").read(262144) if existed and os.path.isfile(lp) and os.path.getsize(lp) <= 262144 else (b"" if not existed else None)
                if new is not None and old is not None and b"\0" not in new and b"\0" not in old:
                    d = "".join(difflib.unified_diff(old.decode("utf-8", "replace").splitlines(True), new.decode("utf-8", "replace").splitlines(True), "a/" + rel, "b/" + rel, n=2))
                    if d and size + len(d) <= max_bytes: patch.append(d); size += len(d); e["in_patch"] = True
                    elif d: e["in_patch"] = False
            except OSError:
                pass
        changes.append(e)
    print(json.dumps({"ok": True, "changes": changes, "patch": "".join(patch)}))

def kill_holder(m):
    h = m["holder"]; live = [p for p in procs_in_pidns(m["pidns"]) if p["host_pid"] != h]
    try: os.kill(h, signal.SIGKILL)                    # PID 1 of the namespace: the kernel kills everything in it
    except OSError: pass
    for _ in range(100):
        if not procs_in_pidns(m["pidns"]): break
        time.sleep(0.05)
    return live

def copy_meta(src, dst, st):
    try: os.lchown(dst, st.st_uid, st.st_gid)
    except OSError: pass
    if not stat.S_ISLNK(st.st_mode):
        try: os.chmod(dst, stat.S_IMODE(st.st_mode))
        except OSError: pass
        try: os.utime(dst, ns=(st.st_atime_ns, st.st_mtime_ns))
        except OSError: pass

def rm(path):
    if os.path.isdir(path) and not os.path.islink(path): shutil.rmtree(path, ignore_errors=True)
    else:
        try: os.unlink(path)
        except OSError: pass

def op_adopt(cpid, base):
    """The sandbox's changes become the container's: its processes are ended first (they are not carried over)."""
    m = load(base); live = kill_holder(m)
    upper = os.path.join(base, "upper"); root = f"/proc/{cpid}/root"
    n = {"written": 0, "deleted": 0, "dirs": 0, "skipped": 0}
    for rel, kind in walk_upper(upper):
        src = os.path.join(upper, rel); dst = os.path.join(root, rel); st = os.lstat(src)
        if rel.split(os.sep)[0] in ("proc", "sys", "dev"): n["skipped"] += 1; continue
        try:
            if kind == "deleted":
                if os.path.lexists(dst): rm(dst); n["deleted"] += 1
            elif kind in ("dir", "opaque_dir"):
                if kind == "opaque_dir" and os.path.lexists(dst): rm(dst)
                if os.path.lexists(dst) and not os.path.isdir(dst): rm(dst)
                if not os.path.isdir(dst): os.makedirs(dst)
                copy_meta(src, dst, st); n["dirs"] += 1
            elif kind == "symlink":
                if os.path.lexists(dst): rm(dst)
                os.symlink(os.readlink(src), dst); copy_meta(src, dst, st); n["written"] += 1
            elif kind == "file":
                if os.path.lexists(dst) and (os.path.isdir(dst) or os.path.islink(dst)): rm(dst)
                shutil.copyfile(src, dst, follow_symlinks=False); copy_meta(src, dst, st); n["written"] += 1
            else:
                n["skipped"] += 1
        except OSError:
            n["skipped"] += 1
    print(json.dumps({"ok": True, **n, "processes_ended": live}))

def op_drop(base):
    if not os.path.isdir(base): print(json.dumps({"ok": True, "absent": True})); return
    try: m = json.load(open(os.path.join(base, "meta.json")))
    except Exception: m = None
    live = kill_holder(m) if m else []
    left = procs_in_pidns(m["pidns"]) if m else []
    shutil.rmtree(base, ignore_errors=True)
    print(json.dumps({"ok": True, "processes_ended": len(live), "processes_left": len(left), "removed": not os.path.exists(base)}))

if __name__ == "__main__":
    a = sys.argv[1:]
    def opt(name, default=None):
        if name in a:
            i = a.index(name); v = a[i + 1]; del a[i:i + 2]; return v
        return default
    try:
        op = a.pop(0)
        if op == "probe": op_probe(int(a[0]))
        elif op == "create": net = opt("--net", "none"); src = opt("--from"); op_create(int(a[0]), a[1], net, src)
        elif op == "exec":
            i = a.index("--"); head, cmd = a[:i], a[i + 1]; a[:] = head
            cwd = opt("--cwd"); timeout = float(opt("--timeout", "0")); uid = opt("--uid"); gid = opt("--gid")
            op_exec(a[0], cwd, timeout, int(uid) if uid else None, int(gid) if gid else None, cmd)
        elif op == "ps": op_ps(a[0])
        elif op == "diff": mb = int(opt("--max-bytes", "200000")); op_diff(int(a[0]), a[1], mb)
        elif op == "adopt": op_adopt(int(a[0]), a[1])
        elif op == "drop": op_drop(a[0])
        else: die("unknown operation")
    except SystemExit: raise
    except BaseException as e:
        die(f"{type(e).__name__}: {e}")
