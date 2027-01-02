"""A VM of its own for a session that needs one: QEMU/KVM in a container (docker group, no change to the host).

  create    -> a thin disk over one prepared base image
  save      -> memory and devices go to a file and QEMU exits: the VM holds no RAM and no CPU
  restore   -> continues exactly where it was (processes, open files, memory)
  creds     -> files a person put in the owner's vault, copied into a VM on request

Control is through two Unix sockets per VM (QMP and the QEMU guest agent): no port, no SSH, no key.
Also a command: python3 vm.py {prepare,list,run,save,restore,stop,destroy,share,cred-add,reap} ...
"""
from __future__ import annotations

import base64
import contextlib
import fcntl
import json
import os
import re
import secrets
import shlex
import shutil
import struct
import zlib
import socket
import subprocess
import sys
import time

HOME = os.environ.get("HOUSHO_VM_HOME") or os.path.join(os.environ.get("HOUSHO_HOME") or os.path.expanduser("~/.housho"), "vm")
IMAGE = os.environ.get("HOUSHO_VM_IMAGE", "housho-vm-host:latest")
MEM_MB = int(os.environ.get("HOUSHO_VM_MEM_MB", "2048"))
CPUS = int(os.environ.get("HOUSHO_VM_CPUS", "2"))
MAX_GB = float(os.environ.get("HOUSHO_VM_MAX_GB", "32"))       # memory all running VMs may hold; the least used are saved first
DISK_GB = int(os.environ.get("HOUSHO_VM_DISK_GB", "20"))
_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._@-]{0,127}$")


class VMError(Exception):
    pass


def _check(*names: str) -> None:
    for n in names:
        if not _NAME.match(n or "") or ".." in n:
            raise VMError(f"invalid name {n!r}")


def _mkdir(*parts: str) -> str:
    path = os.path.join(*parts)
    os.makedirs(path, mode=0o700, exist_ok=True)
    return path


def audit(owner: str, name: str, action: str, detail: str = "") -> None:
    """Who did what to which VM. Commands are recorded, their output and file contents are not."""
    _mkdir(HOME)
    fd = os.open(os.path.join(HOME, "audit.jsonl"), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    with os.fdopen(fd, "a", encoding="utf-8") as f:
        f.write(json.dumps({"t": int(time.time()), "owner": owner, "vm": name, "action": action, "detail": detail[:500]}, ensure_ascii=False) + "\n")


def _docker(*args: str, check: bool = True, timeout: int = 600) -> subprocess.CompletedProcess:
    r = subprocess.run(["docker", *args], capture_output=True, text=True, timeout=timeout)
    if check and r.returncode:
        raise VMError(f"docker {args[0]} failed: {r.stderr.strip()[-400:]}")
    return r


def _run_args(vmdir: str, mem_mb: int) -> list:
    return ["--device", "/dev/kvm", "--group-add", str(os.stat("/dev/kvm").st_gid), "--user", f"{os.getuid()}:{os.getgid()}", "--cap-drop", "ALL",
            "--security-opt", "no-new-privileges", "--pids-limit", "256", "--memory", f"{mem_mb + 768}m",
            "-v", f"{vmdir}:/vm", "-v", f"{_mkdir(HOME, 'base')}:/base:ro"]


def _qemu(mem_mb: int, cpus: int, network: bool, incoming: bool, desktop: bool = False) -> list:
    # a desktop has a screen, served only on a Unix socket in the VM's own directory; the others have none
    screen = ["-vga", "std", "-vnc", "unix:/vm/sock/vnc", "-usb", "-device", "usb-tablet"] if desktop else ["-display", "none"]
    return ["qemu-system-x86_64", "-enable-kvm", "-cpu", "host", "-smp", str(cpus), "-m", str(mem_mb), *screen,
            "-drive", "file=/vm/disk.qcow2,if=virtio", "-drive", "file=/vm/seed.iso,if=virtio,format=raw,readonly=on",
            "-nic", "user,model=virtio-net-pci" + ("" if network else ",restrict=on"),
            "-serial", "file:/vm/console.log", "-qmp", "unix:/vm/sock/qmp,server=on,wait=off",
            "-chardev", "socket,path=/vm/sock/qga,server=on,wait=off,id=qga", "-device", "virtio-serial",
            "-device", "virtserialport,chardev=qga,name=org.qemu.guest_agent.0"] + (["-incoming", "exec:cat /vm/state"] if incoming else [])


class _Wire:
    """One JSON request/reply at a time over a Unix socket (QMP or the guest agent)."""

    def __init__(self, path: str, timeout: float = 30):
        self.s = socket.socket(socket.AF_UNIX)
        self.s.settimeout(timeout)
        fd = os.open(os.path.dirname(path), os.O_PATH)            # a socket path may be at most 107 bytes; this one always is
        try:
            self.s.connect(f"/proc/self/fd/{fd}/{os.path.basename(path)}")
        finally:
            os.close(fd)
        self.f = self.s.makefile("rwb")

    def send(self, command: str, **arguments) -> None:
        self.f.write(json.dumps({"execute": command, **({"arguments": arguments} if arguments else {})}).encode() + b"\n")
        self.f.flush()

    def reply(self):
        while True:
            line = self.f.readline()
            if not line:
                raise VMError("the VM closed the control socket")
            d = json.loads(line.lstrip(b"\xff"))
            if "error" in d:
                raise VMError(d["error"].get("desc", "control command failed"))
            if "return" in d:
                return d["return"]

    def call(self, command: str, **arguments):
        self.send(command, **arguments)
        return self.reply()

    def close(self) -> None:
        with contextlib.suppress(OSError):
            self.f.close()
            self.s.close()


class VM:
    def __init__(self, owner: str, name: str):
        _check(owner, name)
        self.owner, self.name = owner, name
        self.dir = os.path.join(HOME, "vms", owner, name)
        self.container = "housho-vm-" + re.sub(r"[^A-Za-z0-9_.-]", "-", f"{owner}-{name}")[:100]

    # ---- state
    def meta(self) -> dict:
        try:
            with open(os.path.join(self.dir, "meta.json"), encoding="utf-8") as f:
                return json.load(f)
        except (OSError, ValueError):
            return {}

    def _set(self, **kv) -> None:
        m = {**self.meta(), **kv}
        tmp = os.path.join(self.dir, "meta.json.tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(m, f)
        os.replace(tmp, os.path.join(self.dir, "meta.json"))

    def state(self) -> str:
        if not os.path.exists(os.path.join(self.dir, "disk.qcow2")):
            return "absent"
        if _docker("ps", "-q", "--filter", f"name=^{self.container}$").stdout.strip():
            return "running"
        return "saved" if os.path.exists(os.path.join(self.dir, "state")) else "stopped"

    @contextlib.contextmanager
    def lock(self):
        _mkdir(HOME, "locks")
        with open(os.path.join(HOME, "locks", self.container), "w") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            yield

    # ---- lifecycle (callers hold the lock)
    def _create(self, mem_mb: int = 0, cpus: int = CPUS, network: bool = True, desktop: bool = False) -> None:
        mem_mb = mem_mb or (max(MEM_MB, 4096) if desktop else MEM_MB)
        image = "desktop.qcow2" if desktop else "base.qcow2"
        if not os.path.exists(os.path.join(HOME, "base", image)):
            raise VMError(f"no {image} yet: run `python3 vm.py {'prepare-desktop' if desktop else 'prepare <ubuntu cloud image>'}` once")
        _mkdir(HOME, "vms", self.owner)
        _mkdir(self.dir, "sock")
        with open(os.path.join(self.dir, "user-data"), "w") as f:
            f.write("#cloud-config\n")
        with open(os.path.join(self.dir, "meta-data"), "w") as f:
            f.write(f"instance-id: {self.container}\nlocal-hostname: vm\n")
        _docker("run", "--rm", *_run_args(self.dir, mem_mb), IMAGE, "sh", "-c",
                f"cloud-localds /vm/seed.iso /vm/user-data /vm/meta-data && qemu-img create -q -f qcow2 -F qcow2 -b /base/{image} /vm/disk.qcow2 {DISK_GB}G")
        self._set(mem_mb=mem_mb, cpus=cpus, network=network, desktop=desktop, created=time.time(), last_used=time.time())
        audit(self.owner, self.name, "create", f"mem={mem_mb} network={network}")

    def _launch(self, incoming: bool) -> None:
        m = self.meta()
        for s in ("qmp", "qga", "vnc"):
            with contextlib.suppress(OSError):
                os.unlink(os.path.join(self.dir, "sock", s))
        make_room(m["mem_mb"], keep=self.container)
        _docker("rm", "-f", self.container, check=False)
        _docker("run", "-d", "--name", self.container, "--label", "housho-vm=1", "--label", f"housho-vm-home={HOME}",
                *_run_args(self.dir, m["mem_mb"]), IMAGE, *_qemu(m["mem_mb"], m["cpus"], m["network"], incoming, m.get("desktop", False)))

    def _wire(self, which: str, wait: float = 120) -> _Wire:
        """The control socket, once the VM answers on it."""
        end, path = time.time() + wait, os.path.join(self.dir, "sock", which)
        while True:
            try:
                w = _Wire(path, 5)
                if which == "qmp":
                    json.loads(w.f.readline())                 # greeting
                    w.call("qmp_capabilities")
                else:
                    token = int(time.time() * 1000) & 0x7FFFFFFF
                    w.send("guest-sync", id=token)
                    while w.reply() != token:
                        pass
                w.s.settimeout(60)
                return w
            except (OSError, ValueError, VMError) as e:
                if time.time() > end or self.state() != "running":
                    raise VMError(f"the VM does not answer ({which}): {e}; see {self.dir}/console.log")
                time.sleep(0.5)

    def _restore(self) -> None:
        self._launch(incoming=True)
        q = self._wire("qmp")
        try:
            end = time.time() + 600
            while q.call("query-status")["status"] == "inmigrate":
                if time.time() > end:
                    raise VMError("restore did not finish")
                time.sleep(0.2)
            q.call("cont")
        finally:
            q.close()
        os.replace(os.path.join(self.dir, "state"), os.path.join(self.dir, "state.used"))    # never restore a state twice
        os.unlink(os.path.join(self.dir, "state.used"))
        g = self._wire("qga")
        try:
            g.call("guest-exec", path="/bin/date", arg=["-s", f"@{time.time():.3f}"])   # its clock stopped while it was saved
            time.sleep(0.3)
        finally:
            g.close()
        audit(self.owner, self.name, "restore")

    def _ensure(self) -> None:
        s = self.state()
        if s == "absent":
            self._create()
            s = "stopped"
        if s == "saved":
            self._restore()
        elif s == "stopped":
            self._launch(incoming=False)
            self._wire("qga", 240).close()
            audit(self.owner, self.name, "start")

    def _save(self) -> None:
        if self.state() != "running":
            return
        q = self._wire("qmp")
        try:
            q.call("stop")
            q.call("migrate-set-parameters", **{"max-bandwidth": 1 << 40})
            q.call("migrate", uri="exec:cat > /vm/state.tmp")
            end = time.time() + 600
            while True:
                s = q.call("query-migrate").get("status")
                if s == "completed":
                    break
                if s in ("failed", "cancelled") or time.time() > end:
                    q.call("cont")
                    raise VMError("saving the memory failed; the VM keeps running")
                time.sleep(0.2)
            os.chmod(os.path.join(self.dir, "state.tmp"), 0o600)
            os.replace(os.path.join(self.dir, "state.tmp"), os.path.join(self.dir, "state"))
            with contextlib.suppress(VMError, OSError):
                q.call("quit")
        finally:
            q.close()
        _docker("wait", self.container, check=False, timeout=60)
        _docker("rm", "-f", self.container, check=False)
        audit(self.owner, self.name, "save", f"{os.path.getsize(os.path.join(self.dir, 'state')) >> 20} MB")

    # ---- what callers use
    def ensure(self, **create) -> None:
        with self.lock():
            if self.state() == "absent" and any(create.values()):
                self._create(**create)
            self._ensure()

    def viewed(self) -> float:
        """When a person last had the screen open."""
        try:
            return os.path.getmtime(os.path.join(self.dir, "viewing"))
        except OSError:
            return 0

    def save(self, unless_viewed: bool = False) -> None:
        with self.lock():
            if not (unless_viewed and time.time() - self.viewed() < 120):   # not under the hands of someone logging in
                self._save()

    def desk_token(self, new: bool = False) -> str:
        """The secret in the address of this VM's screen. Whoever has it can see and use the screen."""
        path = os.path.join(self.dir, "desk.token")
        if not self.meta().get("desktop"):
            raise VMError("this VM has no desktop")
        if new or not os.path.exists(path):
            with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w") as f:
                f.write(secrets.token_urlsafe(32))
            audit(self.owner, self.name, "desk-url", "issued")
        with open(path) as f:
            return f.read().strip()

    def screen(self) -> bytes:
        """What the screen shows now, as a PNG. Taken by QEMU: nothing in the guest is asked."""
        if not self.meta().get("desktop"):
            raise VMError("this VM has no desktop")
        shot = os.path.join(self.dir, "shot.ppm")
        for tries in range(30):
            with self.lock():
                q = _Wire(os.path.join(self.dir, "sock", "qmp"))
                try:
                    q.call("qmp_capabilities")
                    q.call("screendump", filename="/vm/shot.ppm")
                finally:
                    q.close()
                with open(shot, "rb") as f:
                    ppm = f.read()
                os.remove(shot)
            if len(set(ppm[-30000:])) > 1 or len(set(ppm[20:30020])) > 1:      # a desktop still starting is all black
                break
            time.sleep(2)
        return ppm_to_png(ppm)

    def input(self, action: str, x: int = 0, y: int = 0, text: str = "", key: str = "") -> None:
        """One thing a person would do with mouse and keyboard, by xdotool in the guest."""
        at = ["mousemove", str(int(x)), str(int(y))]
        args = {"click": at + ["click", "1"], "double_click": at + ["click", "--repeat", "2", "1"], "right_click": at + ["click", "3"],
                "move": at, "scroll_down": at + ["click", "--repeat", "4", "5"], "scroll_up": at + ["click", "--repeat", "4", "4"],
                "type": ["type", "--delay", "20", "--", text], "key": ["key", "--", key]}.get(action)
        if args is None:
            raise VMError(f"unknown screen action: {action}")
        code, out = self.run("LANG=C.UTF-8 DISPLAY=:0 xdotool " + " ".join(shlex.quote(a) for a in args), timeout=60, record=False)
        audit(self.owner, self.name, "input", action)              # never what was typed
        if code != 0:
            raise VMError(f"input failed: {out[:300]}")

    def stop(self) -> None:
        """Power off, dropping memory and any saved state. The disk stays."""
        with self.lock():
            _docker("rm", "-f", self.container, check=False)
            with contextlib.suppress(OSError):
                os.unlink(os.path.join(self.dir, "state"))
            audit(self.owner, self.name, "stop")

    def destroy(self) -> None:
        self.stop()
        with self.lock():
            shutil.rmtree(self.dir, ignore_errors=True)
            audit(self.owner, self.name, "destroy")

    def run(self, command: str, timeout: int = 120, stdin: bytes | None = None, record: bool = True) -> tuple[int, str]:
        """Run in the VM as the user `agent` (which has sudo there). Creates, starts or restores the VM as needed."""
        with self.lock():
            self._ensure()
            self._set(last_used=time.time())
            if record:
                audit(self.owner, self.name, "run", command)
            g = self._wire("qga")
            try:
                extra = {"input-data": base64.b64encode(stdin).decode()} if stdin is not None else {}
                pid = g.call("guest-exec", path="/usr/bin/timeout", arg=["-k", "5", str(int(timeout)), "runuser", "-l", "agent", "-c", command],
                             **{"capture-output": True}, **extra)["pid"]
                end = time.time() + timeout + 30
                while True:
                    r = g.call("guest-exec-status", pid=pid)
                    if r["exited"]:
                        break
                    if time.time() > end:
                        raise VMError("the command did not end")
                    time.sleep(0.2)
            finally:
                g.close()
            self._set(last_used=time.time())
            out = base64.b64decode(r.get("out-data", "")) + base64.b64decode(r.get("err-data", ""))
            return r.get("exitcode", -1), out[-200_000:].decode(errors="replace")

    def share_credentials(self) -> list:
        """Copy the owner's vault into this VM's /home/agent. A person asks for this; the model has no tool for it."""
        copied = []
        for rel, path in vault(self.owner):
            with open(path, "rb") as f:
                data = f.read()
            q = "'" + rel.replace("'", "'\\''") + "'"
            code, out = self.run(f"umask 077; mkdir -p -- \"$(dirname -- {q})\" && cat > {q}", stdin=data, record=False)
            if code:
                raise VMError(f"could not copy {rel}: {out[-200:]}")
            copied.append(rel)
        audit(self.owner, self.name, "share-credentials", ", ".join(copied))
        return copied


# ---- the vault: one directory per owner, filled by a person
def vault(owner: str) -> list:
    _check(owner)
    root, out = os.path.join(HOME, "creds", owner), []
    for d, _, names in os.walk(root):
        out += [(os.path.relpath(os.path.join(d, n), root), os.path.join(d, n)) for n in names if not os.path.islink(os.path.join(d, n))]
    return sorted(out)


def vault_add(owner: str, source: str, rel: str) -> str:
    _check(owner)
    rel = os.path.normpath(rel)
    if os.path.isabs(rel) or rel.startswith("..") or rel == ".":
        raise VMError("the destination is a path inside the VM user's home")
    dest = os.path.join(HOME, "creds", owner, rel)
    os.makedirs(os.path.dirname(dest), mode=0o700, exist_ok=True)
    with open(source, "rb") as f, os.fdopen(os.open(dest, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "wb") as g:
        g.write(f.read())
    audit(owner, "-", "cred-add", rel)
    return dest


# ---- all VMs
def all_vms(owner: str | None = None) -> list:
    root, out = os.path.join(HOME, "vms"), []
    for o in sorted(os.listdir(root)) if os.path.isdir(root) else []:
        if owner and o != owner:
            continue
        for n in sorted(os.listdir(os.path.join(root, o))):
            vm = VM(o, n)
            m, s = vm.meta(), vm.state()
            if s != "absent":
                out.append({"owner": o, "name": n, "state": s, "mem_mb": m.get("mem_mb"), "network": m.get("network"), "desktop": m.get("desktop", False),
                            "last_used": max(m.get("last_used", 0), vm.viewed())})
    return out


def make_room(mem_mb: int, keep: str = "") -> None:
    """Before a VM takes memory: save the ones used longest ago until all fit in HOUSHO_VM_MAX_GB."""
    running = [v for v in all_vms() if v["state"] == "running" and VM(v["owner"], v["name"]).container != keep]
    used = sum(v["mem_mb"] for v in running)
    for v in sorted(running, key=lambda v: v["last_used"]):
        if used + mem_mb <= MAX_GB * 1024:
            break
        vm = VM(v["owner"], v["name"])
        with open(os.path.join(HOME, "locks", vm.container), "a") as f:
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)      # one that is running a command is left alone
            except OSError:
                continue
            vm._save()
            used -= v["mem_mb"]
    if used + mem_mb > MAX_GB * 1024:
        raise VMError(f"the running VMs are all busy and another would pass HOUSHO_VM_MAX_GB={MAX_GB:g}")


def reap(idle_s: float) -> list:
    saved = []
    for v in all_vms():
        if v["state"] == "running" and time.time() - v["last_used"] >= idle_s:
            VM(v["owner"], v["name"]).save()
            saved.append(f"{v['owner']}/{v['name']}")
    return saved


def prepare(cloud_image: str) -> None:
    """Once: boot an Ubuntu cloud image, add the guest agent and the `agent` user, keep the result as the base."""
    base = _mkdir(HOME, "base")
    work = _mkdir(HOME, "prepare")
    _mkdir(work, "sock")
    shutil.copyfile(cloud_image, os.path.join(work, "cloud.img"))
    with open(os.path.join(work, "user-data"), "w") as f:
        f.write("#cloud-config\nusers:\n  - name: agent\n    shell: /bin/bash\n    sudo: 'ALL=(ALL) NOPASSWD:ALL'\n    lock_passwd: true\n"
                "package_update: true\npackages: [qemu-guest-agent]\n"
                "runcmd:\n  - [systemctl, start, qemu-guest-agent]\n  - [sh, -c, 'dpkg -s qemu-guest-agent >/dev/null && echo HOUSHO-BASE-OK > /dev/ttyS0']\n"
                "power_state: {mode: poweroff, delay: now}\n")
    with open(os.path.join(work, "meta-data"), "w") as f:
        f.write("instance-id: housho-base\nlocal-hostname: vm\n")
    _docker("run", "--rm", *_run_args(work, MEM_MB), IMAGE, "sh", "-c",
            f"cloud-localds /vm/seed.iso /vm/user-data /vm/meta-data && qemu-img create -q -f qcow2 -F qcow2 -b /vm/cloud.img /vm/disk.qcow2 {DISK_GB}G && "
            + " ".join(_qemu(MEM_MB, CPUS, True, False)), timeout=900)
    with open(os.path.join(work, "console.log"), errors="replace") as f:
        if "HOUSHO-BASE-OK" not in f.read():
            raise VMError(f"preparing the base failed; see {work}/console.log")
    _docker("run", "--rm", *_run_args(work, MEM_MB), "-v", f"{base}:/out", IMAGE, "qemu-img", "convert", "-O", "qcow2", "/vm/disk.qcow2", "/out/base.qcow2", timeout=900)
    shutil.rmtree(work)


def ppm_to_png(ppm: bytes) -> bytes:
    m = re.match(rb"P6\s+(\d+)\s+(\d+)\s+255\s", ppm)
    if not m:
        raise VMError("unexpected screen dump")
    w, h = int(m.group(1)), int(m.group(2))
    rows = b"".join(b"\x00" + ppm[m.end() + y * w * 3:m.end() + (y + 1) * w * 3] for y in range(h))

    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(rows, 6)) + chunk(b"IEND", b"")


DESKTOP_SETUP = r"""#cloud-config
package_update: true
packages: [xserver-xorg-core, xserver-xorg-legacy, xserver-xorg-input-libinput, xinit, x11-xserver-utils, openbox, xdotool, fonts-noto-cjk, fonts-noto-color-emoji, python3-pip, curl, dbus-x11]
write_files:
  - path: /etc/X11/Xwrapper.config
    content: "allowed_users=anybody\nneeds_root_rights=yes\n"
  - path: /etc/housho-xinitrc
    permissions: "0755"
    content: |
      #!/bin/sh
      xrandr -s 1280x800 2>/dev/null
      xset s off -dpms
      openbox &
      # a profile of its own: its logins stay on this disk
      while true; do google-chrome --user-data-dir=$HOME/chrome-profile --no-first-run --no-default-browser-check --password-store=basic --start-maximized; sleep 2; done
  - path: /etc/systemd/system/housho-desktop.service
    content: |
      [Unit]
      After=systemd-user-sessions.service
      [Service]
      User=agent
      PAMName=login
      TTYPath=/dev/tty7
      StandardInput=tty
      ExecStart=/usr/bin/xinit /etc/housho-xinitrc -- :0 vt7 -nolisten tcp -keeptty
      Restart=always
      [Install]
      WantedBy=multi-user.target
runcmd:
  - [sh, -c, 'apt-get install -y linux-modules-extra-$(uname -r) || true']
  - [sh, -c, 'curl -fsSL -o /tmp/chrome.deb https://dl.google.com/linux/direct/google-chrome-stable_current_amd64.deb && apt-get install -y /tmp/chrome.deb && rm /tmp/chrome.deb']
  - [systemctl, enable, housho-desktop.service]
  - [sh, -c, 'command -v google-chrome >/dev/null && command -v xdotool >/dev/null && echo HOUSHO-DESKTOP-OK > /dev/ttyS0']
power_state: {mode: poweroff, delay: now}
"""


def prepare_desktop() -> None:
    """Once, after prepare: the base plus a desktop and Google Chrome."""
    base = os.path.join(HOME, "base")
    work = _mkdir(HOME, "prepare-desktop")
    _mkdir(work, "sock")
    with open(os.path.join(work, "user-data"), "w") as f:
        f.write(DESKTOP_SETUP)
    with open(os.path.join(work, "meta-data"), "w") as f:
        f.write("instance-id: housho-desktop\nlocal-hostname: vm\n")
    _docker("run", "--rm", *_run_args(work, 4096), IMAGE, "sh", "-c",
            f"cloud-localds /vm/seed.iso /vm/user-data /vm/meta-data && qemu-img create -q -f qcow2 -F qcow2 -b /base/base.qcow2 /vm/disk.qcow2 {DISK_GB}G && "
            + " ".join(_qemu(4096, 4, True, False)), timeout=1800)
    with open(os.path.join(work, "console.log"), errors="replace") as f:
        if "HOUSHO-DESKTOP-OK" not in f.read():
            raise VMError(f"preparing the desktop failed; see {work}/console.log")
    _docker("run", "--rm", *_run_args(work, MEM_MB), "-v", f"{base}:/out", IMAGE, "qemu-img", "convert", "-O", "qcow2", "/vm/disk.qcow2", "/out/desktop.qcow2", timeout=900)
    shutil.rmtree(work)


def main(argv: list) -> int:
    if not argv:
        print(__doc__)
        return 2
    cmd, rest = argv[0], argv[1:]
    try:
        if cmd == "prepare":
            prepare(rest[0])
        elif cmd == "prepare-desktop":
            prepare_desktop()
        elif cmd == "create":                                      # create <owner> <name> [--desktop]
            VM(rest[0], rest[1]).ensure(desktop="--desktop" in rest)
        elif cmd == "url":                                         # url <owner> <name> [--new]: the screen's secret address (vm_desk.py)
            print(f"/d/{VM(rest[0], rest[1]).desk_token(new='--new' in rest)}/")
        elif cmd == "list":
            print(json.dumps(all_vms(), indent=1))
        elif cmd == "run":
            code, out = VM(rest[0], rest[1]).run(" ".join(rest[2:]))
            print(out, end="")
            return code
        elif cmd in ("save", "restore", "stop", "destroy"):
            vm = VM(rest[0], rest[1])
            vm.ensure() if cmd == "restore" else getattr(vm, cmd)()
        elif cmd == "share":
            print("\n".join(VM(rest[0], rest[1]).share_credentials()))
        elif cmd == "cred-add":
            print(vault_add(rest[0], rest[1], rest[2]))
        elif cmd == "reap":
            print("\n".join(reap(float(rest[0]) if rest else 600)))
        else:
            print(__doc__)
            return 2
    except (VMError, IndexError) as e:
        print(f"vm: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
