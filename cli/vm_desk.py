"""The screen of one VM in a web page, at an address only its owner was given: /d/<secret>/ . Nothing else is served - no list,
no command, no delete. Listens on 127.0.0.1; putting it on a private network is a separate, deliberate step.
Needs the noVNC files in $HOUSHO_VM_HOME/base/novnc (or $HOUSHO_NOVNC).
"""
import argparse
import base64
import contextlib
import hashlib
import hmac
import mimetypes
import os
import re
import socket
import struct
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import quote, unquote, urlsplit

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vm as V  # noqa: E402

NOVNC = os.environ.get("HOUSHO_NOVNC") or os.path.join(V.HOME, "base", "novnc")


def find(token: str):
    """The VM this secret opens, or None."""
    if not re.fullmatch(r"[A-Za-z0-9_-]{32,}", token):
        return None
    for v in V.all_vms():
        vm = V.VM(v["owner"], v["name"])
        with contextlib.suppress(OSError):
            with open(os.path.join(vm.dir, "desk.token")) as f:
                if hmac.compare_digest(f.read().strip(), token):
                    return vm
    return None


def read_exact(f, n: int) -> bytes:
    data = f.read(n)
    if data is None or len(data) < n:
        raise OSError("closed")
    return data


def bridge(vm, rfile, wfile, conn) -> None:
    """WebSocket binary frames <-> the VM's VNC socket."""
    vnc = socket.socket(socket.AF_UNIX)
    fd = os.open(os.path.join(vm.dir, "sock"), os.O_PATH)
    try:
        vnc.connect(f"/proc/self/fd/{fd}/vnc")
    finally:
        os.close(fd)
    write_lock, done = threading.Lock(), threading.Event()
    mark = os.path.join(vm.dir, "viewing")

    def frame(op: int, data: bytes) -> None:
        n = len(data)
        head = bytes([0x80 | op]) + (bytes([n]) if n < 126 else bytes([126]) + struct.pack(">H", n) if n < 65536 else bytes([127]) + struct.pack(">Q", n))
        with write_lock:
            wfile.write(head + data)
            wfile.flush()

    def from_vm() -> None:
        with contextlib.suppress(OSError):
            while not done.is_set():
                data = vnc.recv(65536)
                if not data:
                    break
                frame(2, data)
        with contextlib.suppress(OSError):
            conn.shutdown(socket.SHUT_RDWR)

    def keep() -> None:                          # while someone looks, the VM is not saved away
        while True:
            with open(mark, "a"):
                os.utime(mark)
            if done.wait(20):
                return
    threading.Thread(target=from_vm, daemon=True).start()
    threading.Thread(target=keep, daemon=True).start()
    V.audit(vm.owner, vm.name, "desk-open")
    try:
        while True:
            b0, b1 = read_exact(rfile, 2)
            n = b1 & 0x7F
            if n == 126:
                n = struct.unpack(">H", read_exact(rfile, 2))[0]
            elif n == 127:
                n = struct.unpack(">Q", read_exact(rfile, 8))[0]
            if not b1 & 0x80 or n > 1 << 20:
                break                                            # a client masks its frames and sends small ones
            key, data = read_exact(rfile, 4), read_exact(rfile, n)
            data = bytes(c ^ key[i & 3] for i, c in enumerate(data))
            op = b0 & 0x0F
            if op == 8:
                break
            if op == 9:
                frame(10, data)
            elif op in (0, 1, 2):
                vnc.sendall(data)
    except (OSError, ValueError):
        pass
    finally:
        done.set()
        vnc.close()
        V.audit(vm.owner, vm.name, "desk-close")


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass                                     # the address is the secret: it is not written anywhere

    def _send(self, code: int, data: bytes = b"", ctype: str = "text/plain", headers=()):
        self.send_response(code)
        for k, v in (("Content-Type", ctype), ("Content-Length", str(len(data))), ("Cache-Control", "no-store"), ("Referrer-Policy", "no-referrer"),
                     ("X-Frame-Options", "DENY"), *headers):
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        m = re.fullmatch(r"/d/([A-Za-z0-9_-]+)/([^?]*)", urlsplit(self.path).path)
        vm = find(m.group(1)) if m else None
        if not vm:
            return self._send(404, b"not found")
        token, rest = m.group(1), unquote(m.group(2))
        if rest == "":
            with contextlib.suppress(V.VMError, OSError):
                vm.ensure()                      # a saved VM comes back when its owner opens it
            return self._send(302, headers=[("Location", f"vnc_lite.html?scale=true&path={quote(f'd/{token}/websockify', safe='')}")])
        if rest == "websockify":
            key = self.headers.get("Sec-WebSocket-Key")
            origin = self.headers.get("Origin")
            if not key or (origin and urlsplit(origin).netloc != self.headers.get("Host")):
                return self._send(403, b"refused")
            accept = base64.b64encode(hashlib.sha1((key + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11").encode()).digest()).decode()
            self.send_response(101)
            for k, v in (("Upgrade", "websocket"), ("Connection", "Upgrade"), ("Sec-WebSocket-Accept", accept)):
                self.send_header(k, v)
            if "binary" in (self.headers.get("Sec-WebSocket-Protocol") or ""):
                self.send_header("Sec-WebSocket-Protocol", "binary")
            self.end_headers()
            self.close_connection = True
            with contextlib.suppress(OSError):
                bridge(vm, self.rfile, self.wfile, self.connection)
            return
        root = os.path.realpath(NOVNC)
        path = os.path.realpath(os.path.join(root, rest))
        if not path.startswith(root + os.sep) or not os.path.isfile(path):
            return self._send(404, b"not found")
        with open(path, "rb") as f:
            self._send(200, f.read(), mimetypes.guess_type(path)[0] or "application/octet-stream")


def main():
    ap = argparse.ArgumentParser(prog="vm_desk", description="VM screens in a web page, by secret address, on 127.0.0.1")
    ap.add_argument("--port", type=int, default=8478)
    a = ap.parse_args()
    if not os.path.isdir(NOVNC):
        sys.exit(f"noVNC files are not at {NOVNC}")
    mimetypes.add_type("text/javascript", ".js")
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), Handler)
    print(f"http://127.0.0.1:{a.port}/d/<secret>/  (secret: python3 vm.py url <owner> <name>)", file=sys.stderr)
    srv.serve_forever()


if __name__ == "__main__":
    main()
