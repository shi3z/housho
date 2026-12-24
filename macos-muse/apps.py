"""Process と Serve: エージェントの会話と切り離して動くプロセスと Web アプリの管理。

状態はすべてファイルに置くので、HOUSHO を再起動しても一覧や停止ができる。
  ~/.museagent/processes/<id>/   meta.json, out.log, err.log, exit
  ~/.housho/apps/<name>/         app.json, public/, src/, logs/      (場所は HOUSHO_APPS_DIR で変更)
アプリは 127.0.0.1 で待ち受け、Tailscale Serve がアプリごとの HTTPS ポートで中継する (HTTP/WebSocket/SSE)。
Funnel (インターネット公開) と serve の reset は使わない。自分で設定した中継だけを外す。
"""
import collections
import contextlib
import fcntl
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
import uuid

PROC_DIR = os.path.expanduser("~/.museagent/processes")
APPS_DIR = os.path.expanduser(os.environ.get("HOUSHO_APPS_DIR", "~/.housho/apps"))
PORTS = range(18000, 19000)        # アプリの 127.0.0.1 側
TAILNET_PORTS = range(9443, 9543)  # Tailscale Serve の HTTPS 側
NAME_RE = re.compile(r"[a-z0-9][a-z0-9_-]{0,39}")
_children = {}


def _write_json(path, data):
    with open(path + ".tmp", "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=1)
    os.replace(path + ".tmp", path)


@contextlib.contextmanager
def _locked(directory):
    os.makedirs(directory, mode=0o700, exist_ok=True)
    with open(os.path.join(directory, ".lock"), "w") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        yield


# ---------------------------------------------------------------- プロセス

def _started_at(pid):
    return subprocess.run(["ps", "-o", "lstart=", "-p", str(pid)], capture_output=True, text=True).stdout.strip()


def start_process(command, cwd, directory, env=None):
    """command を独立したプロセスグループで起動し、meta を返す。終了コードは exit ファイルに残る"""
    os.makedirs(directory, mode=0o700, exist_ok=True)
    exit_path = os.path.join(directory, "exit")
    with contextlib.suppress(FileNotFoundError):
        os.remove(exit_path)
    with open(os.path.join(directory, "out.log"), "ab") as out, open(os.path.join(directory, "err.log"), "ab") as err:
        proc = subprocess.Popen(
            ["/bin/sh", "-c", '/bin/zsh -c "$1"; echo $? > "$2"', "housho", command, exit_path],
            cwd=cwd, stdin=subprocess.DEVNULL, stdout=out, stderr=err, start_new_session=True,
            env={**os.environ, "PYTHONUNBUFFERED": "1", **(env or {})})
    _children[proc.pid] = proc
    return {"command": command, "cwd": cwd, "pid": proc.pid, "lstart": _started_at(proc.pid),
            "started": time.time()}


def alive(meta):
    pid = meta.get("pid")
    if not pid:
        return False
    if pid in _children:
        _children[pid].poll()  # ゾンビを回収する
    # PID が使い回されていないかを起動時刻で確かめる
    return _started_at(pid) == meta.get("lstart") != ""


def stop_group(meta, wait=5.0):
    """子プロセスごと止める。起動した本人のグループだけが対象"""
    if not alive(meta):
        return False
    with contextlib.suppress(ProcessLookupError):
        os.killpg(meta["pid"], signal.SIGTERM)
    deadline = time.monotonic() + wait
    while time.monotonic() < deadline:
        if not alive(meta) and not _group_exists(meta["pid"]):
            return True
        time.sleep(0.1)
    with contextlib.suppress(ProcessLookupError):
        os.killpg(meta["pid"], signal.SIGKILL)
    time.sleep(0.2)
    alive(meta)
    return True


def _group_exists(pgid):
    try:
        os.killpg(pgid, 0)
        return True
    except (ProcessLookupError, PermissionError):
        return False


def _state(meta, directory):
    if alive(meta):
        return "running"
    try:
        with open(os.path.join(directory, "exit")) as f:
            return f"exited({f.read().strip()})"
    except OSError:
        return "stopped"


def read_log(path, tail=50, offset=None, grep=None):
    """ログの一部だけを返す。offset は行番号 (1始まり)、grep は正規表現"""
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            pattern = re.compile(grep) if grep else None
            lines = ((i, x.rstrip("\n")) for i, x in enumerate(f, 1))
            if pattern:
                lines = ((i, x) for i, x in lines if pattern.search(x))
            tail = max(1, min(int(tail), 500))
            if offset:
                picked = []
                for i, x in lines:
                    if i >= int(offset):
                        picked.append((i, x))
                    if len(picked) >= tail:
                        break
            else:
                picked = collections.deque(lines, maxlen=tail)
    except FileNotFoundError:
        return "(ログなし)"
    return "\n".join(f"{i}: {x[:400]}" for i, x in picked) or "(該当する行なし)"


def _load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def process_tool(tools, action, id=None, command=None, cwd=None, stream="out", tail=50, offset=None, grep=None,
                 timeout=30):
    if action == "list":
        rows = []
        for name in sorted(os.listdir(PROC_DIR) if os.path.isdir(PROC_DIR) else []):
            directory = os.path.join(PROC_DIR, name)
            if os.path.isdir(directory):
                meta = _load(os.path.join(directory, "meta.json"))
                rows.append(f"{name}  {_state(meta, directory)}  pid={meta['pid']}  {meta['command'][:80]}")
        return "\n".join(rows) or "プロセスなし"
    if action == "start":
        if not command:
            return "引数エラー: start には command が必要"
        if not tools.perms.check_bash(command):
            return "エラー: ユーザーがコマンド実行を拒否しました"
        pid_name = "p" + uuid.uuid4().hex[:6]
        directory = os.path.join(PROC_DIR, pid_name)
        work = os.path.realpath(tools._local(os.path.expanduser(cwd or ".")))
        meta = start_process(command, work, directory)
        _write_json(os.path.join(directory, "meta.json"), meta)
        time.sleep(0.3)
        return f"id={pid_name} {_state(meta, directory)} pid={meta['pid']}"
    directory = os.path.join(PROC_DIR, str(id))
    if not re.fullmatch(r"p[0-9a-f]{6}", str(id)) or not os.path.isdir(directory):
        return f"エラー: プロセス {id} はありません (action=list で確認)"
    meta = _load(os.path.join(directory, "meta.json"))
    if action == "status":
        return f"{id} {_state(meta, directory)} pid={meta['pid']} cwd={meta['cwd']}\n$ {meta['command']}"
    if action == "logs":
        return read_log(os.path.join(directory, "err.log" if stream == "err" else "out.log"), tail, offset, grep)
    if action == "wait":
        deadline = time.monotonic() + min(float(timeout), 600)
        while alive(meta) and time.monotonic() < deadline:
            if tools.cancel and tools.cancel.is_set():
                break
            time.sleep(0.2)
        return f"{id} {_state(meta, directory)}\n" + read_log(os.path.join(directory, "out.log"), 20)
    if action == "stop":
        stopped = stop_group(meta)
        return f"{id} を停止しました" if stopped else f"{id} は既に終了しています: {_state(meta, directory)}"
    return "引数エラー: action は start/list/status/logs/wait/stop"


# ---------------------------------------------------------------- Tailscale

def tailscale_bin():
    found = shutil.which("tailscale") or "/Applications/Tailscale.app/Contents/MacOS/Tailscale"
    return found if os.path.exists(found) else None


def _ts(*args, timeout=30):
    return subprocess.run([tailscale_bin(), *args], capture_output=True, text=True, timeout=timeout,
                          stdin=subprocess.DEVNULL)


def tailnet():
    """接続していれば {"dns", "ip"}、そうでなければ {"error": 理由}"""
    if not tailscale_bin():
        return {"error": "Tailscale がインストールされていない"}
    try:
        r = _ts("status", "--json", timeout=10)
        d = json.loads(r.stdout)
    except (OSError, ValueError, subprocess.TimeoutExpired) as e:
        return {"error": f"tailscale status が失敗した: {e}"}
    if d.get("BackendState") != "Running":
        return {"error": f"Tailscale が接続されていない ({d.get('BackendState')})"}
    return {"dns": d["Self"]["DNSName"].rstrip("."), "ip": d["Self"]["TailscaleIPs"][0]}


def serve_config():
    r = _ts("serve", "status", "--json", timeout=10)
    if r.returncode:
        raise RuntimeError(r.stderr.strip() or "tailscale serve status が失敗した")
    return json.loads(r.stdout or "{}")


def _proxy_of(config, port):
    for host, web in (config.get("Web") or {}).items():
        if host.endswith(f":{port}"):
            return (web.get("Handlers") or {}).get("/", {}).get("Proxy")
    return None


def expose(local_port, previous=None):
    """空いている HTTPS ポートで中継を足す。(tailnet_port, url)"""
    net = tailnet()
    if "error" in net:
        raise RuntimeError(net["error"])
    config = serve_config()
    used = {int(p) for p in (config.get("TCP") or {})}
    target = f"http://127.0.0.1:{local_port}"
    if previous and _proxy_of(config, previous) == target:
        return previous, f"https://{net['dns']}:{previous}/"
    candidates = ([previous] if previous else []) + list(TAILNET_PORTS)
    port = next(p for p in candidates if p not in used and _free(p, net["ip"]))
    r = _ts("serve", "--bg", f"--https={port}", target)
    if r.returncode:
        raise RuntimeError("tailscale serve が失敗した: " + (r.stderr or r.stdout).strip()[:300])
    return port, f"https://{net['dns']}:{port}/"


def unexpose(tailnet_port, local_port):
    """自分が足した中継 (同じ宛先のもの) だけを外す"""
    if tailnet_port and tailscale_bin() and _proxy_of(serve_config(), tailnet_port) == f"http://127.0.0.1:{local_port}":
        _ts("serve", f"--https={tailnet_port}", "off")


def _free(port, host="127.0.0.1"):
    with socket.socket() as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind((host, port))
        except OSError:
            return False
    return True


# ---------------------------------------------------------------- Web アプリ

def _app_dir(name):
    if not NAME_RE.fullmatch(str(name or "")):
        raise ValueError("name は英小文字・数字・-・_ の40文字以内")
    return os.path.join(APPS_DIR, name)


def _app(name):
    directory = _app_dir(name)
    try:
        return directory, _load(os.path.join(directory, "app.json"))
    except FileNotFoundError:
        raise ValueError(f"アプリ {name} はありません (action=list で確認)") from None


def _save(directory, app):
    _write_json(os.path.join(directory, "app.json"), app)


def _apps():
    for name in sorted(os.listdir(APPS_DIR) if os.path.isdir(APPS_DIR) else []):
        if NAME_RE.fullmatch(name) and os.path.exists(os.path.join(APPS_DIR, name, "app.json")):
            yield _app(name)


def http_check(url, wait=30, proc=None):
    """応答があれば (True, 'HTTP 200')。500 以上は失敗"""
    deadline, last = time.monotonic() + wait, "応答なし"
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    while time.monotonic() < deadline:
        try:
            with opener.open(url, timeout=5) as r:
                return True, f"HTTP {r.status}"
        except urllib.error.HTTPError as e:
            if e.code < 500:
                return True, f"HTTP {e.code}"
            last = f"HTTP {e.code}"
        except OSError as e:
            last = str(getattr(e, "reason", e))
        if proc is not None and not alive(proc):
            return False, "プロセスが終了した"
        time.sleep(0.5)
    return False, last


def _exposed_addresses(pid_group, port):
    """そのポートを 127.0.0.1 以外で待ち受けていれば、そのアドレス"""
    r = subprocess.run(["lsof", "-nP", f"-iTCP:{port}", "-sTCP:LISTEN", "-Fn"], capture_output=True, text=True)
    return [x[1:] for x in r.stdout.splitlines() if x.startswith("n") and not x[1:].startswith(("127.0.0.1:", "[::1]:"))]


def _status_text(directory, app):
    running = alive(app.get("process") or {})
    lines = [f"{app['name']}  {'running' if running else 'stopped'}",
             f"  dir: {directory}", f"  command: {app.get('command') or '(public/ の静的配信)'}"]
    if running:
        lines.append(f"  pid: {app['process']['pid']}  local: http://127.0.0.1:{app['port']}/")
        if app.get("url"):
            lines.append(f"  tailnet: {app['url']}")
    lines.append(f"  logs: {os.path.join(directory, 'logs')}")
    return "\n".join(lines)


def _start(tools, directory, app):
    if alive(app.get("process") or {}):
        return _status_text(directory, app)
    command = app.get("command")
    if command and not tools.perms.check_bash(command):
        return "エラー: ユーザーがコマンド実行を拒否しました"
    with _locked(APPS_DIR):  # ポートの割り当てが競合しないように
        taken = {a["port"] for _, a in _apps() if a["name"] != app["name"] and a.get("port")}
        if not (app.get("port") and app["port"] not in taken and _free(app["port"])):
            app["port"] = next(p for p in PORTS if p not in taken and _free(p))
        if command:
            cwd = os.path.join(directory, "src")
        else:
            cwd = os.path.join(directory, "public")
            command = f'exec {json.dumps(sys.executable)} -m http.server "$PORT" --bind 127.0.0.1'
        app["process"] = start_process(command, cwd, os.path.join(directory, "logs"),
                                       env={"PORT": str(app["port"]), "HOST": "127.0.0.1"})
        app["url"] = None
        _save(directory, app)
    local = f"http://127.0.0.1:{app['port']}/"
    ok, detail = http_check(local, proc=app["process"])
    if not ok:
        stop_group(app["process"])
        return (f"エラー: 起動を確認できない ({detail})。$PORT の 127.0.0.1 で待ち受けること。stderr:\n"
                + read_log(os.path.join(directory, "logs", "err.log"), 20))
    public = _exposed_addresses(app["process"]["pid"], app["port"])
    if public:
        stop_group(app["process"])
        return f"エラー: 127.0.0.1 以外 ({public}) で待ち受けているので停止した。$HOST にバインドすること"
    result = [f"{app['name']} を起動した。local: {local} ({detail})"]
    try:
        app["tailnet_port"], app["url"] = expose(app["port"], app.get("tailnet_port"))
        _save(directory, app)
        ok, detail = http_check(app["url"], wait=60)
        result.append(f"tailnet: {app['url']} ({'このマシンから確認済み: ' + detail if ok else '確認できない: ' + detail})")
        if ok:
            result.append("別の Tailnet ノードからの到達は未確認 (ACL/Grants に従う)")
    except (RuntimeError, OSError, StopIteration, subprocess.TimeoutExpired) as e:
        result.append(f"Tailnet からは使えない: {e}")
    return "\n".join(result)


def _stop(directory, app):
    unexpose(app.get("tailnet_port"), app.get("port"))
    stopped = stop_group(app.get("process") or {})
    app["url"], app["process"] = None, None
    _save(directory, app)
    return f"{app['name']} を停止した" if stopped else f"{app['name']} は起動していなかった"


def serve_tool(tools, action, name=None, command=None, stream="err", tail=50, grep=None):
    try:
        if action == "list":
            return "\n".join(_status_text(d, a) for d, a in _apps()) or "アプリなし"
        if action == "create":
            directory = _app_dir(name)
            if os.path.exists(os.path.join(directory, "app.json")):
                return f"エラー: {name} は既にある"
            for sub in ("public", "src", "logs"):
                os.makedirs(os.path.join(directory, sub), exist_ok=True)
            _save(directory, {"name": name, "command": command, "created": time.time()})
            where = (f"バックエンドのコードは {directory}/src/ に置く (cwd はそこ。$PORT の $HOST で待ち受ける)"
                     if command else f"静的ファイルは {directory}/public/ に置く (index.html)")
            return f"{name} を作成した。{where}。その後 action=start"
        directory, app = _app(name)
        if action == "status":
            return _status_text(directory, app)
        if action == "start":
            if command:
                app["command"] = command
            return _start(tools, directory, app)
        if action == "stop":
            return _stop(directory, app)
        if action == "restart":
            _stop(directory, app)
            if command:
                app["command"] = command
            return _start(tools, directory, app)
        if action == "logs":
            return read_log(os.path.join(directory, "logs", "out.log" if stream == "out" else "err.log"), tail,
                            grep=grep)
        if action == "delete":
            _stop(directory, app)
            trash = os.path.join(APPS_DIR, ".trash")
            os.makedirs(trash, exist_ok=True)
            target = os.path.join(trash, f"{name}-{int(time.time())}")
            os.rename(directory, target)
            return f"{name} を削除した (戻せるように {target} に移した)"
        return "引数エラー: action は create/start/stop/restart/list/status/logs/delete"
    except (ValueError, OSError) as e:
        return f"エラー: {e}"
