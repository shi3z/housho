"""The page people use to see and handle the VMs: state, save, restore, stop, destroy, run a command, the audit trail.

Listens on 127.0.0.1 only. It can run commands in the VMs, so requests must name this host and come from the page itself
(no other site can set the header without a preflight, which is not answered). There is no login: anyone who can open a
connection to this port on this machine can use it.
"""
import argparse, json, os, sys, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vm as V  # noqa: E402

PAGE = """<!doctype html><meta charset=utf-8><title>housho VM</title>
<style>body{font:14px system-ui,sans-serif;margin:24px;max-width:1100px}table{border-collapse:collapse;width:100%}td,th{border-bottom:1px solid #ddd;padding:6px 8px;text-align:left}
.running{color:#0a7d2c;font-weight:600}.saved{color:#1559b7;font-weight:600}.stopped{color:#777}button{margin-right:4px}pre{background:#f5f5f5;padding:10px;overflow:auto;max-height:340px;white-space:pre-wrap}input{width:60%;font-family:monospace}</style>
<h1>VM</h1>
<p>実行中はメモリを使います。「退避」はメモリの内容をディスクに書いて解放し、「復元」で続きから動きます。</p>
<table><thead><tr><th>利用者<th>VM<th>状態<th>メモリ<th>最後の利用<th>操作</thead><tbody id=list></tbody></table>
<h2 id=target>コマンド(VM を選んでください)</h2>
<form id=f><input id=cmd autocomplete=off placeholder="uname -a"> <button>実行</button></form><pre id=out></pre>
<h2>操作の記録</h2><pre id=log></pre>
<script>
let sel=null;
const $=id=>document.getElementById(id);
async function api(path,body){const r=await fetch(path,body===undefined?{}:{method:"POST",headers:{"X-Housho-UI":"1","Content-Type":"application/json"},body:JSON.stringify(body)});const j=await r.json();if(!r.ok)throw new Error(j.error||r.status);return j}
function cell(tr,text,cls){const td=document.createElement("td");td.textContent=text;if(cls)td.className=cls;tr.appendChild(td);return td}
function btn(td,label,fn){const b=document.createElement("button");b.textContent=label;b.onclick=async()=>{b.disabled=true;try{await fn()}catch(e){alert(e.message)}refresh()};td.appendChild(b)}
async function refresh(){const d=await api("/api/vms");const t=$("list");t.textContent="";
 for(const v of d.vms){const tr=document.createElement("tr");cell(tr,v.owner);cell(tr,v.name);cell(tr,{running:"実行中",saved:"退避中",stopped:"停止"}[v.state]||v.state,v.state);
  cell(tr,(v.mem_mb/1024)+" GB"+(v.network?"":"(外部接続なし)"));cell(tr,new Date(v.last_used*1000).toLocaleString());
  const td=cell(tr,""),act=a=>api("/api/act",{owner:v.owner,name:v.name,action:a});
  if(v.state==="running")btn(td,"退避",()=>act("save"));else btn(td,v.state==="saved"?"復元":"起動",()=>act("restore"));
  if(v.state!=="stopped")btn(td,"停止",()=>confirm("メモリの内容は失われます(ディスクは残る)。停止しますか")&&act("stop"));
  btn(td,"削除",()=>confirm("ディスクごと削除します。戻せません。よろしいですか")&&act("destroy"));
  btn(td,"認証情報を渡す",()=>confirm(v.owner+" の置き場のファイルをこの VM にコピーします。VM の中のプログラムが読めるようになります")&&act("share"));
  btn(td,"コマンド",()=>{sel=v;$("target").textContent="コマンド: "+v.owner+"/"+v.name});t.appendChild(tr)}
 $("log").textContent=d.audit.join("\\n")}
$("f").onsubmit=async e=>{e.preventDefault();if(!sel)return;$("out").textContent="実行中…";try{const r=await api("/api/act",{owner:sel.owner,name:sel.name,action:"run",command:$("cmd").value});$("out").textContent=r.output+"\\n[exit "+r.code+"]"}catch(err){$("out").textContent=err.message}refresh()};
refresh();setInterval(refresh,5000);
</script>"""


def audit_tail(n: int = 30) -> list:
    try:
        with open(os.path.join(V.HOME, "audit.jsonl"), encoding="utf-8") as f:
            rows = [json.loads(x) for x in f.readlines()[-n:]]
    except (OSError, ValueError):
        return []
    return [f"{time.strftime('%m-%d %H:%M:%S', time.localtime(r['t']))}  {r['owner']}/{r['vm']}  {r['action']}  {r['detail']}" for r in reversed(rows)]


def act(req: dict) -> dict:
    vm, action = V.VM(str(req.get("owner", "")), str(req.get("name", ""))), req.get("action")
    if vm.state() == "absent":
        raise V.VMError("no such VM")
    if action == "save":
        vm.save()
    elif action == "restore":
        vm.ensure()
    elif action == "stop":
        vm.stop()
    elif action == "destroy":
        vm.destroy()
    elif action == "share":
        return {"copied": vm.share_credentials()}
    elif action == "run":
        code, out = vm.run(str(req.get("command", "")), timeout=120)
        return {"code": code, "output": out[-40000:]}
    else:
        raise V.VMError("unknown action")
    return {"ok": True}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code: int, body, ctype: str = "application/json"):
        data = body.encode() if isinstance(body, str) else json.dumps(body, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype + "; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def _ours(self) -> bool:
        port = self.server.server_address[1]
        return self.headers.get("Host") in (f"127.0.0.1:{port}", f"localhost:{port}")     # stops DNS rebinding

    def do_GET(self):
        if not self._ours():
            return self._send(403, {"error": "bad host"})
        if self.path == "/":
            return self._send(200, PAGE, "text/html")
        if self.path == "/api/vms":
            return self._send(200, {"vms": V.all_vms(), "audit": audit_tail()})
        self._send(404, {"error": "not found"})

    def do_POST(self):
        if not self._ours() or self.headers.get("X-Housho-UI") != "1" or self.path != "/api/act":
            return self._send(403, {"error": "refused"})
        try:
            n = int(self.headers.get("Content-Length") or 0)
            if not 0 < n <= 65536:
                raise ValueError("bad length")
            return self._send(200, act(json.loads(self.rfile.read(n))))
        except (V.VMError, ValueError, OSError) as e:
            return self._send(400, {"error": str(e)})


def main():
    ap = argparse.ArgumentParser(prog="vm_ui", description="web page for the session VMs, on 127.0.0.1")
    ap.add_argument("--port", type=int, default=8477)
    ap.add_argument("--idle", type=float, default=900, help="save VMs unused for this many seconds (0: never)")
    a = ap.parse_args()
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), Handler)

    def reaper():
        while a.idle:
            time.sleep(30)
            try:
                V.reap(a.idle)
            except (V.VMError, OSError) as e:
                print(f"reap: {e}", file=sys.stderr)
    threading.Thread(target=reaper, daemon=True).start()
    print(f"http://127.0.0.1:{a.port}/", file=sys.stderr)
    srv.serve_forever()


if __name__ == "__main__":
    main()
