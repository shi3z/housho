#!/usr/bin/env python3
"""実験: 自然言語の要求を IR にコンパイルして dmir で実行する (読み取り専用)。

  ./compiler.py --root DIR "app で load_config を検索して"

保存済みのプログラムに当たれば LLM を呼ばない。当たらなければ推論サーバーに1回だけ
コンパイルさせる。agent.py は変更していないので、これを呼ばない限り何も変わらない。
"""
import argparse
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.realpath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import agent  # noqa: E402

DMIR = os.path.join(HERE, "target", "release", "dmir")
STORE = os.path.join(HERE, ".store")

PROMPT = """あなたは要求を IR に変換するコンパイラです。IR の行だけを出力してください。説明や ``` は不可。

命令:
{spec}
書式:
  r0 = GREP(pattern="...", path="...")
  r1 = READ(path=r0.first_path, limit=20)
  EMIT(r1)
- レジスタは r0 から順。1行に1命令。最後は EMIT(レジスタ[, レジスタ...])。
- EMIT にはレジスタか、その field (r0.count など) を指定する。件数を聞かれたら .count を出力する。
- 文字列と数値は要求文に書かれているとおりに使う。言い換え、翻訳、推測、書かれていない値の追加はしない。
  省略できる引数は、要求に無ければ書かない。
- 対象や検索語が要求に無い、または「あの」「例の」などで特定できない場合は、次の1行だけ:
  HALT_CLARIFY(missing="足りないもの")
- 上の命令と引数では満たせない条件や操作 (除外、期間、文字コード指定、書き込み、削除、実行など) が
  一つでもあれば、条件を無視せず次の1行だけ。span は要求文の該当部分をそのまま抜き出す:
  HALT_UNSUPPORTED(span="...")

例:
要求: util で parse_args を検索して
r0 = GREP(pattern="parse_args", path="util")
EMIT(r0)
要求: util で parse_args を検索して、昨日変わったものだけ
HALT_UNSUPPORTED(span="昨日変わったものだけ")
要求: 例のログを読んで
HALT_CLARIFY(missing="ファイル名")"""


def dmir(command, root, payload, store=None):
    args = [DMIR, command, "--root", root]
    if store:
        args += ["--store", store]
    r = subprocess.run(args, input=json.dumps(payload), capture_output=True, text=True, timeout=60)
    if r.returncode:
        raise RuntimeError(r.stderr.strip())
    return json.loads(r.stdout)


def spec():
    return subprocess.run([DMIR, "spec"], capture_output=True, text=True, check=True).stdout


def connect(port=8000):
    server = agent.Server(port, 131072)
    server.start()
    return server


def compile_ir(server, request):
    """LLM を1回呼んで IR を得る。(ir, usage) を返す"""
    messages = [{"role": "system", "content": PROMPT.format(spec=spec())},
                {"role": "user", "content": "要求: " + request}]
    message, _, usage, _ = server.chat(messages, 2048, "low")
    return (message.get("content") or "").strip(), usage


def reuse(root, request, store=STORE):
    return dmir("reuse", root, {"request": request}, store)


def run(server, root, request, store=STORE):
    """(trace, usage)。usage が None なら LLM を呼んでいない"""
    if store:
        trace = reuse(root, request, store)
        if trace["status"] != "miss":
            return trace, None
    ir, usage = compile_ir(server, request)
    trace = dmir("run", root, {"request": request, "ir": ir}, store)
    trace["ir"] = ir
    return trace, usage


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("request")
    ap.add_argument("--root", default=".")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--no-cache", action="store_true", help="保存済みプログラムを使わず、保存もしない")
    a = ap.parse_args()
    store = None if a.no_cache else STORE
    root = os.path.realpath(a.root)
    trace = reuse(root, a.request, store) if store else {"status": "miss"}
    if trace["status"] == "miss":
        trace, _ = run(connect(a.port), root, a.request, store)
    print(json.dumps(trace, ensure_ascii=False, indent=2))
    sys.exit(0 if trace["status"] == "ok" else 1)


if __name__ == "__main__":
    main()
