"""LiveCodeBench (AtCoder, 標準入出力) の問題の読み込みと、隔離した採点。

生成されたコードは sandbox-exec の中で実行する: ネットワーク、子プロセス、作業ディレクトリ外への
書き込み、ホームディレクトリの読み取り (専用の venv を除く) を禁止する。
"""
import base64
import io
import json
import os
import pickle
import subprocess
import tempfile
import zlib
from decimal import Decimal, InvalidOperation

DATA = os.path.expanduser("~/.museagent/gvs")
VENV = os.path.join(DATA, "venv")


class _NoGlobals(pickle.Unpickler):
    """非公開テストは pickle した文字列。任意のオブジェクトは読み込まない"""

    def find_class(self, module, name):
        raise pickle.UnpicklingError(f"global {module}.{name} は読み込まない")


def _private_tests(blob):
    raw = zlib.decompress(base64.b64decode(blob))
    return json.loads(_NoGlobals(io.BytesIO(raw)).load())


def load_problems(ids=None):
    out = {}
    with open(os.path.join(DATA, "test6.jsonl"), encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["platform"] != "atcoder" or (ids is not None and r["question_id"] not in ids):
                continue
            out[r["question_id"]] = {
                "id": r["question_id"], "difficulty": r["difficulty"], "statement": r["question_content"],
                "public": json.loads(r["public_test_cases"]),
                "private": _private_tests(r["private_test_cases"]) if ids is not None else None,
            }
    return out


def _same(got, expected):
    a, b = got.strip().split("\n"), expected.strip().split("\n")
    if len(a) != len(b):
        return False
    for x, y in zip(a, b):
        xs, ys = x.split(), y.split()
        if len(xs) != len(ys):
            return False
        for s, t in zip(xs, ys):
            if s != t:
                try:
                    if Decimal(s) != Decimal(t):
                        return False
                except InvalidOperation:
                    return False
    return True


def run_tests(code, tests, timeout=10, stop_at_fail=True):
    """(通過数, 最初に失敗した例 or None)"""
    passed, fail = 0, None
    with tempfile.TemporaryDirectory() as tmp:
        work = os.path.realpath(tmp)
        path = os.path.join(work, "solution.py")
        with open(path, "w", encoding="utf-8") as f:
            f.write(code)
        base = subprocess.run([os.path.join(VENV, "bin", "python"), "-c", "import sys;print(sys.base_prefix)"],
                              capture_output=True, text=True, check=True).stdout.strip()
        allow = " ".join(f'(subpath "{os.path.realpath(p)}")' for p in (VENV, base, work))
        profile = ('(version 1)(allow default)(deny network*)(deny process-fork)'
                   f'(deny file-write*)(allow file-write* (subpath "{work}") (literal "/dev/null"))'
                   '(deny file-read-data (subpath "/Users") (subpath "/Volumes"))'
                   f'(allow file-read-data {allow})')
        env = {"PATH": "/usr/bin:/bin", "HOME": work, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"}
        for t in tests:
            try:
                r = subprocess.run(["sandbox-exec", "-p", profile, os.path.join(VENV, "bin", "python"), path],
                                   input=t["input"], capture_output=True, text=True, timeout=timeout,
                                   cwd=work, env=env, errors="replace")
                got, ok = r.stdout, r.returncode == 0 and _same(r.stdout, t["output"])
                if r.returncode != 0:
                    got = f"<runtime error: {r.stderr[-300:]}>"
            except subprocess.TimeoutExpired:
                got, ok = f"<timed out (>{timeout}s)>", False
            if ok:
                passed += 1
            else:
                fail = fail or {"input": t["input"][:600], "expected": t["output"][:400], "got": got[:400]}
                if stop_at_fail:
                    break
    return passed, fail
