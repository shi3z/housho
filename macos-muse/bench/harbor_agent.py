"""Harbor (Terminal-Bench) 用アダプタ。

エージェント本体はホストで動かし、ファイル操作と bash だけをタスクのコンテナ内で実行する。
Web検索は解答の参照を防ぐため無効にする。
"""
import asyncio
import contextlib
import json
import os
import shlex
import sys
import tempfile
import threading
import time
from concurrent.futures import TimeoutError as FutureTimeout
from pathlib import Path, PurePosixPath

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import agent  # noqa: E402

from harbor.agents.base import BaseAgent  # noqa: E402

agent.MAX_ROUNDS_NONINTERACTIVE = 400  # 打ち切りはタスクの制限時間に任せる
agent.TOOL_SPECS = [t for t in agent.TOOL_SPECS if not t["function"]["name"].startswith("web_")]


class RemoteTools(agent.Tools):
    def __init__(self, call, environment, workdir, output_limit):
        super().__init__(agent.Permissions("skip"), output_limit)
        self.call, self.env, self.workdir = call, environment, workdir

    def _abs(self, path):
        return str(PurePosixPath(self.workdir) / path)

    def _sh(self, command, timeout=60):
        return self.call(self.env.exec(command, timeout_sec=timeout + 30))

    def bash(self, command, timeout=60):
        timeout = min(int(timeout), 600)
        with tempfile.NamedTemporaryFile("w", suffix=".sh") as f:
            f.write(command + "\n")
            f.flush()
            self.call(self.env.upload_file(f.name, "/tmp/.museagent.sh"))
        # 出力はファイルに受ける。常駐プロセスが残っても exec が返るようにする
        r = self._sh(f"cd {shlex.quote(self.workdir)} && timeout -k 5 {timeout} bash /tmp/.museagent.sh "
                     "> /tmp/.museagent.out 2>&1 < /dev/null; echo $?", timeout)
        code = (r.stdout or "").strip().splitlines()[-1:] or ["?"]
        out = self._sh("f=/tmp/.museagent.out; if [ $(wc -c < $f) -gt 60000 ]; then "
                       "head -c 30000 $f; echo; echo ...; tail -c 20000 $f; else cat $f; fi").stdout or ""
        note = ""
        if code[0] in ("124", "137"):
            note = f"\n[タイムアウト ({timeout}秒) で強制終了]"
        elif code[0] != "0":
            note = f"\n[exit code: {code[0]}]"
        return (out.strip() or "(出力なし)") + note

    @contextlib.contextmanager
    def _mirror(self, path, must_exist):
        """コンテナのファイルを一時ディレクトリに写して、ローカル版のツールを流用する"""
        remote = self._abs(path)
        with tempfile.TemporaryDirectory() as tmp:
            local = os.path.join(tmp, PurePosixPath(remote).name)
            if self._sh(f"test -f {shlex.quote(remote)}").return_code == 0:
                self.call(self.env.download_file(remote, local))
            elif must_exist:
                raise FileNotFoundError(f"ファイルがありません: {remote}")
            yield local, remote

    def read_file(self, path, offset=1, limit=400):
        with self._mirror(path, True) as (local, _):
            return super().read_file(local, offset, limit)

    def _modify(self, path, must_exist, operation):
        with self._mirror(path, must_exist) as (local, remote):
            result = operation(local)
            if not result.startswith("エラー"):
                self._sh(f"mkdir -p {shlex.quote(str(PurePosixPath(remote).parent))}")
                self.call(self.env.upload_file(local, remote))
            return result.replace(local, remote)

    def write_file(self, path, content):
        return self._modify(path, False, lambda p: agent.Tools.write_file(self, p, content))

    def edit_file(self, path, old_string, new_string, replace_all=False):
        return self._modify(path, True, lambda p: agent.Tools.edit_file(
            self, p, old_string, new_string, replace_all))

    def list_dir(self, path="."):
        return self.bash(f"ls -Ap -- {shlex.quote(self._abs(path))}")

    def grep(self, pattern, path=".", glob=None):
        include = f"--include={shlex.quote(glob)}" if glob else ""
        return self.bash(f"grep -rnIE --max-count=20 {include} -e {shlex.quote(pattern)} "
                         f"-- {shlex.quote(self._abs(path))} | head -100")


class MuseAgent(BaseAgent):
    @staticmethod
    def name():
        return "museagent"

    def version(self):
        return "0.1"

    async def setup(self, environment):
        pass

    async def run(self, instruction, environment, context):
        loop = asyncio.get_running_loop()
        cancel = threading.Event()
        totals = {"input": 0, "cached": 0, "output": 0}
        work = loop.run_in_executor(None, self._work, instruction, environment, loop, cancel, totals)
        try:
            await asyncio.shield(work)
        except asyncio.CancelledError:
            cancel.set()
            with contextlib.suppress(BaseException):
                await work
            raise
        finally:
            context.n_input_tokens = totals["input"]
            context.n_cache_tokens = totals["cached"]
            context.n_output_tokens = totals["output"]

    def _work(self, instruction, environment, loop, cancel, totals):
        def call(coro):
            future = asyncio.run_coroutine_threadsafe(coro, loop)
            while True:
                try:
                    return future.result(timeout=1)
                except FutureTimeout:
                    if cancel.is_set():
                        future.cancel()
                        raise agent.Cancelled() from None

        self.logs_dir.mkdir(parents=True, exist_ok=True)
        with open(self.logs_dir / "agent.log", "w", buffering=1) as log, \
                open(self.logs_dir / "requests.jsonl", "w", buffering=1) as requests, \
                contextlib.redirect_stdout(log):
            server = agent.Server(int(os.environ.get("MUSEAGENT_PORT", "8000")), 131072)
            server.start()
            server.cancel = cancel
            chat = server.chat

            def measured_chat(*args, **kwargs):
                t0 = time.time()
                message, finish, usage, stats = chat(*args, **kwargs)
                cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
                totals["input"] += usage.get("prompt_tokens", 0)
                totals["cached"] += cached
                totals["output"] += usage.get("completion_tokens", 0)
                requests.write(json.dumps({
                    "t": t0, "prompt": usage.get("prompt_tokens", 0), "cached": cached,
                    "out": usage.get("completion_tokens", 0), "finish": finish, **stats}) + "\n")
                return message, finish, usage, stats

            server.chat = measured_chat
            workdir = call(environment.exec("pwd")).stdout.strip() or "/"
            a = agent.Agent(server, agent.Permissions("skip"),
                            os.environ.get("MUSEAGENT_EFFORT", "medium"))
            a.log_path = str(self.logs_dir / "session.jsonl")
            a.tools = RemoteTools(call, environment, workdir, a.tools.output_limit)
            prompt = a.system["content"].replace(
                "環境: macOS (Apple silicon), shell=zsh", "環境: Linux コンテナ, shell=bash"
            ).replace(f"cwd={os.getcwd()}", f"cwd={workdir}")
            prompt = "\n".join(line for line in prompt.splitlines() if "web_search" not in line)
            a.system = {"role": "system", "content": prompt + "\n- これは無人実行。質問に答える人はいないので、"
                        "自分で判断して最後まで完了させる"}
            try:
                print("finished:", a.run_task(instruction))
            except agent.Cancelled:
                print("cancelled: 制限時間")
            finally:
                server.cancel = None
                server.close_session(a.session_id)
