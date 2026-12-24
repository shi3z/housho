"""Agent: 既存の agent.Agent を使うサブエージェント。

同じ推論サーバー (モデルは1つ) に別々の session_id で並列に投げる。システムプロンプトが同じなので、
共通の先頭部分の KV はサーバーの prefix cache で共有される。サブエージェントはサブエージェントを作れない。
"""
import threading
import time

MAX_TASKS, PARALLEL = 6, 3  # サーバーのセッション枠 (既定4) のうち1つは親が持つ
MAX_ROUNDS, MAX_OUTPUT = 20, 30000
_slots = threading.Semaphore(PARALLEL)


def _run_one(tools, index, task, results):
    import agent

    parent = tools.agent
    ask = threading.Lock()

    class Perms:
        """親の権限をそのまま使う。承認の問い合わせは1つずつ"""

        def check_bash(self, command):
            with ask:
                return tools.perms.check_bash(command)

        def check_write(self, path):
            with ask:
                return tools.perms.check_write(path)

    class Sub(agent.Agent):
        show = False
        say = staticmethod(lambda *a: None)
        report = None
        rounds = output = 0

        def emit(self, kind, **data):
            if kind == "finish":
                self.report = data["report"]
            elif kind == "tool":
                parent.emit("notice", text=f"サブエージェント{index}: {data['name']}")
            elif kind == "usage":
                self.output += data["out"]

        def unattended(self):
            return True

        def take_notes(self):
            self.rounds += 1
            if self.rounds > MAX_ROUNDS or self.output > MAX_OUTPUT:
                raise _Budget()
            return []

        def complete(self):
            return super().complete()

    start = time.monotonic()
    server = agent.Server(parent.server.port, parent.server.context, parent.server.model)
    server.cancel = tools.cancel
    with _slots:
        sub = Sub(server, Perms(), parent.effort, tools.cwd)
        sub.system = parent.system  # 同じ先頭を使って KV を共有する
        sub.tools.cancel, sub.tools.subagent = tools.cancel, True
        sub.log_path = parent.log_path + ".sub"
        try:
            ok = sub.run_task(task + "\n(終わったら finish の report に、分かったことと根拠を書くこと)")
            status = "完了" if ok else "失敗"
            report = sub.report or "(報告なし)"
        except _Budget:
            status, report = "予算超過", f"{sub.rounds} ラウンド / 出力 {sub.output} tok で打ち切った"
        except agent.Cancelled:
            status, report = "中止", ""
        except Exception as e:
            status, report = "失敗", str(e)[:300]
        finally:
            server.close_session(sub.session_id)
    results[index] = (status, report, time.monotonic() - start, sub.output)
    parent.emit("notice", text=f"サブエージェント{index}: {status}")


class _Budget(BaseException):
    pass


def agent_tool(tools, tasks):
    if tools.subagent:
        return "エラー: サブエージェントはサブエージェントを作れない"
    if not isinstance(tasks, list) or not tasks or not all(isinstance(t, str) and t.strip() for t in tasks):
        return "引数エラー: tasks は依頼文の配列"
    if len(tasks) > MAX_TASKS:
        return f"引数エラー: tasks は {MAX_TASKS} 件まで"
    results, threads = {}, []
    for i, task in enumerate(tasks, 1):
        t = threading.Thread(target=_run_one, args=(tools, i, task, results), daemon=True)
        t.start()
        threads.append(t)
    for t in threads:
        t.join()
    if tools.cancel and tools.cancel.is_set():
        import agent
        raise agent.Cancelled()
    return "\n\n".join(f"## {i}. {status} ({sec:.0f}s, 出力 {out} tok)\n{report[:3000]}"
                       for i, (status, report, sec, out) in sorted(results.items()))
