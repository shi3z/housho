"""Schedule と Notify。

ジョブは ~/.housho/schedule/jobs.json に保存する。実行するのは Web UI のプロセス内のスレッドで、
起動し直すと登録済みのジョブを読み直す (Web UI が動いていない間は実行されない)。
止まっていた間に過ぎた時刻は、単発 (at) は1回だけ実行し、定期実行はさかのぼらない。
"""
import contextlib
import fcntl
import json
import os
import subprocess
import threading
import time
import uuid
from datetime import datetime

DIR = os.path.expanduser("~/.housho/schedule")
NOTIFICATIONS = os.path.expanduser("~/.housho/notifications.jsonl")


# ---------------------------------------------------------------- 通知

def notify(tools, message, title="HOUSHO"):
    message, title = str(message)[:500], str(title)[:100]
    os.makedirs(os.path.dirname(NOTIFICATIONS), mode=0o700, exist_ok=True)
    with open(NOTIFICATIONS, "a", encoding="utf-8") as f:
        f.write(json.dumps({"t": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "title": title, "message": message},
                           ensure_ascii=False) + "\n")
    script = 'on run argv\ndisplay notification (item 1 of argv) with title (item 2 of argv)\nend run'
    r = subprocess.run(["osascript", "-e", script, message, title], capture_output=True, text=True, timeout=20)
    shown = "このMacの通知センターに送った" if r.returncode == 0 else f"通知センターに送れない ({r.stderr.strip()[:100]})"
    return f"{shown}。記録: {NOTIFICATIONS}"


# ---------------------------------------------------------------- cron

RANGES = ((0, 59), (0, 23), (1, 31), (1, 12), (0, 7))


def parse_cron(expr):
    """5項目 (分 時 日 月 曜日)。*, */n, a-b, a-b/n, 列挙に対応。不正なら ValueError"""
    fields = expr.split()
    if len(fields) != 5:
        raise ValueError("cron は5項目 (分 時 日 月 曜日)")
    out = []
    for field, (low, high) in zip(fields, RANGES):
        values = set()
        for part in field.split(","):
            span, _, step = part.partition("/")
            step = int(step) if step else 1
            if span == "*":
                a, b = low, high
            elif "-" in span:
                a, b = map(int, span.split("-"))
            else:
                a = b = int(span)
                if "/" in part:
                    b = high
            if not (low <= a <= b <= high) or step < 1:
                raise ValueError(f"cron の値が範囲外: {part}")
            values.update(range(a, b + 1, step))
        out.append(values)
    if 7 in out[4]:
        out[4].add(0)
    return out, fields[2] != "*", fields[4] != "*"


def cron_matches(expr, when):
    (minute, hour, day, month, weekday), has_day, has_weekday = parse_cron(expr)
    by_day, by_weekday = when.day in day, (when.weekday() + 1) % 7 in weekday
    # 日と曜日の両方を指定したときは、どちらかが合えばよい (cron の慣習)
    date_ok = (by_day or by_weekday) if has_day and has_weekday else (by_day and by_weekday)
    return when.minute in minute and when.hour in hour and when.month in month and date_ok


# ---------------------------------------------------------------- ジョブ

@contextlib.contextmanager
def _jobs():
    """ロックを取って読み、抜けるときに書き戻す"""
    os.makedirs(DIR, mode=0o700, exist_ok=True)
    path = os.path.join(DIR, "jobs.json")
    with open(os.path.join(DIR, ".lock"), "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            with open(path, encoding="utf-8") as f:
                jobs = json.load(f)
        except FileNotFoundError:
            jobs = {}
        yield jobs
        with open(path + ".tmp", "w", encoding="utf-8") as f:
            json.dump(jobs, f, ensure_ascii=False, indent=1)
        os.replace(path + ".tmp", path)


def _describe(job):
    when = f"cron '{job['cron']}'" if job.get("cron") else (f"{job['every']}分ごと" if job.get("every")
                                                          else f"{job['at']} に1回")
    state = "停止中" if job.get("paused") else "実行中" if job.get("running") else "有効"
    last = job["history"][-1] if job["history"] else None
    return (f"{job['id']}  {state}  {when}  {job['prompt'][:60]}"
            + (f"  (前回 {last['t']} {last['status']})" if last else ""))


def schedule_tool(tools, action, id=None, prompt=None, cron=None, at=None, every=None):
    try:
        with _jobs() as jobs:
            if action == "list":
                return "\n".join(_describe(j) for j in jobs.values()) or "予定なし"
            if action == "add":
                if not prompt or sum(x is not None for x in (cron, at, every)) != 1:
                    return "引数エラー: add には prompt と、cron / at / every のどれか1つ"
                if cron:
                    parse_cron(cron)
                if at:
                    at = datetime.fromisoformat(at).isoformat(timespec="minutes")
                if every is not None and int(every) < 1:
                    return "引数エラー: every は1以上 (分)"
                same = next((j for j in jobs.values() if (j["prompt"], j.get("cron"), j.get("at"), j.get("every"))
                             == (prompt, cron, at, every)), None)
                if same:
                    return f"同じ予定が登録済み: {_describe(same)}"
                # 予定の実行は無人でコマンドを走らせるので、登録時に許可を取る
                if not tools.perms.check_bash(f"予定を登録: {prompt[:80]}"):
                    return "エラー: ユーザーが登録を拒否しました"
                job = {"id": "s" + uuid.uuid4().hex[:6], "prompt": prompt, "cron": cron, "at": at, "every": every,
                       "cwd": os.path.realpath(tools.cwd or os.getcwd()), "created": time.time(), "history": []}
                jobs[job["id"]] = job
                return "登録した: " + _describe(job)
            job = jobs.get(str(id))
            if not job:
                return f"エラー: 予定 {id} はありません (action=list で確認)"
            if action == "history":
                return "\n".join(f"{h['t']} {h['status']} {h.get('report', '')[:200]}" for h in job["history"]) or "履歴なし"
            if action in ("pause", "resume"):
                job["paused"] = action == "pause"
                return _describe(job)
            if action == "delete":
                del jobs[job["id"]]
                return f"{id} を削除した"
        return "引数エラー: action は add/list/history/pause/resume/delete"
    except ValueError as e:
        return f"引数エラー: {e}"


def due(job, now):
    if job.get("paused") or job.get("running"):
        return False
    minute = now.strftime("%Y-%m-%dT%H:%M")
    if job.get("last_fired") == minute:
        return False
    if job.get("cron"):
        return cron_matches(job["cron"], now)
    if job.get("at"):
        return not job.get("last_fired") and minute >= job["at"]
    return time.time() - job.get("last_run", job["created"]) >= job["every"] * 60


class Scheduler(threading.Thread):
    """run(job) -> (状態, 報告) を呼ぶ。同じジョブは終わるまで次を始めない"""

    def __init__(self, run, interval=10):
        super().__init__(daemon=True)
        self.run_job, self.interval, self.stopped = run, interval, threading.Event()
        with _jobs() as jobs:  # 前のプロセスで実行中だったものは中断として扱う
            for job in jobs.values():
                if job.pop("running", False):
                    job["history"].append({"t": time.strftime("%Y-%m-%d %H:%M"), "status": "interrupted"})

    def tick(self, now=None):
        now = now or datetime.now()
        with _jobs() as jobs:
            ready = [j for j in jobs.values() if due(j, now)]
            for job in ready:
                job.update(running=True, last_fired=now.strftime("%Y-%m-%dT%H:%M"), last_run=time.time())
        threads = [threading.Thread(target=self._execute, args=(dict(j),), daemon=True) for j in ready]
        for t in threads:
            t.start()
        return threads

    def _execute(self, job):
        try:
            status, report = self.run_job(job)
        except Exception as e:
            status, report = "error", str(e)
        with _jobs() as jobs:
            stored = jobs.get(job["id"])
            if stored:
                stored["running"] = False
                stored["history"] = (stored["history"] + [{"t": time.strftime("%Y-%m-%d %H:%M"), "status": status,
                                                           "report": report[:2000]}])[-30:]
        notify(None, f"{job['prompt'][:60]} → {status}: {report[:300]}", "HOUSHO 予定の実行")

    def run(self):
        while not self.stopped.wait(self.interval):
            try:
                self.tick()
            except (OSError, ValueError) as e:
                print(f"予定の確認に失敗: {e}")
