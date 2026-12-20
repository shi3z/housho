#!/usr/bin/env python3
"""終わったタスクのイメージ (alexgshaw/*) を消してディスクを空ける。使い方: image_gc.py <ジョブdir>

60秒ごとに動き、親プロセスが終わったら最後に1回掃除して終了する。他のイメージには触らない。
"""
import json
import os
import shutil
import subprocess
import sys
import time
import tomllib
from pathlib import Path

HERE = Path(__file__).resolve().parent
job, parent, done = Path(sys.argv[1]), os.getppid(), set()
while True:
    alive = os.getppid() == parent
    for result in job.glob("*__*/result.json"):
        if result in done:
            continue
        data = json.loads(result.read_text())
        if not data.get("finished_at"):
            continue
        task = data["task_name"].split("/")[-1]
        env = tomllib.loads((HERE / "data/terminal-bench-2-1" / task / "task.toml").read_text())["environment"]
        image = env.get("docker_image", "")
        if image.startswith("alexgshaw/"):
            r = subprocess.run(["docker", "image", "rm", image], capture_output=True, text=True)
            gone = r.returncode == 0 or "No such image" in r.stderr
            free = shutil.disk_usage(HERE).free / 1e9
            print(f"{time.strftime('%H:%M')} {task}: {'削除' if gone else r.stderr.strip()} 空き {free:.0f}GB", flush=True)
            if not gone:
                continue
        done.add(result)
    if not alive:
        break
    time.sleep(60)
