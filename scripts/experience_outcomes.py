#!/usr/bin/env python3
"""Mark experience records with the outcome of their training trial.

usage: experience_outcomes.py <harbor job dir> [server]
Reads each trial's result.json (reward of the training task's own verifier) and posts verified/failed for the
record whose source is the task name. Only for training tasks: evaluation rewards never reach the store.
"""
import glob, json, os, sys, urllib.request

job, server = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else "http://127.0.0.1:8088")
for f in sorted(glob.glob(os.path.join(job, "*__*", "result.json"))):
    task = os.path.basename(os.path.dirname(f)).split("__")[0]
    r = json.load(open(f))
    rew = ((r.get("verifier_result") or {}).get("rewards") or {}).get("reward")
    if rew is None:
        print(task, "no reward: left unverified")
        continue
    body = json.dumps({"source": task, "outcome": "verified" if rew >= 1 else "failed"}).encode()
    req = urllib.request.Request(server + "/v1/experience/outcome", data=body, headers={"Content-Type": "application/json"})
    print(task, rew, urllib.request.urlopen(req, timeout=30).read().decode())
