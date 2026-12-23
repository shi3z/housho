#!/usr/bin/env python3
"""Terminal-Bench の結果を集計する。使い方: ./summarize.py [--out DIR] ジョブ名...

prefill / decode 時間は、思考か本文が逐次配信された応答でだけ分離できる (初回デルタまでを
prefill とみなす)。ツール呼び出しだけの応答は分離できないので「未分離」に入れる。
"""
import argparse
import json
import re
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent


def seconds(span):
    if not span or not span.get("started_at") or not span.get("finished_at"):
        return None
    a, b = (datetime.fromisoformat(span[k].replace("Z", "+00:00")) for k in ("started_at", "finished_at"))
    return (b - a).total_seconds()


def lines(path):
    return [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []


def trial_record(trial):
    result = json.loads((trial / "result.json").read_text())
    requests = lines(trial / "agent" / "requests.jsonl")
    session = lines(trial / "agent" / "session.jsonl")

    # ツール時間 = 結果の記録時刻 - 直前の記録時刻 (docker exec と cp を含む)
    names, tools, previous = {}, [], None
    for message in session:
        for call in message.get("tool_calls") or []:
            names[call["id"]] = call["function"]["name"]
        t = datetime.fromisoformat(message["t"])
        if message["role"] == "tool":
            name = names.get(message["tool_call_id"], "?")
            if name != "finish":
                tools.append((name, (t - previous).total_seconds(), message["content"]))
        previous = t

    split = [r for r in requests if r["ttft"] is not None]
    # エミュレーション起因が疑われる出力。合否は変えず、該当を記録するだけ (人が確認する)
    suspects = sorted({m[0] for _, _, c in tools for m in re.finditer(
        r"(?i)rosetta error[^\n]{0,80}|qemu[^\n]{0,40}(?:error|signal)[^\n]{0,40}|illegal instruction|exec format error", c)})
    # 直前の応答までの (入力+出力) の9割未満しか再利用できなければ、再prefillとみなす
    broken, before = [], None
    for i, r in enumerate(requests):
        if before and r["cached"] < 0.9 * before:
            broken.append({"request": i, "expected": before, "cached": r["cached"]})
        before = r["prompt"] + r["out"]
    prompt = sum(r["prompt"] for r in requests)
    cached = sum(r["cached"] for r in requests)
    error = (result.get("exception_info") or {}).get("exception_type")
    return {
        "task": result["task_name"].split("/")[-1],
        "trial": trial.name,
        "task_checksum": result.get("task_checksum"),
        "passed": ((result.get("verifier_result") or {}).get("rewards") or {}).get("reward") == 1,
        "timeout": error == "AgentTimeoutError",
        "error": error,
        "total_sec": seconds(result),
        "env_setup_sec": seconds(result.get("environment_setup")),
        "agent_sec": seconds(result.get("agent_execution")),
        "verifier_sec": seconds(result.get("verifier")),
        "requests": len(requests),
        "prefill_sec": sum(r["ttft"] for r in split),
        "decode_sec": sum(r["sec"] - r["ttft"] for r in split),
        "unsplit_sec": sum(r["sec"] for r in requests if r["ttft"] is None),
        "unsplit_requests": len(requests) - len(split),
        "input_tokens": prompt,
        "cached_tokens": cached,
        "new_input_tokens": prompt - cached,
        "output_tokens": sum(r["out"] for r in requests),
        "cache_reuse": cached / prompt if prompt else None,
        "full_reprefills": broken,
        "emulation_suspects": suspects,
        "tool_calls": len(tools),
        "tool_sec": sum(t for _, t, _ in tools),
        "bash_calls": sum(n == "bash" for n, _, _ in tools),
        "bash_sec": sum(t for n, t, _ in tools if n == "bash"),
        "bash_timeouts": sum(n == "bash" and "[タイムアウト (" in c for n, _, c in tools),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("jobs", nargs="+")
    ap.add_argument("--out", type=Path, help="tasks.json と tasks.md を書き出すディレクトリ")
    args = ap.parse_args()

    records = [trial_record(trial) for job in args.jobs
               for trial in sorted((HERE / "results" / "jobs" / job).glob("*__*"))
               if (trial / "result.json").exists()
               and json.loads((trial / "result.json").read_text()).get("finished_at")]

    def f(value):
        return "-" if value is None else f"{value:.0f}"

    out = ["| タスク | 合否 | 時間切れ | 総時間s | agent s | prefill s | decode s | 未分離 s | 入力tok | うち新規 | 出力tok "
           "| 再利用率 | 全再prefill | 推論回数 | ツール回数 | ツールs | うちbash s |",
           "|" + "---|" * 17]
    for r in records:
        out.append(f"| {r['task']} | {'合格' if r['passed'] else '不合格'} | {'あり' if r['timeout'] else 'なし'} "
                   f"| {f(r['total_sec'])} | {f(r['agent_sec'])} | {f(r['prefill_sec'])} | {f(r['decode_sec'])} "
                   f"| {f(r['unsplit_sec'])} | {r['input_tokens']} | {r['new_input_tokens']} | {r['output_tokens']} "
                   f"| {100 * (r['cache_reuse'] or 0):.1f}% | {len(r['full_reprefills'])} | {r['requests']} "
                   f"| {r['tool_calls']} | {f(r['tool_sec'])} | {f(r['bash_sec'])} |")
    if records:
        def total(key):
            return sum(r[key] or 0 for r in records)
        out.append("")
        out.append(f"合格 {sum(r['passed'] for r in records)}/{len(records)}、時間切れ {sum(r['timeout'] for r in records)}件")
        out.append(f"agent実行 {total('agent_sec'):.0f}s = prefill {total('prefill_sec'):.0f} + decode "
                   f"{total('decode_sec'):.0f} + 未分離 {total('unsplit_sec'):.0f} + ツール {total('tool_sec'):.0f} + その他")
        flagged = [r["task"] for r in records if r["emulation_suspects"]]
        out.append(f"エミュレーション起因が疑われる出力のあったタスク: {', '.join(flagged) or 'なし'}")
        errors = [f"{r['task']}({r['error']})" for r in records if r["error"] and not r["timeout"]]
        out.append(f"時間切れ以外の実行エラー: {', '.join(errors) or 'なし'}")
        passed = sum(r["passed"] for r in records)
        hours = total("total_sec") / 3600  # 各トライアルの総時間 (環境構築・agent・verifier) の合計
        agent_hours = total("agent_sec") / 3600
        out.append(f"Tasks/hour: 完了 {len(records) / hours:.2f}、合格 {passed / hours:.2f} (トライアル総時間 {hours:.1f}h)。"
                   f"agent実行時間のみなら 完了 {len(records) / agent_hours:.2f}、合格 {passed / agent_hours:.2f} (agent {agent_hours:.1f}h)")
        out.append(f"Tokens/solved task: 出力 {total('output_tokens') / max(passed, 1):.0f}tok、新規入力 "
                   f"{total('new_input_tokens') / max(passed, 1):.0f}tok、入力全体 {total('input_tokens') / max(passed, 1):.0f}tok "
                   f"(全タスクの消費を合格数で割る)")
        out.append(f"入力 {total('input_tokens')}tok (新規 {total('new_input_tokens')}) / 出力 {total('output_tokens')}tok")
    text = "\n".join(out)
    print(text)
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "tasks.json").write_text(json.dumps(records, indent=1, ensure_ascii=False))
        (args.out / "tasks.md").write_text(text + "\n")


if __name__ == "__main__":
    main()
