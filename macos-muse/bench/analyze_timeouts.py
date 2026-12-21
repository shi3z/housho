#!/usr/bin/env python3
"""時間切れ (または全) タスクの時間分解と原因分類。

使い方: python3 analyze_timeouts.py [--all] [--out DIR] ジョブ名...

測れるもの (ログから直接):  LLM の prefill/decode/未分離、ツール呼び出し時間、検証結果
推定するもの (ヒューリスティック):  bash コマンドの種別 (正規表現)、成果物の最初の書き込み、同一失敗の反復、
  解法切り替えの代理指標、Docker 呼び出しのオーバーヘッド、Rosetta の影響可能性
分類規則はこのファイルの classify() にあり、規則ベース。表は人が確認するための下書きで、判定ではない。
Rosetta による低下は、このログだけでは測れない。可能性のフラグだけを付ける。
"""
import argparse
import json
import re
import statistics
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent

# 命令の種別。上から順に最初に当たったものを採る (パイプ内の別コマンドは見ない)。
CATEGORIES = [
    ("install", r"\b(apt|apt-get|pip3?|npm|yarn|curl|wget|git clone|opam|cargo fetch|conda|dpkg|docker)\b"),
    ("compile", r"\b(gcc|g\+\+|cc|clang\+*|make|cmake|ninja|cargo build|cargo|rustc|javac|ocamlfind|ocamlopt|dune|nasm|ld|tsc|go build|configure)\b"),
    ("run", r"\b(python3?|Rscript|julia|stan|node|java|perl|ruby|ffmpeg|pytest|bash|sh|sage|octave|lua)\b|\./\S+"),
    ("wait", r"\b(sleep|wait|timeout)\b"),
    ("inspect", r"\b(ls|cat|head|tail|grep|rg|find|sed|awk|strings|nm|objdump|file|wc|diff|cmp|od|xxd|hexdump|stat|du|df|echo|pwd|cd|which|readelf|ldd)\b"),
]
ERROR = re.compile(r"(?i)traceback|error|exception|failed|no such file|not found|cannot|undefined|segfault|timed out|"
                   r"\[タイムアウト")
ARTIFACT = re.compile(r"(?<![\w.])/(?:[\w.-]+/)*[\w-]+\.[A-Za-z0-9]{1,8}(?![\w/]|\.\w)")
SWITCH = re.compile(r"(?i)different approach|another approach|alternative|instead|switch|new approach|rewrite|from scratch")


def parse_time(value):
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def lines(path):
    return [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []


def category(command):
    for name, pattern in CATEGORIES:
        if re.search(pattern, command):
            return name
    return "other"


def signature(text):
    text = re.sub(r"0x[0-9a-f]+|\d+(\.\d+)?", "#", text.lower())
    return re.sub(r"\s+", " ", text).strip()[:160]


def time_limit(task):
    toml = HERE / "data" / "terminal-bench-2-1" / task / "task.toml"
    match = re.search(r"\[agent\][^\[]*?timeout_sec\s*=\s*([\d.]+)", toml.read_text()) if toml.exists() else None
    return float(match.group(1)) if match else None


def analyze(trial, rate=None):
    result = json.loads((trial / "result.json").read_text())
    requests = lines(trial / "agent" / "requests.jsonl")
    session = lines(trial / "agent" / "session.jsonl")
    agent = result.get("agent_execution") or {}
    agent_sec = (parse_time(agent["finished_at"]) - parse_time(agent["started_at"])).total_seconds() if agent.get("finished_at") else None
    error = (result.get("exception_info") or {}).get("exception_type")
    passed = ((result.get("verifier_result") or {}).get("rewards") or {}).get("reward") == 1

    start = parse_time(session[0]["t"]) if session else None
    instruction = session[0]["content"] if session and isinstance(session[0].get("content"), str) else ""
    artifacts = sorted(set(ARTIFACT.findall(instruction)))

    names, calls, tools, previous = {}, {}, [], None
    for message in session:
        t = parse_time(message["t"])
        for call in message.get("tool_calls") or []:
            try:
                arguments = json.loads(call["function"]["arguments"])
            except (ValueError, TypeError):
                arguments = {}
            names[call["id"]] = call["function"]["name"]
            calls[call["id"]] = arguments
        if message["role"] == "tool":
            name = names.get(message["tool_call_id"], "?")
            if name != "finish":
                arguments = calls.get(message["tool_call_id"], {})
                command = arguments.get("command", "") if name == "bash" else ""
                tools.append({"name": name, "sec": (t - previous).total_seconds(), "at": (t - start).total_seconds(),
                              "command": command, "args": arguments, "output": message["content"] or "",
                              "category": category(command) if name == "bash" else name})
        previous = t

    split = [r for r in requests if r["ttft"] is not None]
    prefill = sum(r["ttft"] for r in split)
    decode = sum(r["sec"] - r["ttft"] for r in split)
    unsplit = sum(r["sec"] for r in requests if r["ttft"] is None)
    # 未分離の応答 (ttft なし) は、新規入力トークン / 実測 prefill 速度で prefill 時間を推定し、残りを decode とする [推定]
    prefill_est = decode_est = 0.0
    for r in requests:
        if r["ttft"] is not None:
            prefill_est += r["ttft"]
            decode_est += r["sec"] - r["ttft"]
        else:
            guess = min(r["sec"], (r["prompt"] - r["cached"]) / rate) if rate else 0.0
            prefill_est += guess
            decode_est += r["sec"] - guess
    tool_sec = sum(x["sec"] for x in tools)
    by_category = {}
    for x in tools:
        by_category[x["category"]] = by_category.get(x["category"], 0) + x["sec"]

    # Docker 呼び出しのオーバーヘッド: 短い読み取り系呼び出しの中央値 x 呼び出し数 (推定の下限側)
    quick = [x["sec"] for x in tools if x["name"] in ("read_file", "list_dir")]
    docker_overhead = statistics.median(quick) * len(tools) if quick else None

    # 成果物への最初の書き込み (呼び出しが成功したかは見ない)
    def writes(x):
        for path in artifacts:
            if x["name"] in ("write_file", "edit_file") and x["args"].get("path") == path:
                return path
            if x["name"] == "bash" and path in x["command"] and re.search(r">|\bcp\b|\bmv\b|\btee\b|-o\s|open\(|write", x["command"]):
                return path
        return None

    # 入力ファイルの除外: そのパスへの最初のアクセスが書き込みでなく、存在しないという出力でもなければ、開始時から存在した入力とみなす [推定]
    def mentions(x, path):
        return x["args"].get("path") == path or path in x["command"]

    inputs = set()
    for path in artifacts:
        first = next((x for x in tools if mentions(x, path)), None)
        if first and not writes(first) and not re.search(r"(?i)no such file|not found|cannot access|does not exist|存在しません", first["output"][:500]):
            inputs.add(path)
    artifacts = [path for path in artifacts if path not in inputs]
    first_artifact = next(((x["at"], writes(x)) for x in tools if writes(x)), (None, None))
    last_artifact = max((x["at"] for x in tools if writes(x)), default=None)

    # 同一失敗の反復: 同じ正規化コマンドが2回以上、出力にエラーを含む
    seen, repeats = {}, 0
    for x in tools:
        if x["name"] == "bash" and ERROR.search(x["output"][:2000]):
            key = signature(x["command"])
            seen[key] = seen.get(key, 0) + 1
    repeats = sum(n - 1 for n in seen.values() if n > 1)
    error_lines = {}
    for x in tools:
        match = next((signature(line) for line in x["output"].splitlines() if ERROR.search(line)), None)
        if match:
            error_lines[match] = error_lines.get(match, 0) + 1
    repeated_errors = sum(n - 1 for n in error_lines.values() if n > 2)

    written = {x["args"].get("path") for x in tools if x["name"] in ("write_file", "edit_file") and x["args"].get("path")}
    switch_words = sum(bool(SWITCH.search(m.get("reasoning_content") or "")) for m in session if m["role"] == "assistant")

    # 最初の成果物を書くまでの、読み取り系 (inspect/read_file/list_dir) 呼び出しの割合
    before = [x for x in tools if first_artifact[0] is None or x["at"] <= first_artifact[0]]
    inspect_share = (sum(x["category"] in ("inspect", "read_file", "list_dir") for x in before) / len(before)) if before else None
    long_commands = [x for x in tools if x["name"] == "bash" and x["sec"] >= 60]
    verifier = ""
    stdout = trial / "verifier" / "test-stdout.txt"
    if stdout.exists():
        verifier = "; ".join(line.strip()[:160] for line in stdout.read_text(errors="replace").splitlines()
                             if line.startswith(("FAILED", "ERROR")))[:600]

    return {
        "task": result["task_name"].split("/")[-1], "limit_sec": time_limit(result["task_name"].split("/")[-1]), "passed": passed, "timeout": error == "AgentTimeoutError",
        "error": error, "agent_sec": agent_sec, "requests": len(requests), "tool_calls": len(tools),
        "total_sec": (result.get("finished_at") and result.get("started_at") and
                      (parse_time(result["finished_at"]) - parse_time(result["started_at"])).total_seconds()),
        "out_tokens": sum(r["out"] for r in requests),
        "prefill_est": prefill_est, "decode_est": decode_est, "inspect_share_before_first_artifact": inspect_share,
        "llm_prefill": prefill, "llm_decode": decode, "llm_unsplit": unsplit,
        "tool_sec": tool_sec, "tool_by_category": by_category,
        "other_wait": None if agent_sec is None else agent_sec - prefill - decode - unsplit - tool_sec,
        "docker_overhead_est": docker_overhead,
        "artifacts_in_instruction": artifacts,
        "first_artifact_write_sec": first_artifact[0], "first_artifact_path": first_artifact[1],
        "last_artifact_write_sec": last_artifact,
        "seconds_after_last_artifact_write": None if last_artifact is None or agent_sec is None else agent_sec - last_artifact,
        "same_failure_repeats": repeats, "repeated_error_lines": repeated_errors,
        "distinct_files_written": len(written), "switch_word_turns": switch_words,
        "commands_over_60s": len(long_commands), "longest_command_sec": max((x["sec"] for x in tools), default=0),
        "last_commands": [x["command"][:120] for x in tools[-3:] if x["command"]],
        "verifier_failures": verifier,
        "full_reprefills": sum(1 for i, r in enumerate(requests[1:], 1)
                               if r["cached"] < 0.9 * (requests[i - 1]["prompt"] + requests[i - 1]["out"])),
    }


def classify_time(r):
    """時間消費の分類。agent 時間に対する、prefill (推定) / decode (推定) / ツールの最大要素が50%以上ならその要素。"""
    if not r["agent_sec"] or r["requests"] < 5:
        return "Unknown", "ログが短い、または agent 時間なし"
    shares = {"Prefill-bound": r["prefill_est"] / r["agent_sec"], "Decode-bound": r["decode_est"] / r["agent_sec"],
              "Tool-bound": r["tool_sec"] / r["agent_sec"]}
    label, top = max(shares.items(), key=lambda kv: kv[1])
    detail = ", ".join(f"{k.split('-')[0]} {v:.0%}" for k, v in shares.items())
    return (label if top >= 0.5 else "Mixed"), detail


def classify_strategy(r):
    """探索戦略の分類 (時間消費とは独立)。該当するフラグをすべて返し、先頭を主ラベルにする。
    優先順: Repeated failures > Missing deliverable > Excessive exploration > No measurable progress。
    時間は実行時間ではなく『制限時間』に対する割合で見る。合格したタスクは成果物が存在したので、
    成果物に関するフラグ (Missing / Excessive / No progress) は付けない (Repeated failures だけ残す)。
    成果物の検出は、パスを含む書き込み呼び出しだけを見る。スクリプト内で書く場合は見逃す。"""
    if not r["agent_sec"] or r["requests"] < 5:
        return ["Unknown"], "ログが短い"
    flags, notes = [], []
    limit = r["limit_sec"] or r["agent_sec"]
    repeats = r["same_failure_repeats"] + r["repeated_error_lines"]
    if repeats >= 8:
        flags.append("Repeated failures"); notes.append(f"同一失敗 {repeats} 回")
    have = bool(r["artifacts_in_instruction"])
    first, last = r["first_artifact_write_sec"], r["last_artifact_write_sec"]
    share = r["inspect_share_before_first_artifact"]
    if not r["passed"]:
        if have and first is None:
            flags.append("Missing deliverable"); notes.append("成果物を一度も書いていない")
        if have and (first is None or first > 0.5 * limit) and share is not None and share >= 0.5:
            flags.append("Excessive exploration"); notes.append(f"成果物前の読み取り系 {share:.0%}、最初の書き込み {num_(first)}")
        if have and first is not None and last is not None and last < 0.6 * r["agent_sec"]:
            flags.append("No measurable progress"); notes.append(f"最後の成果物更新が {last:.0f}s (終盤40%は更新なし)")
    if flags:
        return flags, "; ".join(notes)
    if r["passed"]:
        return ["Normal"], "合格 (成果物は存在した)"
    if not have:
        return ["Unknown"], "指示文から成果物のパスを特定できず、反復も閾値未満"
    return ["Normal"], "いずれのフラグにも該当しない"


def num_(value):
    return "なし" if value is None else f"{value:.0f}s"


SPEEDS = (1.0, 1.5, 2.0, 3.0, 4.0, 8.0)


def virtual_time(r, sp, sd):
    """prefill を sp 倍、decode を sd 倍にしたときの agent 時間。ツール時間とその他の待ちは固定。
    エージェントは推論とツール実行を直列に行うので、二重計上はない (その他の待ち >= 0 を検証する)。"""
    return r["agent_sec"] - (r["prefill_est"] - r["prefill_est"] / sp) - (r["decode_est"] - r["decode_est"] / sd)


def extra_budget(r, sp, sd):
    """同じ行動比率を保った場合の、追加で使える時間・推論回数・出力トークン [推定]。合格率は推定しない。
    元の軌跡が agent 制限時間で打ち切られたタスク (時間切れ) だけが意味を持つ。"""
    fast = virtual_time(r, sp, sd)
    freed = r["agent_sec"] - fast
    per_round = fast / r["requests"] if r["requests"] else None
    rounds = freed / per_round if per_round else None
    return {"extra_sec": freed, "extra_rounds": rounds,
            "extra_output_tokens": None if rounds is None else rounds * r["out_tokens"] / r["requests"]}


def prefill_rate(trials):
    """実測の prefill 速度 (新規入力トークン/秒) の中央値。ttft が測れた応答のうち新規入力500トークン以上のもの。"""
    rates = []
    for trial in trials:
        for r in lines(trial / "agent" / "requests.jsonl"):
            new = r["prompt"] - r["cached"]
            if r["ttft"] and new >= 500:
                rates.append(new / r["ttft"])
    return statistics.median(rates) if rates else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("jobs", nargs="+")
    ap.add_argument("--all", action="store_true", help="時間切れ以外も分析する")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    trials = [t for job in args.jobs for t in sorted((HERE / "results" / "jobs" / job).glob("*__*"))
              if (t / "result.json").exists() and json.loads((t / "result.json").read_text()).get("finished_at")]
    rate = prefill_rate(trials)
    rows = []
    for trial in trials:
        row = analyze(trial, rate)
        if args.all or row["timeout"]:
            row["time_class"], row["time_detail"] = classify_time(row)
            row["strategy_flags"], row["strategy_detail"] = classify_strategy(row)
            compute = (row["tool_by_category"].get("compile", 0) + row["tool_by_category"].get("run", 0)) / (row["agent_sec"] or 1)
            row["rosetta_possible"] = compute >= 0.4  # 可能性のフラグ。測定ではない
            row["speedup"] = {f"{sp}/{sd}": {"agent_sec": virtual_time(row, sp, sd), **extra_budget(row, sp, sd)}
                              for sp in SPEEDS for sd in SPEEDS} if row["agent_sec"] and row["requests"] else {}
            rows.append(row)

    def pct(value, total):
        return "-" if value is None or not total else f"{value / total:.0%}"

    def num(value, spec=".0f"):
        return "-" if value is None else format(value, spec)

    out = [f"実測 prefill 速度の中央値 (推定に使用): {num(rate)} 新規入力tok/s", "",
           "## 1. 時間消費 (prefill/decode は未分離応答を速度で按分した推定を含む)", "",
           "| タスク | 合否 | agent s | prefill | decode | ツール | うち compile | run | install | inspect | その他待ち "
           "| 時間消費 | 内訳 | Rosetta可能性 |", "|" + "---|" * 14]
    for r in rows:
        a, c = r["agent_sec"], r["tool_by_category"]
        out.append(f"| {r['task']} | {'合格' if r['passed'] else '不合格'} | {num(a)} | {pct(r['prefill_est'], a)} | {pct(r['decode_est'], a)} "
                   f"| {pct(r['tool_sec'], a)} | {pct(c.get('compile', 0), a)} | {pct(c.get('run', 0), a)} "
                   f"| {pct(c.get('install', 0), a)} | {pct(c.get('inspect', 0), a)} | {pct(r['other_wait'], a)} "
                   f"| {r['time_class']} | {r['time_detail']} | {'要確認' if r['rosetta_possible'] else '-'} |")
    negative = [r["task"] for r in rows if r["other_wait"] is not None and r["other_wait"] < -1]
    out += ["", f"二重計上の検査: 『その他の待ち』が負のタスク = {', '.join(negative) or 'なし'} "
            "(負なら推論とツールが重なっており、仮想高速化の前提が崩れる)", "",
            "## 2. 探索戦略 (時間消費とは独立。複数該当あり)", "",
            "| タスク | 時間消費 | 探索戦略 (主ラベル先頭) | 最初の成果物 s | 最終書込から s | 同一失敗 | 書いたファイル数 | 根拠 |",
            "|" + "---|" * 8]
    for r in rows:
        out.append(f"| {r['task']} | {r['time_class']} | {' + '.join(r['strategy_flags'])} | {num(r['first_artifact_write_sec'])} "
                   f"| {num(r['seconds_after_last_artifact_write'])} | {r['same_failure_repeats'] + r['repeated_error_lines']} "
                   f"| {r['distinct_files_written']} | {r['strategy_detail']} |")
    from collections import Counter
    out += ["", "時間消費: " + ", ".join(f"{k} {v}" for k, v in Counter(r["time_class"] for r in rows).items()),
            "探索戦略 (複数該当を各々数える): " + ", ".join(f"{k} {v}" for k, v in
                                           Counter(f for r in rows for f in r["strategy_flags"]).items())]

    timeouts = [r for r in rows if r["timeout"] and r["agent_sec"] and r["requests"]]
    out += ["", "## 3. 仮想高速化 (LLM のみ。ツール時間とその他の待ちは固定) [推定]", "",
            "時間切れタスクの『同じ制限時間で追加で使える量』を示す。**合格率は推定しない。**",
            "元の軌跡と同じ行動比率 (推論回数あたりのツール・出力) が続くと仮定する。実際の追加探索は別の軌跡になる。", "",
            "### 3a. prefill と decode を同じ倍率で高速化: 追加で使える時間 s / 推論回数 / 出力トークン", "",
            "| タスク | 制限 s | " + " | ".join(f"{sp}x" for sp in SPEEDS[1:]) + " |", "|" + "---|" * (len(SPEEDS) + 1)]
    for r in timeouts:
        cells = []
        for sp in SPEEDS[1:]:
            e = r["speedup"][f"{sp}/{sp}"]
            cells.append(f"{e['extra_sec']:.0f}s / {num(e['extra_rounds'], '.0f')}回 / {num(e['extra_output_tokens'], '.0f')}tok")
        out.append(f"| {r['task']} | {num(r['agent_sec'])} | " + " | ".join(cells) + " |")
    out += ["", "### 3b. 独立に高速化した場合の、追加で使える時間 s (prefill のみ / decode のみ)", "",
            "| タスク | prefill 4x | prefill 8x | decode 4x | decode 8x |", "|---|---|---|---|---|"]
    for r in timeouts:
        g = lambda k: r["speedup"][k]["extra_sec"]
        out.append(f"| {r['task']} | {g('4.0/1.0'):.0f} | {g('8.0/1.0'):.0f} | {g('1.0/4.0'):.0f} | {g('1.0/8.0'):.0f} |")
    if timeouts:
        out += ["", "### 3c. 全時間切れタスクの合計 (追加で使える時間 / 全体に占める割合)", "",
                "| 倍率 | 追加時間 h | 制限時間の合計に対する割合 |", "|---|---|---|"]
        limit = sum(r["agent_sec"] for r in timeouts)
        for sp in SPEEDS[1:]:
            total = sum(r["speedup"][f"{sp}/{sp}"]["extra_sec"] for r in timeouts)
            out.append(f"| {sp}x | {total / 3600:.2f} | {total / limit:.0%} |")
    if args.all and rows:
        out += ["", "### 3d. 全タスクの仮想 Tasks/hour (時間のみ。verifier・環境構築は固定。合格数は元の結果のまま) [推定]", "",
                "| 倍率 | 総時間 h | 合格 Tasks/hour |", "|---|---|---|"]
        passed = sum(r["passed"] for r in rows)
        for sp in SPEEDS:
            hours = sum((r["total_sec"] or 0) - (r["agent_sec"] or 0) + (virtual_time(r, sp, sp) if r["agent_sec"] and r["requests"] else (r["agent_sec"] or 0))
                        for r in rows) / 3600
            out.append(f"| {sp}x | {hours:.2f} | {passed / hours:.2f} |")
        out.append("(合格数を固定した値なので、時間切れが解けるようになる効果は含まない。実際の効果は別実験で測る。)")
    out += ["", "注: 命令種別・成果物の書き込み・同一失敗・探索戦略は正規表現とログからの推定。",
            "Docker 呼び出しのオーバーヘッドは読み取り系呼び出しの中央値からの推定。",
            "Rosetta 可能性は『compile+run が agent 時間の40%以上』のフラグで、性能低下を測ったものではない。"]
    print("\n".join(out))
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "timeouts.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False))
        (args.out / "timeouts.md").write_text("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
