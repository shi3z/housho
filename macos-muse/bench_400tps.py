#!/usr/bin/env python3
"""bench_400tps.py — 400 tok/s 目標のベンチマーク

同時セッション数 1, 2, 4, 8, 16, 32, 50 で:
- 合計スループット (tok/s)
- 各セッションの速度
- TTFT (Time To First Token)
- メモリ使用量

DFlash-2 有効/無効の比較
"""

import json
import os
import subprocess
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Optional

PORT = 8000
MAX_TOKENS = 100

@dataclass
class SessionResult:
    session_id: str
    tokens: int
    total_time: float
    ttft: Optional[float]
    tok_per_sec: float
    error: Optional[str] = None


def get_memory_usage():
    """GPU/Unified Memory 使用量を取得"""
    try:
        # macOS では vm_stat と memory_pressure を使用
        result = subprocess.run(
            ["memory_pressure"],
            capture_output=True, text=True, timeout=5
        )
        # "System-wide memory free percentage: XX%"
        for line in result.stdout.split("\n"):
            if "free percentage" in line.lower():
                try:
                    pct = int(line.split(":")[1].strip().replace("%", ""))
                    return {"free_pct": pct, "used_pct": 100 - pct}
                except:
                    pass
    except:
        pass

    # フォールバック: ps でプロセスメモリ
    try:
        result = subprocess.run(
            ["ps", "-o", "rss=", "-p", str(os.getpid())],
            capture_output=True, text=True, timeout=5
        )
        rss_kb = int(result.stdout.strip())
        return {"process_rss_mb": rss_kb // 1024}
    except:
        return {}


def run_session(session_id: str, prompt: str, max_tokens: int = MAX_TOKENS) -> SessionResult:
    """単一セッションでの生成"""
    body = {
        "model": "glimmer_1_5",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
        "session_id": session_id
    }

    req = urllib.request.Request(
        f"http://127.0.0.1:{PORT}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"}
    )

    tokens = 0
    t0 = time.time()
    ttft = None

    try:
        with urllib.request.urlopen(req, timeout=300) as resp:
            for line in resp:
                if not line.startswith(b"data:"):
                    continue
                data = line[5:].strip()
                if data == b"[DONE]":
                    break
                chunk = json.loads(data)
                usage = chunk.get("usage", {})
                if usage.get("completion_tokens"):
                    tokens = usage["completion_tokens"]
                for choice in chunk.get("choices", []):
                    delta = choice.get("delta", {})
                    if (delta.get("content") or delta.get("reasoning_content")) and ttft is None:
                        ttft = time.time() - t0
    except Exception as e:
        return SessionResult(
            session_id=session_id,
            tokens=0,
            total_time=time.time() - t0,
            ttft=None,
            tok_per_sec=0,
            error=str(e)
        )

    total_time = time.time() - t0
    return SessionResult(
        session_id=session_id,
        tokens=tokens,
        total_time=total_time,
        ttft=ttft,
        tok_per_sec=tokens / total_time if total_time > 0 else 0
    )


def close_session(session_id: str):
    try:
        req = urllib.request.Request(
            f"http://127.0.0.1:{PORT}/v1/sessions/{session_id}",
            method="DELETE"
        )
        urllib.request.urlopen(req, timeout=5)
    except:
        pass


def benchmark_concurrent(num_sessions: int, prompts: list[str], max_tokens: int = MAX_TOKENS):
    """並列セッションのベンチマーク"""
    results: list[SessionResult] = []

    mem_before = get_memory_usage()
    t0 = time.time()

    with ThreadPoolExecutor(max_workers=num_sessions) as executor:
        futures = {}
        for i in range(num_sessions):
            session_id = f"bench_{num_sessions}_{i}"
            prompt = prompts[i % len(prompts)]
            future = executor.submit(run_session, session_id, prompt, max_tokens)
            futures[future] = session_id

        for future in as_completed(futures):
            result = future.result()
            results.append(result)
            close_session(futures[future])

    total_time = time.time() - t0
    mem_after = get_memory_usage()

    # 集計
    total_tokens = sum(r.tokens for r in results)
    successful = [r for r in results if r.error is None]
    errors = [r for r in results if r.error is not None]

    ttfts = [r.ttft for r in successful if r.ttft is not None]
    individual_tps = [r.tok_per_sec for r in successful]

    return {
        "num_sessions": num_sessions,
        "total_tokens": total_tokens,
        "total_time": total_time,
        "aggregate_tok_per_sec": total_tokens / total_time if total_time > 0 else 0,
        "successful": len(successful),
        "errors": len(errors),
        "ttft_min": min(ttfts) if ttfts else None,
        "ttft_max": max(ttfts) if ttfts else None,
        "ttft_avg": sum(ttfts) / len(ttfts) if ttfts else None,
        "individual_tps_min": min(individual_tps) if individual_tps else None,
        "individual_tps_max": max(individual_tps) if individual_tps else None,
        "individual_tps_avg": sum(individual_tps) / len(individual_tps) if individual_tps else None,
        "memory_before": mem_before,
        "memory_after": mem_after,
        "error_messages": [r.error for r in errors][:3]  # 最初の3つだけ
    }


def run_full_benchmark(dflash_enabled: bool = True):
    """完全なベンチマーク実行"""
    prompts = [
        "Write a Python function to calculate fibonacci numbers efficiently",
        "Explain the quicksort algorithm step by step",
        "Write a Rust implementation of a binary search tree",
        "Describe how TCP congestion control works",
        "Write a JavaScript async function for rate limiting",
        "Explain the CAP theorem with examples",
        "Write a SQL query to find the top 10 customers by revenue",
        "Describe the difference between processes and threads",
    ]

    # 追加のプロンプト（50セッション用）
    for i in range(50):
        prompts.append(f"Write a function that calculates the {i+1}th prime number")

    session_counts = [1, 2, 4, 8, 16, 32, 50]
    results = []

    mode = "DFlash ON" if dflash_enabled else "DFlash OFF"
    print(f"\n{'='*70}")
    print(f"Benchmark: {mode}")
    print(f"{'='*70}")
    print(f"{'Sessions':>8} {'Tokens':>8} {'Time':>8} {'Agg TPS':>10} {'Ind TPS':>12} {'TTFT':>10}")
    print("-" * 70)

    for n in session_counts:
        result = benchmark_concurrent(n, prompts)
        results.append(result)

        ind_tps = f"{result['individual_tps_avg']:.1f}" if result['individual_tps_avg'] else "N/A"
        ttft = f"{result['ttft_avg']:.2f}s" if result['ttft_avg'] else "N/A"

        print(f"{n:>8} {result['total_tokens']:>8} {result['total_time']:>7.2f}s "
              f"{result['aggregate_tok_per_sec']:>9.1f} {ind_tps:>12} {ttft:>10}")

        if result['errors'] > 0:
            print(f"         Errors: {result['errors']}")

        # クールダウン
        time.sleep(1)

    return results


def check_server_config():
    """サーバー設定を確認"""
    try:
        req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/models")
        with urllib.request.urlopen(req, timeout=10) as resp:
            data = json.load(resp)
            model = data["data"][0]
            print(f"Model: {model['id']}")
            print(f"Context length: {model.get('context_length', 'N/A')}")
    except Exception as e:
        print(f"Server check failed: {e}")


def main():
    print("=" * 70)
    print("M3 Ultra 512GB - 400 tok/s Target Benchmark")
    print("=" * 70)

    check_server_config()

    # DFlash ON (デフォルト)
    results_on = run_full_benchmark(dflash_enabled=True)

    # 最高スループット
    best = max(results_on, key=lambda r: r["aggregate_tok_per_sec"])
    print(f"\nBest result: {best['num_sessions']} sessions, {best['aggregate_tok_per_sec']:.1f} tok/s")

    # 400 tok/s 達成状況
    target = 400
    achieved = best['aggregate_tok_per_sec']
    gap = target - achieved

    print(f"\nTarget: {target} tok/s")
    print(f"Achieved: {achieved:.1f} tok/s")
    print(f"Gap: {gap:.1f} tok/s ({gap/target*100:.1f}%)")

    if achieved >= target:
        print("\n🎉 TARGET ACHIEVED!")
    else:
        print(f"\nTo reach {target} tok/s, need {target/achieved:.2f}x improvement")

    # JSON出力
    output = {
        "target_tps": target,
        "best_tps": achieved,
        "best_sessions": best["num_sessions"],
        "results": results_on
    }

    with open("bench_400tps_results.json", "w") as f:
        json.dump(output, f, indent=2)

    print("\nResults saved to bench_400tps_results.json")


if __name__ == "__main__":
    main()
