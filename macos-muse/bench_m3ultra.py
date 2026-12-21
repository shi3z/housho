#!/usr/bin/env python3
"""bench_m3ultra.py — M3 Ultra 最適化のベンチマーク

単一エージェント vs マルチエージェントのスループット比較、
およびセッションプールの効率測定
"""

import argparse
import json
import os
import sys
import time
import threading
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

# ---------------------------------------------------------------- 設定

DEFAULT_PORT = 8000
DEFAULT_MAX_TOKENS = 100

# ---------------------------------------------------------------- 推論クライアント

def generate_completion(session_id, prompt, max_tokens=100, port=DEFAULT_PORT):
    """単一のコンプリーションを実行"""
    body = {
        "model": "glimmer_1_5",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if session_id:
        body["session_id"] = session_id

    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"}
    )

    tokens = 0
    t0 = time.time()
    ttft = None

    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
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
                    if delta.get("content") and ttft is None:
                        ttft = time.time() - t0
    except Exception as e:
        return {"error": str(e), "session_id": session_id}

    total_time = time.time() - t0
    return {
        "session_id": session_id,
        "tokens": tokens,
        "total_time": total_time,
        "ttft": ttft,
        "tok_per_sec": tokens / total_time if total_time > 0 else 0
    }


def close_session(session_id, port=DEFAULT_PORT):
    """セッションを閉じる"""
    try:
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/sessions/{session_id}",
            method="DELETE"
        )
        urllib.request.urlopen(req, timeout=5)
    except:
        pass


# ---------------------------------------------------------------- ベンチマーク

def bench_single(prompts, max_tokens=100, port=DEFAULT_PORT):
    """単一エージェント (逐次実行) のベンチマーク"""
    results = []
    total_tokens = 0
    t0 = time.time()

    for i, prompt in enumerate(prompts):
        session_id = f"bench_single_{i}"
        result = generate_completion(session_id, prompt, max_tokens, port)
        results.append(result)
        if "tokens" in result:
            total_tokens += result["tokens"]
        close_session(session_id, port)

    total_time = time.time() - t0
    return {
        "mode": "single",
        "num_prompts": len(prompts),
        "total_tokens": total_tokens,
        "total_time": total_time,
        "aggregate_tok_per_sec": total_tokens / total_time if total_time > 0 else 0,
        "results": results
    }


def bench_multi(prompts, max_tokens=100, port=DEFAULT_PORT):
    """マルチエージェント (並列実行) のベンチマーク"""
    results = []
    total_tokens = 0
    t0 = time.time()

    with ThreadPoolExecutor(max_workers=len(prompts)) as executor:
        futures = {}
        for i, prompt in enumerate(prompts):
            session_id = f"bench_multi_{i}"
            future = executor.submit(generate_completion, session_id, prompt, max_tokens, port)
            futures[future] = session_id

        for future in as_completed(futures):
            result = future.result()
            results.append(result)
            if "tokens" in result:
                total_tokens += result["tokens"]
            close_session(futures[future], port)

    total_time = time.time() - t0
    return {
        "mode": "multi",
        "num_prompts": len(prompts),
        "total_tokens": total_tokens,
        "total_time": total_time,
        "aggregate_tok_per_sec": total_tokens / total_time if total_time > 0 else 0,
        "results": results
    }


def bench_sustained(num_sessions, duration_sec=30, max_tokens=100, port=DEFAULT_PORT):
    """持続的マルチセッションベンチマーク

    指定した数のセッションを並列で動かし続け、全体のスループットを測定
    """
    prompts = [
        "Write a Python function to calculate fibonacci numbers",
        "Explain how quicksort algorithm works",
        "Write a Rust implementation of a linked list",
        "Describe the difference between TCP and UDP",
        "Write a SQL query to find duplicate records",
        "Explain how garbage collection works in Python",
        "Write a JavaScript function to debounce events",
        "Describe the CAP theorem in distributed systems",
    ]

    total_tokens = 0
    total_requests = 0
    lock = threading.Lock()
    stop_event = threading.Event()

    def worker(worker_id):
        nonlocal total_tokens, total_requests
        prompt_idx = 0
        while not stop_event.is_set():
            session_id = f"bench_sustained_{worker_id}_{total_requests}"
            prompt = prompts[prompt_idx % len(prompts)]
            result = generate_completion(session_id, prompt, max_tokens, port)
            close_session(session_id, port)

            with lock:
                if "tokens" in result:
                    total_tokens += result["tokens"]
                total_requests += 1
            prompt_idx += 1

    t0 = time.time()
    threads = [threading.Thread(target=worker, args=(i,)) for i in range(num_sessions)]
    for t in threads:
        t.start()

    time.sleep(duration_sec)
    stop_event.set()

    for t in threads:
        t.join()

    total_time = time.time() - t0
    return {
        "mode": "sustained",
        "num_sessions": num_sessions,
        "duration_sec": duration_sec,
        "total_requests": total_requests,
        "total_tokens": total_tokens,
        "total_time": total_time,
        "aggregate_tok_per_sec": total_tokens / total_time if total_time > 0 else 0,
        "requests_per_sec": total_requests / total_time if total_time > 0 else 0
    }


# ---------------------------------------------------------------- メイン

def main():
    ap = argparse.ArgumentParser(description="M3 Ultra ベンチマーク")
    ap.add_argument("--port", type=int, default=DEFAULT_PORT)
    ap.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    ap.add_argument("--sustained", type=int, metavar="N",
                    help="N セッションで持続ベンチマーク")
    ap.add_argument("--duration", type=int, default=30,
                    help="持続ベンチマークの時間 (秒)")
    ap.add_argument("--json", action="store_true", help="JSON で出力")
    args = ap.parse_args()

    # プロンプトセット
    prompts = [
        "Write a Python function that reverses a string",
        "Explain how hash maps work",
        "Write a Rust function to find prime numbers",
        "Describe the observer pattern in software design",
    ]

    results = {}

    if args.sustained:
        print(f"Sustained benchmark: {args.sustained} sessions for {args.duration}s...")
        results["sustained"] = bench_sustained(
            args.sustained, args.duration, args.max_tokens, args.port
        )
    else:
        print("Single agent benchmark (sequential)...")
        results["single"] = bench_single(prompts, args.max_tokens, args.port)

        print("Multi agent benchmark (parallel)...")
        results["multi"] = bench_multi(prompts, args.max_tokens, args.port)

    if args.json:
        print(json.dumps(results, indent=2))
    else:
        print("\n" + "=" * 60)
        print("M3 Ultra Benchmark Results")
        print("=" * 60)

        for mode, data in results.items():
            print(f"\n[{mode.upper()}]")
            if mode == "sustained":
                print(f"  Sessions: {data['num_sessions']}")
                print(f"  Duration: {data['duration_sec']}s")
                print(f"  Requests: {data['total_requests']}")
            else:
                print(f"  Prompts: {data['num_prompts']}")

            print(f"  Total tokens: {data['total_tokens']}")
            print(f"  Total time: {data['total_time']:.2f}s")
            print(f"  Aggregate: {data['aggregate_tok_per_sec']:.1f} tok/s")

            if mode == "sustained":
                print(f"  Requests/sec: {data['requests_per_sec']:.2f}")

        # 比較
        if "single" in results and "multi" in results:
            speedup = (results["multi"]["aggregate_tok_per_sec"] /
                      results["single"]["aggregate_tok_per_sec"]
                      if results["single"]["aggregate_tok_per_sec"] > 0 else 0)
            print(f"\n  Multi/Single speedup: {speedup:.2f}x")


if __name__ == "__main__":
    main()
