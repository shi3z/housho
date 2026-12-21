#!/usr/bin/env python3
"""Extended benchmark to find peak throughput"""

import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

PORT = 8000

def run_session(session_id: str, prompt: str, max_tokens: int = 100):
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
    except Exception as e:
        return {"error": str(e), "tokens": 0, "time": time.time() - t0}

    return {"tokens": tokens, "time": time.time() - t0, "tps": tokens / (time.time() - t0) if time.time() > t0 else 0}


def close_session(session_id):
    try:
        req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/sessions/{session_id}", method="DELETE")
        urllib.request.urlopen(req, timeout=5)
    except:
        pass


def benchmark(num_sessions, max_tokens=100):
    prompts = [f"Write a detailed function for calculating the {i+1}th fibonacci number" for i in range(num_sessions)]

    t0 = time.time()
    results = []

    with ThreadPoolExecutor(max_workers=num_sessions) as executor:
        futures = {}
        for i in range(num_sessions):
            future = executor.submit(run_session, f"bench_{num_sessions}_{i}", prompts[i], max_tokens)
            futures[future] = i

        for future in as_completed(futures):
            results.append(future.result())
            close_session(f"bench_{num_sessions}_{futures[future]}")

    total_time = time.time() - t0
    total_tokens = sum(r.get("tokens", 0) for r in results)
    errors = sum(1 for r in results if "error" in r)

    return {
        "sessions": num_sessions,
        "total_tokens": total_tokens,
        "time": total_time,
        "tps": total_tokens / total_time if total_time > 0 else 0,
        "errors": errors
    }


def main():
    print("Extended throughput benchmark (no DFlash)")
    print("=" * 60)
    print(f"{'Sessions':>10} {'Tokens':>10} {'Time':>10} {'TPS':>12} {'Errors':>8}")
    print("-" * 60)

    best_tps = 0
    best_sessions = 0

    # Test wider range of session counts
    for n in [1, 2, 4, 8, 12, 16, 20, 24, 28, 32, 40, 48, 56, 64]:
        result = benchmark(n, max_tokens=100)
        print(f"{result['sessions']:>10} {result['total_tokens']:>10} {result['time']:>9.2f}s {result['tps']:>11.1f} {result['errors']:>8}")

        if result['tps'] > best_tps and result['errors'] == 0:
            best_tps = result['tps']
            best_sessions = result['sessions']

        time.sleep(0.5)  # Brief cooldown

    print("=" * 60)
    print(f"Best: {best_sessions} sessions at {best_tps:.1f} tok/s")
    print(f"Target: 400 tok/s, Gap: {400 - best_tps:.1f} tok/s")


if __name__ == "__main__":
    main()
