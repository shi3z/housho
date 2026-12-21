#!/usr/bin/env python3
"""Deep analysis benchmark - longer generations, memory analysis"""

import json
import subprocess
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

PORT = 8000

def run_session(session_id, prompt, max_tokens):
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
    prefill_tokens = 0
    t0 = time.time()
    ttft = None
    try:
        with urllib.request.urlopen(req, timeout=600) as resp:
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
                if usage.get("prompt_tokens"):
                    prefill_tokens = usage["prompt_tokens"]
                for choice in chunk.get("choices", []):
                    delta = choice.get("delta", {})
                    if (delta.get("content") or delta.get("reasoning_content")) and ttft is None:
                        ttft = time.time() - t0
    except Exception as e:
        return {"error": str(e)}
    return {
        "tokens": tokens,
        "prefill": prefill_tokens,
        "time": time.time() - t0,
        "ttft": ttft
    }


def close_session(session_id):
    try:
        req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/sessions/{session_id}", method="DELETE")
        urllib.request.urlopen(req, timeout=5)
    except:
        pass


def benchmark(num_sessions, max_tokens):
    prompts = [f"Write a detailed essay about topic {i+1} with examples and explanations" for i in range(num_sessions)]

    t0 = time.time()
    results = []

    with ThreadPoolExecutor(max_workers=num_sessions) as ex:
        futures = {}
        for i in range(num_sessions):
            f = ex.submit(run_session, f"deep_{num_sessions}_{i}", prompts[i], max_tokens)
            futures[f] = i
        for f in as_completed(futures):
            results.append(f.result())
            close_session(f"deep_{num_sessions}_{futures[f]}")

    total_time = time.time() - t0
    total_gen = sum(r.get("tokens", 0) for r in results)
    total_prefill = sum(r.get("prefill", 0) for r in results)
    errors = sum(1 for r in results if "error" in r)

    return {
        "sessions": num_sessions,
        "max_tokens": max_tokens,
        "total_gen": total_gen,
        "total_prefill": total_prefill,
        "time": total_time,
        "gen_tps": total_gen / total_time if total_time > 0 else 0,
        "prefill_tps": total_prefill / total_time if total_time > 0 else 0,
        "errors": errors
    }


def main():
    print("Deep throughput analysis")
    print("=" * 70)

    # Test different max_tokens to see impact of generation length
    print("\n1. Impact of generation length (32 sessions)")
    print("-" * 70)
    print(f"{'MaxTok':>8} {'GenTok':>10} {'Time':>10} {'Gen TPS':>12}")

    for max_tok in [50, 100, 200, 300, 500]:
        r = benchmark(32, max_tok)
        print(f"{max_tok:>8} {r['total_gen']:>10} {r['time']:>9.2f}s {r['gen_tps']:>11.1f}")
        time.sleep(1)

    # Test session count impact with longer generations
    print("\n2. Session scaling with 200 tokens per session")
    print("-" * 70)
    print(f"{'Sessions':>10} {'GenTok':>10} {'Time':>10} {'Gen TPS':>12}")

    best_tps = 0
    best_sessions = 0
    for n in [4, 8, 16, 24, 32, 48, 64]:
        r = benchmark(n, 200)
        print(f"{n:>10} {r['total_gen']:>10} {r['time']:>9.2f}s {r['gen_tps']:>11.1f}")
        if r['gen_tps'] > best_tps:
            best_tps = r['gen_tps']
            best_sessions = n
        time.sleep(1)

    print("=" * 70)
    print(f"Peak: {best_sessions} sessions at {best_tps:.1f} tok/s")
    print(f"Target: 400 tok/s, Gap: {400 - best_tps:.1f} tok/s ({(400 - best_tps)/400*100:.1f}%)")

    # Theoretical analysis
    print("\n3. Theoretical limits")
    print("-" * 70)

    # M3 Ultra specs
    memory_bw_gb_s = 800  # GB/s memory bandwidth
    model_size_gb = 16    # 30B INT4 model

    # Memory-bound throughput estimate
    # For each token, we need to read the entire model weights
    mem_bound_tps = memory_bw_gb_s / model_size_gb
    print(f"Memory bandwidth: {memory_bw_gb_s} GB/s")
    print(f"Model size: {model_size_gb} GB (INT4)")
    print(f"Memory-bound theoretical max: {mem_bound_tps:.0f} tok/s")
    print(f"Achieved: {best_tps:.1f} tok/s ({best_tps/mem_bound_tps*100:.1f}% of theoretical)")


if __name__ == "__main__":
    main()
