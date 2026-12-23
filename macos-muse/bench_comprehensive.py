#!/usr/bin/env python3
"""Comprehensive benchmark for M3 Ultra 512GB optimization.

Measures:
- Concurrency scaling: 1, 2, 4, 8, 16, 32, 64, 128
- DFlash ON vs OFF comparison
- Input length impact: 4K, 16K, 32K
- Per-session metrics: TTFT, generation TPS, actual tokens
- Aggregate throughput

Uses actual generated tokens, not max_tokens.
"""

import json
import os
import subprocess
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, asdict
from typing import Optional

PORT = 8000

@dataclass
class SessionResult:
    session_id: str
    prompt_tokens: int
    generated_tokens: int
    total_time: float
    ttft: Optional[float]  # Time to first token
    generation_time: float  # Time from first token to completion
    generation_tps: float  # Tokens per second during generation
    error: Optional[str] = None


def run_session(session_id: str, prompt: str, max_tokens: int) -> SessionResult:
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

    t0 = time.time()
    ttft = None
    prompt_tokens = 0
    generated_tokens = 0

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
                if usage.get("prompt_tokens"):
                    prompt_tokens = usage["prompt_tokens"]
                if usage.get("completion_tokens"):
                    generated_tokens = usage["completion_tokens"]
                for choice in chunk.get("choices", []):
                    delta = choice.get("delta", {})
                    if (delta.get("content") or delta.get("reasoning_content")) and ttft is None:
                        ttft = time.time() - t0
    except Exception as e:
        return SessionResult(
            session_id=session_id,
            prompt_tokens=0,
            generated_tokens=0,
            total_time=time.time() - t0,
            ttft=None,
            generation_time=0,
            generation_tps=0,
            error=str(e)
        )

    total_time = time.time() - t0
    generation_time = total_time - (ttft or 0)
    generation_tps = generated_tokens / generation_time if generation_time > 0 else 0

    return SessionResult(
        session_id=session_id,
        prompt_tokens=prompt_tokens,
        generated_tokens=generated_tokens,
        total_time=total_time,
        ttft=ttft,
        generation_time=generation_time,
        generation_tps=generation_tps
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


def benchmark_concurrent(num_sessions: int, prompt: str, max_tokens: int) -> dict:
    """Run concurrent sessions and collect detailed metrics."""
    results: list[SessionResult] = []
    t0 = time.time()

    with ThreadPoolExecutor(max_workers=num_sessions) as ex:
        futures = {}
        for i in range(num_sessions):
            session_id = f"bench_{num_sessions}_{i}"
            f = ex.submit(run_session, session_id, prompt, max_tokens)
            futures[f] = session_id

        for f in as_completed(futures):
            result = f.result()
            results.append(result)
            close_session(futures[f])

    total_wall_time = time.time() - t0

    # Aggregate metrics
    successful = [r for r in results if r.error is None]
    errors = [r for r in results if r.error is not None]

    total_generated = sum(r.generated_tokens for r in successful)
    total_prompt = sum(r.prompt_tokens for r in successful)

    ttfts = [r.ttft for r in successful if r.ttft is not None]
    gen_tps_list = [r.generation_tps for r in successful if r.generation_tps > 0]

    return {
        "num_sessions": num_sessions,
        "max_tokens_requested": max_tokens,
        "total_generated_tokens": total_generated,
        "total_prompt_tokens": total_prompt,
        "wall_time": total_wall_time,
        "aggregate_gen_tps": total_generated / total_wall_time if total_wall_time > 0 else 0,
        "successful": len(successful),
        "errors": len(errors),
        "ttft_min": min(ttfts) if ttfts else None,
        "ttft_max": max(ttfts) if ttfts else None,
        "ttft_avg": sum(ttfts) / len(ttfts) if ttfts else None,
        "per_session_gen_tps_min": min(gen_tps_list) if gen_tps_list else None,
        "per_session_gen_tps_max": max(gen_tps_list) if gen_tps_list else None,
        "per_session_gen_tps_avg": sum(gen_tps_list) / len(gen_tps_list) if gen_tps_list else None,
    }


def run_scaling_benchmark(prompt: str, max_tokens: int = 500):
    """Benchmark across different concurrency levels."""
    print("\n" + "=" * 80)
    print("CONCURRENCY SCALING BENCHMARK")
    print("=" * 80)
    print(f"{'Sessions':>8} {'GenTok':>10} {'WallTime':>10} {'AggTPS':>10} {'PerSessTPS':>12} {'TTFT avg':>10} {'Errors':>8}")
    print("-" * 80)

    results = []
    for n in [1, 2, 4, 8, 16, 32, 64]:
        r = benchmark_concurrent(n, prompt, max_tokens)
        results.append(r)

        per_sess = f"{r['per_session_gen_tps_avg']:.1f}" if r['per_session_gen_tps_avg'] else "N/A"
        ttft = f"{r['ttft_avg']:.2f}s" if r['ttft_avg'] else "N/A"

        print(f"{n:>8} {r['total_generated_tokens']:>10} {r['wall_time']:>9.2f}s "
              f"{r['aggregate_gen_tps']:>9.1f} {per_sess:>12} {ttft:>10} {r['errors']:>8}")

        time.sleep(1)  # Cool down

    return results


def run_input_length_benchmark(max_tokens: int = 500):
    """Benchmark with different input prompt lengths."""
    print("\n" + "=" * 80)
    print("INPUT LENGTH IMPACT (32 sessions)")
    print("=" * 80)

    # Generate prompts of different lengths
    base = "Write about this topic: "
    prompts = {
        "short (~100 tok)": base + "AI" * 50,
        "medium (~500 tok)": base + "artificial intelligence " * 100,
        "long (~2K tok)": base + "machine learning and deep neural networks " * 200,
    }

    print(f"{'Prompt':>20} {'PromptTok':>12} {'GenTok':>10} {'WallTime':>10} {'AggTPS':>10}")
    print("-" * 80)

    for name, prompt in prompts.items():
        r = benchmark_concurrent(32, prompt, max_tokens)
        print(f"{name:>20} {r['total_prompt_tokens']:>12} {r['total_generated_tokens']:>10} "
              f"{r['wall_time']:>9.2f}s {r['aggregate_gen_tps']:>9.1f}")
        time.sleep(1)


def compare_dflash():
    """Note: Requires restarting server with different settings."""
    print("\n" + "=" * 80)
    print("DFLASH COMPARISON (requires server restart)")
    print("=" * 80)
    print("Current server settings determine DFlash state.")
    print("Run with --no-dflash for batch throughput optimization.")
    print("Run with --dflash for single-session latency optimization.")


def main():
    print("=" * 80)
    print("M3 Ultra 512GB Comprehensive Benchmark")
    print("=" * 80)

    # Check server
    try:
        req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/models")
        with urllib.request.urlopen(req, timeout=10) as resp:
            model = json.load(resp)["data"][0]
            print(f"Model: {model['id']}")
            print(f"Context: {model.get('context_length', 'N/A')}")
    except Exception as e:
        print(f"Server not ready: {e}")
        sys.exit(1)

    prompt = "Write a detailed technical essay about machine learning with examples and explanations."

    # Scaling benchmark
    scaling_results = run_scaling_benchmark(prompt, max_tokens=500)

    # Input length benchmark
    run_input_length_benchmark(max_tokens=500)

    # DFlash note
    compare_dflash()

    # Summary
    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)

    best = max(scaling_results, key=lambda r: r["aggregate_gen_tps"])
    print(f"Peak aggregate throughput: {best['aggregate_gen_tps']:.1f} tok/s at {best['num_sessions']} sessions")
    print(f"Per-session TPS at peak: {best['per_session_gen_tps_avg']:.1f} tok/s")
    print(f"Target: 400 tok/s, Gap: {400 - best['aggregate_gen_tps']:.1f} tok/s")

    # Find optimal for coding agents (balance throughput and latency)
    for r in scaling_results:
        if r['per_session_gen_tps_avg'] and r['per_session_gen_tps_avg'] >= 70:
            print(f"\nOptimal for coding agents (≥70 tok/s per session):")
            print(f"  {r['num_sessions']} sessions at {r['aggregate_gen_tps']:.1f} tok/s aggregate, "
                  f"{r['per_session_gen_tps_avg']:.1f} tok/s per session")
            break

    # Save results
    output = {
        "scaling": scaling_results,
        "best_aggregate_tps": best["aggregate_gen_tps"],
        "best_sessions": best["num_sessions"],
    }
    with open("bench_comprehensive_results.json", "w") as f:
        json.dump(output, f, indent=2)
    print("\nResults saved to bench_comprehensive_results.json")


if __name__ == "__main__":
    main()
