#!/usr/bin/env python3
"""Sample sizes and detectable differences for the test-time scaling comparison (docs/test-time-scaling-protocol.md).

    scripts/tts_power.py [--tasks 51] [--concurrency 4] [--wall-h 1.0] [--sims 4000] [--seed 20261225]

Standard library only. Three things:
  1. samples per arm that a two-sided test at alpha 0.05 needs for 80 % power, two independent proportions (normal
     approximation with pooled variance under H0);
  2. the smallest difference detectable with a given number of samples per arm;
  3. the same for the design that is actually run: the SAME tasks in both arms, R repeats each, tasks of very
     different difficulty. Simulated: a task's success probability under the baseline is Beta-distributed around the
     mean (concentration 0.6: most tasks are nearly always or nearly never solved, as in the pilot), the treatment
     adds `delta` on the logit-free scale min(1, p + delta * w) with task weights that average 1; the test is a
     sign-flip permutation test on the per-task differences of success rates. This is the test of the protocol.
GPU hours: tasks x repeats x wall limit / concurrent tasks, per arm (the device is occupied for that long whatever
the arm does inside the limit)."""
import argparse, math, random
from statistics import NormalDist

Z = NormalDist()


def n_two_prop(p1, p2, alpha=0.05, power=0.8):
    za, zb = Z.inv_cdf(1 - alpha / 2), Z.inv_cdf(power)
    pb = (p1 + p2) / 2
    return math.ceil(((za * math.sqrt(2 * pb * (1 - pb)) + zb * math.sqrt(p1 * (1 - p1) + p2 * (1 - p2))) / (p2 - p1)) ** 2)


def mde_two_prop(p1, n, alpha=0.05, power=0.8):
    lo, hi = 0.0, 1 - p1
    for _ in range(50):
        mid = (lo + hi) / 2
        if mid <= 0 or n_two_prop(p1, p1 + mid, alpha, power) > n:
            lo = mid
        else:
            hi = mid
    return hi


def beta(rng, mean, conc):
    return rng.betavariate(max(1e-3, mean * conc), max(1e-3, (1 - mean) * conc))


def paired_power(tasks, repeats, p0, delta, sims, rng, conc=0.6, perms=400, alpha=0.05):
    """Share of simulated experiments in which the sign-flip permutation test on per-task differences rejects."""
    hits = 0
    for _ in range(sims):
        d = []
        for _t in range(tasks):
            p = beta(rng, p0, conc)
            q = min(1.0, max(0.0, p + delta * rng.choice((0.0, 1.0, 2.0))))      # the gain is uneven across tasks, `delta` on average
            a = sum(rng.random() < p for _ in range(repeats))
            b = sum(rng.random() < q for _ in range(repeats))
            d.append((b - a) / repeats)
        obs = abs(sum(d))
        if obs == 0:
            continue
        ge = sum(abs(sum(x if rng.random() < 0.5 else -x for x in d)) >= obs - 1e-12 for _ in range(perms))
        hits += (ge + 1) / (perms + 1) <= alpha
    return hits / sims


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", type=int, default=51)
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--wall-h", type=float, default=1.0)
    ap.add_argument("--sims", type=int, default=1500)
    ap.add_argument("--seed", type=int, default=20261225)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    gpu_h = lambda n: n * a.wall_h / a.concurrency
    print("1. independent samples per arm for 80 % power, two-sided alpha 0.05 (GPU hours per arm at "
          f"{a.wall_h:g} h per task, {a.concurrency} tasks at once)")
    print("   baseline   +10 points            +20 points")
    for p in (0.05, 0.10, 0.25, 0.35, 0.50):
        n10, n20 = n_two_prop(p, p + 0.10), n_two_prop(p, p + 0.20)
        print(f"   {p:.2f}      {n10:4d}  ({gpu_h(n10):6.1f} GPU h)   {n20:4d}  ({gpu_h(n20):5.1f} GPU h)")
    print("2. smallest detectable difference (80 % power) with n independent samples per arm")
    print("   n per arm   baseline 0.10   0.25   0.50     GPU h per arm")
    for n in (24, 51, 102, 153, 204, 408):
        print(f"   {n:4d}        " + "   ".join(f"+{100 * mde_two_prop(p, n):4.1f}" for p in (0.10, 0.25, 0.50)) + f"      {gpu_h(n):6.1f}")
    print(f"3. the design that is run: the same tasks in both arms, sign-flip permutation test on per-task differences; power from {a.sims} simulated experiments")
    print("   tasks x repeats   baseline   power at +10   +20   +30     false positives at +0     GPU h per arm")
    for tasks, reps in ((24, 1), (24, 2), (a.tasks, 1), (a.tasks, 2), (a.tasks, 3), (a.tasks, 4)):
        for p0 in (0.10, 0.25, 0.40):
            pw = [paired_power(tasks, reps, p0, d, a.sims, rng) for d in (0.10, 0.20, 0.30, 0.0)]
            print(f"   {tasks:3d} x {reps}          {p0:.2f}       {pw[0]:.2f}          {pw[1]:.2f}  {pw[2]:.2f}    {pw[3]:.3f}                     {gpu_h(tasks * reps):6.1f}")


if __name__ == "__main__":
    main()
