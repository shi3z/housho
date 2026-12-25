#!/usr/bin/env python3
"""Summary of a muse_attn_spa_bench log: gain by share fraction and group size, K/V bytes, cp.async, numerics.
   summary.py LOG"""
import sys, statistics as st

def cells(path):
    out = []
    for line in open(path, errors="replace"):
        if line.startswith("CELL "):
            out.append(dict(kv.split("=", 1) for kv in line.split()[1:] if "=" in kv))
    return out

def f(d, k):
    try:
        v = float(d.get(k, "nan"))
        return v if v > 0 else None
    except ValueError:
        return None

def cur(d):
    """the current kernel as the product runs it (score workspace 272 MiB): split if the scores fit, else streaming"""
    return f(d, "b_us") if d["fits272"] == "1" else f(d, "b_stream_us")

def cur_bytes(d):
    """K/V bytes the current kernel's blocks load per layer (ARITHMETIC from its launch rules)"""
    T, pos = int(d["T"]), int(d["pos_rows"])
    pages = int(d["maxpos"]) // 64 + 1
    if d["fits272"] == "1":
        b1 = 16 if T * 2 * pages >= 432 else 8
        b2 = 2 if T <= 2 else 4 if T <= 32 else 8 if T <= 128 else 16
        return pos * 512 * (16 // b1) + pos * 512 * (16 // b2)
    b = 2 if T <= 2 else 4 if T <= 16 else 8 if T <= 64 else 16
    return pos * 512 * 3 * (16 // b)

def rng(v):
    v = [x for x in v if x]
    return "-" if not v else "%.2f (%.2f..%.2f)" % (st.median(v), min(v), max(v))

def ratio(a, b):
    return a / b if a and b else None

def main():
    cs = cells(sys.argv[1])
    grid = [d for d in cs if d["sec"] == "grid"]
    print("cells %d (grid %d)\n" % (len(cs), len(grid)))
    if grid:
        sh = [d for d in grid if d["share"] != "0"]
        print("fast on shared pages / fast on private pages (time): median (min..max) %s\n" % rng([ratio(f(d, "b_us"), f(d, "a_us")) for d in sh]))
        print("Speed-up over the current kernel by share fraction, median (min..max) over batch 8..128 x prefix x suffix:\n")
        print("| share of the batch | cells | sg | fg | tc1 ungrouped | tc1 grouped | grouped / ungrouped tc1 (>1: grouping helps) | tc1 ungrouped, shared vs private pages |")
        print("|---:|---:|---|---|---|---|---|---|")
        base = {(d["B"], d["prefix"], d["suffix"]): d for d in grid if d["share"] == "0"}
        for s in sorted({d["share"] for d in grid}, key=int):
            sel = [d for d in grid if d["share"] == s and d["B"] != "1"]
            print("| %s %% | %d | %s | %s | %s | %s | %s | %s |" % (
                s, len(sel), rng([ratio(cur(d), f(d, "sg_us")) for d in sel]), rng([ratio(cur(d), f(d, "fg_us")) for d in sel]),
                rng([ratio(cur(d), f(d, "tcn1_us")) for d in sel]), rng([ratio(cur(d), f(d, "tc1_us")) for d in sel]),
                rng([ratio(f(d, "tcn1_us"), f(d, "tc1_us")) for d in sel]),
                rng([ratio(f(base[(d["B"], d["prefix"], d["suffix"])], "tcn1_us"), f(d, "tcn1_us")) for d in sel if (d["B"], d["prefix"], d["suffix"]) in base])))
        print("\nBy prefix length, share 100 %, grouped / ungrouped tc1:")
        for p in sorted({d["prefix"] for d in grid}, key=int):
            sel = [d for d in grid if d["share"] == "100" and d["prefix"] == p]
            print("  prefix %s: %s; best cell %s" % (p, rng([ratio(f(d, "tcn1_us"), f(d, "tc1_us")) for d in sel]),
                                                max(sel, key=lambda d: ratio(f(d, "tcn1_us"), f(d, "tc1_us")) or 0)["B"] if sel else "-"))
    gs = [d for d in cs if d["sec"] == "gsize"]
    if gs:
        print("\nGroup size (all rows in groups of g, suffix 512), microseconds per layer:\n")
        print("| batch | prefix | g | current | sg | fg | tc1 ungrouped | tc1 grouped | grouped / ungrouped | K/V MB loaded: current | tc1 grouped | distinct |")
        print("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for d in gs:
            print("| %s | %s | %s | %.0f | %.0f | %.0f | %.0f | %.0f | %.2f | %.0f | %.0f | %.0f |" % (
                d["B"], d["prefix"], d["gsize"], cur(d), f(d, "sg_us") or -1, f(d, "fg_us") or -1, f(d, "tcn1_us"), f(d, "tc1_us"), f(d, "tcn1_us") / f(d, "tc1_us"),
                cur_bytes(d) / 1e6, int(d["tc1_loaded"]) * 1024 / 1e6, int(d["pos_unique"]) * 1024 / 1e6))
    for sec, lab in (("agents", lambda d: "B %s" % d["B"]), ("prefill", lambda d: "%s rows at %s" % (d["rows"], d["ctx"])),
                     ("forkpf", lambda d: "%s agents x %s rows, prefix %s" % (d["agents"], d["rows_each"], d["prefix"]))):
        sel = [d for d in cs if d["sec"] == sec]
        if not sel:
            continue
        print("\n%s, microseconds per layer (x = speed-up over current):\n" % sec)
        print("| cell | current | flash | sg | fg | tc1 ungrouped | tc1 grouped | tc1 form | TFLOPS | K/V MB loaded: current | tc1 grouped | distinct | max / mean abs diff tc1 | gpu |")
        print("|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---|---|")
        for d in sel:
            c = cur(d)
            x = lambda k: "-" if not f(d, k) else "%.0f (%.2fx)" % (f(d, k), c / f(d, k))
            print("| %s | %.0f | %s | %s | %s | %s | %s | %s | %s | %.0f | %.0f | %.0f | %s | %s |" % (
                lab(d), c, x("fl_us"), x("sg_us"), x("fg_us"), x("tcn1_us"), x("tc1_us"), d["tc1_cfg"], d["tc1_tflops"],
                cur_bytes(d) / 1e6, int(d["tc1_loaded"]) * 1024 / 1e6, int(d["pos_unique"]) * 1024 / 1e6, d["d_tc1"], d["gpu"].replace("_", " ")[:12]))
    if any("tc1_sync_us" in d for d in cs):
        r = [ratio(f(d, "tc1_sync_us"), f(d, "tc1_us")) for d in cs if "/ca" in d["tc1_cfg"]]
        n = sum(1 for d in cs if "/ca" in d["tc1_cfg"])
        print("\ncp.async: the best tc1 form uses it in %d of %d cells; there, best without / best with: %s" % (n, len(cs), rng(r)))
        r = [ratio(f(d, "tcn1_us"), f(d, "tc1_us")) for d in cs if d.get("share", "x") != "0"]
    def mx(k, i):
        v = [float(d[k].split("/")[i]) for d in cs if "nan" not in d[k]]
        return max(v) if v else float("nan")
    print("\nNumerics over all cells (output of magnitude %.3f mean abs):" % st.mean(float(d["mean_abs_out"]) for d in cs))
    for k, name in (("d_fl", "existing flash"), ("d_tc0", "tc0"), ("d_tc1", "tc1")):
        print("  %s vs fast: largest max abs diff %.3e, largest mean abs diff %.3e" % (name, mx(k, 0), mx(k, 1)))
    bad = [d for d in cs if d["sg_bits"] == "DIFFERENT" or d["fg_bits"] == "DIFFERENT" or d["tc_bits"] != "all_forms_identical"]
    print("  cells where sg != fast, fg != flash or two tc forms differ: %d of %d" % (len(bad), len(cs)))
    pu = [(int(d["T"]), float(d["plan_us"].split("/")[-1]), float(d["upload_us"]), int(d["maxpos"])) for d in cs]
    print("\nHost planning (rows, largest position): microseconds to plan / to upload the items")
    for T, p, u, m in sorted(set(pu))[::max(1, len(set(pu)) // 12)]:
        print("  %4d rows up to %5d: %.0f / %.0f" % (T, m, p, u))
    t = [int(d["gpu"].split(",")[0]) for d in cs]
    ck = sorted({d["gpu"].split(",")[1].strip("_") for d in cs})
    print("\nGPU during the cells: %d..%d C, clocks %s, throttle flags %s" % (min(t), max(t), ", ".join(ck), sorted({d["gpu"].split(",")[2].strip("_") for d in cs})))

if __name__ == "__main__":
    main()
