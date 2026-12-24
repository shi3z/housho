#!/usr/bin/env python3
"""Tables from the CELL lines of muse_attn_spa_bench logs.  tables.py LOG [LOG ...]"""
import sys

def cells(paths):
    out = []
    for p in paths:
        for line in open(p, errors="replace"):
            if not line.startswith("CELL "):
                continue
            d = {}
            for kv in line.split()[1:]:
                if "=" in kv:
                    k, v = kv.split("=", 1)
                    d[k] = v
            out.append(d)
    return out

def f(d, k):
    try:
        v = float(d[k])
        return v if v >= 0 else None
    except Exception:
        return None

def cur(d):
    """the current kernel as the product runs it: split if the scores fit 272 MiB, else streaming"""
    return f(d, "b_us") if d["fits272"] == "1" else f(d, "b_stream_us")

def x(a, b):
    return "-" if not a or not b else "%.2fx" % (a / b)

def us(v):
    return "-" if v is None else ("%.0f" % v if v >= 100 else "%.1f" % v)

def row(d, label):
    c = cur(d)
    pa = f(d, "a_us") if d["fits272"] == "1" else f(d, "a_stream_us")
    temp = d["gpu"].split(",")[0]
    clock = d["gpu"].split(",")[1].strip("_")
    return "| %s | %s | %s | %s (%s) | %s (%s) | %s (%s) | %s (%s) | %s (%s) | %s | %s | %s | %s C %s |" % (
        label, us(pa), us(c), us(f(d, "sg_us")), x(c, f(d, "sg_us")), us(f(d, "fg_us")), x(c, f(d, "fg_us")),
        us(f(d, "tcn1_us")), x(c, f(d, "tcn1_us")), us(f(d, "tc1_us")), x(c, f(d, "tc1_us")), us(f(d, "tc0_us")), x(c, f(d, "tc0_us")),
        d["tc1_cfg"], d["tc1_tflops"], d["d_tc1"], temp, clock)

HEAD = ("| cell | a: fast, private | b: fast, shared | sg (x b) | fg (x b) | tc1 ungrouped (x b) | tc1 grouped (x b) | tc0 grouped (x b) | tc1 form | tc1 TFLOPS | tc1 max/mean abs diff | gpu |\n"
        "|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---|---|")

def main():
    cs = cells(sys.argv[1:])
    for sec in ("grid", "gsize", "prefill", "agents"):
        sel = [d for d in cs if d["sec"] == sec]
        if not sel:
            continue
        print("\n### %s (microseconds per layer, whole batch)\n" % sec)
        print(HEAD)
        for d in sel:
            if sec in ("grid", "gsize"):
                label = "B %s, prefix %s, suffix %s, share %s %% (%s x %s)" % (d["B"], d["prefix"], d["suffix"], d["share"], d["groups"], d["gsize"])
            elif sec == "prefill":
                label = "%s rows at %s" % (d["rows"], d["ctx"])
            else:
                label = "B %s, %s shared, ctx %s" % (d["B"], d["prefix"], d["ctx"])
            print(row(d, label))
    bad = [d for d in cs if d["sg_bits"] == "DIFFERENT" or d["fg_bits"] == "DIFFERENT" or d["tc_bits"] != "all_forms_identical"]
    print("\ncells: %d; cells with an identity failure: %d" % (len(cs), len(bad)))
    def mx(k, i):
        v = [float(d[k].split("/")[i]) for d in cs if "nan" not in d[k]]
        return max(v) if v else float("nan")
    for k in ("d_fl", "d_tc0", "d_tc1"):
        print("%s: largest max abs diff %.3e, largest mean abs diff %.3e" % (k, mx(k, 0), mx(k, 1)))

main()
