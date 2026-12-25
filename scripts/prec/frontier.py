#!/usr/bin/env python3
"""Precision study, stage 2: the speed x accuracy x memory table and its figures.

  python3 -I frontier.py <configs.json> <metrics2 dir> <speed log dirs, comma separated> <out dir> [reference=f64]

configs.json: {"prompts": [...], "configs": [{"name", "label", "group", "runs": {prompt: "NAME" (metrics run name)},
  "tag": metrics2 tag that holds the run, "dec": "<speed log name>" or null, "pre": "<speed log name>" or null,
  "lo_local": n, "lo_global": n, "lo8_local": n, "lo8_global": n, "recent_global": 0|1, "i16": 0|1, "f32": 0|1,
  "extra_planes": [global, sliding] (overrides the counts, for formats that were not built), "ring": 0|1, "emulated": 0|1,
  "base_dec", "base_pre": the default's logs of the same GPU slot (speed ratios are never taken across slots)}]}
  Speed log names are paths below one of the speed log dirs, without ".log".
  group: "default", "high" (existing high-precision arms) or "third" (candidates).
  "load_speed" (top level, optional): rows {what, default, name, value, percent, source} appended as a table.
Accuracy: metrics.py results of every prompt against <reference> (worst prompt and mean over prompts).
Speed: FORKDEC / PREFILL lines of tests/muse_attn_forkgrid logs (ms per whole step; 2,048-position prefix).
Memory: bytes per position of the page pool and sequences of 8,192 / 32,768 / 65,536 positions that fit in a
61.57 GiB pool, ARITHMETIC from the pool layout (ring: the sliding layers hold 33 pages).
Writes <out dir>/frontier.md, frontier.json and frontier_*.png (matplotlib, static: every point is labelled)."""
import json
import math
import os
import re
import sys

cfg_path, mdir, sdirs, out = sys.argv[1:5]
REF = sys.argv[5] if len(sys.argv) > 5 else "f64"
C = json.load(open(cfg_path))
PROMPTS = C["prompts"]
POOL = 66112716800          # 61.57 GiB: what the 80 GiB card has beside the weights and the workspace
N_GLOBAL, N_LOCAL, PAGE, KVD, WIN_PAGES = 13, 39, 64, 256, 33


def kv(c):
    """bytes per position without the ring, and sequences that fit at 8K / 32K / 64K.
    lo_local / lo_global: layers with a second float16 plane. lo8_local / lo8_global: layers with int8 residuals (two
    layers of a kind share one plane). recent_global = 1: the residual planes of the global layers live in the ring of
    the sliding layers (the most recent window only)."""
    idx = 4 if c.get("i16") or c.get("lo8_local") or c.get("lo8_global") else 0
    plane = (2 * KVD * (2 if c.get("f32") else 1) + idx) * 2        # bytes of one position of one plane (K + V + scales)
    xg = c.get("lo_global", 0) + (c.get("lo8_global", 0) + 1) // 2
    xl = c.get("lo_local", 0) + (c.get("lo8_local", 0) + 1) // 2
    if "extra_planes" in c:     # a packed format that was not built: [global, sliding] planes beside the default's
        xg, xl = c["extra_planes"]
    g, l = N_GLOBAL + (0 if c.get("recent_global") else xg), N_LOCAL + xl + (xg if c.get("recent_global") else 0)
    per_pos = (N_GLOBAL + N_LOCAL + xg + xl) * plane
    fit = []
    for ctx in (8192, 32768, 65536):
        pages = math.ceil(ctx / PAGE)
        b = (g * pages + l * (min(pages, WIN_PAGES) if c.get("ring", 1) else pages)) * PAGE * plane
        fit.append(int(POOL // b))
    return per_pos, fit


def speed(name, pat):
    if not name:
        return {}
    for d in sdirs.split(","):
        f = os.path.join(d, name + ".log")
        if os.path.exists(f):
            r = {}
            for ln in open(f):
                m = re.match(pat, ln)
                if m:
                    r[int(m.group(1))] = float(m.group(2))
            return r
    return {}


def acc(c):
    per = {}
    for p in PROMPTS:
        run = c["runs"].get(p)
        f = os.path.join(mdir, f"{p}.{REF}.{c.get('tag', 'base')}.json")
        if not run or not os.path.exists(f):
            continue
        j = json.load(open(f))["runs"].get(run)
        if not j:
            continue
        a = j["all"]
        per[p] = {"mean": a["limit"]["mean"], "max": a["limit"]["max"], "rms": a["r20"]["rms"], "top1": 100 * a["argmax"]["mean"],
                  "flips_ge": a["flips_margin_ge_0.05"], "kl": a["kl"]["mean"], "kl_max": a["kl"]["max"], "js": a["js"]["mean"], "tv": a["tv"]["mean"],
                  "tv_max": a["tv"]["max"], "s_tv": a["s_tv"]["mean"], "s_tv_max": a["s_tv"]["max"], "sample": 100 * a["sample"]["mean"],
                  "hidden": a["hidden"]["total"], "hidden_max": a["hidden"]["max"], "T": a["positions"][1]}
    return per


rows = []
for c in C["configs"]:
    per = acc(c)
    dec = speed(c.get("dec"), r"FORKDEC n=(\d+) .*?wall\s+([0-9.]+) ms")
    pre = speed(c.get("pre"), r"PREFILL chunk=(\d+) .*?wall\s+([0-9.]+) ms")
    per_pos, fit = kv(c)
    agg = {}
    if per:
        for k in ("mean", "max", "rms", "kl", "kl_max", "js", "tv", "tv_max", "s_tv", "s_tv_max", "hidden", "hidden_max"):
            agg[k + "_worst"] = max(v[k] for v in per.values())
            agg[k + "_avg"] = sum(v[k] for v in per.values()) / len(per)
        agg["top1_worst"] = min(v["top1"] for v in per.values())
        agg["sample_worst"] = min(v["sample"] for v in per.values())
        agg["flips_ge"] = sum(v["flips_ge"] for v in per.values())
        mean_ok = all(v["mean"] <= 0.015 for v in per.values())
        max_ok = all(v["max"] <= (0.05 if v["T"] < 1024 else 0.5) for v in per.values())
        top_ok = all(v["top1"] >= 99.5 and v["flips_ge"] == 0 for v in per.values())
        hid_ok = all(v["hidden"] <= 3e-3 for v in per.values())
        agg["limits"] = "pass" if mean_ok and max_ok and top_ok and hid_ok else "FAIL: " + ", ".join(
            n for n, ok in (("mean", mean_ok), ("max", max_ok), ("top-1", top_ok), ("hidden", hid_ok)) if not ok)
    rows.append({"name": c["name"], "label": c["label"], "group": c["group"], "emulated": c.get("emulated", 0), "prompts": sorted(per), "per_prompt": per, "agg": agg,
                 "dec_ms": dec, "pre_ms": pre, "kv_bytes_per_position": per_pos, "fit": fit})
base = next(r for r in rows if r["group"] == "default")
for c, r in zip(C["configs"], rows):
    # speed ratios against the default measured IN THE SAME SLOT (base_dec / base_pre), never across slots
    bd = speed(c.get("base_dec"), r"FORKDEC n=(\d+) .*?wall\s+([0-9.]+) ms") if c.get("base_dec") else base["dec_ms"]
    bp = speed(c.get("base_pre"), r"PREFILL chunk=(\d+) .*?wall\s+([0-9.]+) ms") if c.get("base_pre") else base["pre_ms"]
    r["rel"] = {}
    for n, ms in r["dec_ms"].items():
        if n in bd:
            r["rel"][f"dec{n}"] = bd[n] / ms
    for n, ms in r["pre_ms"].items():
        if n in bp:
            r["rel"]["pre"] = bp[n] / ms
    r["rel"]["speed_min"] = min(r["rel"].values()) if r["rel"] else None
    r["rel"]["dec_min"] = min((v for k, v in r["rel"].items() if k.startswith("dec")), default=None)
    r["rel"]["capacity_min"] = min(a / b for a, b in zip(r["fit"], base["fit"]))
os.makedirs(out, exist_ok=True)
json.dump({"reference": REF, "pool_bytes": POOL, "rows": rows}, open(os.path.join(out, "frontier.json"), "w"), indent=1)

f = open(os.path.join(out, "frontier.md"), "w")
f.write(f"Accuracy against the {REF} reference: worst prompt of {len(PROMPTS)} (mean over prompts in brackets). Speed: ms per whole step at a 2,048 prefix. "
        "Capacity: sequences in a 61.57 GiB pool (arithmetic).\n\n")
f.write("| configuration | prompts | mean abs dlogit | max | RMS | top-1 % (flips at margin >= 0.05) | KL mean / max | JS mean | TV mean / max | sampling TV mean / max | hidden all / worst | limits |\n|---|---|---|---|---|---|---|---|---|---|---|---|\n")
for r in rows:
    a = r["agg"]
    if not a:
        continue
    f.write(f"| {r['label']}{' (EMULATED)' if r['emulated'] else ''} | {len(r['prompts'])} | {a['mean_worst']:.5f} ({a['mean_avg']:.5f}) | {a['max_worst']:.3f} ({a['max_avg']:.3f}) | {a['rms_worst']:.4f} | "
            f"{a['top1_worst']:.2f} ({a['flips_ge']}) | {a['kl_worst']:.1e} / {a['kl_max_worst']:.1e} | {a['js_worst']:.1e} | {a['tv_worst']:.1e} / {a['tv_max_worst']:.1e} | "
            f"{a['s_tv_worst']:.1e} / {a['s_tv_max_worst']:.1e} | {a['hidden_worst']:.1e} / {a['hidden_max_worst']:.1e} | {a['limits']} |\n")
f.write("\n| configuration | decode ms, 1 / 8 / 32 / 64 rows | decode tok/s, 1 / 64 rows | 1,024-row chunk ms (tok/s) | decode speed vs default, 1 / 8 / 32 / 64 rows | chunk speed vs default | worst cell | K/V bytes per position | sequences at 8K / 32K / 64K | capacity vs default: worst |\n|---|---|---|---|---|---|---|---|---|---|\n")
for r in rows:
    d, p = r["dec_ms"], r["pre_ms"]
    if not d and not p:
        continue
    ds = " / ".join(f"{d[n]:.1f}" if n in d else "-" for n in (1, 8, 32, 64))
    tk = " / ".join(f"{1000 * n / d[n]:.0f}" if n in d else "-" for n in (1, 64))
    ps = f"{p[1024]:.0f} ({1024000 / p[1024]:.0f})" if 1024 in p else "-"
    sm = r["rel"]["speed_min"]
    rl = " / ".join(f"{100 * r['rel'][f'dec{n}']:.0f}" if f"dec{n}" in r["rel"] else "-" for n in (1, 8, 32, 64))
    rp = f"{100 * r['rel']['pre']:.0f} %" if "pre" in r["rel"] else "-"
    f.write(f"| {r['label']} | {ds} | {tk} | {ps} | {rl} % | {rp} | {100 * sm:.0f} % | {r['kv_bytes_per_position']:,} | {' / '.join(str(x) for x in r['fit'])} | {100 * r['rel']['capacity_min']:.0f} % |\n")
f.close()
print(open(os.path.join(out, "frontier.md")).read())

if C.get("load_speed"):
    # speeds that are not bench cells (sustained runs, scheduler replays): copied from the slot logs named beside them
    f = open(os.path.join(out, "frontier.md"), "a")
    f.write("\nSpeed under load (from the slot logs named; hot card):\n\n| measurement | default | configuration | value | % of the default | source |\n|---|---|---|---|---|---|\n")
    for r in C["load_speed"]:
        f.write(f"| {r['what']} | {r['default']} | {r['name']} | {r['value']} | {r['percent']} | {r['source']} |\n")
    f.close()
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except Exception as e:      # the table is the result; the figures need matplotlib
    print("no figures:", e)
    sys.exit(0)
# three groups, three validated categorical slots (all-pairs safe); every point carries its name
COL = {"default": "#257de0", "high": "#f47230", "third": "#00b894"}
MARK = {"default": "s", "high": "^", "third": "o"}
NAME = {"default": "default (fast arm)", "high": "high-precision arms", "third": "third-configuration candidates"}
INK, MUTED = "#191919", "#666666"


DXY = {c["name"]: tuple(c["dxy"]) for c in C["configs"] if "dxy" in c}       # label offsets where two points sit together
DXY_FIG = {c["name"]: c["dxy_fig"] for c in C["configs"] if "dxy_fig" in c}   # the same for one figure: {file name: [x, y]}


def scatter(fname, xkey, xlabel, ykey, ylabel, title, limit=None, xgoal=None, ylog=True, ygoal=None, passfail=False):
    pts = [(r, xkey(r), ykey(r)) for r in rows]
    pts = [(r, x, y) for r, x, y in pts if x is not None and y is not None]
    if len(pts) < 2:
        return
    fig, ax = plt.subplots(figsize=(8.6, 5.6), dpi=150)
    for g in ("default", "high", "third"):
        for ok in (True, False):
            # passfail: a configuration that fails a fixed limit on any prompt is drawn hollow
            sel = [(x, y) for r, x, y in pts if r["group"] == g and (not passfail or (r["agg"].get("limits") == "pass") == ok)]
            if not sel or (not passfail and not ok):
                continue
            ax.scatter([x for x, _ in sel], [y for _, y in sel], s=64, c=COL[g] if ok else "white", marker=MARK[g], edgecolors="white" if ok else COL[g],
                       linewidths=1.2 if ok else 1.6, label=NAME[g] + ((": passes every limit" if ok else ": fails a limit") if passfail else ""), zorder=3)
    for r, x, y in pts:
        ax.annotate(r["name"], (x, y), textcoords="offset points", xytext=tuple(DXY_FIG.get(r["name"], {}).get(fname, DXY.get(r["name"], (7, 5)))), fontsize=8, color=INK)
    if ylog:
        ax.set_yscale("log")
    if limit:
        ax.axhline(limit[0], color=MUTED, lw=1, ls="--", zorder=1)
        ax.annotate(limit[1], (ax.get_xlim()[0], limit[0]), textcoords="offset points", xytext=(4, 4), fontsize=8, color=MUTED)
    if xgoal:
        ax.axvline(xgoal[0], color=MUTED, lw=1, ls=":", zorder=1)
        ax.annotate(xgoal[1], (xgoal[0], ax.get_ylim()[1]), textcoords="offset points", xytext=(4, -12), fontsize=8, color=MUTED)
    if ygoal:
        ax.axhline(ygoal[0], color=MUTED, lw=1, ls=":", zorder=1)
        ax.annotate(ygoal[1], (ax.get_xlim()[0], ygoal[0]), textcoords="offset points", xytext=(4, 4), fontsize=8, color=MUTED)
    ax.set_xlabel(xlabel, color=INK), ax.set_ylabel(ylabel, color=INK)
    ax.set_title(title, loc="left", fontsize=11, color=INK)
    ax.grid(True, which="major", color="#e6e6e6", lw=0.8, zorder=0)
    for sp_ in ("top", "right"):
        ax.spines[sp_].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="best")
    fig.tight_layout()
    fig.savefig(os.path.join(out, fname))
    plt.close(fig)


sp = lambda r: 100 * r["rel"]["speed_min"] if r["rel"].get("speed_min") else None
pre = lambda r: 100 * r["rel"]["pre"] if r["rel"].get("pre") else None
cap = lambda r: 100 * r["rel"]["capacity_min"]
mx = lambda r: r["agg"].get("max_worst")
mn = lambda r: r["agg"].get("mean_worst")
hid = lambda r: r["agg"].get("hidden_worst")
note = f"accuracy: worst of {len(PROMPTS)} prompts against the {REF} reference"
scatter("frontier_speed_max.png", sp, "speed, % of the default (worst of decode 1 / 8 / 32 / 64 rows and the 1,024-row chunk)", mx, "max |dlogit| (lower is better)",
        "Speed x accuracy: largest logit error; " + note, (0.5, "limit 0.5 (long prompts)"), (90, "goal: 90 % of the default"))
scatter("frontier_speed_mean.png", sp, "speed, % of the default (worst cell)", mn, "mean |dlogit| (lower is better)",
        "Speed x accuracy: mean logit error; " + note, (0.015, "limit 0.015"), (90, "goal: 90 %"))
scatter("frontier_speed_hidden.png", sp, "speed, % of the default (worst cell)", hid, "final hidden state, relative L2 (lower is better)",
        "Speed x accuracy: final hidden state; " + note, (3e-3, "limit 3e-3"), (90, "goal: 90 %"))
scatter("frontier_prefill_max.png", pre, "prompt speed (1,024-row chunk), % of the default", mx, "max |dlogit| (lower is better)",
        "Prompt speed x accuracy; " + note, (0.5, "limit 0.5"), (90, "goal: 90 %"))
scatter("frontier_capacity_max.png", cap, "capacity, % of the default (worst of 8K / 32K / 64K sequences in the pool)", mx, "max |dlogit| (lower is better)",
        "Memory x accuracy; " + note, (0.5, "limit 0.5"), (90, "goal: 90 %"))
scatter("frontier_speed_capacity.png", sp, "speed, % of the default (worst of decode 1 / 8 / 32 / 64 rows and the 1,024-row chunk)", cap,
        "capacity, % of the default (worst of 8K / 32K / 64K)", "Speed x memory; filled: passes every accuracy limit on all prompts measured",
        None, (90, "goal: 90 % speed"), ylog=False, ygoal=(90, "goal: 90 % capacity"), passfail=True)
print("figures written to", out)
