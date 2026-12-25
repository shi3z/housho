#!/usr/bin/env python3
"""Long-prompt logits of muse_cuda_check runs against reference B, per configuration (CPU only).
   recon_table.py REF_DIR NAME=OUT_DIR [NAME=OUT_DIR ...] [--prompt long2675]
   Metric of the tool: |dlogit| over the ids present in both top-20 lists. Per configuration: mean, max, top-1,
   flips (position, reference margin), and the 5 positions with the largest |d| with the reference rank of that
   logit, the reference margin top1 - top2 and whether the argmax changed there. Also: sha256 of the json
   (two runs of one configuration with equal sha256 gave the same top-20 values at every position)."""
import sys, json, hashlib
args = [a for a in sys.argv[1:] if not a.startswith("--")]
prompt = sys.argv[sys.argv.index("--prompt") + 1] if "--prompt" in sys.argv else "long2675"
if "--prompt" in sys.argv: args.remove(prompt)
ref = json.load(open(args[0] + "/" + prompt + ".torch.json"))["topk"]
print("| configuration | mean | max (position) | top-1 | flips: position (reference margin) | 5 largest: position / abs d / reference rank of that logit / reference margin | sha256 of the top-20 file |")
print("|---|---:|---|---:|---|---|---|")
for a in args[1:]:
    name, d = a.split("=", 1)
    path = d + "/" + prompt + ".gpu.json"
    try:
        raw = open(path, "rb").read()
    except OSError:
        print("| %s | not run | | | | | |" % name)
        continue
    g = json.loads(raw)["topk"]
    sha = hashlib.sha256(json.dumps(g).encode()).hexdigest()[:12]
    n = min(len(ref), len(g))
    s = cnt = 0
    per, flips, top1 = [], [], 0
    for p in range(n):
        r = {int(i): (k, v) for k, (i, v) in enumerate(ref[p])}
        best = (0.0, -1)
        for i, v in g[p]:
            if int(i) in r:
                dd = abs(v - r[int(i)][1])
                s += dd; cnt += 1
                if dd > best[0]: best = (dd, r[int(i)][0] + 1)
        margin = ref[p][0][1] - ref[p][1][1]
        same = int(g[p][0][0]) == int(ref[p][0][0])
        top1 += same
        if not same: flips.append("%d (%.4f)" % (p, margin))
        per.append((best[0], p, best[1], margin, same))
    per.sort(reverse=True)
    print("| %s | %.5f | %.4f (%d) | %d / %d | %s | %s | %s |" % (name, s / cnt, per[0][0], per[0][1], top1, n, ", ".join(flips) or "none",
          "; ".join("%d / %.3f / rank %d / %.3f%s" % (p, dd, rk, m, "" if sm else " FLIP") for dd, p, rk, m, sm in per[:5]), sha))
