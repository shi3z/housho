#!/usr/bin/env python3
"""Identity check of the hierarchical arrangement (benchmarks/research/PROTOCOL.md, addendum 1).

    python3 identity.py --ref uncached_area_..._greedy.json CELL.json [CELL.json ...]

Cells run with --greedy --stable. Every worker's timeline is a list of records (kind, hash of the text). Model output
(records `assistant` and `tool_call`) is a function of the context only when sampling is greedy, so two arrangements
that gave a worker the same tokens must write the same model output until something from OUTSIDE the model differs:
a tool result (evidence ids are given in the order in which workers happen to finish, a fetch reports how it was
served) or a note of the runtime. The check walks both timelines together:
  - equal records are counted (model-output records separately);
  - the first difference in a record that is not model output ends the comparison of that worker (environment);
  - a first difference IN model output, with everything before it equal, is a VIOLATION: the same context produced
    different tokens.
Exit 1 on any violation or when a worker has no compared model output at all.
"""
import argparse, json, sys

MODEL = ("assistant", "tool_call")


def compare(ref, cell):
    wr = {w["key"]: w for w in ref["workers"]}
    out = dict(workers=0, compared_records=0, compared_model=0, generated_compared_workers=0, full=0, env=0, violations=[], empty=[])
    for w in cell["workers"]:
        r = wr.get(w["key"])
        if r is None:
            continue
        out["workers"] += 1
        a, b = r["trace"], w["trace"]
        n_model = 0
        i = 0
        while i < min(len(a), len(b)) and a[i] == b[i]:
            n_model += a[i][0] in MODEL
            i += 1
        out["compared_records"] += i
        out["compared_model"] += n_model
        if i == len(a) == len(b):
            out["full"] += 1
        elif i < min(len(a), len(b)) and a[i][0] in MODEL and b[i][0] in MODEL:
            out["violations"].append("%s: record %d (%s) differs after %d equal records" % (w["key"], i, a[i][0], i))
        else:
            out["env"] += 1
        if n_model == 0:
            out["empty"].append(w["key"])
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True)
    ap.add_argument("cells", nargs="+")
    a = ap.parse_args()
    ref = json.load(open(a.ref))
    bad = False
    for f in a.cells:
        c = json.load(open(f))
        o = compare(ref, c)
        ok = not o["violations"] and not o["empty"] and o["workers"] == len(ref["workers"])
        bad |= not ok
        print("IDENTITY %s vs %s: %s | workers %d | records compared equal %d, of them model output (replies and tool calls) %d | timelines equal to the end %d, ended by a differing tool result or runtime note %d | violations %d%s%s"
              % (c["cell"], ref["cell"], "EQUAL" if ok else "NOT SHOWN EQUAL", o["workers"], o["compared_records"], o["compared_model"], o["full"], o["env"], len(o["violations"]),
                 (" " + "; ".join(o["violations"][:5])) if o["violations"] else "", (" | no model output compared for " + ",".join(o["empty"])) if o["empty"] else ""))
    sys.exit(1 if bad else 0)
