#!/usr/bin/env python3
"""Reads a HOUSHO memory log (segments.log) and prints it, or summarises it per agent.
   memdump.py <segments.log> [--summary] [--agent N] [--max-chars N]"""
import struct
import sys

KINDS = ["user", "assistant", "tool_call", "tool_result", "plan", "decision", "file_change", "error", "test_result", "agent_message", "note", "mem_view"]
HDR = struct.Struct("<IBiiQdI")


def read(path):
    data = open(path, "rb").read()
    off, out = 0, []
    while off + HDR.size <= len(data):
        magic, kind, agent, task, cause, t, n = HDR.unpack_from(data, off)
        if magic != 0x47455348 or off + HDR.size + n > len(data):
            break
        out.append(dict(addr=len(out) + 1, kind=KINDS[kind], agent=agent, cause=cause, time=t,
                        text=data[off + HDR.size: off + HDR.size + n].decode("utf-8", "replace")))
        off += HDR.size + n
    return out


if __name__ == "__main__":
    segs = read(sys.argv[1])
    args = sys.argv[2:]
    t0 = segs[0]["time"] if segs else 0
    if "--summary" in args:
        agents = {}
        for s in segs:
            a = agents.setdefault(s["agent"], dict(first=s["time"], last=s["time"], kinds={}, tools={}, chars=0))
            a["last"] = s["time"]
            a["kinds"][s["kind"]] = a["kinds"].get(s["kind"], 0) + 1
            a["chars"] += len(s["text"])
            if s["kind"] == "tool_call":
                name = s["text"].split("\n", 1)[0]
                a["tools"][name] = a["tools"].get(name, 0) + 1
        for k, a in sorted(agents.items()):
            print("agent %d: t=%.0f..%.0f s, %d chars, kinds %s\n   tools %s" % (k, a["first"] - t0, a["last"] - t0, a["chars"], a["kinds"], a["tools"]))
    else:
        only = int(args[args.index("--agent") + 1]) if "--agent" in args else None
        mx = int(args[args.index("--max-chars") + 1]) if "--max-chars" in args else 300
        for s in segs:
            if only is not None and s["agent"] != only:
                continue
            print("#%d t=%.0f [%s a%d <-#%d] %s" % (s["addr"], s["time"] - t0, s["kind"], s["agent"], s["cause"], s["text"][:mx].replace("\n", " | ")))
