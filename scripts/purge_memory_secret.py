#!/usr/bin/env python3
"""Emergency L2 (EpisodicLog events.jsonl + events.idx) & L3 (BrainVault *.md) secret purge tool.

Reads secret patterns via --pattern-file or stdin (so secrets never appear in shell history / ps),
atomically replaces any leaked occurrence across L2 JSONL logs and L3 Markdown vaults with
[PURGED_SECRET], and rebuilds L2 events.idx byte offsets so O(1) episodic lookups remain valid.
"""
import argparse
import glob
import json
import os
import sys
import tempfile


def atomic_write(path: str, data: bytes) -> None:
    d = os.path.dirname(os.path.abspath(path))
    fd, tmp = tempfile.mkstemp(prefix=".purge_", dir=d)
    try:
        os.write(fd, data)
        os.fsync(fd)
        os.close(fd)
        os.replace(tmp, path)
    except Exception:
        try:
            os.close(fd)
        except OSError:
            pass
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def rebuild_episodic_idx(jsonl_path: str) -> int:
    idx_path = os.path.join(os.path.dirname(jsonl_path), "events.idx")
    idx_lines = []
    off = 0
    with open(jsonl_path, "rb") as f:
        for raw in f:
            line = raw.decode("utf-8", "replace").strip()
            if line:
                try:
                    ev = json.loads(line)
                    eid = int(ev.get("event_id", 0))
                    ts = int(ev.get("timestamp_ms", 0))
                    sid = str(ev.get("session_id", ""))
                    uid = str(ev.get("user_id", "default"))
                    kind = str(ev.get("kind", ""))
                    idx_lines.append(f"{eid}\t{off}\t{len(raw)}\t{ts}\t{sid}\t{uid}\t{kind}\n")
                except Exception:
                    pass
            off += len(raw)
    atomic_write(idx_path, "".join(idx_lines).encode("utf-8"))
    return len(idx_lines)


def purge_file(path: str, patterns: list[str], dry_run: bool) -> int:
    try:
        text = open(path, encoding="utf-8", errors="replace").read()
    except OSError:
        return 0
    hits = 0
    new_text = text
    for pat in patterns:
        c = new_text.count(pat)
        if c > 0:
            hits += c
            new_text = new_text.replace(pat, "[PURGED_SECRET]")
    if hits > 0 and not dry_run:
        atomic_write(path, new_text.encode("utf-8"))
        if os.path.basename(path) == "events.jsonl":
            rebuild_episodic_idx(path)
    return hits


def main() -> int:
    ap = argparse.ArgumentParser(description="Purge leaked secrets across HOUSHO L2 EpisodicLog & L3 BrainVault")
    ap.add_argument("--root", action="append", required=True, help="Directory root(s) to scan (e.g. brain_dir, memory_users, memory_history)")
    ap.add_argument("--pattern-file", default="", help="File containing one secret string per line (or omit to read stdin)")
    ap.add_argument("--dry-run", action="store_true", help="Report affected files/hits without modifying disk")
    args = ap.parse_args()

    if args.pattern_file:
        raw_lines = open(args.pattern_file, encoding="utf-8").read().splitlines()
    else:
        raw_lines = sys.stdin.read().splitlines()
    patterns = [l for l in raw_lines if len(l) >= 6]
    if not patterns:
        print("error: provide at least one pattern (len >= 6) via --pattern-file or stdin", file=sys.stderr)
        return 2

    files_hit = 0
    total_hits = 0
    for root in args.root:
        for dirpath, _dirs, filenames in os.walk(root):
            for fn in sorted(filenames):
                if fn == "events.jsonl" or fn.endswith(".md"):
                    p = os.path.join(dirpath, fn)
                    h = purge_file(p, patterns, args.dry_run)
                    if h > 0:
                        files_hit += 1
                        total_hits += h
                        print(f"  {'[DRY-RUN]' if args.dry_run else '[PURGED]'} {p}: {h} occurrence(s)")
    print(f"summary: files_affected={files_hit}, occurrences={total_hits}, dry_run={args.dry_run}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
