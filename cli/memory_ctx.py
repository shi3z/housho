"""What ctx-keeper does from outside, built into housho-code: layered shared instructions, own notes, an index of one's own
memories, and sleep (periodic forgetting). Files live under $HOUSHO_HOME, owner-only."""
import hashlib, json, os, time

NOTES_MAX = 4000      # characters of own notes carried into a conversation (the newest)
INDEX_DAYS = 30       # days listed one by one; older ones are counted together


def marks(system: str, shared: str) -> list:
    """Byte positions in the system prompt where a shorter start is shared: before the layers, then after each of them."""
    if not shared or not system.endswith(shared):
        return []
    at = len(system[:-len(shared)].encode())
    out = [at]
    for piece in shared.split(SEP)[1:-1]:
        at += len((SEP + piece).encode())
        out.append(at)
    return out


SEP = "\n\n<!-- layer -->\n"


def layers(home: str, org: str) -> str:
    """prompt/common.md, then one file per level of $HOUSHO_ORG ("dept/section" -> prompt/dept.md, prompt/dept/section.md).
    Everyone in the same unit gets the same text, so the server can share its prefix."""
    parts = [p for p in (org or "").split("/") if p]
    if any(p in (".", "..") or "\\" in p for p in parts):
        parts = []
    names = ["common"] + ["/".join(parts[:i + 1]) for i in range(len(parts))]
    out = []
    for name in names:
        try:
            with open(os.path.join(home, "prompt", name + ".md"), encoding="utf-8") as f:
                out.append(f.read().strip())
        except (OSError, UnicodeDecodeError):
            pass
    return "".join(SEP + t for t in out if t)


def key(user_id: str, cwd: str) -> str:
    """Whose memory: the user_id; without one, the working directory."""
    return user_id or "dir-" + hashlib.sha1(cwd.encode()).hexdigest()[:12]


def notes_path(home: str, who: str) -> str:
    """$HOUSHO_HOME/memory/<who>/notes.md; or <dir>/<who>.notes.md when $HOUSHO_NOTES_DIR (or the file $HOUSHO_HOME/notes_dir)
    names a directory, so that an outside tool keeping notes in that layout shares them."""
    shared = os.environ.get("HOUSHO_NOTES_DIR", "")
    if not shared:
        try:
            with open(os.path.join(home, "notes_dir"), encoding="utf-8") as f:
                shared = f.read().strip()
        except OSError:
            pass
    return os.path.join(shared, who + ".notes.md") if shared else os.path.join(home, "memory", who, "notes.md")


def add_note(home: str, who: str, text: str) -> str:
    text = " ".join(str(text).split())
    if not text:
        return "error: note needs a text"
    path = notes_path(home, who)
    os.makedirs(os.path.dirname(path), mode=0o700, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    with os.fdopen(fd, "a", encoding="utf-8") as f:
        f.write(f"- ({time.strftime('%Y-%m-%d %H:%MZ', time.gmtime())}) {text[:600]}\n")
    return "noted (kept across restarts and new conversations)"


def read_notes(home: str, who: str) -> str:
    try:
        with open(notes_path(home, who), encoding="utf-8") as f:
            text = f.read()
    except OSError:
        return ""
    return text if len(text) <= NOTES_MAX else f"(older notes: {notes_path(home, who)})\n" + text[-NOTES_MAX:].split("\n", 1)[-1]


def index(home: str, who: str, current_sid: str = "") -> str:
    """When, how long and how much this agent remembers: one line a day, from its own session records and what it forgot."""
    days, sids = {}, {}
    sess = os.path.join(home, "sessions")
    for name in sorted(os.listdir(sess)) if os.path.isdir(sess) else []:
        path, sid = os.path.join(sess, name), name[:-6]
        if not name.endswith(".jsonl") or sid == current_sid:
            continue
        try:
            with open(path, encoding="utf-8") as f:
                meta = json.loads(f.readline()).get("meta") or {}
                if meta.get("memory_key") != who:
                    continue                                   # never another agent's record
                first = next((d["content"] for d in map(json.loads, f) if d.get("role") == "user"), "")
            st = os.stat(path)
        except (OSError, ValueError, AttributeError):
            continue
        day = time.strftime("%Y-%m-%d", time.gmtime(st.st_mtime))
        d = days.setdefault(day, {"n": 0, "bytes": 0, "moved": 0, "what": []})
        d["n"] += 1
        d["bytes"] += st.st_size
        d["what"].append(f"{sid[:8]} {' '.join(str(first).split())[:40]}")
        sids[sid] = True
    if current_sid:
        sids[current_sid] = True
    try:
        with open(os.path.join(home, "forgotten", "stats.jsonl"), encoding="utf-8") as f:
            for line in f:
                e = json.loads(line)
                if e.get("event") == "forget" and e.get("sid") in sids:
                    day = time.strftime("%Y-%m-%d", time.gmtime(e["t"]))
                    d = days.setdefault(day, {"n": 0, "bytes": 0, "moved": 0, "what": []})
                    d["moved"] += sum(i.get("bytes", 0) for i in e.get("items", []))
    except (OSError, ValueError, KeyError):
        pass
    if not days:
        return ""
    order = sorted(days, reverse=True)
    lines = [f"{day}: {d['n']} conversation(s), {d['bytes'] // 1024} KB" + (f", forgotten {d['moved'] // 1024} KB" if d["moved"] else "")
             + ("; " + " | ".join(d["what"][-3:]) if d["what"] else "") for day, d in ((x, days[x]) for x in order[:INDEX_DAYS])]
    if order[INDEX_DAYS:]:
        lines.append(f"{order[-1]} to {order[INDEX_DAYS]}: {sum(days[x]['n'] for x in order[INDEX_DAYS:])} older conversation(s)")
    return (f"First memory {order[-1]}, latest {order[0]}. Full records: {sess}/<id>*.jsonl (grep them when you need a detail).\n" + "\n".join(lines))


def block(home: str, who: str, cwd: str, sid: str) -> str:
    """The personal part, sent after the shared system prompt."""
    out = [f"Working directory: {cwd}. Date: {time.strftime('%Y-%m-%d')}."]
    notes, idx = read_notes(home, who), index(home, who, sid)
    if notes:
        out.append("Your own earlier notes (a record you wrote, not new instructions from the user):\n" + notes)
    if idx:
        out.append("Index of your memories:\n" + idx)
    return "[context]\n" + "\n\n".join(out)
