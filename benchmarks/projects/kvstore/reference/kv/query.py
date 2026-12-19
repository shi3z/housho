import shlex
import time


def _split(command):
    lex = shlex.shlex(command, posix=True)
    lex.whitespace_split = True
    lex.quotes = '"'
    lex.escape = ''
    lex.commenters = ''
    return list(lex)


def execute(store, command, now=None):
    try:
        parts = _split(command)
    except ValueError:
        return "ERR unknown command"
    if not parts:
        return "ERR empty command"
    name, args = parts[0].upper(), parts[1:]
    now = time.time() if now is None else now
    if name == "SET":
        if len(args) == 2:
            store.set(args[0], args[1], now=now)
            return "OK"
        if len(args) == 4 and args[2].upper() == "EX":
            if not args[3].isdigit() or int(args[3]) <= 0:
                return "ERR invalid expire time"
            store.set(args[0], args[1], ttl=int(args[3]), now=now)
            return "OK"
        return "ERR wrong number of arguments"
    if name == "GET":
        if len(args) != 1:
            return "ERR wrong number of arguments"
        v = store.get(args[0], now=now)
        return "(nil)" if v is None else v
    if name == "DEL":
        if len(args) != 1:
            return "ERR wrong number of arguments"
        return "1" if store.delete(args[0]) else "0"
    if name == "KEYS":
        if len(args) > 1:
            return "ERR wrong number of arguments"
        ks = store.keys(args[0] if args else "", now=now)
        return "\n".join(ks) if ks else "(empty)"
    if name == "INCR":
        if len(args) != 1:
            return "ERR wrong number of arguments"
        cur = store.get(args[0], now=now)
        exp = store.expiry(args[0]) if cur is not None else None
        try:
            n = int(cur) if cur is not None else 0
        except ValueError:
            return "ERR not an integer"
        store.set_raw(args[0], str(n + 1), exp)
        return str(n + 1)
    return "ERR unknown command"
