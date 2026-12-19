import json
import os
import time


class Store:
    def __init__(self, path):
        self.path = path
        self.data = {}
        self.lines = 0
        if os.path.exists(path):
            with open(path) as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    self.lines += 1
                    rec = json.loads(line)
                    if rec.get("op") == "del":
                        self.data.pop(rec["k"], None)
                    else:
                        self.data[rec["k"]] = (rec["v"], rec.get("exp"))

    def _append(self, rec):
        with open(self.path, "a") as f:
            f.write(json.dumps(rec) + "\n")
            f.flush()
            os.fsync(f.fileno())
        self.lines += 1

    def _live(self, key, now):
        if key not in self.data:
            return False
        exp = self.data[key][1]
        return exp is None or exp > now

    def set(self, key, value, ttl=None, now=None):
        if not isinstance(key, str) or not isinstance(value, str):
            raise TypeError("keys and values are strings")
        now = time.time() if now is None else now
        exp = None
        if ttl is not None:
            if isinstance(ttl, bool) or not isinstance(ttl, (int, float)) or ttl <= 0:
                raise ValueError("ttl must be a positive number")
            exp = now + ttl
        self.set_raw(key, value, exp)

    def set_raw(self, key, value, exp):
        self.data[key] = (value, exp)
        self._append({"op": "set", "k": key, "v": value, "exp": exp})

    def expiry(self, key):
        return self.data[key][1] if key in self.data else None

    def get(self, key, now=None):
        now = time.time() if now is None else now
        return self.data[key][0] if self._live(key, now) else None

    def delete(self, key):
        existed = self._live(key, time.time())
        if key in self.data:
            del self.data[key]
            self._append({"op": "del", "k": key})
        return existed

    def keys(self, prefix="", now=None):
        now = time.time() if now is None else now
        return sorted(k for k in self.data if k.startswith(prefix) and self._live(k, now))

    def compact(self):
        now = time.time()
        live = {k: v for k, v in self.data.items() if self._live(k, now)}
        tmp = self.path + ".tmp"
        with open(tmp, "w") as f:
            for k in sorted(live):
                f.write(json.dumps({"op": "set", "k": k, "v": live[k][0], "exp": live[k][1]}) + "\n")
        os.replace(tmp, self.path)
        removed = self.lines - len(live)
        self.data = live
        self.lines = len(live)
        return removed
