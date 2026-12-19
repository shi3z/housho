=== STAGE 1 ===
Build "kv", a small persistent key-value store library with a command language. Python 3, standard library only (there is no network). The package is `kv/` (with `kv/__init__.py`). Write your own tests under `tests/` with `unittest` and run them with the `run` tool: `python3 -m unittest discover -s tests`.

Module `kv/store.py` - class `Store(path)`:
- Data lives in the file at `path` as an append-only log, one JSON object per line. Opening an existing file restores the data; a missing file is an empty store. Every change is on disk when the method returns.
- `set(key, value, ttl=None, now=None)`: keys and values are strings (anything else raises `TypeError`). `ttl` is seconds to live from `now`; `now` is a number of seconds and defaults to `time.time()`. A `ttl` that is not a positive number raises `ValueError`.
- `get(key, now=None)` returns the value or `None`. A key whose time to live has passed (expiry time <= now) is gone.
- `delete(key)` returns `True` if the key existed (and was not expired at `time.time()`), else `False`.
- `keys(prefix="", now=None)` returns the sorted list of live keys that start with `prefix`.
- `compact()` rewrites the file so that it holds exactly one line per live key, and returns the number of lines removed.

Module `kv/query.py`:
- `execute(store, command, now=None)` runs one command line and returns a string. Command names are case-insensitive; arguments are separated by spaces; an argument in double quotes may contain spaces.
- `SET key value` -> `OK`; `SET key value EX seconds` sets a time to live (seconds must be a positive integer, otherwise `ERR invalid expire time`).
- `GET key` -> the value, or `(nil)`.
- `DEL key` -> `1` if it existed, else `0`.
- `KEYS` or `KEYS prefix` -> the keys, one per line, or `(empty)`.
- `INCR key` -> adds 1 to the integer stored at key (a missing key counts as 0) and returns the new value; a value that is not an integer gives `ERR not an integer`. INCR keeps the key's time to live unchanged.
- Wrong number of arguments -> `ERR wrong number of arguments`. Unknown command -> `ERR unknown command`. An empty line -> `ERR empty command`.

Module `kv/cli.py`:
- `main(argv, stdout)` where `argv` is `[dbpath, word, word, ...]`: joins the words into one command (a word containing a space is put in double quotes), executes it on the store at `dbpath`, writes the result and a newline to `stdout`, and returns 0, or 1 if the result starts with `ERR`. With fewer than two items in `argv` it writes `usage: kv <dbpath> <command>` and returns 2.

When everything works and your tests pass, reply with a short report.
