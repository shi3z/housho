=== STAGE 1 ===
Build "ledger", a small bookkeeping library. Python 3, standard library only (there is no network). The package is `ledger/` (with `ledger/__init__.py`). Write your own tests under `tests/` with `unittest` and run them with the `run` tool: `python3 -m unittest discover -s tests`.

Module `ledger/money.py` - amounts are integers of cents everywhere in the library:
- `parse_amount(text)` -> cents. Accepts an optional leading `-`, digits, and optionally a `.` followed by one or two digits (`"12"`, `"12.5"`, `"-0.05"`). Surrounding whitespace is ignored. Anything else raises `ValueError`.
- `format_amount(cents)` -> text with exactly two decimals and a leading `-` for negative amounts (`1250` -> `"12.50"`, `-5` -> `"-0.05"`).

Module `ledger/book.py` - class `Book()`:
- `add(date, account, cents, memo="")` records an entry and returns its number (1, 2, 3, ... in the order added). `date` is a `YYYY-MM-DD` string that must be a real calendar date; `account` is a non-empty string without commas; `cents` is a non-zero integer. A violation raises `ValueError`.
- `transfer(date, source, target, cents, memo="")` moves a positive amount: one entry of `-cents` on `source` and one of `+cents` on `target`, both with the memo. Returns the two entry numbers as a tuple. `source == target` or `cents <= 0` raises `ValueError`.
- `entries(account=None)` returns a list of dicts `{"n", "date", "account", "cents", "memo"}` ordered by date, then by entry number, optionally only those of one account.
- `balance(account, until=None)` is the sum of the account's entries, with `until` only those dated on or before that date. An unknown account has balance 0.
- `accounts()` returns the sorted list of account names that have entries.

Module `ledger/csvio.py`:
- `dump(book)` returns CSV text: the header line `date,account,amount,memo`, then one line per entry in the order of `entries()`, amounts formatted with `format_amount`, lines ending in `\n`. Memos may contain commas and double quotes and must survive a round trip (use the `csv` module).
- `load(text)` returns a new `Book` with the entries of the CSV in file order. A wrong header raises `ValueError("line 1: bad header")`. A bad row raises `ValueError` whose message starts with `line <n>:` where n is the 1-based line number in the text. Empty lines are skipped.

Module `ledger/report.py`:
- `monthly(book, account)` returns a list of `(month, total, balance)` tuples, one for every month from the account's first entry to its last, including months without entries (total 0), where `month` is `YYYY-MM`, `total` the sum of that month's entries and `balance` the running balance at the end of the month. An account without entries gives `[]`.
- `render(book, account)` returns one line per month, `<month> <total> <balance>` with amounts formatted by `format_amount`, joined by `\n`; `(no entries)` for an account without entries.

When everything works and your tests pass, reply with a short report.
