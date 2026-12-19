import datetime


def check_date(date):
    if not isinstance(date, str) or len(date) != 10:
        raise ValueError("bad date")
    try:
        datetime.datetime.strptime(date, "%Y-%m-%d")
    except ValueError:
        raise ValueError("bad date")


class Book:
    def __init__(self):
        self._entries = []

    def add(self, date, account, cents, memo=""):
        check_date(date)
        if not isinstance(account, str) or not account or "," in account:
            raise ValueError("bad account")
        if isinstance(cents, bool) or not isinstance(cents, int) or cents == 0:
            raise ValueError("bad amount")
        n = len(self._entries) + 1
        self._entries.append({"n": n, "date": date, "account": account, "cents": cents, "memo": memo})
        return n

    def transfer(self, date, source, target, cents, memo=""):
        if source == target or isinstance(cents, bool) or not isinstance(cents, int) or cents <= 0:
            raise ValueError("bad transfer")
        check_date(date)
        a = self.add(date, source, -cents, memo)
        b = self.add(date, target, cents, memo)
        return (a, b)

    def entries(self, account=None):
        es = [dict(e) for e in self._entries if account is None or e["account"] == account]
        return sorted(es, key=lambda e: (e["date"], e["n"]))

    def balance(self, account, until=None):
        return sum(e["cents"] for e in self._entries if e["account"] == account and (until is None or e["date"] <= until))

    def accounts(self):
        return sorted({e["account"] for e in self._entries})
