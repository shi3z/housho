from .money import format_amount


def monthly(book, account):
    es = book.entries(account)
    if not es:
        return []
    totals = {}
    for e in es:
        totals[e["date"][:7]] = totals.get(e["date"][:7], 0) + e["cents"]
    y, m = int(es[0]["date"][:4]), int(es[0]["date"][5:7])
    last = es[-1]["date"][:7]
    out, bal = [], 0
    while True:
        key = "%04d-%02d" % (y, m)
        bal += totals.get(key, 0)
        out.append((key, totals.get(key, 0), bal))
        if key == last:
            return out
        m += 1
        if m == 13:
            y, m = y + 1, 1


def render(book, account):
    rows = monthly(book, account)
    if not rows:
        return "(no entries)"
    return "\n".join("%s %s %s" % (k, format_amount(t), format_amount(b)) for k, t, b in rows)
