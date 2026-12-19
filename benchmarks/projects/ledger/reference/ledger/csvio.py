import csv
import io

from .book import Book
from .money import format_amount, parse_amount


def dump(book):
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(["date", "account", "amount", "memo"])
    for e in book.entries():
        w.writerow([e["date"], e["account"], format_amount(e["cents"]), e["memo"]])
    return buf.getvalue()


def load(text):
    book = Book()
    reader = csv.reader(io.StringIO(text))
    first = True
    for row in reader:
        line = reader.line_num
        if not row:
            continue
        if first:
            if row != ["date", "account", "amount", "memo"]:
                raise ValueError("line 1: bad header")
            first = False
            continue
        if len(row) != 4:
            raise ValueError("line %d: expected 4 fields" % line)
        try:
            book.add(row[0], row[1], parse_amount(row[2]), row[3])
        except ValueError as e:
            raise ValueError("line %d: %s" % (line, e))
    if first:
        raise ValueError("line 1: bad header")
    return book
