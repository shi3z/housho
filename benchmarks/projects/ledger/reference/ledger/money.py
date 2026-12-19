import re

_AMOUNT = re.compile(r"^(-?)(\d+)(?:\.(\d{1,2}))?$")


def parse_amount(text):
    if not isinstance(text, str):
        raise ValueError("amount must be text")
    m = _AMOUNT.match(text.strip())
    if not m:
        raise ValueError("bad amount: %r" % text)
    cents = int(m.group(2)) * 100 + int((m.group(3) or "0").ljust(2, "0"))
    return -cents if m.group(1) else cents


def format_amount(cents):
    sign = "-" if cents < 0 else ""
    cents = abs(cents)
    return "%s%d.%02d" % (sign, cents // 100, cents % 100)
