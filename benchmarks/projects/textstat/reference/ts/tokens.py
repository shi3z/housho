import re

_WORD = re.compile(r"[A-Za-z0-9]+(?:['\-][A-Za-z0-9]+)*")


def words(text):
    return [w.lower() for w in _WORD.findall(text)]


def sentences(text):
    out = []
    for part in re.findall(r"[^.!?]*[.!?]+|[^.!?]+$", text):
        s = " ".join(part.split())
        if s and words(s):
            out.append(s)
    return out
