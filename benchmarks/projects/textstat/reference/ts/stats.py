from .tokens import sentences, words


def word_count(text):
    return len(words(text))


def frequencies(text, stopwords=()):
    stop = {s.lower() for s in stopwords}
    out = {}
    for w in words(text):
        if w not in stop:
            out[w] = out.get(w, 0) + 1
    return out


def top_words(text, n, stopwords=()):
    if isinstance(n, bool) or not isinstance(n, int) or n < 0:
        raise ValueError("n must be a non-negative integer")
    f = frequencies(text, stopwords)
    return sorted(f.items(), key=lambda kv: (-kv[1], kv[0]))[:n]


def average_sentence_length(text):
    ss = sentences(text)
    if not ss:
        return 0.0
    return round(sum(len(words(s)) for s in ss) / len(ss), 2)


def longest_words(text, n):
    return sorted(set(words(text)), key=lambda w: (-len(w), w))[:n]
