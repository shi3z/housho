from .stats import average_sentence_length, top_words, word_count
from .tokens import sentences


def render(text, top=3, stopwords=()):
    lines = ["words: %d" % word_count(text), "sentences: %d" % len(sentences(text)),
             "average sentence length: %.2f" % average_sentence_length(text), "top words:"]
    tw = top_words(text, top, stopwords)
    lines += ["  %s: %d" % kv for kv in tw] or ["  (none)"]
    return "\n".join(lines)
