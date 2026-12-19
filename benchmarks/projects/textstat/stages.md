=== STAGE 1 ===
Build "ts", a small text statistics toolkit. Python 3, standard library only (there is no network). The package is `ts/` (with `ts/__init__.py`). Write your own tests under `tests/` with `unittest` and run them with the `run` tool: `python3 -m unittest discover -s tests`.

Module `ts/tokens.py`:
- `words(text)` returns the list of words in order, lowercased. A word is a run of ASCII letters and digits that may contain apostrophes or hyphens between two letters or digits (`don't`, `well-known`); leading and trailing apostrophes or hyphens are not part of a word.
- `sentences(text)` returns the list of sentences with surrounding whitespace removed. A sentence ends at `.`, `!` or `?` (a run of such marks ends one sentence and stays attached to it). Text after the last mark is a sentence too if it contains at least one word. Whitespace inside a sentence, including line breaks, is collapsed to single spaces. Sentences without any word are dropped.

Module `ts/stats.py`:
- `word_count(text)` -> number of words.
- `frequencies(text, stopwords=())` -> dict word -> count, without the words in `stopwords` (compared in lowercase).
- `top_words(text, n, stopwords=())` -> list of `(word, count)` for the n most frequent words, most frequent first, ties in alphabetical order. `n` must be a non-negative integer, otherwise `ValueError`.
- `average_sentence_length(text)` -> words per sentence as a float rounded to 2 decimals; `0.0` for text without sentences.
- `longest_words(text, n)` -> the n longest distinct words, longest first, ties in alphabetical order.

Module `ts/report.py`:
- `render(text, top=3, stopwords=())` returns exactly these lines joined by `\n` (no trailing newline):
  `words: <word count>`
  `sentences: <number of sentences>`
  `average sentence length: <value with exactly 2 decimals>`
  `top words:`
  then one line per top word: two spaces, the word, a colon, a space, the count (for example `  deck: 4`); if there is no word, a single line `  (none)`.

Module `ts/cli.py`:
- `main(argv, stdin, stdout)`: reads the text from the file named by the first non-option argument, or from `stdin` if there is none. Options: `--top N` (default 3) and `--stop a,b,c` (comma-separated stopwords). Writes the report and a newline to `stdout` and returns 0. A file that cannot be read: writes `error: cannot read <name>` and a newline to `stdout`, returns 1. A `--top` value that is not a non-negative integer: writes `error: --top needs a non-negative integer` and a newline, returns 2.

When everything works and your tests pass, reply with a short report.
