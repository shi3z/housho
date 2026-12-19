import sys

from .query import execute
from .store import Store


def main(argv, stdout):
    if len(argv) < 2:
        stdout.write("usage: kv <dbpath> <command>\n")
        return 2
    words = ['"%s"' % w if " " in w else w for w in argv[1:]]
    out = execute(Store(argv[0]), " ".join(words))
    stdout.write(out + "\n")
    return 1 if out.startswith("ERR") else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:], sys.stdout))
