import sys

from .report import render


def main(argv, stdin, stdout):
    top, stop, name = 3, (), None
    i = 0
    while i < len(argv):
        if argv[i] == "--top" and i + 1 < len(argv):
            if not argv[i + 1].isdigit():
                stdout.write("error: --top needs a non-negative integer\n")
                return 2
            top = int(argv[i + 1])
            i += 2
        elif argv[i] == "--stop" and i + 1 < len(argv):
            stop = tuple(s for s in argv[i + 1].split(",") if s)
            i += 2
        else:
            name = argv[i]
            i += 1
    if name is None:
        text = stdin.read()
    else:
        try:
            with open(name) as f:
                text = f.read()
        except OSError:
            stdout.write("error: cannot read %s\n" % name)
            return 1
    stdout.write(render(text, top, stop) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:], sys.stdin, sys.stdout))
