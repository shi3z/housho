#!/usr/bin/env python3
"""Real-PTY and non-TTY automated tests for bracketed paste in cli/housho_code.py."""
import io
import os
import pty
import select
import subprocess
import sys
import threading
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "cli"))
import housho_code as hc  # noqa: E402


def run_pty_case(writes: list[tuple[float, bytes]], turns: int = 1) -> tuple[list[str], str]:
    master, slave = pty.openpty()
    out_buf = io.StringIO()
    results: list[str] = []
    err: list[BaseException] = []

    def reader():
        with os.fdopen(slave, "rb", buffering=0) as f:
            try:
                for _ in range(turns):
                    results.append(hc.read_interactive_input(f, out_buf))
            except BaseException as e:
                err.append(e)

    th = threading.Thread(target=reader, daemon=True)
    th.start()
    time.sleep(0.05)  # allow tcsetattr to enter cbreak mode
    try:
        for delay, payload in writes:
            if delay > 0:
                time.sleep(delay)
            os.write(master, payload)
        th.join(timeout=5.0)
        assert not th.is_alive(), "reader thread hung"
        if err:
            raise err[0]
    finally:
        os.close(master)
    return results, out_buf.getvalue()


def main():
    failed = 0

    def check(ok: bool, msg: str):
        nonlocal failed
        print(f"  [{'PASS' if ok else 'FAIL'}] {msg}")
        if not ok:
            failed += 1

    # 1. Multi-line bracketed paste (Japanese + code + table) submitted as ONE turn
    mail_body = "鳳つばささん\n1行目: 表\n| A | B |\n| 1 | 2 |\n```python\nprint('ok')\n```"
    res, echo = run_pty_case([
        (0.0, b"\x1b[200~" + mail_body.encode("utf-8") + b"\x1b[201~"),
        (0.05, b"\r"),
    ])
    check(len(res) == 1 and res[0].strip() == mail_body and "\x1b[200~" not in echo and "\x1b[201~" not in echo,
          "PTY: multi-line Japanese/code bracketed paste returns as 1 turn with no raw markers echoed")

    # 2. Markers ESC[200~ and ESC[201~ split across separate reads + CRLF inside paste
    res, _ = run_pty_case([
        (0.0, b"\x1b[20"),
        (0.01, b"0~lineA\r"),
        (0.01, b"\nlineB\x1b[20"),
        (0.01, b"1~\r"),
    ])
    check(res == ["lineA\nlineB\n"], "PTY: split ESC[200~ / ESC[201~ and split CRLF collapse cleanly")

    # 3. Large single-line paste > 8 KiB (exceeds Linux 4096-byte MAX_CANON)
    big = "X" * 8192 + "\nTAIL"
    res, _ = run_pty_case([
        (0.0, b"\x1b[200~" + big.encode("utf-8") + b"\x1b[201~"),
        (0.05, b"\r"),
    ])
    check(res == [big + "\n"], "PTY: >8 KiB single-line paste does not truncate at Linux 4096B MAX_CANON")

    # 4. Mixed normal typing, Japanese backspace, and pasted block in one turn
    res, _ = run_pty_case([
        (0.0, "あいう".encode("utf-8") + b"\x7f" + b": \x1b[200~p1\np2\x1b[201~ end\r"),
    ])
    check(res == ["あい: p1\np2 end\n"], "PTY: mixed CJK typing + backspace + bracketed paste + suffix")

    # 5. Two consecutive turns arriving in one burst + Ctrl-D EOF on third
    res, _ = run_pty_case([
        (0.0, b"first\rsecond\r\x04"),
    ], turns=3)
    check(res == ["first\n", "second\n", ""], "PTY: consecutive turns in one burst + Ctrl-D EOF preserved")

    # 6. Non-TTY fallback still collapses bracketed paste across newlines
    s = io.StringIO("\x1b[200~row1\nrow2\nrow3\x1b[201~\nnext\n")
    r1 = hc.read_interactive_input(s)
    r2 = hc.read_interactive_input(s)
    check(r1 == "row1\nrow2\nrow3\n" and r2 == "next\n", "Non-TTY fallback collapses ESC[200~...ESC[201~ into 1 turn")

    # 7. Real housho_code.py process on a PTY emits ESC[?2004h on start and ESC[?2004l on /exit
    master, slave = pty.openpty()
    cli_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "cli", "housho_code.py")
    env = os.environ.copy()
    env["HOUSHO_HOME"] = "/tmp/housho_bp_test_home"
    proc = subprocess.Popen(
        [sys.executable, cli_path, "--no-skills", "--no-warm"],
        stdin=slave, stdout=slave, stderr=slave, env=env, close_fds=True,
    )
    os.close(slave)
    captured = b""
    try:
        t0 = time.time()
        while time.time() - t0 < 5.0 and b"> " not in captured:
            if select.select([master], [], [], 0.1)[0]:
                captured += os.read(master, 4096)
        os.write(master, b"\x1b[200~/exit\x1b[201~\r")
        proc.wait(timeout=5.0)
        t1 = time.time()
        while time.time() - t1 < 1.0:
            if select.select([master], [], [], 0.05)[0]:
                try:
                    d = os.read(master, 4096)
                    if not d:
                        break
                    captured += d
                except OSError:
                    break
            else:
                break
    finally:
        os.close(master)
        if proc.poll() is None:
            proc.kill()
    check(b"\x1b[?2004h" in captured and b"\x1b[?2004l" in captured and proc.returncode == 0,
          "Live housho_code.py on PTY emits ESC[?2004h at prompt, accepts pasted /exit, and restores ESC[?2004l on exit")

    print(f"FAILED ({failed})" if failed else "ALL BRACKETED PASTE TESTS PASSED")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
