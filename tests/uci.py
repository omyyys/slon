import os
from pathlib import Path
import select
import subprocess
import sys
import time

BINARY = Path(__file__).resolve().parents[1] / "build" / "slon-uci"
QUIET = "6k1/5ppp/8/8/8/8/5PPP/6K1"


class Engine:
    def __init__(self, binary=BINARY):
        self.process = subprocess.Popen([binary], stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0)
        self.buffer = b""

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.process.kill()
        self.process.wait()
        self.process.stdin.close()
        self.process.stdout.close()

    def send(self, *commands):
        self.process.stdin.write("".join(f"{command}\n" for command in commands).encode())

    def line(self, timeout=5):
        deadline = time.monotonic() + timeout
        while b"\n" not in self.buffer:
            remaining = deadline - time.monotonic()
            if remaining <= 0 or not select.select([self.process.stdout], [], [], remaining)[0]:
                raise AssertionError(f"no reply within {timeout} seconds")
            chunk = os.read(self.process.stdout.fileno(), 65536)
            assert chunk, "the engine stopped"
            self.buffer += chunk
        line, self.buffer = self.buffer.split(b"\n", 1)
        return line.decode()

    def until(self, prefix, timeout=5):
        lines = [self.line(timeout)]
        while not lines[-1].startswith(prefix):
            lines.append(self.line(timeout))
        return lines

    def silent(self, seconds):
        return not self.buffer and not select.select([self.process.stdout], [], [], seconds)[0]


def test_handshake():
    with Engine() as engine:
        assert engine.silent(0.1), "nothing may be printed before the first command"
        engine.send("uci")
        assert engine.until("uciok")[0] == "id name slon"
        engine.send("", "nonsense", "  isready  ")
        assert engine.line() == "readyok"
        engine.send("quit")
        assert engine.process.wait(2) == 0


def test_depth():
    with Engine() as engine:
        engine.send("position startpos moves e2e4 e7e5", "go depth 3")
        lines = engine.until("bestmove")
        assert [line.split()[2] for line in lines[:-1]] == ["1", "2", "3"], lines
        assert lines[-2].split()[-1] == lines[-1].split()[1], lines


def test_mate():
    with Engine() as engine:
        for fen, score, best in (("6k1/5ppp/8/8/8/8/8/R3K3 w - - 0 1", "mate 1", "a1a8"),
                                 ("7k/8/8/8/8/8/R7/1R4K1 w - - 0 1", "mate 2", None),
                                 ("k7/8/1K6/8/8/8/8/7R b - - 0 1", "mate -1", "a8b8")):
            engine.send("ucinewgame", f"position fen {fen}", "go depth 5")
            lines = engine.until("bestmove")
            assert f"score {score} " in lines[-2], lines
            assert best in (None, lines[-1].split()[1]), lines


def test_promotion_and_castling():
    with Engine() as engine:
        engine.send("position fen 8/P7/8/8/8/8/7k/K7 w - - 0 1", "go depth 1")
        assert engine.until("bestmove")[-1] == "bestmove a7a8q"
        engine.send("position startpos moves e2e4 e7e5 g1f3 b8c6 f1c4 f8c5 e1g1 g8f6", "go depth 1")
        assert "illegal" not in "".join(engine.until("bestmove"))


def test_infinite_and_stop():
    with Engine() as engine:
        engine.send("position startpos", "go infinite", "isready")
        engine.until("readyok", 1)
        time.sleep(0.2)
        engine.send("stop")
        start = time.monotonic()
        engine.until("bestmove")
        assert time.monotonic() - start < 0.1

        # The mate is found at once, but the answer has to wait
        engine.send("position fen 6k1/5ppp/8/8/8/8/8/R3K3 w - - 0 1", "go infinite")
        engine.until("info depth 1")
        assert engine.silent(0.3)
        engine.send("isready", "stop")
        assert engine.line() == "readyok"
        assert engine.line() == "bestmove a1a8"


def test_commands_during_search():
    with Engine() as engine:
        engine.send("position startpos", "go depth 4", "position fen 6k1/5ppp/8/8/8/8/8/R3K3 w - - 0 1", "go depth 2")
        engine.until("bestmove")
        assert engine.until("bestmove")[-1] == "bestmove a1a8"
        engine.send("position startpos", "go infinite", "position fen 8/P7/8/8/8/8/7k/K7 w - - 0 1", "go depth 1")
        engine.until("bestmove")
        assert engine.until("bestmove")[-1] == "bestmove a7a8q"
        engine.send("go infinite", "quit")
        assert engine.process.wait(1) == 0


def test_clock():
    with Engine() as engine:
        for command, low, high in (("go movetime 200", 0.19, 0.3),
                                   ("go wtime 6000 btime 100 winc 0 binc 0", 0.05, 0.85),
                                   ("go wtime 100 btime 9000 movestogo 1", 0.01, 0.1),
                                   ("go wtime 5 btime 9000", 0, 0.03),
                                   ("go wtime -20 btime 9000", 0, 0.03),
                                   ("go wtime 1000 btime 1 winc 200", 0.05, 0.55)):
            engine.send("position startpos", "isready")
            engine.until("readyok")
            start = time.monotonic()
            engine.send(command)
            engine.until("bestmove")
            elapsed = time.monotonic() - start
            assert low <= elapsed <= high, f"{command}: {elapsed:.3f}"

        # Black uses its own clock
        engine.send("position startpos moves e2e4", "go wtime 60000 btime 300")
        start = time.monotonic()
        engine.until("bestmove")
        assert time.monotonic() - start < 0.1

        # The only legal move needs no thought
        engine.send("position fen 6k1/pp3ppp/8/8/3R4/8/5PPP/1r4K1 w - - 0 1", "go wtime 60000 btime 60000")
        start = time.monotonic()
        assert engine.until("bestmove")[-1] == "bestmove d4d1"
        assert time.monotonic() - start < 0.1


def test_game_over():
    with Engine() as engine:
        for fen, score in (("R5k1/5ppp/8/8/8/8/8/4K3 b - - 0 1", "mate 0"), ("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1", "cp 0")):
            engine.send(f"position fen {fen}", "go depth 3")
            assert engine.until("bestmove") == [f"info depth 0 score {score}", "bestmove 0000"]


def test_invalid_positions():
    with Engine() as engine:
        for fen in ("", "8/8/8/8/8/8/8/8 w - - 0 1", "k7/8/8/8/8/8/8/KK6 w - - 0 1", "k7/8/8/8/8/8/8/K8 w - - 0 1",
                    "k7/8/8/8/8/8/K7 w - - 0 1", "k7/8/8/8/8/8/8/K7/8 w - - 0 1", "k7/8/8/8/8/8/8/K7 x - - 0 1",
                    "kx6/8/8/8/8/8/8/K7 w - - 0 1", "k6P/8/8/8/8/8/8/K7 w - - 0 1", "k6R/8/8/8/8/8/8/K7 w - - 0 1",
                    "ppppppppp/8/8/8/8/8/8/K7 w - - 0 1", "k7/8/8/8/8/8/8/K7"):
            engine.send(f"position fen {fen}", "isready")
            lines = engine.until("readyok")
            assert len(lines) == 2 and "invalid position" in lines[0], (fen, lines)

        engine.send("position startpos moves e2e4 e2e4", "isready")
        assert "illegal move: e2e4" in engine.until("readyok")[0]
        engine.send("position", "isready")
        assert "expected" in engine.until("readyok")[0]

        # Rights and squares that cannot be used are ignored
        engine.send(f"position fen {QUIET} w KQkq e6 0 1", "go depth 2")
        assert "illegal" not in "".join(engine.until("bestmove"))


def test_repetition():
    with Engine() as engine:
        # White is a queen down, and going back to h5 repeats the position
        moves = "h5e8 g8h7 e8h5 h7g8 h5e8 g8h7"
        engine.send(f"position fen 6k1/6p1/8/7Q/8/8/qr6/7K w - - 0 1 moves {moves}", "go depth 3")
        lines = engine.until("bestmove")
        assert lines[-1] == "bestmove e8h5" and "score cp 0 " in lines[-2], lines


def test_long_game():
    with Engine() as engine:
        moves = " ".join(["g1f3 g8f6 f3g1 f6g8"] * 150)
        engine.send(f"position startpos moves {moves}", "go depth 2")
        assert engine.until("bestmove")[-1].startswith("bestmove ")


def main():
    failures = 0
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            try:
                test()
            except (AssertionError, subprocess.TimeoutExpired) as error:
                failures += 1
                print(f"{name}: {error or 'failed'}")

    print(f"{failures} UCI tests failed" if failures else "All UCI tests passed")
    return bool(failures)


if __name__ == "__main__":
    sys.exit(main())
