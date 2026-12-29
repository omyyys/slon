import os
from pathlib import Path
import select
import subprocess
import tarfile
import time

ROOT = Path(__file__).resolve().parents[1]
COMPILER = Path(os.environ.get("SBPL", ROOT.parent / "sbplsbpl" / "sbpl"))
PROMPTS = b"white> ", b"black> "


class EngineError(Exception):
    pass


class OutOfTime(EngineError):
    pass


class BuildError(Exception):
    pass


def git(*args):
    return subprocess.run(["git", "-C", ROOT, *args], capture_output=True)


def compile_engine(source, output, clock):
    programs = [("slon.sbpl", output)]
    if clock:
        programs.append(("uci.sbpl", uci_binary(output)))

    for program, binary in programs:
        if not (source / "src" / program).is_file():
            raise BuildError(f"src/{program} is missing" + (", which --clock needs" if clock else ""))

        result = subprocess.run([COMPILER, "-s", "-o", binary, source / "src" / program],
                                capture_output=True, text=True)
        if result.returncode:
            raise BuildError(result.stderr.strip() or "the compiler failed")


def uci_binary(binary):
    return binary.with_name("slon-uci")


# A version is an executable, a folder with the sources, or a git revision.
# Every version is copied or built into the folder, so later edits cannot affect a running match.
def prepare(version, folder, clock=False):
    folder.mkdir()
    binary = folder / "slon"
    path = Path(version)

    if path.is_file():
        if clock:
            raise BuildError(f"--clock needs a folder or a git revision, not an executable: {version}")
        if not os.access(path, os.X_OK):
            raise BuildError(f"not an executable: {version}")
        binary.write_bytes(path.read_bytes())
        binary.chmod(0o755)
        return binary, version

    if path.is_dir():
        compile_engine(path, binary, clock)
        return binary, "working tree" if path.resolve() == ROOT else version

    commit = git("rev-parse", "--verify", "--quiet", "--short", "--end-of-options", f"{version}^{{commit}}")
    if commit.returncode:
        raise BuildError(f"not an executable, a folder or a git revision: {version}")

    commit = commit.stdout.decode().strip()
    archive = folder / "source.tar"
    result = git("archive", "-o", archive, commit)
    if result.returncode:
        raise BuildError(result.stderr.decode().strip())

    with tarfile.open(archive) as tar:
        tar.extractall(folder / "source")
    compile_engine(folder / "source", binary, clock)
    return binary, version if version.startswith(commit) else f"{version} ({commit})"


class Engine:
    def __init__(self, binary, timeout, go="go"):
        self.timeout = timeout
        self.go = go
        self.finished = False
        self.thinking = 0
        self.moves = 0

        # A session of its own keeps Ctrl-C from reaching the engine
        self.process = subprocess.Popen([binary], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                        stderr=subprocess.STDOUT, bufsize=0, start_new_session=True)

    def close(self):
        self.process.kill()
        self.process.wait()
        self.process.stdin.close()
        self.process.stdout.close()

    # Reads up to the next prompt, or to the end of the output once the game is over
    def read(self):
        deadline = time.monotonic() + self.timeout
        output = b""

        while not output.endswith(PROMPTS):
            remaining = deadline - time.monotonic()
            if remaining <= 0 or not select.select([self.process.stdout], [], [], remaining)[0]:
                raise EngineError(f"no reply within {self.timeout:g} seconds")

            chunk = os.read(self.process.stdout.fileno(), 65536)
            if not chunk:
                self.finished = True
                break
            output += chunk

        return output.decode(errors="replace")

    def start(self):
        self.read()
        if self.finished:
            raise EngineError("stopped before the game began")

    def send(self, command):
        try:
            self.process.stdin.write(f"{command}\n".encode())
        except OSError:
            raise EngineError("stopped unexpectedly")

        reply = self.read()
        if self.finished and find_result(reply) is None:
            raise EngineError("stopped unexpectedly")
        return reply

    # Returns the result once the game is over, and None until then
    def play(self, move):
        reply = self.send(move)
        if "Illegal move" in reply:
            raise EngineError(f"rejected the move {move}")
        return find_result(reply)

    def legal_moves(self):
        return self.send("moves").split("\n", 1)[0].split()

    def claim_draw(self):
        return find_result(self.send("draw"))

    def choose_move(self):
        start = time.perf_counter()
        reply = self.send(self.go)
        self.thinking += time.perf_counter() - start
        self.moves += 1

        for line in reply.splitlines():
            if line.startswith("slon plays "):
                return line.split()[2], find_result(reply)
        raise EngineError(f"did not answer '{self.go}' with a move")


# Only the UCI program knows about clocks, so it chooses the moves, while the other one still judges the game
class ClockEngine(Engine):
    def __init__(self, binary, timeout, clock):
        super().__init__(binary, timeout)
        self.increment = clock[1]
        self.remaining = clock[0]
        self.played = []
        self.uci = subprocess.Popen([uci_binary(binary)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT, bufsize=0, start_new_session=True)

    def close(self):
        super().close()
        self.uci.kill()
        self.uci.wait()
        self.uci.stdin.close()
        self.uci.stdout.close()

    def ask(self, commands, answer):
        try:
            self.uci.stdin.write(commands.encode())
        except OSError:
            raise EngineError("stopped unexpectedly")

        deadline = time.monotonic() + self.timeout + self.remaining / 1000
        output = b""
        while True:
            for line in output.split(b"\n")[:-1]:
                if line.startswith(answer):
                    return line.decode()

            waiting = deadline - time.monotonic()
            if waiting <= 0 or not select.select([self.uci.stdout], [], [], waiting)[0]:
                raise EngineError("did not answer in time")
            chunk = os.read(self.uci.stdout.fileno(), 65536)
            if not chunk:
                raise EngineError("stopped unexpectedly")
            output += chunk

    def start(self):
        super().start()
        self.ask("uci\n", b"uciok")

    def play(self, move):
        result = super().play(move)
        self.played.append(move)
        return result

    # The other clock is not needed, so both sides are told the same time
    def choose_move(self):
        clock = max(1, int(self.remaining))
        position = f"position startpos moves {' '.join(self.played)}" if self.played else "position startpos"
        go = f"go wtime {clock} btime {clock} winc {self.increment} binc {self.increment}"

        start = time.perf_counter()
        move = self.ask(f"{position}\n{go}\n", b"bestmove ").split()[1]
        elapsed = time.perf_counter() - start

        self.thinking += elapsed
        self.moves += 1
        self.remaining -= elapsed * 1000
        if self.remaining < 0:
            raise OutOfTime(f"ran out of time by {-self.remaining:.0f} ms")

        self.remaining += self.increment
        return move, self.play(move)


# The last line of a finished game reads like "Checkmate, 1-0"
def find_result(reply):
    for line in reply.splitlines():
        reason, separator, score = line.rpartition(", ")
        if separator and score in ("1-0", "0-1", "1/2-1/2"):
            return score, reason
    return None
