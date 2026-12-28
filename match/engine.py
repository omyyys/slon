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


class BuildError(Exception):
    pass


def git(*args):
    return subprocess.run(["git", "-C", ROOT, *args], capture_output=True)


def compile_engine(source, output):
    result = subprocess.run([COMPILER, "-s", "-o", output, source / "src" / "slon.sbpl"],
                            capture_output=True, text=True)
    if result.returncode:
        raise BuildError(result.stderr.strip() or "the compiler failed")


# A version is an executable, a folder with the sources, or a git revision.
# Every version is copied or built into the folder, so later edits cannot affect a running match.
def prepare(version, folder):
    folder.mkdir()
    binary = folder / "slon"
    path = Path(version)

    if path.is_file():
        if not os.access(path, os.X_OK):
            raise BuildError(f"not an executable: {version}")
        binary.write_bytes(path.read_bytes())
        binary.chmod(0o755)
        return binary, version

    if path.is_dir():
        compile_engine(path, binary)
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
    compile_engine(folder / "source", binary)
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


# The last line of a finished game reads like "Checkmate, 1-0"
def find_result(reply):
    for line in reply.splitlines():
        reason, separator, score = line.rpartition(", ")
        if separator and score in ("1-0", "0-1", "1/2-1/2"):
            return score, reason
    return None
