"""Play two versions of slon against each other and report which one is stronger.

A version is an executable, a folder with the sources, or a git revision.
For example, to compare the last commit with the current changes:

    python3 match/match.py HEAD .

Both versions may search the same number of positions for each move, which keeps the results repeatable.
Use --time instead to include the effect of a change in speed.
Use --clock to give each version a clock for the whole game, which also measures how well it divides its time.
"""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from math import isinf
import os
from pathlib import Path
import random
import sys
import tempfile
import threading

from engine import BuildError, ClockEngine, Engine, EngineError, OutOfTime, prepare
from stats import elo, estimate

OPENINGS = Path(__file__).with_name("openings.txt")
RANDOM_PLIES = 2
DEFAULT_NODES = 10000
FEW_PAIRS = 30

OLD, NEW = 0, 1
stopping = threading.Event()


class MatchError(Exception):
    pass


class Stopped(Exception):
    pass


@dataclass
class Game:
    pair: int
    opening: str
    white: int
    moves: list
    score: str
    reason: str
    thinking: list
    counts: list
    problem: str = ""

    def points(self, side):
        if self.score == "1/2-1/2":
            return 0.5
        return float((self.score == "1-0") == (self.white == side))


def read_openings():
    openings = []
    for line in OPENINGS.read_text().splitlines():
        if line.strip():
            name, moves = line.split(":")
            openings.append((name, moves.split()))
    return openings


def open_engine(binary, options):
    if options.clock:
        return ClockEngine(binary, options.timeout, options.clock)
    return Engine(binary, options.timeout, options.go)


def check_engine(binary, label, options):
    engine = open_engine(binary, options)
    try:
        engine.start()
        engine.choose_move()
    except EngineError as error:
        hint = "" if options.clock or options.go == "go" else ", --no-limit is for versions without limits"
        raise MatchError(f"{label} {error}{hint}")
    finally:
        engine.close()


def random_moves(binary, timeout, moves, generator):
    engine = Engine(binary, timeout)
    try:
        engine.start()
        for move in moves:
            engine.play(move)

        added = []
        while len(added) < RANDOM_PLIES:
            move = generator.choice(engine.legal_moves())
            if engine.play(move):
                return None
            added.append(move)
        return added
    finally:
        engine.close()


# The engines always answer a position with the same move, so repeating an opening would repeat the game.
# Once the list runs out, its openings return with random moves added.
def choose_openings(count, seed, binary, timeout):
    generator = random.Random(seed)
    openings = read_openings()
    generator.shuffle(openings)
    chosen = openings[:count]
    seen = {tuple(moves) for _, moves in chosen}
    attempts = 0

    while len(chosen) < count:
        name, moves = openings[len(chosen) % len(openings)]
        added = random_moves(binary, timeout, moves, generator)
        attempts += 1
        if attempts > 20 * count:
            raise MatchError("could not find enough different openings, play fewer games")

        if added and tuple(moves + added) not in seen:
            seen.add(tuple(moves + added))
            chosen.append((f"{name} + {' '.join(added)}", moves + added))
    return chosen


def play_game(binaries, pair, opening, white, options):
    name, opening_moves = opening
    engines = []
    moves = []

    def finish(score, reason, problem=""):
        return Game(pair, name, white, moves, score, reason, [engine.thinking for engine in engines],
                    [engine.moves for engine in engines], problem)

    def forfeit(loser, error):
        label = options.labels[loser]
        reason = "out of time" if isinstance(error, OutOfTime) else "forfeit"
        return finish("0-1" if loser == white else "1-0", reason, f"{label} {error}")

    try:
        for binary in binaries:
            engines.append(open_engine(binary, options))

        for side, engine in enumerate(engines):
            try:
                engine.start()
                for move in opening_moves:
                    if engine.play(move):
                        raise MatchError(f"the opening {name} ends the game")
            except EngineError as error:
                raise MatchError(f"{options.labels[side]} {error} in the opening {name}")
        moves += opening_moves

        while len(moves) < 2 * options.max_moves:
            if stopping.is_set():
                raise Stopped

            side = white if len(moves) % 2 == 0 else 1 - white
            mover, waiting = engines[side], engines[1 - side]

            try:
                result = mover.claim_draw()
                if result:
                    return finish(result[0], "repetition or fifty quiet moves")
                move, result = mover.choose_move()
            except EngineError as error:
                return forfeit(side, error)

            moves.append(move)
            try:
                confirmed = waiting.play(move)
            except EngineError as error:
                if "rejected" in str(error):
                    raise MatchError(f"the versions disagree on the rules: {options.labels[1 - side]} {error} "
                                     f"after {' '.join(moves[:-1])}")
                return forfeit(1 - side, error)

            if result != confirmed:
                raise MatchError(f"the versions disagree on the result: {result} and {confirmed} "
                                 f"after {' '.join(moves)}")
            if result:
                return finish(result[0], result[1].lower())

        return finish("1/2-1/2", f"stopped after {options.max_moves} moves")
    finally:
        for engine in engines:
            engine.close()


def play_match(binaries, openings, options, status):
    games = []
    jobs = [(pair, opening, white) for pair, opening in enumerate(openings) for white in (OLD, NEW)]

    with ThreadPoolExecutor(options.jobs) as pool:
        futures = [pool.submit(play_game, binaries, pair, opening, white, options) for pair, opening, white in jobs]
        try:
            for future in as_completed(futures):
                games.append(future.result())
                wins, draws, losses = tally(games, NEW)
                status(f"  {len(games)}/{len(jobs)} games, new has +{wins} ={draws} -{losses}")
        except KeyboardInterrupt:
            status("  stopping...")
        finally:
            stopping.set()
            pool.shutdown(cancel_futures=True)

    return sorted(games, key=lambda game: (game.pair, game.white))


def tally(games, side):
    points = Counter(game.points(side) for game in games)
    return points[1.0], points[0.5], points[0.0]


def pair_scores(games):
    pairs = {}
    for game in games:
        pairs.setdefault(game.pair, []).append(game.points(NEW))
    return [sum(points) / 2 for points in pairs.values() if len(points) == 2]


def format_elo(value):
    if isinf(value):
        return "+inf" if value > 0 else "-inf"
    return f"{round(value):+d}" if round(value) else "0"


def same_play(games):
    pairs = {}
    for game in games:
        pairs.setdefault(game.pair, []).append(game.moves)
    return all(len(moves) == 2 and moves[0] == moves[1] for moves in pairs.values())


def verdict(games, score, interval):
    if same_play(games):
        return "Both versions played exactly the same moves."
    if score in (0, 1):
        return f"The new version {'won' if score else 'lost'} every game, so the difference cannot be measured."
    if interval is None:
        return "Not enough variation between the games to say more."
    low, high, _ = interval
    if low > 0.5:
        return "The new version is stronger."
    if high < 0.5:
        return "The new version is weaker."
    return "No clear difference. More games would narrow the range."


def report(games):
    score = sum(game.points(NEW) for game in games) / len(games)
    pairs = pair_scores(games)
    interval = estimate(pairs)

    print(f"  {'new version':<18} {'games':>6} {'wins':>6} {'draws':>6} {'losses':>6} {'score':>7}")
    for name, group in (("all games", games), ("as white", [game for game in games if game.white == NEW]),
                        ("as black", [game for game in games if game.white == OLD])):
        if group:
            points = sum(game.points(NEW) for game in group) / len(group)
            wins, draws, losses = tally(group, NEW)
            print(f"  {name:<18} {len(group):>6} {wins:>6} {draws:>6} {losses:>6} {points:>7.1%}")

    print(f"\n  {'Elo difference':<18} {format_elo(elo(score))}")
    if interval:
        low, high, superiority = interval
        print(f"  {'95% range':<18} {format_elo(elo(low))} to {format_elo(elo(high))}")
        print(f"  {'chance stronger':<18} {superiority:.1%}")

    average = sum(len(game.moves) for game in games) / len(games) / 2
    print(f"\n  {'average length':<18} {average:.0f} moves")
    for side, name in (OLD, "old"), (NEW, "new"):
        thinking = sum(game.thinking[side] for game in games)
        count = sum(game.counts[side] for game in games)
        if count:
            print(f"  {f'{name} time per move':<18} {thinking / count * 1e3:.0f} ms")

    print("\n  how games ended")
    for reason, count in Counter(game.reason for game in games).most_common():
        print(f"  {count:>6}  {reason}")

    print(f"\n  {verdict(games, score, interval)}")
    if interval and len(pairs) < FEW_PAIRS:
        print(f"  With fewer than {2 * FEW_PAIRS} games, the range is only a rough guide.")

    problems = [game for game in games if game.problem]
    if problems:
        print("\n  problems")
        for game in problems:
            print(f"  {game.opening}: {game.problem}, move {len(game.moves) // 2 + 1}")
    print()


def save_games(path, games, labels):
    with open(path, "w") as file:
        for number, game in enumerate(games, 1):
            file.write(f"game {number}\nwhite: {labels[game.white]}\nblack: {labels[1 - game.white]}\n"
                       f"opening: {game.opening}\nresult: {game.score}, {game.problem or game.reason}\n"
                       f"{' '.join(game.moves)}\n\n")


def positive(kind):
    def convert(text):
        value = kind(text)
        if not 0 < value < float("inf"):
            raise argparse.ArgumentTypeError("must be positive")
        return value
    return convert


# Reads "10+0.1" as ten seconds for the game and a tenth of a second for each move, both in milliseconds
def clock(text):
    base, _, increment = text.partition("+")
    try:
        base, increment = float(base) * 1000, float(increment or 0) * 1000
    except ValueError:
        raise argparse.ArgumentTypeError("must look like 10+0.1")
    if not (1 <= base < float("inf") and 0 <= increment < float("inf")):
        raise argparse.ArgumentTypeError("must have a positive time and no negative increment")
    return round(base), round(increment)


def parse_options():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("old", help="version to use as the baseline")
    parser.add_argument("new", help="version to compare with it")
    parser.add_argument("-n", "--games", type=positive(int), default=100,
                        help="number of games, two for each opening (default: 100)")
    parser.add_argument("-j", "--jobs", type=positive(int), default=max(1, (os.cpu_count() or 1) // 2),
                        help="games to play at the same time (default: half of the processors)")
    limit = parser.add_mutually_exclusive_group()
    limit.add_argument("--nodes", type=positive(int), default=DEFAULT_NODES,
                       help=f"positions each version may search for a move (default: {DEFAULT_NODES})")
    limit.add_argument("--time", type=positive(int), metavar="MS", help="milliseconds for each move instead")
    limit.add_argument("--clock", type=clock, metavar="SEC+INC",
                       help="seconds for the whole game and for each move instead, such as 10+0.1")
    limit.add_argument("--no-limit", action="store_true",
                       help="let each version use its own default, for versions without limits")
    parser.add_argument("--max-moves", type=positive(int), default=200,
                        help="call a game a draw after this many moves by each side (default: 200)")
    parser.add_argument("--timeout", type=positive(float), default=60,
                        help="seconds before a silent engine forfeits (default: 60)")
    parser.add_argument("--seed", type=int, default=1, help="changes the choice of openings (default: 1)")
    parser.add_argument("--save", type=Path, metavar="FILE", help="write the moves of every game to a file")
    options = parser.parse_args()

    if options.games % 2:
        parser.error("--games must be even, because each opening is played with both colours")
    if options.no_limit:
        options.go, options.limit = "go", "the default of each version"
    elif options.clock:
        base, increment = options.clock
        options.go, options.limit = None, f"{base / 1000:g} s for each game and {increment / 1000:g} s for each move"
    elif options.time:
        options.go, options.limit = f"go time {options.time}", f"{options.time} ms for each move"
    else:
        options.go, options.limit = f"go nodes {options.nodes}", f"{options.nodes} positions for each move"

    if options.save and not options.save.parent.is_dir():
        parser.error(f"no such folder: {options.save.parent}")
    return options


def main():
    options = parse_options()
    terminal = sys.stderr.isatty()

    def status(text):
        if terminal:
            print(f"\r\033[K{text}", end="", file=sys.stderr, flush=True)

    with tempfile.TemporaryDirectory(prefix="slon-match-") as folder:
        try:
            status("  building...")
            prepared = [prepare(version, Path(folder) / name, bool(options.clock))
                        for version, name in ((options.old, "old"), (options.new, "new"))]
            binaries = [binary for binary, _ in prepared]
            options.labels = [f"old, {prepared[OLD][1]}", f"new, {prepared[NEW][1]}"]

            status("")
            print(f"\n  old:   {prepared[OLD][1]}\n  new:   {prepared[NEW][1]}\n  limit: {options.limit}\n", flush=True)

            for binary, label in zip(binaries, options.labels):
                check_engine(binary, label, options)

            openings = choose_openings(options.games // 2, options.seed, binaries[OLD], options.timeout)
            games = play_match(binaries, openings, options, status)
        except (BuildError, EngineError, MatchError, OSError) as error:
            status("")
            print(f"error: {error}", file=sys.stderr)
            return 1
        except KeyboardInterrupt:
            status("")
            return 130

    status("")
    if not games:
        print("  No games were finished.\n")
        return 1

    if len(games) < options.games:
        print(f"  Stopped early, after {len(games)} of {options.games} games.\n")
    report(games)
    if options.save:
        save_games(options.save, games, options.labels)
    return 0


if __name__ == "__main__":
    sys.exit(main())
