"""
python3 bench/bench.py . --save build/baseline.csv
python3 bench/bench.py HEAD . --depth 9 --repeat 3
"""

import argparse
from contextlib import ExitStack
import csv
from pathlib import Path
import re
from statistics import median
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / name) for name in ("match", "tests")]

from engine import BuildError, prepare, uci_binary
from uci import Engine


def positions(path):
    cases = {}
    for number, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        group, _, position = line.strip().partition(" ")
        if not position.startswith(("startpos", "fen ")) or position in cases:
            raise ValueError(f"{path} line {number} has an invalid or duplicate position")
        cases[position] = group

    if not cases:
        raise ValueError(f"no positions in {path}")
    return cases


def search(engine, position, depth):
    engine.send("ucinewgame", f"position {position}", "isready")
    setup = engine.until("readyok")
    if len(setup) != 1:
        raise ValueError(f"{position} produced {setup[0]}")

    start = perf_counter()
    engine.send(f"go depth {depth}")
    lines = engine.until("bestmove ", timeout=60)
    elapsed = perf_counter() - start

    progress = lines[-2] if len(lines) > 1 else ""
    info = re.match(r"info depth (\d+) score (cp|mate) (-?\d+) nodes (\d+) ", progress)
    if not info or not re.fullmatch(r"bestmove [a-h][1-8][a-h][1-8][qrbn]?", lines[-1]):
        raise ValueError(f"no completed search for {position} ({lines[-2:]})")

    reached, kind, score, nodes = info.groups()
    if int(reached) != depth and kind != "mate":
        raise ValueError(f"{position} reached depth {reached}, expected {depth}")

    return (lines[-1].split()[1], f"{kind} {score}", int(reached), int(nodes)), elapsed


def measure(engines, cases, depth, repeat):
    results = [{} for _ in engines]
    for engine in engines:
        engine.send("uci")
        engine.until("uciok")
        search(engine, "startpos", min(depth, 6))

    for turn in range(repeat):
        print(f"Round {turn + 1}/{repeat}", flush=True)
        for index, position in enumerate(cases):
            order = range(len(engines))
            if (turn + index) % 2:
                order = reversed(order)
            for side in order:
                result, seconds = search(engines[side], position, depth)
                first, times = results[side].setdefault(position, (result, []))
                if result != first:
                    raise ValueError(f"version {side + 1} changed result on {position} from {first} to {result}")
                times.append(seconds)
    return results


def report(cases, results):
    print(f"\n{'Category':<12} {'Count':>5}" + "      Nodes   Seconds        NPS" * len(results))
    for group in [*dict.fromkeys(cases.values()), None]:
        selected = [p for p in cases if group is None or cases[p] == group]
        rates = []
        row = f"{group or 'Total':<12} {len(selected):5}"
        for version in results:
            nodes = sum(version[p][0][-1] for p in selected)
            seconds = sum(median(version[p][1]) for p in selected)
            rates.append(nodes / seconds)
            row += f" {nodes:10,} {seconds:9.3f} {rates[-1]:10,.0f}"
        if len(rates) == 2:
            row += f"  {rates[1] / rates[0] - 1:+.1%}"
        print(row)

    differences = 0
    for position in cases:
        old, new = results[0][position][0], results[-1][position][0]
        if old != new:
            differences += 1
            print(f"{position}\n  {old} -> {new}")
    if len(results) == 2:
        print(f"\n{differences} positions differed in move, score, depth or nodes")
    return differences


def save(path, labels, cases, results):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(["version", "category", "position", "move", "score", "depth", "nodes", "round", "seconds"])
        for label, version in zip(labels, results):
            for position, (result, times) in version.items():
                for turn, elapsed in enumerate(times, 1):
                    writer.writerow([label, cases[position], position, *result, turn, f"{elapsed:.9f}"])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("baseline", nargs="?", default=".")
    parser.add_argument("candidate", nargs="?")
    parser.add_argument("--positions", type=Path, default=HERE / "positions.txt")
    parser.add_argument("--depth", type=int, default=9)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--save", type=Path)
    args = parser.parse_args()
    if not 1 <= args.depth <= 64 or args.repeat < 1:
        parser.error("depth must be 1 to 64 and repeat must be positive")

    cases = positions(args.positions)
    labels, engines = [], []
    with TemporaryDirectory() as tmp, ExitStack() as stack:
        for side, version in enumerate([args.baseline, args.candidate]):
            if version is None:
                continue
            source = not Path(version).is_file()
            binary, label = prepare(version, Path(tmp) / str(side), clock=source)
            engines.append(stack.enter_context(Engine(uci_binary(binary) if source else binary)))
            labels.append(label)
            print(f"Version {side + 1}  {label}")

        print(f"{len(cases)} positions at depth {args.depth}")
        results = measure(engines, cases, args.depth, args.repeat)

    if args.save:
        save(args.save, labels, cases, results)
    return int(bool(report(cases, results)))


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (AssertionError, BuildError, OSError, ValueError) as error:
        sys.exit(f"bench failed: {error}")
