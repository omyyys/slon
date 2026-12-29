"""Sample quiet positions from the CC0 Lichess Stockfish evaluation archive.

Install with python3 -m pip install numpy scipy zstandard.
Run python3 tune/lichess.py to stream the public archive until the phase
quotas are filled or pass a local .jsonl.zst or .jsonl file instead.
The output columns are FEN, depth and White-relative centipawns.
For a larger run use --count 1000000 --output build/lichess/million.tsv
then run python3 tune/stockfish.py build/lichess/million.tsv.
"""

import argparse
import io
from itertools import islice
import json
from pathlib import Path
import re
import subprocess
from urllib.request import urlopen

import tune

ARCHIVE = "https://database.lichess.org/lichess_db_eval.jsonl.zst"
BUILD = tune.ROOT / "build/lichess"
DATA = BUILD / "positions.tsv"
FEN = re.compile(r"[pnbrqkPNBRQK1-8/]+ [wb] (?:-|(?=[KQkq])K?Q?k?q?) (?:-|[a-h][36])")


def labels(lines, min_depth, max_cp):
    for line in lines:
        try:
            item = json.loads(line)
            fen = item["fen"]
            if not FEN.fullmatch(fen):
                continue
            evaluation = max(item["evals"], key=lambda e: e["depth"])
            depth = evaluation["depth"]
            pv = evaluation["pvs"][0]
            cp = pv.get("cp")
            if type(depth) is int and depth >= min_depth and type(cp) is int and abs(cp) <= max_cp and "mate" not in pv:
                yield fen, depth, cp
        except (ValueError, KeyError, IndexError, TypeError, AttributeError):
            continue


def records(source, min_depth, max_cp):
    stream = urlopen(source, timeout=90) if source.startswith("https://") else open(source, "rb")
    with stream:
        if source.endswith(".zst"):
            import zstandard
            with zstandard.ZstdDecompressor().stream_reader(stream, read_across_frames=True) as reader:
                yield from labels(io.BufferedReader(reader), min_depth, max_cp)
        else:
            yield from labels(stream, min_depth, max_cp)


def batches(items, size=2048):
    items = iter(items)
    while batch := list(islice(items, size)):
        yield batch


def evaluate(binary, batch, mode="--fen"):
    text = "".join(fen + "\n" for fen, depth, cp in batch)
    data = subprocess.check_output([binary, mode], input=text, text=True)
    full, *rows = data.splitlines()
    return int(full), rows


def band(phase):
    return int(phase > 8) + int(phase > 16)


def collect(items, binary, count, output):
    quotas = [(count + i) // 3 for i in range(3)]
    counts = [0, 0, 0]
    seen = set()

    def candidates():
        for fen, depth, cp in items:
            pieces = fen.split()[0].lower()
            phase = pieces.count("n") + pieces.count("b") + 2 * pieces.count("r") + 4 * pieces.count("q")
            group = band(phase)
            if counts[group] < quotas[group]:
                yield fen, depth, cp

    for batch in batches(candidates()):
        _, rows = evaluate(binary, batch)
        for row in rows:
            index, _, key, phase, _ = row.split(maxsplit=4)
            group = band(int(phase))
            if counts[group] == quotas[group] or key in seen:
                continue
            fen, depth, cp = batch[int(index)]
            output.write(f"{fen}\t{depth}\t{cp}\n")
            seen.add(key)
            counts[group] += 1
            if len(seen) % 25000 == 0:
                print(f"{len(seen)} positions, endgame/middle/early {counts}", flush=True)
        if counts == quotas:
            break
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", nargs="?", default=ARCHIVE)
    parser.add_argument("--count", type=int, default=250000)
    parser.add_argument("--min-depth", type=int, default=18)
    parser.add_argument("--max-cp", type=int, default=500)
    parser.add_argument("--output", type=Path, default=DATA)
    args = parser.parse_args()
    if min(args.count, args.min_depth, args.max_cp) <= 0:
        parser.error("count, min-depth and max-cp must be positive")

    BUILD.mkdir(parents=True, exist_ok=True)
    binary = BUILD / "positions"
    tune.compile_extractor(tune.ROOT, binary)
    items = records(args.source, args.min_depth, args.max_cp)
    with args.output.open("x") as output:
        counts = collect(items, binary, args.count, output)
    print(f"Saved {sum(counts)} positions to {args.output}")
    if sum(counts) < args.count:
        raise SystemExit(f"Archive ended before filling quotas, endgame/middle/early {counts}")


if __name__ == "__main__":
    main()
