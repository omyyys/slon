"""Fit Slon's tapered evaluation to White-relative Stockfish labels from lichess.py.

Run python3 tune/stockfish.py --features on the quiet TSV from lichess.py.
Omit --features to tune the piece-square tables instead. Compare with
python3 match/match.py . build/features/candidate --time 30 -n 200
or use build/lichess/candidate for the tables.
"""

import argparse
import hashlib
import re
import shutil
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix, vstack
from scipy.special import expit

import lichess
import tune


def split(fen):
    # Keep positions with the same pawn structure together, including colour reversals.
    ranks = fen.split()[0].split("/")
    pawns = []
    for rank in ranks:
        row = "".join("." * int(c) if c.isdigit() else c if c in "Pp" else "." for c in rank)
        pawns.append(row)
    key = min("".join(pawns), "".join(pawns[::-1]).swapcase())
    return int.from_bytes(hashlib.blake2b(key.encode(), digest_size=8).digest(), "big") % 10


def read_labels(lines):
    for line in lines:
        fen, depth, cp = line.strip().split("\t")
        yield fen, int(depth), int(cp)


def activity_batch(labels, folds, full, records, seen):
    rows, offsets, targets, groups = [], [], [], []
    for index, phase, base, counts in tune.samples(records, seen, full):
        rows.append([count * weight / full for weight in (phase, full - phase) for count in counts])
        offsets.append(base)
        targets.append(labels[index])
        groups.append(folds[index])
    matrix = csr_matrix(rows) if rows else csr_matrix((0, 0))
    return matrix, np.array(offsets), np.array(targets), np.array(groups)


def dataset(lines, binary, features=False):
    seen = set()
    blocks = []
    extract = activity_batch if features else tune.feature_batch
    for batch in lichess.batches(read_labels(lines)):
        full, rows = lichess.evaluate(binary, batch, "--features" if features else "--fen")
        labels = [cp for fen, depth, cp in batch]
        folds = [split(fen) for fen, depth, cp in batch]
        block = extract(labels, folds, full, rows, seen)
        if block[0].shape[0]:
            blocks.append(block)
    if not blocks:
        raise ValueError("no usable positions")
    matrices, bases, labels, folds = zip(*blocks)
    return vstack(matrices, format="csr"), np.concatenate(bases), np.concatenate(labels), np.concatenate(folds)


LIMITS = {
    "RESTRICTED": (10, 10),
    "SPACE": (3, 0),
    "WEAK_RING": (14, 0),
    "SHIELD": (10, 0),
    "SUPPORTED": (10, 12),
    "PHALANX": (8, 10),
    "BLOCKED_PASSER": (15, 20),
    "PAWN_THREAT": (30, 30),
    "MINOR_THREAT": (20, 20),
    "HANGING": (25, 25),
    "BISHOP_PAIR": (35, 40),
    "DEFENDED_MINOR": (12, 12),
    "OPEN_ROOK": (18, 15),
    "PASSER_KINGS": (0, 6),
    "PASSER_UNSAFE": (0, 25),
    "PASSER_CLEAR": (0, 25),
}

WEIGHTS = re.compile(r"\[ ([0-9 ]+) \] drop let (middle|ending)_weights")


def weights(source):
    tables = WEIGHTS.findall(source)
    if [name for values, name in tables] != ["middle", "ending"]:
        raise ValueError("expected middlegame and endgame weights")
    if any(len(values.split()) != len(LIMITS) for values, _ in tables):
        raise ValueError("expected one weight per feature")
    return np.array([int(x) for values, _ in tables for x in values.split()])


def feature_bounds(source):
    for i, name in enumerate(LIMITS):
        if f"const {name} {i}" not in source.splitlines():
            raise ValueError(f"unexpected index for {name}")
    return [(0, limit) for phase in zip(*LIMITS.values()) for limit in phase]


def render(source, delta):
    tables = iter(np.split(weights(source) + delta, 2))

    def replace(match):
        values = " ".join(map(str, next(tables)))
        return f"[ {values} ] drop let {match[2]}_weights"

    return WEIGHTS.sub(replace, source)


def train(matrix, base, labels, folds, target_scale, bounds=None):
    # Both engines score from White's perspective here. Fit Slon's scale on training data only.
    targets = expit(labels / target_scale)
    train, dev, test = folds >= 2, folds == 1, folds == 0
    if not all(mask.any() for mask in (train, dev, test)):
        raise ValueError("need more distinct pawn structures to split the dataset")
    print(f"Train {train.sum()}, validation {dev.sum()}, test {test.sum()}", flush=True)
    training = matrix[train], base[train], targets[train]
    validation = matrix[dev]
    errors = {}
    for strength in (0.1, 0.3, 1, 3, 10):
        delta, scale = tune.fit(*training, strength, bounds)
        errors[strength] = tune.loss(base[dev] + validation @ delta, targets[dev], scale)
        print(f"Penalty {strength:4}   validation MSE {errors[strength]:.7f}", flush=True)
    strength = min(errors, key=errors.get)
    del training, validation
    delta, scale = tune.fit(matrix[~test], base[~test], targets[~test], strength, bounds)
    print(f"Selected penalty {strength}, Slon scale {scale:.2f}, Stockfish scale {target_scale}")
    candidate = base + matrix @ delta
    for name, mask in (("Fit", ~test), ("Test", test)):
        before = tune.loss(base[mask], targets[mask], scale)
        after = tune.loss(candidate[mask], targets[mask], scale)
        print(f"{name} MSE {before:.7f} -> {after:.7f}")
    return delta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, nargs="?", default=lichess.DATA)
    parser.add_argument("--target-scale", type=int, default=180, help="Stockfish sigmoid scale in centipawns")
    parser.add_argument("--features", action="store_true", help="fit positional features on prefiltered quiet positions")
    args = parser.parse_args()
    if args.target_scale <= 0:
        parser.error("target scale must be positive")
    build = tune.ROOT / "build/features" if args.features else lichess.BUILD
    build.mkdir(parents=True, exist_ok=True)
    binary = build / "positions"
    tune.compile_extractor(tune.ROOT, binary)
    with args.data.open() as lines:
        data = dataset(lines, binary, args.features)
    folder = build / "candidate"
    if args.features:
        source = (tune.ROOT / "src/evaluate.nara").read_text()
        initial = weights(source)
        matrix, base, labels, folds = data
        # Remove the current bonus so training is reproducible after adopting a fit.
        baseline = np.round(base - matrix @ initial, 8)
        fitted = train(matrix, baseline, labels, folds, args.target_scale, feature_bounds(source))
        print("Weights", fitted)
        shutil.copytree(tune.ROOT / "src", folder / "src", dirs_exist_ok=True)
        (folder / "src/evaluate.nara").write_text(render(source, fitted - initial))
        print(f"Candidate saved in {folder}")
    else:
        delta = train(*data, args.target_scale)
        tune.save_candidate(folder, delta)


if __name__ == "__main__":
    main()
