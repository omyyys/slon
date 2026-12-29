"""Fit Slon's tapered piece values to saved self-play results.

Use game logs from match/match.py --save with at least three opening families.
Install numpy and scipy, run python3 tune/tune.py build/*/games.txt
then python3 match/match.py . build/tuned --time 30 -n 200.
The candidate is a separate source tree. Only scores.sbpl changes.
The loss is mean squared error between expected White points and the result.
Files are mirrored to share data. Capture ordering keeps its original values.
"""

import argparse
import os
from pathlib import Path
import random
import re
import shutil
import subprocess

import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.sparse import csr_matrix
from scipy.special import expit

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "build" / "tuned"
KINDS = ("pawn", "knight", "bishop", "rook", "queen", "king")
SQUARES = len(KINDS) * 32
SIZE = SQUARES + 5
RESULTS = {"1-0": 1.0, "1/2-1/2": 0.5, "0-1": 0.0}


def read_games(paths):
    games = {}
    for path in paths:
        for block in path.read_text().strip().split("\n\n"):
            _, _, _, opening, result, moves = block.splitlines()
            score, reason = result.removeprefix("result: ").split(", ", 1)
            if reason not in ("checkmate", "stalemate", "insufficient material", "repetition or fifty quiet moves"):
                continue
            family = opening.removeprefix("opening: ").split(" + ")[0]
            games[moves] = family, RESULTS[score]
    return games


def split_games(games, seed):
    families = sorted({family for family, score in games.values()})
    if len(families) < 3:
        raise ValueError("need games from at least three opening families")
    random.Random(seed).shuffle(families)
    holdout = max(1, len(families) // 5)
    folds = {family: -1 if i < holdout else (i - holdout) % 5 for i, family in enumerate(families)}
    return np.array([folds[family] for family, score in games.values()])


def compile_extractor(root, binary):
    compiler = os.environ.get("SBPL", ROOT.parent / "sbplsbpl" / "sbpl")
    subprocess.run([compiler, "-s", "-o", binary, root / "tune/positions.sbpl"], check=True)


def extract(games, root, binary):
    compile_extractor(root, binary)
    data = subprocess.check_output([binary], input="\n".join(games) + "\n", text=True)
    full, *records = data.splitlines()
    return int(full), records


def column(kind, square):
    rank, file = divmod(square, 8)
    return kind * 32 + rank * 4 + min(file, 7 - file)


def features(games, folds, full, records):
    results = [score for family, score in games.values()]
    batch = feature_batch(results, folds, full, records, set())
    if -1 not in batch[3] or len(set(batch[3])) < 3:
        raise ValueError("need quiet positions in training, cross-validation and held-out games")
    return batch


def samples(records, seen, full):
    for record in records:
        game, ply, key, phase, middle, ending, score, *values = map(int, record.split())
        if key in seen:
            continue
        seen.add(key)
        base = (middle * phase + ending * (full - phase)) / full
        if int(base) != score:
            raise ValueError(f"evaluation mismatch in game {game + 1} at ply {ply}")
        yield game, phase, base, values


def feature_batch(results, folds, full, records, seen):
    rows, cols, values, offsets, targets, groups = [], [], [], [], [], []
    for game, phase, base, pieces in samples(records, seen, full):
        for piece in pieces:
            kind, square = divmod(abs(piece) - 1, 64)
            sign = 1 if piece > 0 else -1
            for start, weight in ((0, phase), (SIZE, full - phase)):
                if not weight:
                    continue
                rows.append(len(targets))
                cols.append(start + column(kind, square))
                values.append(sign * weight / full)
                if kind < 5:
                    rows.append(len(targets))
                    cols.append(start + SQUARES + kind)
                    values.append(sign * weight / full)
        offsets.append(base)
        targets.append(results[game])
        groups.append(folds[game])

    matrix = csr_matrix((values, (rows, cols)), shape=(len(targets), SIZE * 2))
    matrix.eliminate_zeros()
    return matrix, np.array(offsets), np.array(targets), np.array(groups)


def loss(scores, targets, scale):
    # Preserve SBPL integer division at exact centipawn boundaries.
    points = expit(np.trunc(np.round(scores, 8)) / scale)
    return np.mean((points - targets) ** 2)


def fit(matrix, base, targets, strength, bounds=None):
    scale = minimize_scalar(lambda s: loss(base, targets, s), bounds=(30, 600), method="bounded").x
    if bounds is None:
        bounds = [(-25, 25)] * (2 * SIZE)
        penalty = strength * np.tile([5e-8] * SQUARES + [2e-8] * 5, 2)
    else:
        penalty = np.full(len(bounds), strength * 5e-8)

    # Use a smooth loss for the gradient and integer weights for validation.
    def objective(delta):
        prediction = expit((base + matrix @ delta) / scale)
        error = prediction - targets
        gradient = matrix.T @ (error * prediction * (1 - prediction))
        return (np.mean(error ** 2) + penalty @ (delta ** 2),
                2 * gradient / (scale * len(targets)) + 2 * penalty * delta)

    result = minimize(objective, np.zeros(len(bounds)), jac=True, method="L-BFGS-B",
                      bounds=bounds, options={"gtol": 1e-9, "ftol": 1e-13})
    if not result.success:
        raise ValueError(result.message)
    return np.rint(result.x).astype(int), scale


def select_penalty(matrix, base, targets, groups):
    folds = np.unique(groups)
    errors = {}
    for strength in (1, 3, 10, 30, 100):
        errors[strength] = 0
        for fold in folds:
            test = groups == fold
            delta, scale = fit(matrix[~test], base[~test], targets[~test], strength)
            scores = base[test] + matrix[test] @ delta
            errors[strength] += sum(test) * loss(scores, targets[test], scale) / len(base)
        print(f"Penalty {strength:3}   cross-validation MSE {errors[strength]:.6f}")
    return min(errors, key=errors.get)


def render(source, delta):
    for start, suffix in ((0, ""), (SIZE, "_endgame")):
        for kind, name in enumerate(KINDS):
            table = name + suffix + "_squares"
            pattern = r"\[\n([\s\d-]+)\] drop let " + table + r"\b"
            match = re.search(pattern, source)
            if not match or len(match[1].split()) != 64:
                raise ValueError(f"expected 64 entries in {table}")
            scores = list(map(int, match[1].split()))
            # A uniform offset changes material without changing capture ordering.
            material = delta[start + SQUARES + kind] if kind < 5 else 0
            for square in range(64):
                if kind == 0 and square // 8 in (0, 7):
                    continue
                scores[square] += material + delta[start + column(kind, square)]
            text = "".join("   " + "".join(f"{x:4d}" for x in scores[i:i+8]) + "\n"
                           for i in range(0, 64, 8))
            source = source[:match.start(1)] + text + source[match.end(1):]
    return source


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("games", type=Path, nargs="+")
    parser.add_argument("--seed", type=int, default=821)
    args = parser.parse_args()
    games = read_games(args.games)
    folds = split_games(games, args.seed)
    BUILD.mkdir(parents=True, exist_ok=True)
    full, records = extract(games, ROOT, BUILD / "positions")
    matrix, base, targets, groups = features(games, folds, full, records)
    valid = groups == -1
    training = matrix[~valid], base[~valid], targets[~valid]
    strength = select_penalty(*training, groups[~valid])
    delta, scale = fit(*training, strength)
    candidate = base + matrix @ delta
    print(f"{len(games)} games, {sum(folds == -1)} held out, penalty {strength}, sigmoid scale {scale:.2f}")
    for label, mask in (("Training", ~valid), ("Validation", valid)):
        before = loss(base[mask], targets[mask], scale)
        after = loss(candidate[mask], targets[mask], scale)
        print(f"{label} ({sum(mask)} positions) MSE {before:.6f} -> {after:.6f}")
    if loss(candidate[valid], targets[valid], scale) >= loss(base[valid], targets[valid], scale):
        print("No improvement on held-out games. Keep the baseline weights.")

    save_candidate(BUILD, delta)


def save_candidate(folder, delta):
    output = folder / "src"
    shutil.copytree(ROOT / "src", output, dirs_exist_ok=True)
    scores = output / "scores.sbpl"
    scores.write_text(render(scores.read_text(), delta))
    print(f"Candidate saved in {folder}")


if __name__ == "__main__":
    main()
