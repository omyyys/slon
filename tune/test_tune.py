import io
import json
from pathlib import Path
import shutil
import tempfile
import unittest

import numpy as np

import lichess
import stockfish
import tune


class TuningTests(unittest.TestCase):
    def test_labels(self):
        fen = "4k3/8/8/8/4P3/8/8/4K3 b - -"

        def record(depth, pv):
            return json.dumps({"fen": fen, "evals": [
                {"depth": depth, "pvs": [pv, {"cp": 31}]},
                {"depth": 16, "pvs": [{"cp": 19}]},
            ]})

        lines = ["{", "{}", record(18, {"cp": -500}), record(22, {"mate": 2}),
                 record(17, {"cp": 0}), record(20, {"cp": 501})]
        self.assertEqual(list(lichess.labels(lines, 18, 500)), [(fen, 18, -500)])
        reverse = "4k3/8/8/4p3/8/8/8/4K3 w - -"
        self.assertEqual(stockfish.split(fen), stockfish.split(reverse))

    def test_collection(self):
        late = "4k3/8/8/8/4P3/8/8/4K3 b - -"
        middle = "r2k2r1/pppb1p1p/2p5/8/3Bn3/8/PPP2PPP/2KR1B1R b - -"
        early = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq -"
        check = "4k3/8/8/8/4R3/8/8/4K3 b - -"
        draw = "4k3/8/8/8/8/8/8/4K3 b - -"
        capture = "4k3/8/8/8/3q4/8/8/3RK3 w - -"
        items = [(fen, 20, i) for i, fen in enumerate(
            [check, draw, capture, late, late, middle, early, early])]
        with tempfile.TemporaryDirectory() as folder:
            binary = Path(folder) / "positions"
            tune.compile_extractor(tune.ROOT, binary)
            output = io.StringIO()
            self.assertEqual(lichess.collect(items, binary, 6, output), [1, 1, 1])
            output.seek(0)
            _, _, labels, _ = stockfish.dataset(output, binary)
            np.testing.assert_array_equal(labels, [3, 5, 6])

    def test_grouping(self):
        with tempfile.TemporaryDirectory() as folder:
            log = Path(folder) / "games.txt"
            names = ["Italian", "Italian + d2d3 a7a6", "French", "Dutch"]
            log.write_text("".join(
                f"game {i}\nwhite: A\nblack: B\nopening: {name}\nresult: 1-0, checkmate\nline{i}\n\n"
                for i, name in enumerate(names)))
            games = tune.read_games([log, log])
            self.assertEqual(len(games), 4)
            folds = tune.split_games(games, 821)
            self.assertEqual(folds[0], folds[1])
            self.assertEqual(set(folds), {-1, 0, 1})

    def test_fit(self):
        games = {"a": ("A", 1), "b": ("B", 0), "c": ("C", 1)}
        rows = ["0 12 101 24 0 0 0 50", "1 15 102 24 0 0 0 -50", "2 12 103 0 0 0 0 50"]
        matrix, base, targets, groups = tune.features(games, [0, 1, -1], 24, rows + rows)
        self.assertEqual(len(groups), 3)
        delta, scale = tune.fit(matrix, base, targets, 3)
        self.assertLess(tune.loss(base + matrix @ delta, targets, scale), tune.loss(base, targets, scale))

    def test_small_gradient(self):
        rows = [f"{i} 0 {i} 24 0 0 0 50" for i in range(100)]
        matrix, base, targets, _ = tune.feature_batch([0.51] * 100, [0] * 100, 24, rows, set())
        delta, scale = tune.fit(matrix, base, targets, 0.1)
        self.assertLess(tune.loss(base + matrix @ delta, targets, scale), tune.loss(base, targets, scale))

    def test_render_against_engine(self):
        games = {
            "e2e4 e7e5 g1f3 b8c6 f1c4 g8f6 b1c3 f8b4 f3g5 e8g8 a2a3 b4c3 d2c3 d7d6 c1e3 h7h6": ("A", 1),
            "e2e4 e7e5 g1f3 b8c6 b1c3 g8f6 d2d4 f8b4 c1g5 b4c3 b2c3 h7h6 g5f6 d8f6 d4d5 c6e7": ("B", 0),
            "e2e4 e7e5 f1c4 g8f6 d2d3 c7c6 g1f3 d7d5 e4d5 c6d5 c4b5 c8d7 b1c3 d5d4 b5d7 b8d7": ("C", 0.5),
        }
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            shutil.copytree(tune.ROOT / "src", root / "src")
            (root / "tune").mkdir()
            shutil.copy(tune.ROOT / "tune/positions.nara", root / "tune")
            full, rows = tune.extract(games, root, root / "initial")
            matrix, base, _, _ = tune.features(games, [0, 1, -1], full, rows)
            delta = np.arange(2 * tune.SIZE) % 9 - 4
            scores = root / "src/scores.nara"
            scores.write_text(tune.render(scores.read_text(), delta))
            _, updated = tune.extract(games, root, root / "candidate")
            actual = {r.split()[2]: int(r.split()[6]) for r in updated}
            expected = np.trunc(np.round(base + matrix @ delta, 8))
            for row, value in zip(rows, expected):
                self.assertEqual(actual[row.split()[2]], value)

    def test_feature_weights_against_engine(self):
        batch = [
            ("4k3/8/8/4n3/3P4/2P5/8/4K3 b - -", 22, 1),
            ("4k3/8/4r3/8/3N4/2P5/8/K7 w - -", 25, 2),
            ("6k1/8/8/5N2/8/8/5PPP/6K1 w - -", 28, 3),
        ]
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            shutil.copytree(tune.ROOT / "src", root / "src")
            (root / "tune").mkdir()
            shutil.copy(tune.ROOT / "tune/positions.nara", root / "tune")
            binary = root / "positions"
            tune.compile_extractor(root, binary)
            full, rows = lichess.evaluate(binary, batch, "--features")
            self.assertEqual(len(rows), len(batch))
            matrix, base, labels, _ = stockfish.activity_batch([1, 2, 3], [0, 1, 2], full, rows + rows, set())
            np.testing.assert_array_equal(labels, [1, 2, 3])
            path = root / "src/evaluate.nara"
            delta = np.arange(matrix.shape[1]) + 1
            path.write_text(stockfish.render(path.read_text(), delta))
            tune.compile_extractor(root, binary)
            _, updated = lichess.evaluate(binary, batch, "--features")
            actual = [int(row.split()[6]) for row in updated]
            np.testing.assert_array_equal(actual, np.trunc(np.round(base + matrix @ delta, 8)))


if __name__ == "__main__":
    unittest.main()
